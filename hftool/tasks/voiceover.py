"""Voiceover pipeline task.

Orchestrates script parsing, TTS generation per segment, audio merging,
and optional video muxing. Supports three entry points:

  A. Auto-voiceover: video → scene detection → VLM analysis → script → TTS → merge
  B. Re-voice: video → extract audio → ASR → script → TTS → merge
  C. Manual script: script file → TTS → merge (original, unchanged)

Supports every catalog TTS model that loads in-process (Kokoro, Chatterbox, Phonon, Bark, MMS-TTS).
Models that run only in an isolated environment (Ming) are rejected up front.
"""

import errno
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import time
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from hftool.io.script_parser import ScriptData, ScriptSegment, parse_script
from hftool.io.audio_mixer import SegmentAudio, merge_segments, merge_with_video
from rich.markup import escape

if TYPE_CHECKING:
    from hftool.core.models import ModelInfo

# Chatterbox has one expressiveness setting (exaggeration), so a script "emotion"
# selects its intensity. docs/voiceover.md documents these names.
EMOTION_LEVELS: Dict[str, float] = {
    "flat": 0.0,
    "calm": 0.25,
    "neutral": 0.4,
    "expressive": 0.6,
    "excited": 0.8,
    "dramatic": 1.0,
}


# A script-supplied voice for a model that takes voice names. Letters, digits, "_" and "-" make a name;
# "," keeps Kokoro voice blends ("af_heart,am_adam"). Kokoro loads a value that ends in ".pt" or contains
# a path as a file with torch.load, so separators, dots and "~" must never get through.
_VOICE_NAME_RE = re.compile(r"[A-Za-z0-9_,-]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


# Windows lacks O_NOFOLLOW and O_NONBLOCK; O_BINARY exists only there.
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_BINARY = getattr(os, "O_BINARY", 0)
_SEGMENT_SIDECAR_RE = re.compile(r"^seg_\d+\.json$")


def _open_regular_file(path: str, follow_symlinks: bool = True) -> Optional[int]:
    """Open a file read-only and return the descriptor, or None unless it is a regular file.

    Opening never blocks (a FIFO opens at once) and the type is checked on the descriptor, so a device or a
    pipe is never read. With ``follow_symlinks=False`` a symbolic link is refused.
    """
    flags = os.O_RDONLY | _NONBLOCK | _BINARY | (0 if follow_symlinks else _NOFOLLOW)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return None
    try:
        is_regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
    except OSError:
        is_regular = False
    if not is_regular:
        os.close(descriptor)
        return None
    return descriptor


def _file_sha256(path: str, follow_symlinks: bool = True) -> Optional[str]:
    """SHA-256 hex digest of a regular file's content, or None when it cannot be read."""
    descriptor = _open_regular_file(path, follow_symlinks)
    if descriptor is None:
        return None
    digest = hashlib.sha256()
    try:
        with os.fdopen(descriptor, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _remove_quietly(path: str) -> None:
    """Remove a temporary file if it is still there."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _create_temp_file(directory: str, prefix: str, suffix: str) -> Tuple[int, str]:
    """Create a new, unpredictably named file in ``directory``; return its write descriptor and path.

    Like ``mkstemp`` (exclusive creation, so an existing name or link is never opened), but the file gets the
    permissions of a file written directly (0666 less the umask) instead of 0600, because it is moved into place
    as a segment, the merged narration or, through it, the user's output.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _BINARY
    for _ in range(100):
        path = os.path.join(directory, f"{prefix}{secrets.token_hex(8)}{suffix}")
        try:
            return os.open(path, flags, 0o666), path
        except FileExistsError:
            continue
    raise FileExistsError(errno.EEXIST, "No unused temporary file name", directory)


def _make_temp_file(directory: str, prefix: str, suffix: str) -> str:
    """Create an empty, uniquely named file in ``directory`` and return its path."""
    descriptor, path = _create_temp_file(directory, prefix, suffix)
    os.close(descriptor)
    return path


def printable(value: Any) -> str:
    """``str(value)`` with control characters shown as ``\\xNN`` escapes, for logs and error messages."""
    return _CONTROL_CHARS_RE.sub(lambda match: f"\\x{ord(match.group()):02x}", str(value))


def _unit_interval(value: float) -> Optional[float]:
    return float(value) if 0.0 <= value <= 1.0 else None


def emotion_level(emotion: Any) -> Optional[float]:
    """Map a script ``emotion`` (a name or a number from 0.0 to 1.0) to an intensity, or None."""
    if emotion is None or isinstance(emotion, bool):
        return None
    if isinstance(emotion, (int, float)):
        return _unit_interval(emotion)
    if not isinstance(emotion, str):
        return None
    name = emotion.strip().lower()
    if name in EMOTION_LEVELS:
        return EMOTION_LEVELS[name]
    try:
        return _unit_interval(float(name))
    except ValueError:
        return None


def resolve_voiceover_tts_model(tts_model: str) -> Tuple[str, "ModelInfo"]:
    """Return the catalog key and entry of a TTS model the voiceover pipeline can load.

    Accepts a catalog key, alias or repo id. Voiceover loads its TTS model in-process,
    so a model that runs only in an isolated environment is rejected.
    """
    from hftool.core.models import get_model_key, get_models_for_task
    from hftool.utils.errors import HFToolError

    models = get_models_for_task("text-to-speech")
    supported = ", ".join(key for key, info in models.items() if not info.environment)
    keys_by_lower_name = {name.lower(): name for name in models}
    try:
        key = get_model_key("text-to-speech", keys_by_lower_name.get(tts_model.lower(), tts_model))
    except ValueError:
        raise HFToolError(
            f"Unknown TTS model '{printable(tts_model)}' for voiceover. Supported models: {supported}.",
            suggestion="List text-to-speech models with: hftool models -t text-to-speech. To use another Hub "
            "model, register it as a text-to-speech model first (in the TUI, press f to find it and i to "
            "install it for the text-to-speech task), then pass its repository id to --tts-model.",
            sanitize=False,  # a repository id is not a path; the generic pass would drop its '/'
        ) from None
    info = models[key]
    if info.environment:
        raise HFToolError(
            f"TTS model '{key}' runs only in its isolated environment, and voiceover loads its TTS "
            f"model in-process. Supported models: {supported}.",
            suggestion=f"Choose a supported model with --tts-model, or use '{key}' for single lines: "
            f"hftool -t tts -m {key}",
        )
    return key, info


class VoiceoverTask:
    """Voiceover pipeline orchestrator.

    Entry points:
    - run()        → Entry Point C (manual script → TTS → merge)
    - run_auto()   → Entry Point A (video → VLM → script → TTS → merge)
    - run_revoice() → Entry Point B (video → ASR → script → TTS → merge)
    """

    # Fit-mode tuning (used when fit_narration=True).
    FIT_GAP_MS = 150          # minimum silent gap inserted between segments
    FIT_TAIL_MARGIN_MS = 300  # extra video tail beyond narration end

    # Bump when segment audio can change for the same key inputs (for example a changed default inside a
    # TTS runner) or when the sidecar format changes.
    SEGMENT_KEY_VERSION = 1
    SEGMENT_KEY_MAX_BYTES = 4096  # a real sidecar is about 200 bytes; anything larger is not ours

    def __init__(
        self,
        device: str = "auto",
        dtype: Optional[str] = None,
        tts_model: str = "kokoro",
        voice: Optional[str] = None,
        voice_ref: Optional[str] = None,
        exaggeration: float = 0.4,
        segments_dir: Optional[str] = None,
        vlm_model: str = "qwen3-vl-8b",
        narration_style: str = "tutorial",
        scene_threshold: float = 3.0,
        no_edit: bool = False,
        save_script: Optional[str] = None,
        regenerate: bool = False,
    ):
        self.device = device
        self.dtype = dtype
        self.tts_model = tts_model
        self.voice = voice
        self.voice_ref = voice_ref
        self.exaggeration = exaggeration
        self.segments_dir = segments_dir
        self.vlm_model = vlm_model
        self.narration_style = narration_style
        self.scene_threshold = scene_threshold
        self.scene_grouping = True
        self.no_edit = no_edit
        self.save_script = save_script
        self.regenerate = regenerate
        self._catalog_traits: Optional[Tuple[str, Optional[str]]] = None
        self._file_hashes: Dict[str, Optional[str]] = {}
        self._tts_task = None
        self._vlm_task = None
        self._console = None
        self.log_callback = None
        self.progress_callback = None

    def _get_console(self):
        """Get or create a Rich console for progress reporting."""
        if self._console is None:
            try:
                from rich.console import Console
                self._console = Console()
            except ImportError:
                self._console = None
        return self._console

    def _log(self, message: str) -> None:
        """Print a status message."""
        if self.log_callback:
            self.log_callback(message)
            return
        console = self._get_console()
        if console:
            console.print(message)
        else:
            print(message)

    def validate_tts_model(self) -> Tuple[str, "ModelInfo"]:
        """Resolve ``tts_model`` against the catalog; fails before any pipeline work starts."""
        return resolve_voiceover_tts_model(self.tts_model)

    def _apply_default_voice(self, model_info: "ModelInfo") -> None:
        """Use the catalog's default voice when the user chose none."""
        if not self.voice:
            self.voice = model_info.inference_defaults.get("voice")

    def _voice_traits(self) -> Tuple[str, Optional[str]]:
        """Return (voice kind, emotion kwarg name) of the TTS model.

        Before the model is loaded the traits are derived from the catalog repository id the way the loader
        detects the model type, so reuse can be decided without loading.
        """
        if self._tts_task is not None and self._tts_task._pipeline is not None:
            pipeline = self._tts_task._pipeline
            return self._tts_task.voice_kind(pipeline), self._tts_task.emotion_param(pipeline)
        if self._catalog_traits is None:
            from hftool.tasks.text_to_speech import TextToSpeechTask

            _, model_info = self.validate_tts_model()
            model_type = TextToSpeechTask(device=self.device, dtype=self.dtype)._detect_model_type(model_info.repo_id)
            self._catalog_traits = (
                TextToSpeechTask.VOICE_KINDS.get(model_type, "none"),
                TextToSpeechTask.EMOTION_PARAMS.get(model_type),
            )
        return self._catalog_traits

    def _load_tts(self) -> None:
        """Load the TTS task and model, downloading if needed."""
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.core.download import ensure_model_available

        _, model_info = self.validate_tts_model()
        self._tts_task = TextToSpeechTask(device=self.device, dtype=self.dtype)

        # Auto-install pip dependencies and download model if needed
        self._log(f"  Ensuring TTS model: {model_info.name} ({model_info.size_str})...")
        model_path = ensure_model_available(
            repo_id=model_info.repo_id,
            size_gb=model_info.size_gb,
            task_name="text-to-speech",
            model_name=model_info.name,
            # Ask by default like every other task; HFTOOL_AUTO_DOWNLOAD or auto_download = true opts in.
            auto_download=False,
            pip_dependencies=model_info.pip_dependencies,
            gated=model_info.gated,
            revision=model_info.revision,
            ignore_patterns=model_info.ignore_patterns,
        )
        # Load the pinned local snapshot, as `hftool run` does.
        model_id = str(model_path)
        # A voice the user did not choose comes from the model's catalog defaults,
        # so each TTS model gets a voice it actually has.
        self._apply_default_voice(model_info)

        load_kwargs = {}
        if self.voice_ref:
            load_kwargs["voice_ref"] = self.voice_ref

        self._log(f"  Loading TTS model: {self.tts_model}")
        pipeline = self._tts_task.load_pipeline(model_id, **load_kwargs)
        self._tts_task._pipeline = pipeline

    def _get_segments_dir(self, output_path: str) -> str:
        """Determine segments directory."""
        if self.segments_dir:
            return self.segments_dir

        # Default: alongside output file
        output_dir = os.path.dirname(os.path.abspath(output_path))
        return os.path.join(output_dir, "voiceover_segments")

    def _segment_infer_kwargs(self, segment: ScriptSegment) -> Dict[str, Any]:
        """Inference kwargs for one segment: its own voice and emotion, else the run-wide options."""
        kind, param = self._voice_traits()
        infer_kwargs: Dict[str, Any] = {}
        if kind == "name":
            voice = segment.voice or self.voice
            if voice:
                infer_kwargs["voice"] = voice
        elif kind == "reference":
            voice_ref = segment.voice or self.voice_ref
            if voice_ref:
                infer_kwargs["voice_ref"] = voice_ref
        if param:
            level = emotion_level(segment.emotion)
            infer_kwargs[param] = self.exaggeration if level is None else level
        return infer_kwargs

    def _validate_voices(self, script: ScriptData) -> None:
        """Voice checks that need no loaded model; run for the whole script before anything is loaded."""
        from hftool.utils.errors import HFToolError

        for seg in script.segments:
            if seg.voice is not None and not isinstance(seg.voice, str):
                raise HFToolError(f"Segment {printable(seg.id)}: 'voice' must be a string")

        kind, _ = self._voice_traits()
        if kind == "none":
            if self.voice:
                raise HFToolError(
                    f"--voice: TTS model '{self.tts_model}' has no selectable voices.",
                    suggestion="Remove --voice, or choose a TTS model that has voices.",
                )
            for seg in script.segments:
                if seg.voice:
                    raise HFToolError(
                        f"Segment {printable(seg.id)}: TTS model '{self.tts_model}' has no selectable voices.",
                        suggestion="Remove the segment's 'voice' field, or choose a TTS model that has voices.",
                    )
            return
        if kind == "name":
            for seg in script.segments:
                if seg.voice:
                    self._require_voice_name(seg)

    def _check_voices(self, script: ScriptData) -> None:
        """Check every voice the run will use, before any audio is generated."""
        from hftool.utils.errors import HFToolError

        self._validate_voices(script)
        pipeline = self._tts_task._pipeline
        kind, _ = self._voice_traits()
        if kind == "none":
            return

        voices: List[Tuple[str, str]] = []
        if kind == "reference" and self.voice_ref:
            voices.append(("--voice-ref", self.voice_ref))
        elif kind == "name" and self.voice:
            # The run-wide --voice is typed by the user, who may legitimately name a voice file, so it is
            # not restricted to voice names. Only script-supplied voices are untrusted (see below).
            voices.append(("--voice", self.voice))
        for seg in script.segments:
            if not seg.voice:
                continue
            voices.append((f"Segment {printable(seg.id)}", seg.voice))

        checked = set()
        for source, voice in voices:
            if voice in checked:
                continue
            checked.add(voice)
            try:
                self._tts_task.check_voice(pipeline, voice)
            except HFToolError as exc:
                raise HFToolError(
                    printable(f"{source}: {exc.message}"),
                    suggestion=exc.suggestion,
                    original_error=exc.original_error,
                    sanitize=False,  # exc.message is already sanitised; a second pass would mangle paths
                ) from exc

    @staticmethod
    def _require_voice_name(segment: ScriptSegment) -> None:
        """Reject a script voice that is not a plain voice name before it reaches the TTS handler."""
        from hftool.utils.errors import HFToolError, sanitize_path

        if not _VOICE_NAME_RE.fullmatch(segment.voice):
            raise HFToolError(
                f"Segment {printable(segment.id)}: voice '{printable(sanitize_path(segment.voice))}' "
                "is not a valid voice name.",
                suggestion="Use a voice name made of letters, digits, '_' and '-' (',' blends Kokoro voices). "
                "Paths and file names are not accepted in a script.",
                sanitize=False,  # the generic pass would merge path segments into a different name
            )

    def _warn_about_emotions(self, script: ScriptData) -> None:
        """Warn once per run about script emotions the TTS model cannot honour."""
        emotions = [seg.emotion for seg in script.segments if seg.emotion is not None and seg.emotion != ""]
        if not emotions:
            return
        if self._tts_task.emotion_param(self._tts_task._pipeline) is None:
            self._log(
                f"[yellow]Warning:[/yellow] TTS model '{self.tts_model}' has no emotion control; "
                f"'emotion' is ignored for {len(emotions)} segment(s)."
            )
            return
        unknown = sorted({escape(printable(value)) for value in emotions if emotion_level(value) is None})
        if unknown:
            names = ", ".join(EMOTION_LEVELS)
            self._log(
                f"[yellow]Warning:[/yellow] Unrecognised emotion value(s): {', '.join(unknown)}. "
                f"Those segments use exaggeration {self.exaggeration}. "
                f"Use a number from 0.0 to 1.0 or one of: {names}."
            )

    def _generate_segment(
        self,
        segment: ScriptSegment,
        seg_path: str,
        index: int,
        total: int,
    ) -> float:
        """Generate TTS audio for a single segment.

        Returns:
            Duration of generated audio in seconds
        """
        self._log(
            f"  [{index}/{total}] Seg {escape(printable(segment.id))} @ {segment.start_ms / 1000:.0f}s"
        )

        t0 = time.time()

        result = self._tts_task.run_inference(
            self._tts_task._pipeline, segment.text, **self._segment_infer_kwargs(segment)
        )

        self._tts_task.save_output(result, seg_path)

        elapsed = time.time() - t0
        sample_rate = result.get("sampling_rate", 24000)
        audio = result.get("audio")

        if hasattr(audio, "shape"):
            # numpy array or torch tensor
            n_samples = audio.shape[-1] if len(audio.shape) > 1 else audio.shape[0]
            duration = n_samples / sample_rate
        else:
            duration = 0.0

        self._log(
            f"           generated {duration:.1f}s audio in {elapsed:.1f}s"
        )

        if self.progress_callback:
            self.progress_callback(index, total)

        return duration

    def _file_fingerprint(self, path: str) -> Optional[str]:
        """Content hash of a file a segment depends on, cached for the run."""
        if path not in self._file_hashes:
            self._file_hashes[path] = _file_sha256(path)
        return self._file_hashes[path]

    def _segment_key(self, segment: ScriptSegment, model_info: "ModelInfo") -> str:
        """Hash of everything that shapes the audio of one segment."""
        # The voice traits are part of the payload: a key computed before the model loads can then only match
        # a stored key when the predicted traits equal the real ones. The local model path is never included.
        kind, emotion_param = self._voice_traits()
        kwargs = self._segment_infer_kwargs(segment)
        payload = {
            "version": self.SEGMENT_KEY_VERSION,
            "repo_id": model_info.repo_id,
            "revision": model_info.revision,
            "voice_kind": kind,
            "emotion_param": emotion_param,
            "text": segment.text,
            "kwargs": kwargs,
            "files": {
                name: self._file_fingerprint(value)
                for name, value in kwargs.items()
                if isinstance(value, str) and os.path.isfile(value)
            },
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=repr)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _segment_keys(self, script: ScriptData) -> List[str]:
        """Reuse key of every segment, in script order."""
        _, model_info = self.validate_tts_model()
        return [self._segment_key(seg, model_info) for seg in script.segments]

    @staticmethod
    def _segment_key_path(seg_path: str) -> str:
        """Sidecar path that holds the reuse key of a segment WAV."""
        return os.path.splitext(seg_path)[0] + ".json"

    @staticmethod
    def _read_segment_record(path: str) -> Optional[Dict[str, Any]]:
        """Read a sidecar defensively; anything unreadable, oversized or not an object is None."""
        limit = VoiceoverTask.SEGMENT_KEY_MAX_BYTES
        descriptor = _open_regular_file(path, follow_symlinks=False)
        if descriptor is None:
            return None
        try:
            with os.fdopen(descriptor, "rb") as handle:
                if os.fstat(handle.fileno()).st_size > limit:
                    return None
                data = handle.read(limit + 1)
            if len(data) > limit:
                return None
            record = json.loads(data.decode("utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        return record if isinstance(record, dict) else None

    def _is_segment_reusable(self, seg_path: str, key: str) -> bool:
        """True when the WAV is the exact file hftool wrote for this key."""
        record = self._read_segment_record(self._segment_key_path(seg_path))
        if record is None:
            return False
        if record.get("version") != self.SEGMENT_KEY_VERSION or record.get("key") != key:
            return False
        wav_hash = _file_sha256(seg_path, follow_symlinks=False)
        return wav_hash is not None and record.get("wav_sha256") == wav_hash

    def _pending_segments(self, seg_paths: List[str], keys: List[str]) -> Set[int]:
        """Indexes of the segments that must be generated."""
        if self.regenerate:
            return set(range(len(seg_paths)))
        return {i for i, (path, key) in enumerate(zip(seg_paths, keys)) if not self._is_segment_reusable(path, key)}

    def _write_segment_key(self, seg_path: str, key: str, wav_sha256: str) -> None:
        """Write the sidecar through a temporary file; a link planted at the final name is replaced, not followed."""
        record = {"version": self.SEGMENT_KEY_VERSION, "key": key, "wav_sha256": wav_sha256}
        key_path = self._segment_key_path(seg_path)
        descriptor, tmp_path = _create_temp_file(os.path.dirname(seg_path), ".seg_", ".tmp.json")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(record, handle, sort_keys=True)
            os.replace(tmp_path, key_path)
        finally:
            _remove_quietly(tmp_path)

    def _generate_segment_file(self, segment: ScriptSegment, seg_path: str, key: str, index: int, total: int) -> None:
        """Generate a segment into a temporary file, move it into place, then record its key."""
        # Must end in .wav (save_audio picks the format from the extension); the leading dot keeps it out of
        # seg_*.wav.
        tmp_path = _make_temp_file(os.path.dirname(seg_path), ".seg_", ".tmp.wav")
        try:
            self._generate_segment(segment, tmp_path, index, total)
            wav_hash = _file_sha256(tmp_path, follow_symlinks=False)
            if wav_hash is None:
                from hftool.utils.errors import HFToolError

                raise HFToolError("A generated segment could not be read back.")
            os.replace(tmp_path, seg_path)
        finally:
            _remove_quietly(tmp_path)
        # Only after the WAV is complete and in place.
        self._write_segment_key(seg_path, key, wav_hash)

    def _index_segment_sources(self, seg_dir: str, wanted_keys: Set[str]) -> Dict[str, Tuple[str, str]]:
        """Map each wanted key to a (WAV path, WAV hash) already in the folder, whatever its segment number."""
        index: Dict[str, Tuple[str, str]] = {}
        try:
            with os.scandir(seg_dir) as entries:
                names = sorted(entry.name for entry in entries if _SEGMENT_SIDECAR_RE.match(entry.name))
        except OSError:
            return index
        for name in names:
            record = self._read_segment_record(os.path.join(seg_dir, name))
            if record is None or record.get("version") != self.SEGMENT_KEY_VERSION:
                continue
            key = record.get("key")
            if key not in wanted_keys or key in index:
                continue
            wav_path = os.path.join(seg_dir, os.path.splitext(name)[0] + ".wav")
            wav_hash = _file_sha256(wav_path, follow_symlinks=False)
            if wav_hash is not None and record.get("wav_sha256") == wav_hash:
                index[key] = (wav_path, wav_hash)
        return index

    @staticmethod
    def _copy_to_temp(source: str, directory: str, expected_hash: str) -> Optional[str]:
        """Copy a verified source WAV to its own temporary file; None when the copy is not the expected audio."""
        descriptor = _open_regular_file(source, follow_symlinks=False)
        if descriptor is None:
            return None
        tmp_path = _make_temp_file(directory, ".seg_", ".tmp.wav")
        is_copied = False
        try:
            with os.fdopen(descriptor, "rb") as src, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            is_copied = _file_sha256(tmp_path, follow_symlinks=False) == expected_hash
        except OSError:
            pass
        finally:
            if not is_copied:
                _remove_quietly(tmp_path)
        return tmp_path if is_copied else None

    def _stage_relocations(
        self, seg_paths: List[str], keys: List[str], pending: Set[int], index: Dict[str, Tuple[str, str]]
    ) -> Dict[int, Tuple[str, str]]:
        """Phase A: copy every needed source to a temporary file; nothing in the folder is overwritten yet."""
        staged: Dict[int, Tuple[str, str]] = {}
        try:
            for i in sorted(pending):
                source = index.get(keys[i])
                tmp_path = source and self._copy_to_temp(source[0], os.path.dirname(seg_paths[i]), source[1])
                if tmp_path:
                    staged[i] = (tmp_path, source[1])
        except BaseException:
            for tmp_path, _ in staged.values():
                _remove_quietly(tmp_path)
            raise
        return staged

    def _commit_relocations(self, staged: Dict[int, Tuple[str, str]], seg_paths: List[str], keys: List[str]) -> None:
        """Phase B: move each staged copy onto its final name and record its key."""
        try:
            for i, (tmp_path, wav_hash) in staged.items():
                os.replace(tmp_path, seg_paths[i])
                self._write_segment_key(seg_paths[i], keys[i], wav_hash)
        finally:
            for tmp_path, _ in staged.values():
                _remove_quietly(tmp_path)

    def _relocate_segments(self, seg_paths: List[str], keys: List[str], pending: Set[int]) -> Dict[int, str]:
        """Reuse audio that is in the folder under another segment number; returns index -> source file name."""
        index = self._index_segment_sources(os.path.dirname(seg_paths[0]), {keys[i] for i in pending})
        if not index:
            return {}
        staged = self._stage_relocations(seg_paths, keys, pending, index)
        self._commit_relocations(staged, seg_paths, keys)
        return {i: os.path.basename(index[keys[i]][0]) for i in staged}

    def _settle_segments(self, seg_paths: List[str], keys: List[str]) -> Tuple[Set[int], Dict[int, str]]:
        """Segments still to generate, and the ones whose audio was moved in from another segment number."""
        pending = self._pending_segments(seg_paths, keys)
        relocated: Dict[int, str] = {}
        if pending and not self.regenerate:
            relocated = self._relocate_segments(seg_paths, keys, pending)
            pending -= set(relocated)
        return pending, relocated

    def _plan_segments(
        self, script: ScriptData, seg_paths: List[str]
    ) -> Tuple[List[str], Set[int], Dict[int, str]]:
        """Decide which segments to generate; load the TTS model only when at least one is needed."""
        keys = self._segment_keys(script)
        pending, relocated = self._settle_segments(seg_paths, keys)
        if not pending:
            self._log(f"  All {len(seg_paths)} segments are unchanged; the TTS model is not loaded")
            return keys, pending, relocated
        self._log("[bold]Loading TTS model...[/bold]")
        self._load_tts()
        loaded_keys = self._segment_keys(script)
        if loaded_keys != keys:
            # The loaded model is not the type its repository id suggested: decide again.
            keys = loaded_keys
            pending, relocated = self._settle_segments(seg_paths, keys)
        to_generate = ScriptData(segments=[script.segments[i] for i in sorted(pending)], metadata=script.metadata)
        self._check_voices(to_generate)
        self._warn_about_emotions(to_generate)
        return keys, pending, relocated

    def _synthesise_segments(
        self, script: ScriptData, seg_paths: List[str], keys: List[str], pending: Set[int],
        relocated: Optional[Dict[int, str]] = None,
    ) -> None:
        """Generate the pending segments and log the reused ones."""
        relocated = relocated or {}
        total = len(seg_paths)
        for i, (seg, seg_path) in enumerate(zip(script.segments, seg_paths)):
            if i in pending:
                self._generate_segment_file(seg, seg_path, keys[i], i + 1, total)
                continue
            origin = f" (audio from {escape(printable(relocated[i]))})" if i in relocated else ""
            self._log(
                f"  [{i + 1}/{total}] Seg {escape(printable(seg.id))} @ {seg.start_ms / 1000:.0f}s: reused{origin}"
            )
            if self.progress_callback:
                self.progress_callback(i + 1, total)
        self._log(f"  Reused {total - len(pending)} of {total} segments")

    def _load_vlm(self) -> None:
        """Load the VLM provider (local model or API client)."""
        from hftool.io.vlm_providers import create_vlm_provider

        self._log(f"  Loading VLM: {self.vlm_model}")
        self._vlm_task = create_vlm_provider(
            self.vlm_model, device=self.device, dtype=self.dtype,
        )
        self._vlm_task.load()

    def _unload_vlm(self) -> None:
        """Unload VLM to free VRAM (no-op for API providers)."""
        if self._vlm_task:
            if self._vlm_task.is_local:
                self._log("  Unloading VLM to free VRAM...")
            self._vlm_task.cleanup()
            self._vlm_task = None

    def _extract_audio(self, video_path: str, output_path: str) -> str:
        """Extract audio track from a video file as WAV.

        Args:
            video_path: Path to input video
            output_path: Path for extracted WAV file

        Returns:
            Path to the extracted audio file

        Raises:
            HFToolError: If FFmpeg fails
        """
        from hftool.utils.errors import HFToolError
        from hftool.utils.deps import check_ffmpeg

        check_ffmpeg()

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            output_path,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            stderr_tail = result.stderr[-500:] if result.stderr else "No error output"
            raise HFToolError(
                f"FFmpeg audio extraction failed: {stderr_tail}",
                suggestion="Check that the video file contains an audio track.",
            )

        return output_path

    def _transcribe_to_script(self, audio_path: str) -> ScriptData:
        """Transcribe audio to a ScriptData with timed segments.

        Uses the ASR (Whisper) task to get timestamped chunks, then converts
        them into ScriptSegment objects.

        Args:
            audio_path: Path to WAV audio file

        Returns:
            ScriptData with transcribed segments
        """
        from hftool.tasks.speech_to_text import SpeechToTextTask

        stt_task = SpeechToTextTask(device=self.device, dtype=self.dtype)
        stt_task.load_pipeline("openai/whisper-large-v3")

        result = stt_task.run_inference(
            stt_task._pipeline,
            audio_path,
            return_timestamps=True,
        )

        stt_task.cleanup()

        chunks = result.get("chunks", [])
        segments: List[ScriptSegment] = []

        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "").strip()
            if not text:
                continue

            timestamp = chunk.get("timestamp", (0.0, 0.0))
            start_s, end_s = timestamp
            if start_s is None:
                start_s = 0.0
            if end_s is None:
                end_s = start_s + 5.0

            segments.append(ScriptSegment(
                id=i + 1,
                start_ms=int(start_s * 1000),
                end_ms=int(end_s * 1000),
                text=text,
            ))

        return ScriptData(
            segments=segments,
            metadata={"source_format": "asr", "source_file": audio_path},
        )

    @staticmethod
    def _validate_unique_ids(script: ScriptData) -> None:
        """Segments with one id would share a file; refuse before any file is touched."""
        from hftool.utils.errors import HFToolError

        for seg_id, count in Counter(seg.id for seg in script.segments).items():
            if count > 1:
                raise HFToolError(
                    f"Segment ids must be unique; id {printable(seg_id)} appears more than once.",
                    suggestion="Renumber the segments so each id is used once.",
                    sanitize=False,
                )

    @staticmethod
    def _merge_narration(segment_audios: List[SegmentAudio], merged_audio_path: str) -> None:
        """Merge through a temporary file so ffmpeg never writes through a link planted at the final name."""
        tmp_path = _make_temp_file(os.path.dirname(merged_audio_path), ".merged_", ".wav")
        try:
            merge_segments(segment_audios, tmp_path)
            os.replace(tmp_path, merged_audio_path)
        finally:
            _remove_quietly(tmp_path)

    def _generate_and_merge(
        self,
        script: ScriptData,
        output_path: str,
        video_path: Optional[str] = None,
        keep_audio: bool = False,
        fit_narration: bool = False,
    ) -> str:
        """Run TTS generation, audio merge, and video merge from a ScriptData.

        This is the shared backend for all three entry points (A, B, C).

        Args:
            script: Parsed script with segments
            output_path: Path for final output
            video_path: Optional video to merge with
            keep_audio: If True, duck original audio instead of stripping
            fit_narration: If True, reflow segment starts using actual synth
                durations so speech never overlaps, and extend the video tail
                (hold last frame) so the final segment is not cut off.

        Returns:
            Path to the output file
        """
        from hftool.utils.deps import check_ffmpeg

        check_ffmpeg()

        self._file_hashes = {}
        _, model_info = self.validate_tts_model()
        self._apply_default_voice(model_info)
        self._validate_voices(script)  # before any file is hashed or any model is loaded
        self._validate_unique_ids(script)

        seg_dir = self._get_segments_dir(output_path)
        os.makedirs(seg_dir, exist_ok=True)
        seg_paths = [os.path.join(seg_dir, f"seg_{seg.id:03d}.wav") for seg in script.segments]
        keys, pending, relocated = self._plan_segments(script, seg_paths)

        # Generate TTS segments (reused ones keep their WAV; stale files in the folder are never merged)
        self._log("[bold]Generating TTS audio...[/bold]")
        t_start = time.time()
        self._synthesise_segments(script, seg_paths, keys, pending, relocated)

        gen_time = time.time() - t_start
        self._log(f"  TTS generation completed in {gen_time:.1f}s")

        # Determine segment start times. In fit mode, reflow using the actual
        # synthesized durations so longer-than-window clips push later segments
        # back instead of overlapping them.
        starts_ms = [seg.start_ms for seg in script.segments]
        narration_end_ms: Optional[int] = None
        if fit_narration:
            from hftool.io.audio_mixer import fit_segment_placement, get_media_duration_ms

            durations_ms = [get_media_duration_ms(p) for p in seg_paths]
            fitted = fit_segment_placement(starts_ms, durations_ms, gap_ms=self.FIT_GAP_MS)
            shifted = sum(1 for a, b in zip(starts_ms, fitted) if a != b)
            if shifted:
                self._log(f"  Fit mode: shifted {shifted} segment(s) to avoid overlap")
            starts_ms = fitted
            narration_end_ms = max(
                (s + d for s, d in zip(starts_ms, durations_ms)), default=0
            )

        segment_audios: List[SegmentAudio] = [
            SegmentAudio(path=p, start_ms=starts_ms[i], segment_id=seg.id)
            for i, (seg, p) in enumerate(zip(script.segments, seg_paths))
        ]

        # Merge audio segments
        self._log("[bold]Merging audio segments...[/bold]")
        merged_audio_path = os.path.join(seg_dir, "merged_narration.wav")
        self._merge_narration(segment_audios, merged_audio_path)
        self._log(f"  Merged audio: {merged_audio_path}")

        # Merge with video or copy audio output
        if video_path:
            self._log("[bold]Merging with video...[/bold]")
            # In fit mode, extend the video tail if narration overruns it so the
            # last segment is not clipped.
            tail_pad_ms = 0
            if fit_narration and narration_end_ms is not None:
                from hftool.io.scene_detector import get_video_duration_ms

                video_dur_ms = get_video_duration_ms(video_path)
                overrun = narration_end_ms - video_dur_ms
                if overrun > 0:
                    tail_pad_ms = overrun + self.FIT_TAIL_MARGIN_MS
                    self._log(
                        f"  Fit mode: extending video tail by {tail_pad_ms / 1000:.1f}s "
                        "(holding last frame)"
                    )
            merge_with_video(
                video_path, merged_audio_path, output_path,
                keep_original=keep_audio, tail_pad_ms=tail_pad_ms,
            )
        else:
            import shutil
            shutil.copy2(merged_audio_path, output_path)

        size_mb = os.path.getsize(output_path) / 1024 / 1024
        total_time = time.time() - t_start
        self._log(f"\n[bold green]Done![/bold green] {output_path} ({size_mb:.1f} MB) in {total_time / 60:.1f} min")

        return output_path

    def run(
        self,
        script_path: str,
        output_path: str,
        video_path: Optional[str] = None,
        keep_audio: bool = False,
        normalize_script: bool = False,
        fit_narration: bool = False,
    ) -> str:
        """Entry Point C: Run voiceover from a manual script file.

        Args:
            script_path: Path to SRT or JSON script file
            output_path: Path for final output (WAV if audio-only, MP4 if video)
            video_path: Optional path to input video (for video+audio output)
            keep_audio: If True, duck original video audio instead of stripping
            normalize_script: If True, strip caption markup (leading "N. ",
                bullets, markdown, spaced em/en dashes) before TTS.
            fit_narration: If True, prevent overlap/tail cutoff using actual
                synth durations.

        Returns:
            Path to the output file
        """
        self.validate_tts_model()

        self._log("[bold]Step 1:[/bold] Parsing script...")
        script = parse_script(script_path, normalize=normalize_script)
        self._log(f"  Loaded {len(script.segments)} segments ({script.total_duration_s:.0f}s total)")

        return self._generate_and_merge(
            script, output_path, video_path, keep_audio, fit_narration=fit_narration
        )

    def run_auto(
        self,
        video_path: str,
        output_path: str,
        keep_audio: bool = False,
        fit_narration: bool = False,
    ) -> str:
        """Entry Point A: Auto-generate voiceover from video.

        Pipeline: scene detection → keyframe extraction → VLM frame analysis
        → script generation → optional review → TTS → audio merge → video merge.

        VRAM management: VLM is loaded, used, and unloaded before TTS is loaded.

        Args:
            video_path: Path to input video file
            output_path: Path for final output
            keep_audio: If True, duck original video audio

        Returns:
            Path to the output file
        """
        self.validate_tts_model()

        from hftool.utils.errors import HFToolError
        from hftool.utils.deps import check_ffmpeg
        from hftool.io.scene_detector import detect_scenes, extract_keyframes
        from hftool.io.script_generator import analyze_frames, group_scenes, generate_script
        from hftool.io.script_review import review_script

        check_ffmpeg()

        if not os.path.exists(video_path):
            raise HFToolError(
                f"Video file not found: {video_path}",
                suggestion="Check the file path and try again.",
            )

        work_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(work_dir, exist_ok=True)

        # Step 1: Scene detection
        self._log("[bold]Step 1:[/bold] Detecting scenes...")
        scenes = detect_scenes(video_path, threshold=self.scene_threshold)
        self._log(f"  Found {len(scenes.scenes)} scenes in {scenes.video_duration_ms / 1000:.0f}s video")

        # Step 2: Keyframe extraction
        self._log("[bold]Step 2:[/bold] Extracting keyframes...")
        keyframe_dir = os.path.join(work_dir, "voiceover_keyframes")
        scenes = extract_keyframes(video_path, scenes, keyframe_dir)
        total_frames = sum(len(s.keyframe_paths) for s in scenes.scenes)
        self._log(f"  Extracted {total_frames} keyframes")

        # Step 3: VLM frame analysis + script generation
        self._log("[bold]Step 3:[/bold] Analyzing frames with VLM...")
        self._load_vlm()

        analyses = analyze_frames(self._vlm_task, scenes)
        self._log(f"  Analyzed {len(analyses)} frames")

        # Step 4: VLM scene grouping (merge adjacent scenes with same activity)
        if self.scene_grouping:
            self._log("[bold]Step 4:[/bold] Grouping scenes by activity...")
            scenes, analyses = group_scenes(self._vlm_task, analyses, scenes)
            self._log(f"  {len(scenes.scenes)} logical segments")

        self._log("[bold]Step 5:[/bold] Generating narration script...")
        script = generate_script(
            self._vlm_task,
            analyses,
            scenes,
            style=self.narration_style,
            video_duration_ms=scenes.video_duration_ms,
        )
        self._log(f"  Generated {len(script.segments)} narration segments")

        # Unload VLM before TTS (critical for VRAM on single-GPU systems)
        self._unload_vlm()

        # Save script if requested
        if self.save_script:
            from hftool.io.script_review import _write_json
            _write_json(script, self.save_script)
            self._log(f"  Script saved to: {self.save_script}")

        # Step 6: Review script
        self._log("[bold]Step 6:[/bold] Reviewing script...")
        script = review_script(
            script,
            work_dir=work_dir,
            no_edit=self.no_edit,
            save_path=self.save_script,
        )

        # Step 7: TTS + merge (shared with other entry points)
        self._log("[bold]Step 7:[/bold] Generating voiceover...")
        return self._generate_and_merge(
            script, output_path, video_path, keep_audio, fit_narration=fit_narration
        )

    def run_revoice(
        self,
        video_path: str,
        output_path: str,
        keep_audio: bool = False,
        fit_narration: bool = False,
    ) -> str:
        """Entry Point B: Re-voice existing narration.

        Pipeline: extract audio → ASR transcription → optional review → TTS
        → audio merge → video merge.

        Args:
            video_path: Path to input video with existing narration
            output_path: Path for final output
            keep_audio: If True, duck original audio instead of replacing

        Returns:
            Path to the output file
        """
        self.validate_tts_model()

        from hftool.utils.errors import HFToolError
        from hftool.utils.deps import check_ffmpeg
        from hftool.io.script_review import review_script

        check_ffmpeg()

        if not os.path.exists(video_path):
            raise HFToolError(
                f"Video file not found: {video_path}",
                suggestion="Check the file path and try again.",
            )

        work_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(work_dir, exist_ok=True)

        # Step 1: Extract audio
        self._log("[bold]Step 1:[/bold] Extracting audio from video...")
        audio_path = os.path.join(work_dir, "voiceover_extracted_audio.wav")
        self._extract_audio(video_path, audio_path)
        self._log(f"  Extracted audio: {audio_path}")

        # Step 2: Transcribe with Whisper
        self._log("[bold]Step 2:[/bold] Transcribing audio with ASR...")
        script = self._transcribe_to_script(audio_path)
        self._log(f"  Transcribed {len(script.segments)} segments")

        # Step 3: Review script
        self._log("[bold]Step 3:[/bold] Reviewing transcript...")
        if self.save_script:
            from hftool.io.script_review import _write_json
            _write_json(script, self.save_script)
            self._log(f"  Script saved to: {self.save_script}")

        script = review_script(
            script,
            work_dir=work_dir,
            no_edit=self.no_edit,
            save_path=self.save_script,
        )

        # Step 4-6: TTS + merge
        self._log("[bold]Step 4:[/bold] Generating voiceover...")
        return self._generate_and_merge(
            script, output_path, video_path, keep_audio, fit_narration=fit_narration
        )

    def cleanup(self) -> None:
        """Clean up all loaded model resources."""
        if self._tts_task:
            self._tts_task.cleanup()
            self._tts_task = None
        if self._vlm_task:
            self._vlm_task.cleanup()
            self._vlm_task = None


def create_task(device: str = "auto", dtype: Optional[str] = None) -> VoiceoverTask:
    """Factory function to create a VoiceoverTask.

    Args:
        device: Device to run on ("auto", "cuda", "mps", "cpu")
        dtype: Data type ("bfloat16", "float16", "float32")

    Returns:
        Configured VoiceoverTask instance
    """
    return VoiceoverTask(device=device, dtype=dtype)
