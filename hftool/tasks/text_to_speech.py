"""Text-to-speech task handler.

Supports Kokoro, Phonon, Ming, Chatterbox, Bark, and MMS-TTS.
"""

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from hftool.tasks.base import BaseTask, TextInputMixin, consume_seed
from hftool.io.output_handler import save_audio
from hftool.utils.errors import HFToolError, sanitize_path

# Short text synthesised to resolve a Phonon voice name before a run.
_VOICE_PROBE_TEXT = "Test."

# Files hftool reads from the downloaded Kokoro folder; the repo id tells the kokoro package the model generation.
_KOKORO_REPO_ID = "hexgrad/Kokoro-82M"
_KOKORO_CONFIG_FILE = "config.json"
_KOKORO_WEIGHTS_FILE = "kokoro-v1_0.pth"
_KOKORO_VOICES_DIR = "voices"
_KOKORO_REDOWNLOAD_SUGGESTION = "Download it again: hftool download -t text-to-speech -m kokoro -f"

# Matches the Ming repo name only on name boundaries: the repo id, the catalog key, or a
# models-dir / hub-cache directory ("org--Ming-3.0-tts-0.5B"), never e.g. "charming-tts".
_MING_MODEL_RE = re.compile(r"(?:^|[\\/]|--)ming-(?:3\.0-)?tts(?:-[^\\/]*)?(?:$|[\\/])", re.IGNORECASE)


# Checked in order against the lower-cased model name or path; the first match decides the model type.
_MODEL_TYPE_PATTERNS = (
    ("kokoro", re.compile("kokoro")),
    ("phonon", re.compile("phonon")),
    ("ming", _MING_MODEL_RE),
    ("chatterbox", re.compile("chatterbox")),
    ("mms-tts", re.compile("mms-tts")),
    ("bark", re.compile("bark")),
    ("glmtts", re.compile("glm-tts")),
)


class TextToSpeechTask(TextInputMixin, BaseTask):
    """Handler for text-to-speech synthesis.

    Supported models:
    - Kokoro (hexgrad/Kokoro-82M) - default, lightweight, CPU-capable
    - Phonon (gradium/phonon-31m-en) - small CPU TTS with a large voice catalog
    - Ming-3.0-tts (inclusionAI/Ming-3.0-tts-0.5B) - runs in an isolated environment
    - Chatterbox (ResembleAI/chatterbox) - voice cloning, emotion control
    - Bark (suno/bark, suno/bark-small) - high quality
    - MMS-TTS (facebook/mms-tts-*) - lightweight, multilingual
    """

    # Model-specific default configurations
    MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
        "kokoro": {
            "sample_rate": 24000,
        },
        "phonon": {
            "sample_rate": 24000,
        },
        "ming": {
            "sample_rate": 44100,
        },
        "chatterbox": {
            "sample_rate": 24000,
            "exaggeration": 0.4,
            "cfg_weight": 0.5,
            "temperature": 0.7,
        },
        "bark": {
            "sample_rate": 24000,
        },
        "mms-tts": {
            "sample_rate": 16000,
        },
    }

    # How each typed runner reads a voice: "name" is a voice name passed as ``voice``,
    # "reference" is a reference-audio path passed as ``voice_ref``. Types not listed take no voice.
    VOICE_KINDS: Dict[str, str] = {"kokoro": "name", "phonon": "name", "ming": "name", "chatterbox": "reference"}
    # Inference kwarg that sets expressiveness on a 0.0-1.0 scale, for the types that have one.
    EMOTION_PARAMS: Dict[str, str] = {"chatterbox": "exaggeration"}

    def __init__(self, device: str = "auto", dtype: Optional[str] = None):
        super().__init__(device, dtype)
        self._model_name: Optional[str] = None
        self._model_type: Optional[str] = None  # "kokoro", "chatterbox", "bark", "mms-tts", etc.
        self._sample_rate: int = 24000

    # Options users pass after "--" arrive as inference kwargs, but these must be known
    # when the model loads: ptts sizes its CPU thread pool once, at load time.
    LOAD_TIME_OPTIONS = ("threads",)

    def execute(
        self,
        model: str,
        input_data: Any,
        output_path: Optional[str] = None,
        **kwargs,
    ) -> Any:
        """Run the pipeline, moving load-time options out of the inference kwargs."""
        load_kwargs = dict(kwargs.pop("load_kwargs", None) or {})
        infer_kwargs = dict(kwargs.pop("infer_kwargs", None) or {})
        for key in self.LOAD_TIME_OPTIONS:
            # Command-line values (kwargs) win over catalog defaults (infer_kwargs).
            for source in (infer_kwargs, kwargs):
                if key in source:
                    load_kwargs[key] = source.pop(key)
        return super().execute(
            model, input_data, output_path,
            load_kwargs=load_kwargs, infer_kwargs=infer_kwargs, **kwargs,
        )

    def _get_model_config(self, model: str) -> Dict[str, Any]:
        """Get default config for a specific model."""
        model_lower = model.lower()
        if self._is_ming_model(model):
            return self.MODEL_CONFIGS["ming"].copy()
        for key, config in self.MODEL_CONFIGS.items():
            if key != "ming" and key.lower() in model_lower:
                return config.copy()
        return {"sample_rate": 24000}

    @staticmethod
    def _is_ming_model(model: str) -> bool:
        """True only for the Ming repo id, catalog key or a path containing its directory."""
        return bool(_MING_MODEL_RE.search(model))

    def _detect_model_type(self, model: str) -> str:
        """Detect model type from model name/path."""
        model_lower = model.lower()
        for model_type, pattern in _MODEL_TYPE_PATTERNS:
            if pattern.search(model_lower):
                return model_type
        return "transformers"

    def load_pipeline(self, model: str, **kwargs) -> Any:
        """Load a TTS pipeline.

        Args:
            model: HuggingFace model name or local path
            **kwargs: Additional arguments for loading
                - voice_ref: Path to reference audio for voice cloning (Chatterbox)

        Returns:
            Loaded pipeline or model components
        """
        from hftool.core.device import configure_rocm_env, detect_device

        configure_rocm_env()

        self._model_name = model
        self._model_type = self._detect_model_type(model)

        # Get model config
        config = self._get_model_config(model)
        self._sample_rate = config.get("sample_rate", 24000)

        # Determine device
        device = self.device if self.device != "auto" else detect_device()

        return self._load_by_type(self._model_type, model, device, **kwargs)

    def _load_by_type(self, model_type: str, model: str, device: str, **kwargs) -> Any:
        """Load the pipeline of an already detected model type."""
        if model_type == "kokoro":
            return self._load_kokoro(model, device, **kwargs)
        elif model_type == "phonon":
            return self._load_phonon(model, **kwargs)
        elif model_type == "ming":
            return self._load_ming(model, device, **kwargs)
        elif model_type == "chatterbox":
            return self._load_chatterbox(model, device, **kwargs)
        elif model_type == "glmtts":
            return self._load_glmtts(model)
        else:
            return self._load_transformers(model, device, **kwargs)

    def _load_kokoro(self, model: str, device: str, **kwargs) -> Dict[str, Any]:
        """Load Kokoro TTS from its downloaded catalog folder, so nothing goes to the Hub cache."""
        from hftool.utils.deps import check_dependency
        check_dependency("kokoro", extra="with_tts_kokoro")

        if not os.path.isdir(model):
            raise HFToolError(
                f"Kokoro loads from its downloaded model folder, which was not found: {sanitize_path(model)}",
                suggestion="Download it first: hftool download -t text-to-speech -m kokoro",
                sanitize=False,
            )
        missing = self._kokoro_missing_files(Path(model))
        if missing:
            raise HFToolError(
                f"The Kokoro model folder is incomplete ({', '.join(missing)} missing): {sanitize_path(model)}",
                suggestion=_KOKORO_REDOWNLOAD_SUGGESTION,
                sanitize=False,
            )

        from kokoro import KModel, KPipeline

        target = self._kokoro_device(device)
        kmodel = self._build_kokoro_model(KModel, Path(model), target)
        pipe = self._build_kokoro_pipeline(KPipeline, kmodel, kwargs.get("lang", "a"))  # 'a' = American English

        return {
            "type": "kokoro",
            "pipeline": pipe,
            "device": target,
            "voices_dir": str(Path(model) / _KOKORO_VOICES_DIR),
        }

    @staticmethod
    def _kokoro_missing_files(folder: Path) -> List[str]:
        """Name the files Kokoro needs that the downloaded folder lacks."""
        missing = []
        if not (folder / _KOKORO_CONFIG_FILE).is_file():
            missing.append(_KOKORO_CONFIG_FILE)
        if not (folder / _KOKORO_WEIGHTS_FILE).is_file():
            missing.append(_KOKORO_WEIGHTS_FILE)
        voices = folder / _KOKORO_VOICES_DIR
        if not voices.is_dir() or not any(voices.glob("*.pt")):
            missing.append(f"{_KOKORO_VOICES_DIR}/*.pt")
        return missing

    @staticmethod
    def _kokoro_device(device: str) -> str:
        """Kokoro runs on CUDA/ROCm or CPU only, as its own default did; anything else maps to CPU."""
        return device if device == "cpu" or device.startswith("cuda") else "cpu"

    @staticmethod
    def _build_kokoro_model(kmodel_cls: Any, folder: Path, target: str) -> Any:
        """Build the KModel from the local config and weights, on the target device."""
        import inspect
        model_kwargs: Dict[str, Any] = {
            "config": str(folder / _KOKORO_CONFIG_FILE),
            "model": str(folder / _KOKORO_WEIGHTS_FILE),
        }
        # kokoro releases before 0.8.2 have no repo_id argument
        if "repo_id" in inspect.signature(kmodel_cls.__init__).parameters:
            model_kwargs["repo_id"] = _KOKORO_REPO_ID
        return kmodel_cls(**model_kwargs).to(target).eval()

    @staticmethod
    def _build_kokoro_pipeline(pipeline_cls: Any, kmodel: Any, lang: str) -> Any:
        """Build the KPipeline around an already loaded KModel."""
        import inspect
        params = inspect.signature(pipeline_cls.__init__).parameters
        # kokoro 0.9+ renamed 'lang' to 'lang_code'
        pipe_kwargs: Dict[str, Any] = {("lang_code" if "lang_code" in params else "lang"): lang, "model": kmodel}
        if "repo_id" in params:
            pipe_kwargs["repo_id"] = _KOKORO_REPO_ID
        return pipeline_cls(**pipe_kwargs)

    @staticmethod
    def _resolve_kokoro_voice(pipeline: Dict[str, Any], voice: Any) -> Any:
        """Map Kokoro voice names to the .pt files of the downloaded folder, so no voice is fetched from the Hub."""
        return TextToSpeechTask._join_kokoro_parts(TextToSpeechTask._kokoro_voice_parts(pipeline, voice), voice)

    @staticmethod
    def _join_kokoro_parts(parts: Optional[List[Any]], voice: Any) -> Any:
        """Build the value handed to kokoro from resolved parts (the original voice when nothing was resolved)."""
        if parts is None:
            return voice
        resolved = [path for path, _from_folder in parts]
        if any("," in path for path in resolved):
            # kokoro splits the voice string on ',', which would cut a path with a comma in it
            # and send the fragments to the Hub. Hand it the loaded voice pack instead.
            return TextToSpeechTask._load_kokoro_voice_pack(resolved)
        return ",".join(resolved)

    @staticmethod
    def _kokoro_voice_parts(pipeline: Dict[str, Any], voice: Any) -> Optional[List[Any]]:
        """Resolve each comma-separated voice to ``(path, came_from_model_folder)``; None when nothing to resolve."""
        voices_dir = pipeline.get("voices_dir")
        if not voices_dir or not isinstance(voice, str):
            return None
        import click

        available = sorted(path.stem for path in Path(voices_dir).glob("*.pt"))
        lang_code = getattr(pipeline["pipeline"], "lang_code", None)
        noted: set = set()
        parts = []
        for part in voice.split(","):
            name = part.strip()
            if name.endswith(".pt"):
                parts.append(TextToSpeechTask._resolve_kokoro_file(name, Path(voices_dir), available))
                continue
            if name not in available:
                raise HFToolError(
                    f"Kokoro voice '{name}' is not in the downloaded model folder",
                    suggestion=f"Available voices: {', '.join(available)}",
                )
            if lang_code and name[0] != lang_code and name not in noted:
                noted.add(name)
                click.echo(
                    f"Note: Kokoro voice '{name}' is for another language than this pipeline ('{lang_code}').",
                    err=True,
                )
            parts.append((str(Path(voices_dir) / f"{name}.pt"), True))
        return parts

    @staticmethod
    def _resolve_kokoro_file(name: str, voices_dir: Path, available: List[str]) -> Any:
        """Resolve a ``.pt`` voice value: an existing file stays, a bare ``<voice>.pt`` maps into the folder."""
        if os.path.isfile(name):
            return name, False
        if Path(name).name == name and Path(name).stem in available:
            return str(voices_dir / name), True
        raise HFToolError(
            f"Kokoro voice file '{os.path.basename(name)}' was not found",
            suggestion=f"A .pt path must point to an existing file. Available voices: {', '.join(available)}",
        )

    @staticmethod
    def _load_kokoro_voice_pack(paths: List[str]) -> Any:
        """Load voice .pt files and average them for a blend, as kokoro does for a comma-joined string."""
        import pickle

        import torch
        packs = []
        for path in paths:
            try:
                packs.append(torch.load(path, map_location="cpu", weights_only=True))
            except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as exc:
                raise HFToolError(
                    f"Kokoro voice file '{os.path.basename(path)}' could not be loaded",
                    suggestion=_KOKORO_REDOWNLOAD_SUGGESTION,
                    original_error=exc,
                ) from exc
        return packs[0] if len(packs) == 1 else torch.mean(torch.stack(packs), dim=0)

    def _load_phonon(self, model: str, **kwargs) -> Dict[str, Any]:
        """Load a Phonon checkpoint through the ptts runtime (CPU only).

        Args:
            model: Local checkpoint directory, or a Hub repo id / ``hf://`` reference.
            **kwargs: ``revision`` pins a Hub repo; ``threads`` sizes the CPU pool
                (``1`` with a fixed ``seed`` repeats a line on every run, up to
                inaudible one-bit rounding); ``lang`` selects text normalization (default ``"en"``).
        """
        from hftool.utils.deps import check_dependency
        check_dependency("ptts", extra="with_tts_phonon")

        import ptts

        threads = kwargs.get("threads")
        if threads is not None:
            # ptts builds its thread pool once, so this must run before the model loads.
            ptts.set_num_threads(int(threads))

        tts = ptts.TTS(model=self._phonon_model_ref(model, kwargs.get("revision")),
                       lang=kwargs.get("lang", "en"))
        self._sample_rate = tts.sample_rate
        return {"type": "phonon", "model": tts}

    @staticmethod
    def _phonon_model_ref(model: str, revision: Optional[str] = None) -> str:
        """Turn a local path or Hub repo id into the reference ptts expects."""
        if model.startswith("hf://") or os.path.exists(model):
            return model
        return f"hf://{model}@{revision}" if revision else f"hf://{model}"

    def _load_ming(self, model: str, device: str, **kwargs) -> Dict[str, Any]:
        """Load Ming-3.0-tts through the upstream ``MingTTS`` class.

        The upstream code is not a pip package: it is importable only inside the
        isolated environment whose source path the worker puts on ``sys.path``,
        so it is imported here and never at module import time.

        Args:
            model: Local checkpoint directory or Hub repo id.
            device: Torch device string chosen by automatic placement (e.g. ``cuda:1``).
            **kwargs: ``text_normalization`` enables upstream FST normalization
                (needs ``pynini``; off by default).
        """
        try:
            from ming_tts import MingTTS
        except ImportError as exc:
            raise HFToolError(
                f"Ming TTS code is not available: {exc}",
                suggestion="Run this model through its isolated environment (catalog "
                           "environment 'ming-tts'); it cannot run in the main image.",
            ) from exc

        tts = MingTTS(
            model,
            device=device,
            text_normalization=bool(kwargs.get("text_normalization", False)),
        )
        self._sample_rate = int(tts.sample_rate)
        self._run_ming_istft_in_float32(tts)
        return {"type": "ming", "model": tts}

    @staticmethod
    def _run_ming_istft_in_float32(tts: Any) -> None:
        """Keep Ming's ISTFT head in float32, outside autocast.

        Upstream casts the model to bfloat16 and decodes under bfloat16 autocast,
        so the head multiplies a bfloat16 tensor by a complex number. Recent torch
        builds have no GPU kernel for that complex bfloat16 product, so the head
        runs in float32 with autocast disabled.
        """
        import torch

        for module in tts.model.modules():
            if not (hasattr(module, "istft") and hasattr(module, "out")):
                continue
            module.float()
            original_forward = module.forward

            def forward_in_float32(x, *args, _forward=original_forward, **kwargs):
                with torch.autocast(device_type="cuda", enabled=False):
                    return _forward(x.float(), *args, **kwargs)

            module.forward = forward_in_float32

    def _load_chatterbox(self, model: str, device: str, **kwargs) -> Dict[str, Any]:
        """Load Chatterbox TTS from its downloaded catalog folder, so nothing goes to the Hub cache."""
        from hftool.utils.deps import check_dependency
        check_dependency("chatterbox", extra="with_tts_chatterbox", pip_name="chatterbox-tts>=0.1.2")

        if not os.path.isdir(model):
            raise HFToolError(
                f"Chatterbox loads from its downloaded model folder, which was not found: {sanitize_path(model)}",
                suggestion="Download it first: hftool download -t text-to-speech -m chatterbox",
                sanitize=False,
            )

        from hftool.core.device import configure_rocm_env
        configure_rocm_env()

        # The perth watermarking C extension may fail to compile during
        # runtime install.  Patch it with the dummy so chatterbox doesn't
        # crash — watermarking is not needed for voiceover output.
        import perth
        if perth.PerthImplicitWatermarker is None:
            perth.PerthImplicitWatermarker = perth.DummyWatermarker

        from chatterbox.tts import ChatterboxTTS

        try:
            tts = ChatterboxTTS.from_local(Path(model), device)
        except FileNotFoundError as exc:
            raise HFToolError(
                f"The Chatterbox model folder is incomplete: {sanitize_path(model)}",
                suggestion="Download it again: hftool download -t text-to-speech -m chatterbox -f",
                original_error=exc,
                sanitize=False,
            ) from exc
        self._sample_rate = tts.sr

        voice_ref = kwargs.get("voice_ref")

        return {
            "type": "chatterbox",
            "model": tts,
            "device": device,
            "voice_ref": voice_ref,
        }

    def _load_transformers(self, model: str, device: str, **kwargs) -> Any:
        """Load a transformers-based TTS pipeline (Bark, MMS-TTS, etc.)."""
        from hftool.utils.deps import check_dependencies
        check_dependencies(["transformers", "torch"], extra="with_tts")

        try:
            from transformers import pipeline

            pipe = pipeline(
                "text-to-speech",
                model=model,
                device=device if device != "mps" else -1,
                **kwargs
            )
            return pipe
        except Exception:
            return self._load_model_components(model, device, **kwargs)

    def _load_model_components(self, model: str, device: str, **kwargs) -> Dict[str, Any]:
        """Load model components directly for models that don't support pipeline."""
        from transformers import AutoProcessor, AutoModel
        import torch

        if self.dtype:
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            dtype = dtype_map.get(self.dtype, torch.float32)
        else:
            dtype = torch.float32

        processor = AutoProcessor.from_pretrained(model, **kwargs)
        model_obj = AutoModel.from_pretrained(model, torch_dtype=dtype, **kwargs)

        if device != "cpu":
            model_obj = model_obj.to(device)

        return {
            "type": "components",
            "processor": processor,
            "model": model_obj,
            "device": device,
        }

    def _load_glmtts(self, model: str) -> Dict[str, Any]:
        """Load GLM-TTS (requires external setup)."""
        glmtts_path = os.environ.get("GLMTTS_PATH", "./GLM-TTS")

        if not os.path.exists(glmtts_path):
            raise RuntimeError(
                "GLM-TTS requires manual setup. Please run:\n"
                "  git clone https://github.com/zai-org/GLM-TTS.git\n"
                "  cd GLM-TTS && pip install -r requirements.txt\n"
                "Then set GLMTTS_PATH environment variable to the path."
            )

        return {
            "type": "glmtts",
            "path": glmtts_path,
        }

    def get_default_kwargs(self) -> Dict[str, Any]:
        """Get default inference kwargs."""
        return {}

    def _typed_runners(self) -> Dict[str, Any]:
        """Inference method per pipeline ``type`` key of the dict pipelines."""
        return {
            "kokoro": self._run_kokoro,
            "phonon": self._run_phonon,
            "ming": self._run_ming,
            "chatterbox": self._run_chatterbox,
            "glmtts": self._run_glmtts,
            "components": self._run_seedless_components,
        }

    @staticmethod
    def _pipeline_type(pipeline: Any) -> str:
        """Pipeline ``type`` key, or "" for pipelines that are not dicts."""
        return pipeline.get("type", "") if isinstance(pipeline, dict) else ""

    def voice_kind(self, pipeline: Any) -> str:
        """How the loaded model reads a voice: "name", "reference" or "none"."""
        return self.VOICE_KINDS.get(self._pipeline_type(pipeline), "none")

    def emotion_param(self, pipeline: Any) -> Optional[str]:
        """Inference kwarg that sets expressiveness (0.0-1.0), or None when the model has none."""
        return self.EMOTION_PARAMS.get(self._pipeline_type(pipeline))

    def check_voice(self, pipeline: Any, voice: str) -> None:
        """Raise HFToolError when the loaded model cannot use ``voice``.

        Does nothing for model types without a checker.
        """
        checkers = {
            "kokoro": self._check_kokoro_voice,
            "phonon": self._check_phonon_voice,
            "chatterbox": self._check_chatterbox_voice,
        }
        checker = checkers.get(self._pipeline_type(pipeline))
        if checker is not None:
            checker(pipeline, voice)

    @staticmethod
    def _check_kokoro_voice(pipeline: Dict[str, Any], voice: str) -> None:
        parts = TextToSpeechTask._kokoro_voice_parts(pipeline, voice)
        resolved = TextToSpeechTask._join_kokoro_parts(parts, voice)
        all_from_folder = bool(parts) and all(from_folder for _path, from_folder in parts)
        loader = getattr(pipeline["pipeline"], "load_voice", None)
        if loader is None:
            return  # Older runtime without a lookup: fail open.
        try:
            # Resolves and caches the voice pack exactly as inference will.
            loader(resolved)
        except Exception as exc:  # upstream error types vary; re-raised as HFToolError
            raise HFToolError(
                f"Kokoro voice '{voice}' could not be loaded",
                suggestion=(
                    _KOKORO_REDOWNLOAD_SUGGESTION if all_from_folder
                    else "Check that the voice file exists and is a valid Kokoro voice."
                ),
                original_error=exc,
            ) from exc

    @staticmethod
    def _check_phonon_voice(pipeline: Dict[str, Any], voice: str) -> None:
        # The ptts runtime resolves names itself (case-insensitive, downloaded from its voice
        # catalog on first use) and offers no lookup, so synthesise one short probe to resolve it.
        try:
            pipeline["model"].synth(_VOICE_PROBE_TEXT, voice=voice)
        except Exception as exc:  # upstream error types vary; re-raised as HFToolError
            raise HFToolError(
                f"Phonon voice '{voice}' could not be loaded",
                suggestion="Check the voice name against the Phonon voice catalog.",
                original_error=exc,
            ) from exc

    def _check_chatterbox_voice(self, pipeline: Dict[str, Any], voice: str) -> None:
        if not os.path.isfile(voice):
            raise HFToolError(
                f"Reference audio not found: {sanitize_path(voice)}",
                suggestion="Give the path of an existing audio file (WAV, MP3, FLAC or OGG).",
                sanitize=False,  # sanitize_path already handled the path; the generic pass mangles relative ones
            )
        model = pipeline["model"]
        prepare = getattr(model, "prepare_conditionals", None)
        conds_by_ref = self._chatterbox_conds(pipeline)
        if prepare is None or voice in conds_by_ref:
            return  # Older runtime without the helper, or already processed: nothing to check.
        active_conds = getattr(model, "conds", None)
        try:
            # Processes the recording exactly as generation would, and keeps the result for it.
            prepare(voice)
            conds_by_ref[voice] = model.conds
        except Exception as exc:  # decoder error types vary; re-raised as HFToolError
            raise HFToolError(
                f"Reference audio could not be read: {sanitize_path(voice)}",
                suggestion="Give an audio file that is not empty or corrupt (WAV, MP3, FLAC or OGG).",
                original_error=exc,
                sanitize=False,
            ) from exc
        finally:
            model.conds = active_conds  # Upstream keeps the last reference active on the model.

    @staticmethod
    def _chatterbox_conds(pipeline: Dict[str, Any]) -> Dict[Optional[str], Any]:
        """Per-reference conditioning cache; ``None`` holds the model's built-in voice."""
        model = pipeline["model"]
        return pipeline.setdefault("conds_by_ref", {None: getattr(model, "conds", None)})

    def _run_seedless_components(self, pipeline: Dict[str, Any], text: str, **kwargs) -> Any:
        """Run a components pipeline, which takes no seed."""
        consume_seed(kwargs)
        return self._run_components(pipeline, text, **kwargs)

    def run_inference(self, pipeline: Any, text: str, **kwargs) -> Any:
        """Run TTS inference.

        Args:
            pipeline: Loaded TTS pipeline or components
            text: Text to synthesize
            **kwargs: Additional inference arguments
                - exaggeration: Chatterbox emotion control (default 0.4)
                - cfg_weight: Chatterbox pacing control (default 0.5)
                - temperature: Chatterbox consistency (default 0.7)
                - voice_ref: Path to reference audio for voice cloning

        Returns:
            Audio data dict with 'audio' and 'sampling_rate' keys
        """
        if isinstance(pipeline, dict):
            runner = self._typed_runners().get(pipeline.get("type", ""))
            if runner is not None:
                return runner(pipeline, text, **kwargs)

        # Standard transformers pipeline
        consume_seed(kwargs)
        result = pipeline(text, **kwargs)

        if isinstance(result, dict):
            return result
        elif hasattr(result, "audio"):
            return {"audio": result.audio, "sampling_rate": self._sample_rate}
        else:
            return {"audio": result, "sampling_rate": self._sample_rate}

    def _run_kokoro(self, pipeline: Dict[str, Any], text: str, **kwargs) -> Dict[str, Any]:
        """Run Kokoro TTS inference."""
        import numpy as np

        pipe = pipeline["pipeline"]
        voice = self._resolve_kokoro_voice(pipeline, kwargs.get("voice", "af_heart"))  # Default voice
        speed = kwargs.get("speed", 1.0)

        # Kokoro generates audio in chunks via a generator
        audio_chunks = []
        for chunk in pipe(text, voice=voice, speed=speed):
            if chunk.audio is not None:
                audio_chunks.append(chunk.audio)

        if not audio_chunks:
            raise RuntimeError("Kokoro produced no audio output")

        audio = np.concatenate(audio_chunks)
        return {"audio": audio, "sampling_rate": 24000}

    def _run_phonon(self, pipeline: Dict[str, Any], text: str, **kwargs) -> Dict[str, Any]:
        """Run Phonon TTS inference.

        Recognised kwargs: ``voice`` (a catalog voice name such as ``Hadley``),
        ``temperature``, ``seed`` and ``cfg_coef``. Anything else is ignored.
        """
        tts = pipeline["model"]
        synth_kwargs = {
            key: kwargs[key]
            for key in ("voice", "temperature", "seed", "cfg_coef")
            if kwargs.get(key) is not None
        }
        audio = tts.synth(text, **synth_kwargs)
        return {"audio": audio, "sampling_rate": tts.sample_rate}

    def _run_ming(self, pipeline: Dict[str, Any], text: str, **kwargs) -> Dict[str, Any]:
        """Run Ming-3.0-tts inference.

        Recognised kwargs: ``ming_task`` (upstream task name, default ``IP``),
        ``voice`` (built-in voice for ``IP``), ``language_id``, ``instruction``
        (``FREEFORM``), ``style`` (``VOICE_DESIGN``), ``prompt_wav_path`` and
        ``prompt_text`` (voice cloning with ``TTS``), ``cfg``, ``sigma`` and
        ``temperature``. No reference voice is needed for the default task.
        """
        tts = pipeline["model"]
        task = str(kwargs.get("ming_task") or "IP").upper()

        controls = None
        if task == "IP":
            controls = {"ip": kwargs.get("voice") or "US_Emma"}
        elif task == "VOICE_DESIGN":
            controls = {"style": kwargs.get("style")}

        synth_kwargs: Dict[str, Any] = {
            "task": task,
            "text": text,
            "language_id": kwargs.get("language_id"),
            "controls": controls,
            "use_zero_spk_emb": task in ("IP", "VOICE_DESIGN", "FREEFORM"),
        }
        for key in ("instruction", "prompt_wav_path", "prompt_text", "cfg", "sigma", "temperature"):
            if kwargs.get(key) is not None:
                synth_kwargs[key] = kwargs[key]
        if task == "TTS":
            synth_kwargs["use_spk_emb"] = True

        waveform = tts.synthesize(**synth_kwargs)
        audio = waveform.float().cpu().numpy()  # (1, samples), like Chatterbox
        return {"audio": audio, "sampling_rate": int(tts.sample_rate)}

    def _run_chatterbox(self, pipeline: Dict[str, Any], text: str, **kwargs) -> Dict[str, Any]:
        """Run Chatterbox TTS inference."""
        model = pipeline["model"]
        voice_ref = kwargs.get("voice_ref") or pipeline.get("voice_ref")

        config = self._get_model_config("chatterbox")
        exaggeration = kwargs.get("exaggeration", config.get("exaggeration", 0.4))
        cfg_weight = kwargs.get("cfg_weight", config.get("cfg_weight", 0.5))
        temperature = kwargs.get("temperature", config.get("temperature", 0.7))

        generate_kwargs = {
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "temperature": temperature,
        }

        wav = self._generate_chatterbox(pipeline, text, voice_ref, generate_kwargs)

        # wav is a torch tensor of shape [1, samples]
        audio = wav.cpu().numpy()

        return {"audio": audio, "sampling_rate": model.sr}

    def _generate_chatterbox(self, pipeline: Dict[str, Any], text: str, voice_ref: Optional[str],
                             generate_kwargs: Dict[str, Any]) -> Any:
        """Generate with the conditioning of ``voice_ref``, processing each reference once.

        Upstream keeps the last reference's conditioning on the model, so without this a call that
        gives no reference would speak in the previous call's voice.
        """
        model = pipeline["model"]
        conds_by_ref = self._chatterbox_conds(pipeline)
        if voice_ref in conds_by_ref:
            model.conds = conds_by_ref[voice_ref]
            return model.generate(text, **generate_kwargs)
        wav = model.generate(text, audio_prompt_path=voice_ref, **generate_kwargs)
        conds_by_ref[voice_ref] = model.conds
        return wav

    def _run_components(self, components: Dict[str, Any], text: str, **kwargs) -> Dict[str, Any]:
        """Run inference with component-based model."""
        import torch

        processor = components["processor"]
        model = components["model"]
        device = components["device"]

        inputs = processor(text=text, return_tensors="pt")

        if device != "cpu":
            inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output = model.generate(**inputs, **kwargs)

        if hasattr(output, "cpu"):
            audio = output.cpu().numpy()
        else:
            audio = output

        return {"audio": audio, "sampling_rate": self._sample_rate}

    def _run_glmtts(self, pipeline: Dict[str, Any], text: str, **kwargs) -> Dict[str, Any]:
        """Run GLM-TTS inference via their script."""
        import tempfile
        import json

        glmtts_path = pipeline["path"]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"text": text}, f)
            input_file = f.name

        with tempfile.TemporaryDirectory() as output_dir:
            cmd = [
                "python", os.path.join(glmtts_path, "glmtts_inference.py"),
                "--text", text,
                "--output_dir", output_dir,
            ]

            try:
                subprocess.run(cmd, cwd=glmtts_path, check=True, capture_output=True)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"GLM-TTS inference failed: {e.stderr.decode()}")
            finally:
                os.unlink(input_file)

            audio_files = [f for f in os.listdir(output_dir) if f.endswith(".wav")]
            if not audio_files:
                raise RuntimeError("GLM-TTS did not produce output audio")

            from hftool.io.input_loader import load_audio_array
            audio, sr = load_audio_array(os.path.join(output_dir, audio_files[0]))

            return {"audio": audio, "sampling_rate": sr}

    def save_output(self, result: Any, output_path: str, **kwargs) -> str:
        """Save generated audio to file.

        Args:
            result: Audio data from inference
            output_path: Path to save audio
            **kwargs: Additional save arguments

        Returns:
            Path to saved file
        """
        sample_rate = kwargs.pop("sample_rate", self._sample_rate)

        if isinstance(result, dict):
            sample_rate = result.get("sampling_rate", result.get("sample_rate", sample_rate))

        return save_audio(result, output_path, sample_rate=sample_rate, **kwargs)


def create_task(device: str = "auto", dtype: Optional[str] = None) -> TextToSpeechTask:
    """Factory function to create a TextToSpeechTask.

    Args:
        device: Device to run on ("auto", "cuda", "mps", "cpu")
        dtype: Data type ("bfloat16", "float16", "float32")

    Returns:
        Configured TextToSpeechTask instance
    """
    return TextToSpeechTask(device=device, dtype=dtype)
