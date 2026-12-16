"""Reuse of unchanged voiceover segments between runs (fake TTS models only)."""

import dataclasses
import glob
import json
import os
import sys
import time
import wave
import zlib

import numpy as np
import pytest

from hftool.io.script_parser import ScriptData, ScriptSegment
from hftool.tasks.text_to_speech import TextToSpeechTask
from hftool.tasks.voiceover import VoiceoverTask
from hftool.utils.errors import HFToolError

SAMPLE_RATE = 24000
SAMPLES_PER_CHAR = 600


class FakeKokoro:
    def __init__(self, known=("af_heart", "am_adam")):
        self.known = known

    def load_voice(self, voice):
        if voice not in self.known:
            raise FileNotFoundError(voice)


def kokoro_pipeline():
    return {"type": "kokoro", "pipeline": FakeKokoro()}


def chatterbox_pipeline():
    return {"type": "chatterbox", "model": object()}


def seg(seg_id, text=None, voice=None, emotion=None, start_ms=None):
    start = seg_id * 1000 if start_ms is None else start_ms
    return ScriptSegment(
        id=seg_id, start_ms=start, end_ms=start + 900,
        text=text or f"Line number {seg_id}", voice=voice, emotion=emotion,
    )


def script_of(*segments):
    return ScriptData(segments=list(segments))


def three(overrides=None):
    overrides = overrides or {}
    segments = [seg(1), seg(2), seg(3)]
    for segment in segments:
        for name, value in overrides.get(segment.id, {}).items():
            setattr(segment, name, value)
    return script_of(*segments)


class Env:
    """What the fakes recorded."""

    def __init__(self):
        self.inferred = []
        self.merged = []
        self.loads = 0
        self.messages = []
        self.progress = []
        self.task = None

    @property
    def texts(self):
        return [text for text, _ in self.inferred]


def fake_audio(text):
    """The audio the fake model produces for a text: it depends on the text, so a wrong copy is detectable."""
    rng = np.random.default_rng(zlib.crc32(text.encode()))
    return rng.uniform(-0.5, 0.5, SAMPLES_PER_CHAR * len(text)).astype("float32")


def expected_frames(text):
    return (fake_audio(text) * 32767).astype("<i2").tobytes()


def wav_frames(path):
    with wave.open(str(path), "rb") as handle:
        return handle.readframes(handle.getnframes())


def numbered(*texts):
    """A script whose ids are the positions of the texts, as an SRT editor or the TUI assigns them."""
    return script_of(*[seg(i + 1, text=text) for i, text in enumerate(texts)])


def assert_audio_matches(tmp_path, *texts):
    for i, text in enumerate(texts, start=1):
        assert wav_frames(seg_dir(tmp_path) / f"seg_{i:03d}.wav") == expected_frames(text), i


def _wav_duration_ms(path):
    with wave.open(path, "rb") as handle:
        return int(handle.getnframes() * 1000 / handle.getframerate())


@pytest.fixture(autouse=True)
def env(monkeypatch):
    recorded = Env()

    def _infer(self, pipeline, text, **kwargs):
        recorded.inferred.append((text, kwargs))
        return {"audio": fake_audio(text), "sampling_rate": SAMPLE_RATE}

    def _save(self, result, path, **kwargs):
        pcm = (np.asarray(result["audio"]) * 32767).astype("<i2")
        with wave.open(path, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(result["sampling_rate"])
            handle.writeframes(pcm.tobytes())
        return path

    def _merge(segments, output_path):
        recorded.merged.append(list(segments))
        with open(output_path, "wb") as handle:
            handle.write(b"merged")
        return output_path

    monkeypatch.setattr("hftool.utils.deps.check_ffmpeg", lambda: None)
    monkeypatch.setattr(TextToSpeechTask, "run_inference", _infer)
    monkeypatch.setattr(TextToSpeechTask, "save_output", _save)
    monkeypatch.setattr("hftool.tasks.voiceover.merge_segments", _merge)
    monkeypatch.setattr("hftool.io.audio_mixer.get_media_duration_ms", _wav_duration_ms)
    return recorded


def run(env, task, script, tmp_path, pipeline, **kwargs):
    """One CLI-like invocation: a fresh task, a lazy model load, one merge."""
    env.inferred.clear()
    env.merged.clear()
    env.messages.clear()
    env.progress.clear()
    env.loads = 0

    def _load():
        env.loads += 1
        task._tts_task = TextToSpeechTask(device="cpu")
        task._tts_task._pipeline = pipeline

    task._load_tts = _load
    task.log_callback = env.messages.append
    task.progress_callback = lambda index, total: env.progress.append((index, total))
    env.task = task
    return task._generate_and_merge(script, str(tmp_path / "out.wav"), **kwargs)


def kokoro_task(voice="af_heart", **kwargs):
    return VoiceoverTask(device="cpu", tts_model="kokoro", voice=voice, **kwargs)


def chatterbox_task(**kwargs):
    return VoiceoverTask(device="cpu", tts_model="chatterbox", **kwargs)


def seg_dir(tmp_path):
    return tmp_path / "voiceover_segments"


def first_run(env, tmp_path, script=None, task=None):
    run(env, task or kokoro_task(), script or three(), tmp_path, kokoro_pipeline())


def rerun(env, tmp_path, script=None, task=None, **kwargs):
    run(env, task or kokoro_task(), script or three(), tmp_path, kokoro_pipeline(), **kwargs)


class TestUnchangedRerun:
    def test_second_run_reuses_everything(self, env, tmp_path):
        first_run(env, tmp_path)
        assert len(env.inferred) == 3
        assert env.loads == 1

        rerun(env, tmp_path)
        assert env.inferred == []
        assert env.loads == 0
        assert env.task._tts_task is None
        assert (tmp_path / "out.wav").exists()
        assert [(s.segment_id, s.path) for s in env.merged[0]] == [
            (i, str(seg_dir(tmp_path) / f"seg_{i:03d}.wav")) for i in (1, 2, 3)
        ]
        assert any("Reused 3 of 3 segments" in m for m in env.messages)
        assert sum(m.endswith(": reused") for m in env.messages) == 3
        assert env.progress == [(1, 3), (2, 3), (3, 3)]

    def test_first_run_reuses_nothing(self, env, tmp_path):
        first_run(env, tmp_path)
        assert any("Reused 0 of 3 segments" in m for m in env.messages)
        assert not any(m.endswith(": reused") for m in env.messages)


class TestTextChange:
    def test_only_changed_segment_is_synthesised(self, env, tmp_path):
        first_run(env, tmp_path)
        rerun(env, tmp_path, three({2: {"text": "A different line"}}))
        assert env.texts == ["A different line"]
        assert env.loads == 1
        assert any("Reused 2 of 3 segments" in m for m in env.messages)
        assert any("generated" in m for m in env.messages)
        assert sum(m.endswith(": reused") for m in env.messages) == 2


class TestSidecar:
    def test_content_and_no_local_paths(self, env, tmp_path):
        first_run(env, tmp_path)
        sidecars = sorted(glob.glob(str(seg_dir(tmp_path) / "seg_*.json")))
        assert len(sidecars) == 3
        for path in sidecars:
            text = open(path, encoding="utf-8").read()
            record = json.loads(text)
            assert set(record) == {"version", "key", "wav_sha256"}
            assert record["version"] == VoiceoverTask.SEGMENT_KEY_VERSION
            assert str(tmp_path) not in text


class TestKokoroVoices:
    def test_run_voice_change(self, env, tmp_path):
        script = three({3: {"voice": "am_adam"}})
        first_run(env, tmp_path, script)
        rerun(env, tmp_path, three({3: {"voice": "am_adam"}}), task=kokoro_task(voice="am_adam"))
        assert env.texts == ["Line number 1", "Line number 2"]

    def test_segment_voice_change(self, env, tmp_path):
        first_run(env, tmp_path)
        rerun(env, tmp_path, three({2: {"voice": "am_adam"}}))
        assert env.texts == ["Line number 2"]
        assert env.inferred[0][1]["voice"] == "am_adam"


class TestChatterboxOptions:
    def _first(self, env, tmp_path, script, task=None):
        run(env, task or chatterbox_task(), script, tmp_path, chatterbox_pipeline())

    def _again(self, env, tmp_path, script, task=None):
        self._first(env, tmp_path, script, task)

    def test_emotion_change(self, env, tmp_path):
        self._first(env, tmp_path, three({1: {"emotion": "calm"}}))
        self._again(env, tmp_path, three({1: {"emotion": "excited"}}))
        assert env.texts == ["Line number 1"]

    def test_exaggeration_change(self, env, tmp_path):
        self._first(env, tmp_path, three({3: {"emotion": "excited"}}), chatterbox_task(exaggeration=0.4))
        self._again(env, tmp_path, three({3: {"emotion": "excited"}}), chatterbox_task(exaggeration=0.7))
        assert env.texts == ["Line number 1", "Line number 2"]

    def test_emotion_spelling_does_not_matter(self, env, tmp_path):
        self._first(env, tmp_path, three({3: {"emotion": "excited"}}))
        self._again(env, tmp_path, three({3: {"emotion": 0.8}}))
        assert env.inferred == []

    def test_reference_content_change(self, env, tmp_path):
        ref_a = tmp_path / "a.wav"
        ref_b = tmp_path / "b.wav"
        ref_a.write_bytes(b"voice-one")
        ref_b.write_bytes(b"voice-two")

        def script():
            return three({1: {"voice": str(ref_a)}, 2: {"voice": str(ref_b)}})

        self._first(env, tmp_path, script(), chatterbox_task(voice_ref=str(ref_a)))
        self._again(env, tmp_path, script(), chatterbox_task(voice_ref=str(ref_a)))
        assert env.inferred == []

        ref_a.write_bytes(b"voice-ONE")  # same path and size, different content
        self._again(env, tmp_path, script(), chatterbox_task(voice_ref=str(ref_a)))
        assert env.texts == ["Line number 1", "Line number 3"]


class TestModelIdentity:
    def _patch_catalog(self, monkeypatch, **changes):
        original = VoiceoverTask.validate_tts_model

        def _validate(self):
            key, info = original(self)
            return key, dataclasses.replace(info, **changes)

        monkeypatch.setattr(VoiceoverTask, "validate_tts_model", _validate)

    def test_revision_change(self, env, tmp_path, monkeypatch):
        first_run(env, tmp_path)
        self._patch_catalog(monkeypatch, revision="0" * 40)
        rerun(env, tmp_path)
        assert len(env.inferred) == 3

    def test_repo_id_change(self, env, tmp_path, monkeypatch):
        first_run(env, tmp_path)
        original = VoiceoverTask.validate_tts_model(kokoro_task())[1]
        self._patch_catalog(monkeypatch, repo_id=original.repo_id + "-mirror")
        rerun(env, tmp_path)
        assert len(env.inferred) == 3


class TestInferenceKwargs:
    def test_any_new_kwarg_invalidates(self, env, tmp_path, monkeypatch):
        first_run(env, tmp_path)
        original = VoiceoverTask._segment_infer_kwargs

        def _with_speed(self, segment):
            return {**original(self, segment), "speed": 1.2}

        monkeypatch.setattr(VoiceoverTask, "_segment_infer_kwargs", _with_speed)
        rerun(env, tmp_path)
        assert len(env.inferred) == 3
        assert all(kwargs["speed"] == 1.2 for _, kwargs in env.inferred)


class TestTimingOnly:
    def test_retimed_segments_are_reused(self, env, tmp_path):
        first_run(env, tmp_path)
        retimed = script_of(seg(1, start_ms=50), seg(2, start_ms=5000), seg(3, start_ms=9000))
        rerun(env, tmp_path, retimed)
        assert env.inferred == []
        assert [s.start_ms for s in env.merged[0]] == [50, 5000, 9000]


class TestRegenerate:
    def test_forces_every_segment(self, env, tmp_path):
        first_run(env, tmp_path)
        rerun(env, tmp_path, task=kokoro_task(regenerate=True))
        assert len(env.inferred) == 3
        assert any("Reused 0 of 3 segments" in m for m in env.messages)


def _remove(path):
    os.remove(path)


def _truncate(path):
    with open(path, "r+b") as handle:
        handle.truncate(100)


def _write_text(content):
    def _do(path):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
    return _do


def _sidecar_version(path):
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    record["version"] = record["version"] + 1
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle)


class TestNeverTrusted:
    @pytest.mark.parametrize(
        "target, damage",
        [
            ("json", _remove),
            ("json", _write_text("{not json")),
            ("json", _write_text("[1, 2, 3]")),
            ("json", _sidecar_version),
            ("json", _write_text("[" * 2000)),
            ("json", _write_text('{"version": 1, "pad": "' + "x" * 10000 + '"}')),
            ("wav", _truncate),
            ("wav", _remove),
        ],
        ids=[
            "no-sidecar", "invalid-json", "json-list", "wrong-version", "deeply-nested", "oversized",
            "truncated-wav", "no-wav",
        ],
    )
    def test_damaged_segment_is_regenerated(self, env, tmp_path, target, damage):
        first_run(env, tmp_path)
        damage(str(seg_dir(tmp_path) / f"seg_002.{target}"))
        rerun(env, tmp_path)
        assert env.texts == ["Line number 2"]

    def test_leftover_temp_file_is_never_reused(self, env, tmp_path):
        first_run(env, tmp_path)
        os.remove(seg_dir(tmp_path) / "seg_002.wav")
        leftover = seg_dir(tmp_path) / ".seg_002.tmp.wav"
        leftover.write_bytes(b"partial")
        rerun(env, tmp_path)
        assert env.texts == ["Line number 2"]
        assert leftover.read_bytes() == b"partial"  # files hftool did not create in this run stay
        assert_audio_matches(tmp_path, "Line number 1", "Line number 2", "Line number 3")


class TestInterruptedRun:
    def test_finished_segments_survive(self, env, tmp_path, monkeypatch):
        original = TextToSpeechTask.run_inference

        def _fail_on_second(self, pipeline, text, **kwargs):
            if text == "Line number 2":
                raise RuntimeError("synthesis failed")
            return original(self, pipeline, text, **kwargs)

        monkeypatch.setattr(TextToSpeechTask, "run_inference", _fail_on_second)
        with pytest.raises(RuntimeError):
            first_run(env, tmp_path)
        folder = seg_dir(tmp_path)
        assert (folder / "seg_001.wav").exists()
        assert (folder / "seg_001.json").exists()
        assert not (folder / "seg_002.wav").exists()
        assert glob.glob(str(folder / "*.tmp.wav")) == []
        assert glob.glob(str(folder / ".*.tmp.wav")) == []

        monkeypatch.setattr(TextToSpeechTask, "run_inference", original)
        rerun(env, tmp_path)
        assert env.texts == ["Line number 2", "Line number 3"]

    def test_failed_save_keeps_previous_wav(self, env, tmp_path, monkeypatch):
        first_run(env, tmp_path)
        wav = seg_dir(tmp_path) / "seg_002.wav"
        before = wav.read_bytes()

        def _partial_save(self, result, path, **kwargs):
            with open(path, "wb") as handle:
                handle.write(b"RIFFpartial")
            raise OSError("disk full")

        monkeypatch.setattr(TextToSpeechTask, "save_output", _partial_save)
        with pytest.raises(OSError):
            rerun(env, tmp_path, three({2: {"text": "Changed line two"}}))
        assert wav.read_bytes() == before
        assert glob.glob(str(seg_dir(tmp_path) / ".*.tmp.wav")) == []

    def test_crash_between_rename_and_key(self, env, tmp_path, monkeypatch):
        first_run(env, tmp_path)

        def _crash(self, seg_path, key, wav_sha256):
            raise RuntimeError("crashed before the key was written")

        with monkeypatch.context() as patch:
            patch.setattr(VoiceoverTask, "_write_segment_key", _crash)
            with pytest.raises(RuntimeError):
                rerun(env, tmp_path, three({2: {"text": "Changed line two"}}))

        rerun(env, tmp_path)  # the original text again
        assert env.texts == ["Line number 2"]


class TestValidationBeforeAudio:
    def test_bad_voice_on_changed_segment(self, env, tmp_path):
        first_run(env, tmp_path)
        wav = seg_dir(tmp_path) / "seg_003.wav"
        before = wav.read_bytes()
        with pytest.raises(HFToolError) as exc_info:
            rerun(env, tmp_path, three({3: {"voice": "nope"}}))
        assert exc_info.value.message.startswith("Segment 3:")
        assert env.inferred == []
        assert wav.read_bytes() == before


class TestFitNarration:
    def _script(self):
        long_text = "A rather long sentence that takes a while to say " * 2
        return script_of(seg(1, text=long_text), seg(2), seg(3))

    def test_reused_durations_give_same_placement(self, env, tmp_path):
        run(env, kokoro_task(), self._script(), tmp_path, kokoro_pipeline(), fit_narration=True)
        first = [s.start_ms for s in env.merged[0]]
        first_duration = _wav_duration_ms(str(seg_dir(tmp_path) / "seg_001.wav"))
        assert first[0] == 1000
        assert first[1] == first[0] + first_duration + VoiceoverTask.FIT_GAP_MS
        assert first[1] > 2000  # segment 1 overran segment 2's requested start

        run(env, kokoro_task(), self._script(), tmp_path, kokoro_pipeline(), fit_narration=True)
        assert env.inferred == []
        assert env.loads == 0
        assert [s.start_ms for s in env.merged[0]] == first


class TestStaleFiles:
    def test_removed_segment_is_not_merged_and_stays(self, env, tmp_path):
        first_run(env, tmp_path)
        rerun(env, tmp_path, script_of(seg(1), seg(2)))
        assert [s.segment_id for s in env.merged[0]] == [1, 2]
        assert (seg_dir(tmp_path) / "seg_003.wav").exists()


class TestLogSafety:
    def test_messages_print_without_markup_errors(self, env, tmp_path):
        from rich.console import Console

        script = script_of(seg(1, text="[/x] [bold"), seg(2), seg(3))
        first_run(env, tmp_path, script)
        rerun(env, tmp_path, script)
        console = Console(record=True, width=200)
        for message in env.messages:
            console.print(message)


TEXTS = ["Alpha line", "Bravo line", "Charlie line", "Delta line", "Echo line"]


class TestMispredictedModelType:
    def test_second_run_loads_once_and_synthesises_nothing(self, env, tmp_path):
        run(env, kokoro_task(voice=None), three(), tmp_path, chatterbox_pipeline())
        assert len(env.inferred) == 3
        run(env, kokoro_task(voice=None), three(), tmp_path, chatterbox_pipeline())
        assert env.loads == 1
        assert env.inferred == []
        assert any("Reused 3 of 3 segments" in m for m in env.messages)


class TestRelocation:
    def test_insert_and_renumber_synthesises_only_the_new_line(self, env, tmp_path):
        first_run(env, tmp_path, numbered(*TEXTS))
        assert len(env.inferred) == 5

        texts = TEXTS[:1] + ["Inserted line"] + TEXTS[1:]
        rerun(env, tmp_path, numbered(*texts))
        assert env.texts == ["Inserted line"]
        assert_audio_matches(tmp_path, *texts)
        assert any("Reused 5 of 6 segments" in m for m in env.messages)
        assert any(m.endswith("Seg 3 @ 3s: reused (audio from seg_002.wav)") for m in env.messages)
        assert sum("(audio from" in m for m in env.messages) == 4

        rerun(env, tmp_path, numbered(*texts))  # the relocated files are reusable in place
        assert env.inferred == []
        assert env.loads == 0

    def test_delete_first_line_and_renumber_needs_no_model(self, env, tmp_path):
        first_run(env, tmp_path, numbered(*TEXTS))
        texts = TEXTS[1:]
        rerun(env, tmp_path, numbered(*texts))
        assert env.inferred == []
        assert env.loads == 0
        assert_audio_matches(tmp_path, *texts)
        assert any("Reused 4 of 4 segments" in m for m in env.messages)
        assert glob.glob(str(seg_dir(tmp_path) / ".seg_*")) == []

    def test_regenerate_does_not_relocate(self, env, tmp_path):
        first_run(env, tmp_path, numbered(*TEXTS))
        rerun(env, tmp_path, numbered(*TEXTS[1:]), task=kokoro_task(regenerate=True))
        assert len(env.inferred) == 4

    def test_tampered_source_is_not_relocated(self, env, tmp_path):
        first_run(env, tmp_path, numbered(*TEXTS))
        with open(seg_dir(tmp_path) / "seg_002.wav", "ab") as handle:
            handle.write(b"tamper")
        texts = TEXTS[1:]
        rerun(env, tmp_path, numbered(*texts))
        assert env.texts == [TEXTS[1]]
        assert_audio_matches(tmp_path, *texts)


class TestDuplicateIds:
    def test_rejected_before_any_work(self, env, tmp_path):
        script = script_of(seg(1), seg(2), seg(2, text="Another line"))
        with pytest.raises(HFToolError) as exc_info:
            run(env, kokoro_task(), script, tmp_path, kokoro_pipeline())
        assert "id 2 appears more than once" in exc_info.value.message
        assert env.inferred == []
        assert env.loads == 0
        assert not seg_dir(tmp_path).exists()


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX links and FIFOs")


@posix_only
class TestHostileFolder:
    def test_symlinked_sidecar_is_not_trusted(self, env, tmp_path):
        first_run(env, tmp_path)
        sidecar = seg_dir(tmp_path) / "seg_002.json"
        elsewhere = tmp_path / "elsewhere.json"
        elsewhere.write_bytes(sidecar.read_bytes())  # a valid record, reached through a link
        sidecar.unlink()
        sidecar.symlink_to(elsewhere)
        rerun(env, tmp_path)
        assert env.texts == ["Line number 2"]

    def test_symlinked_wav_is_not_trusted(self, env, tmp_path):
        first_run(env, tmp_path)
        wav = seg_dir(tmp_path) / "seg_002.wav"
        elsewhere = tmp_path / "elsewhere.wav"
        elsewhere.write_bytes(wav.read_bytes())
        wav.unlink()
        wav.symlink_to(elsewhere)
        rerun(env, tmp_path)
        assert env.texts == ["Line number 2"]
        assert not wav.is_symlink()

    def _assert_quick_regeneration(self, env, tmp_path):
        started = time.monotonic()
        rerun(env, tmp_path)
        assert time.monotonic() - started < 10
        assert env.texts == ["Line number 2"]

    @pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="needs /dev/zero")
    def test_sidecar_linked_to_a_device(self, env, tmp_path):
        first_run(env, tmp_path)
        sidecar = seg_dir(tmp_path) / "seg_002.json"
        sidecar.unlink()
        sidecar.symlink_to("/dev/zero")
        self._assert_quick_regeneration(env, tmp_path)

    def test_fifo_sidecar(self, env, tmp_path):
        first_run(env, tmp_path)
        sidecar = seg_dir(tmp_path) / "seg_002.json"
        sidecar.unlink()
        os.mkfifo(sidecar)
        self._assert_quick_regeneration(env, tmp_path)

    def test_planted_link_is_replaced_not_followed(self, env, tmp_path):
        first_run(env, tmp_path)
        victim = tmp_path / "victim.txt"
        victim.write_text("do not touch")
        sidecar = seg_dir(tmp_path) / "seg_002.json"
        sidecar.unlink()
        sidecar.symlink_to(victim)
        rerun(env, tmp_path)
        assert env.texts == ["Line number 2"]
        assert victim.read_text() == "do not touch"
        assert sidecar.is_file() and not sidecar.is_symlink()

    def test_planted_link_at_merged_narration_is_not_followed(self, env, tmp_path):
        first_run(env, tmp_path)
        victim = tmp_path / "victim.txt"
        victim.write_text("do not touch")
        merged = seg_dir(tmp_path) / "merged_narration.wav"
        merged.unlink()
        merged.symlink_to(victim)
        rerun(env, tmp_path)
        assert victim.read_text() == "do not touch"
        assert merged.is_file() and not merged.is_symlink()


@posix_only
class TestFilePermissions:
    """Files moved into place through a temporary name get the usual mode, not the 0600 of mkstemp."""

    def test_written_files_follow_the_umask(self, env, tmp_path):
        previous = os.umask(0o022)
        try:
            first_run(env, tmp_path)
            relocate = numbered("New first line", "Line number 1", "Line number 2", "Line number 3")
            rerun(env, tmp_path, script=relocate)
        finally:
            os.umask(previous)
        folder = seg_dir(tmp_path)
        written = [folder / "seg_001.wav", folder / "seg_001.json", folder / "seg_002.wav", folder / "seg_002.json",
                   folder / "merged_narration.wav", tmp_path / "out.wav"]
        for path in written:
            assert os.stat(path).st_mode & 0o777 == 0o644, path
        assert not glob.glob(str(folder / ".*")), "no temporary files are left behind"
