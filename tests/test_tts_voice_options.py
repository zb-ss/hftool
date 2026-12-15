"""Tests for TTS voice/emotion semantics and the Chatterbox conditioning cache (fakes only)."""

import numpy as np
import pytest

from hftool.utils.errors import HFToolError


def _task():
    from hftool.tasks.text_to_speech import TextToSpeechTask

    return TextToSpeechTask(device="cpu")


class FakeKokoroPipe:
    def __init__(self, known=("af_heart",)):
        self.known = known
        self.loaded = []

    def load_voice(self, voice):
        self.loaded.append(voice)
        if voice not in self.known:
            raise FileNotFoundError(voice)


class FakePhononModel:
    def __init__(self, known=("Hadley",)):
        self.known = known
        self.calls = []

    def synth(self, text, voice=None):
        self.calls.append((text, voice))
        if voice not in self.known:
            raise KeyError(voice)
        return np.zeros(4)


class _Wav:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def numpy(self):
        return self._data


class FakeChatterbox:
    sr = 24000

    def __init__(self):
        self.conds = "builtin"
        self.prepared = []
        self.used = []
        self.kwargs = []
        self.undecodable = set()

    def prepare_conditionals(self, path, exaggeration=0.5):
        if path in self.undecodable:
            raise RuntimeError("cannot decode")
        self.prepared.append(path)
        self.conds = f"conds:{path}"

    def generate(self, text, audio_prompt_path=None, **kw):
        if audio_prompt_path:
            self.prepared.append(audio_prompt_path)
            self.conds = f"conds:{audio_prompt_path}"
        self.used.append(self.conds)
        self.kwargs.append(kw)
        return _Wav(np.zeros((1, 3)))


class TestVoiceSemantics:
    def test_voice_kind_and_emotion_param(self):
        task = _task()
        assert task.voice_kind({"type": "kokoro"}) == "name"
        assert task.voice_kind({"type": "phonon"}) == "name"
        assert task.voice_kind({"type": "chatterbox"}) == "reference"
        assert task.voice_kind({"type": "mystery"}) == "none"
        assert task.voice_kind(object()) == "none"
        assert task.emotion_param({"type": "chatterbox"}) == "exaggeration"
        assert task.emotion_param({"type": "kokoro"}) is None
        assert task.emotion_param({"type": "phonon"}) is None
        assert task.emotion_param({"type": "mystery"}) is None
        assert task.emotion_param(object()) is None


class TestCheckVoice:
    def test_kokoro_unknown_voice(self):
        pipe = FakeKokoroPipe()
        with pytest.raises(HFToolError, match="nope"):
            _task().check_voice({"type": "kokoro", "pipeline": pipe}, "nope")

    def test_kokoro_known_voice(self):
        pipe = FakeKokoroPipe()
        _task().check_voice({"type": "kokoro", "pipeline": pipe}, "af_heart")
        assert pipe.loaded == ["af_heart"]

    def test_kokoro_without_load_voice_passes(self):
        _task().check_voice({"type": "kokoro", "pipeline": object()}, "anything")

    def test_phonon_unknown_voice(self):
        with pytest.raises(HFToolError, match="nope"):
            _task().check_voice({"type": "phonon", "model": FakePhononModel()}, "nope")

    def test_phonon_known_voice(self):
        model = FakePhononModel()
        _task().check_voice({"type": "phonon", "model": model}, "Hadley")
        assert model.calls == [("Test.", "Hadley")]

    def test_chatterbox_missing_file(self, tmp_path):
        with pytest.raises(HFToolError, match="Reference audio not found"):
            _task().check_voice({"type": "chatterbox", "model": FakeChatterbox()}, str(tmp_path / "missing.wav"))

    def test_chatterbox_existing_file(self, tmp_path):
        ref = tmp_path / "ref.wav"
        ref.write_bytes(b"x")
        _task().check_voice({"type": "chatterbox", "model": FakeChatterbox()}, str(ref))

    def test_chatterbox_undecodable_reference(self, tmp_path):
        ref = tmp_path / "bad.wav"
        ref.write_bytes(b"x")
        model = FakeChatterbox()
        model.undecodable.add(str(ref))
        with pytest.raises(HFToolError, match="could not be read"):
            _task().check_voice({"type": "chatterbox", "model": model}, str(ref))
        assert model.conds == "builtin"

    def test_chatterbox_check_fills_cache_and_restores_conditioning(self, tmp_path):
        ref = tmp_path / "ref.wav"
        ref.write_bytes(b"x")
        task = _task()
        model = FakeChatterbox()
        pipeline = {"type": "chatterbox", "model": model, "voice_ref": None}
        task.check_voice(pipeline, str(ref))
        task.check_voice(pipeline, str(ref))
        assert model.prepared == [str(ref)]
        assert model.conds == "builtin"
        # Generation reuses the checked reference without processing it again.
        task._run_chatterbox(pipeline, "hi", voice_ref=str(ref))
        assert model.prepared == [str(ref)]
        assert model.used == [f"conds:{ref}"]

    def test_type_without_checker_passes(self):
        _task().check_voice({"type": "mystery"}, "whatever")


class TestChatterboxConditioningCache:
    def test_each_reference_processed_once(self):
        task = _task()
        model = FakeChatterbox()
        pipeline = {"type": "chatterbox", "model": model, "voice_ref": None}

        for ref in ("A", None, "A", "B"):
            kwargs = {"voice_ref": ref} if ref else {}
            result = task._run_chatterbox(pipeline, "hi", exaggeration=0.9, **kwargs)
            assert result["sampling_rate"] == 24000

        assert model.prepared == ["A", "B"]
        assert model.used == ["conds:A", "builtin", "conds:A", "conds:B"]
        assert all(kw["exaggeration"] == 0.9 for kw in model.kwargs)

    def test_pipeline_default_reference_is_used(self):
        task = _task()
        model = FakeChatterbox()
        pipeline = {"type": "chatterbox", "model": model, "voice_ref": "D"}
        task._run_chatterbox(pipeline, "hi")
        task._run_chatterbox(pipeline, "again")
        assert model.prepared == ["D"]
        assert model.used == ["conds:D", "conds:D"]
