"""Per-segment voice and emotion handling in the voiceover pipeline (fake TTS models only)."""

import glob
import json

import numpy as np
import pytest

from hftool.io.script_parser import ScriptData, ScriptSegment
from hftool.tasks.text_to_speech import TextToSpeechTask
from hftool.tasks.voiceover import VoiceoverTask, emotion_level
from hftool.utils.errors import HFToolError


class FakeKokoro:
    def __init__(self, known=("af_heart", "am_adam")):
        self.known = known
        self.load_calls = []

    def load_voice(self, voice):
        self.load_calls.append(voice)
        if voice not in self.known:
            raise FileNotFoundError(voice)


def kokoro_pipeline(known=("af_heart", "am_adam")):
    fake = FakeKokoro(known)
    return {"type": "kokoro", "pipeline": fake}, fake


def seg(seg_id, voice=None, emotion=None):
    return ScriptSegment(
        id=seg_id, start_ms=seg_id * 1000, end_ms=seg_id * 1000 + 900,
        text=f"Line {seg_id}", voice=voice, emotion=emotion,
    )


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def _infer(self, pipeline, text, **kwargs):
        recorded.append((text, kwargs))
        return {"audio": np.zeros(2400, dtype="float32"), "sampling_rate": 24000}

    monkeypatch.setattr(TextToSpeechTask, "run_inference", _infer)
    monkeypatch.setattr(TextToSpeechTask, "save_output", lambda self, result, path, **kw: path)
    return recorded


def make_task(pipeline, **kwargs):
    messages = []
    task = VoiceoverTask(device="cpu", **kwargs)
    task._tts_task = TextToSpeechTask(device="cpu")
    task._tts_task._pipeline = pipeline
    task.log_callback = messages.append
    task.messages = messages
    return task


def generate(task, segment):
    task._generate_segment(segment, "unused.wav", 1, 1)


class TestKokoroVoices:
    def test_segment_voice_overrides_run_voice(self, calls):
        pipeline, _ = kokoro_pipeline()
        task = make_task(pipeline, tts_model="kokoro", voice="af_heart")
        generate(task, seg(1, voice="am_adam"))
        assert calls[0][1] == {"voice": "am_adam"}

    def test_segment_without_voice_uses_run_voice(self, calls):
        pipeline, _ = kokoro_pipeline()
        task = make_task(pipeline, tts_model="kokoro", voice="af_heart")
        generate(task, seg(1))
        assert calls[0][1] == {"voice": "af_heart"}


class TestChatterboxOptions:
    def _task(self, **kwargs):
        return make_task({"type": "chatterbox", "model": object()}, tts_model="chatterbox", **kwargs)

    def test_segment_voice_becomes_reference(self, calls, tmp_path):
        ref = tmp_path / "a.wav"
        ref.write_bytes(b"x")
        task = self._task(voice_ref="run.wav")
        generate(task, seg(1, voice=str(ref)))
        assert calls[0][1]["voice_ref"] == str(ref)
        assert "voice" not in calls[0][1]

    def test_run_reference_used_without_segment_voice(self, calls):
        task = self._task(voice_ref="run.wav")
        generate(task, seg(1))
        assert calls[0][1]["voice_ref"] == "run.wav"

    def test_no_reference_by_default(self, calls):
        generate(self._task(), seg(1))
        assert "voice_ref" not in calls[0][1]

    @pytest.mark.parametrize(
        "emotion, expected",
        [("excited", 0.8), ("0.3", 0.3), (0.3, 0.3), ("Calm", 0.25), (None, 0.4)],
    )
    def test_emotion_sets_exaggeration(self, calls, emotion, expected):
        generate(self._task(), seg(1, emotion=emotion))
        assert calls[0][1]["exaggeration"] == pytest.approx(expected)

    def test_default_exaggeration_from_task(self, calls):
        generate(self._task(exaggeration=0.7), seg(1))
        assert calls[0][1]["exaggeration"] == 0.7


class TestEmotionLevel:
    @pytest.mark.parametrize("value", [None, "", True, "1.5", -0.1, "wistful"])
    def test_unusable_values(self, value):
        assert emotion_level(value) is None

    def test_names_and_numbers(self):
        assert emotion_level(" Dramatic ") == 1.0
        assert emotion_level(0) == 0.0
        assert emotion_level("0.5") == 0.5


class TestEmotionWarnings:
    def test_one_warning_for_model_without_emotion(self, calls):
        pipeline, _ = kokoro_pipeline()
        task = make_task(pipeline, tts_model="kokoro")
        script = ScriptData(segments=[seg(1, emotion="sad"), seg(2, emotion="happy"), seg(3, emotion="x")])
        task._warn_about_emotions(script)
        assert len(task.messages) == 1
        assert "no emotion control" in task.messages[0]
        generate(task, script.segments[0])
        assert "exaggeration" not in calls[0][1]

    def test_one_warning_for_unrecognised_chatterbox_emotion(self):
        task = make_task({"type": "chatterbox", "model": object()}, tts_model="chatterbox")
        script = ScriptData(segments=[seg(1, emotion="wistful"), seg(2, emotion="wistful"), seg(3, emotion="excited")])
        task._warn_about_emotions(script)
        assert len(task.messages) == 1
        assert "Unrecognised emotion" in task.messages[0]

    def test_no_warning_without_emotions(self):
        pipeline, _ = kokoro_pipeline()
        task = make_task(pipeline, tts_model="kokoro")
        task._warn_about_emotions(ScriptData(segments=[seg(1), seg(2)]))
        assert task.messages == []


class TestValidationBeforeAudio:
    @pytest.fixture(autouse=True)
    def _no_ffmpeg(self, monkeypatch):
        monkeypatch.setattr("hftool.utils.deps.check_ffmpeg", lambda: None)

    def _run(self, task, pipeline, script, tmp_path):
        def _load():
            task._tts_task = TextToSpeechTask(device="cpu")
            task._tts_task._pipeline = pipeline

        task._load_tts = _load
        task._generate_and_merge(script, str(tmp_path / "out.wav"))

    def _assert_nothing_generated(self, calls, tmp_path):
        assert calls == []
        assert glob.glob(str(tmp_path / "**" / "seg_*.wav"), recursive=True) == []

    def test_unknown_kokoro_segment_voice(self, calls, tmp_path):
        pipeline, fake = kokoro_pipeline()
        task = VoiceoverTask(device="cpu", tts_model="kokoro", voice="af_heart")
        script = ScriptData(segments=[seg(1, voice="am_adam"), seg(2, voice="nope"), seg(3, voice="am_adam")])
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, pipeline, script, tmp_path)
        assert exc_info.value.message.startswith("Segment 2:")
        self._assert_nothing_generated(calls, tmp_path)
        assert fake.load_calls.count("am_adam") == 1

    def test_missing_chatterbox_segment_reference(self, calls, tmp_path):
        ref = tmp_path / "ok.wav"
        ref.write_bytes(b"x")
        task = VoiceoverTask(device="cpu", tts_model="chatterbox")
        script = ScriptData(segments=[seg(1, voice=str(ref)), seg(2, voice="missing.wav")])
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, {"type": "chatterbox", "model": object()}, script, tmp_path)
        assert exc_info.value.message.startswith("Segment 2:")
        assert "Reference audio not found" in exc_info.value.message
        self._assert_nothing_generated(calls, tmp_path)

    def test_unusable_run_voice(self, calls, tmp_path):
        pipeline, _ = kokoro_pipeline()
        task = VoiceoverTask(device="cpu", tts_model="kokoro", voice="nope")
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, pipeline, ScriptData(segments=[seg(1)]), tmp_path)
        assert exc_info.value.message.startswith("--voice:")
        self._assert_nothing_generated(calls, tmp_path)

    def test_missing_run_reference(self, calls, tmp_path):
        task = VoiceoverTask(device="cpu", tts_model="chatterbox", voice_ref="missing.wav")
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, {"type": "chatterbox", "model": object()}, ScriptData(segments=[seg(1)]), tmp_path)
        assert exc_info.value.message.startswith("--voice-ref:")
        self._assert_nothing_generated(calls, tmp_path)

    def test_undecodable_chatterbox_reference_fails_before_synthesis(self, calls, tmp_path):
        from tests.test_tts_voice_options import FakeChatterbox

        good = tmp_path / "good.wav"
        bad = tmp_path / "bad.wav"
        good.write_bytes(b"x")
        bad.write_bytes(b"x")
        model = FakeChatterbox()
        model.undecodable.add(str(bad))
        task = VoiceoverTask(device="cpu", tts_model="chatterbox")
        script = ScriptData(segments=[seg(1, voice=str(good)), seg(2, voice=str(bad))])
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, {"type": "chatterbox", "model": model}, script, tmp_path)
        assert exc_info.value.message.startswith("Segment 2:")
        assert model.used == []
        self._assert_nothing_generated(calls, tmp_path)

    def test_relative_reference_path_is_not_mangled(self, calls, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        task = VoiceoverTask(device="cpu", tts_model="chatterbox")
        script = ScriptData(segments=[seg(1, voice="refs/alice.wav")])
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, {"type": "chatterbox", "model": object()}, script, tmp_path)
        message = exc_info.value.message
        assert message.startswith("Segment 1:")
        assert "alice.wav" in message
        assert "refsalice" not in message

    @pytest.mark.parametrize("voice", [["af_heart"], {"name": "x"}, 5])
    def test_non_string_voice_is_rejected(self, calls, tmp_path, voice):
        pipeline, _ = kokoro_pipeline()
        task = VoiceoverTask(device="cpu", tts_model="kokoro")
        with pytest.raises(HFToolError, match="Segment 1: 'voice' must be a string"):
            self._run(task, pipeline, ScriptData(segments=[seg(1, voice=voice)]), tmp_path)
        self._assert_nothing_generated(calls, tmp_path)

    @pytest.mark.parametrize(
        "voice", ["voices/x.pt", "x.pt", "../x", "/etc/x", "~/x", "a b", "a\x1bb"],
    )
    def test_script_voice_name_must_be_plain(self, calls, tmp_path, voice):
        pipeline, fake = kokoro_pipeline()
        task = VoiceoverTask(device="cpu", tts_model="kokoro")
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, pipeline, ScriptData(segments=[seg(1, voice=voice)]), tmp_path)
        assert exc_info.value.message.startswith("Segment 1:")
        assert "valid voice name" in exc_info.value.message
        assert "\x1b" not in exc_info.value.message
        assert fake.load_calls == []
        self._assert_nothing_generated(calls, tmp_path)

    def test_rejected_path_is_named_as_written(self, calls, tmp_path):
        pipeline, _fake = kokoro_pipeline()
        task = VoiceoverTask(device="cpu", tts_model="kokoro")
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, pipeline, ScriptData(segments=[seg(2, voice="voices/af_heart.pt")]), tmp_path)
        # Paths are shortened to the file name (home paths to ~/...), never merged into another name.
        assert "voice 'af_heart.pt'" in exc_info.value.message
        assert "voicesaf_heart" not in exc_info.value.message

    def test_voice_blend_is_accepted(self, calls, tmp_path):
        pipeline, fake = kokoro_pipeline(known=("af_heart,am_adam",))
        task = make_task(pipeline, tts_model="kokoro")
        task._check_voices(ScriptData(segments=[seg(1, voice="af_heart,am_adam")]))
        assert fake.load_calls == ["af_heart,am_adam"]

    def test_run_wide_voice_is_not_restricted_to_names(self, calls, tmp_path):
        pipeline, fake = kokoro_pipeline(known=("my/voice.pt",))
        task = make_task(pipeline, tts_model="kokoro", voice="my/voice.pt")
        task._check_voices(ScriptData(segments=[seg(1)]))
        assert fake.load_calls == ["my/voice.pt"]

    def test_segment_without_voice_support(self, calls, tmp_path):
        task = VoiceoverTask(device="cpu", tts_model="bark")
        script = ScriptData(segments=[seg(1), seg(2, voice="anyone")])
        with pytest.raises(HFToolError) as exc_info:
            self._run(task, {"type": "bark"}, script, tmp_path)
        assert exc_info.value.message.startswith("Segment 2:")
        assert "has no selectable voices" in exc_info.value.message
        self._assert_nothing_generated(calls, tmp_path)


class TestScriptTextInOutput:
    def test_emotion_markup_does_not_break_rich_output(self):
        from rich.console import Console

        task = make_task({"type": "chatterbox", "model": object()}, tts_model="chatterbox")
        task._warn_about_emotions(ScriptData(segments=[seg(1, emotion="[/x]")]))
        assert len(task.messages) == 1
        console = Console(record=True, width=200)
        console.print(task.messages[0])  # raises MarkupError if the value is read as markup
        assert "[/x]" in console.export_text()

    def test_control_characters_are_shown_escaped(self):
        task = make_task({"type": "chatterbox", "model": object()}, tts_model="chatterbox")
        task._warn_about_emotions(ScriptData(segments=[seg(1, emotion="a\x1b[31mb\x07")]))
        assert "\x1b" not in task.messages[0]
        assert "\x07" not in task.messages[0]
        assert "\\x1b" in task.messages[0]

    def test_segment_id_control_characters_in_error(self):
        task = make_task({"type": "bark"}, tts_model="bark")
        segment = ScriptSegment(id="1\x1b[2J", start_ms=0, end_ms=900, text="Line", voice="anyone")
        script = ScriptData(segments=[segment])
        with pytest.raises(HFToolError) as exc_info:
            task._check_voices(script)
        assert "\x1b" not in exc_info.value.message


class TestEmotionZeroRoundTrip:
    def test_zero_survives_both_serialisers(self):
        script = ScriptData(segments=[seg(1, emotion=0), seg(2, emotion=0.0), seg(3, emotion="")])
        for payload in (json.loads(script.to_json())["segments"], json.loads(script.to_editor_json())):
            assert payload[0]["emotion"] == 0
            assert payload[1]["emotion"] == 0.0
            assert "emotion" not in payload[2]


class TestChatterboxVoiceoverLoad:
    def test_loads_the_catalog_folder_with_the_entry_patterns(self, monkeypatch, tmp_path):
        import sys
        import types
        from pathlib import Path

        from hftool.core.models import MODEL_REGISTRY

        from_local_calls = []

        class FakeChatterboxTTS:
            sr = 24000
            conds = "builtin"

            @classmethod
            def from_local(cls, ckpt_dir, device):
                from_local_calls.append((ckpt_dir, device))
                return cls()

        perth = types.ModuleType("perth")
        perth.PerthImplicitWatermarker = object()
        perth.DummyWatermarker = object()
        package = types.ModuleType("chatterbox")
        tts_module = types.ModuleType("chatterbox.tts")
        tts_module.ChatterboxTTS = FakeChatterboxTTS
        package.tts = tts_module
        monkeypatch.setitem(sys.modules, "perth", perth)
        monkeypatch.setitem(sys.modules, "chatterbox", package)
        monkeypatch.setitem(sys.modules, "chatterbox.tts", tts_module)
        monkeypatch.setattr("hftool.utils.deps.check_dependency", lambda *a, **k: None)
        monkeypatch.setattr("hftool.core.device.configure_rocm_env", lambda *a, **k: None)

        folder = tmp_path / "ResembleAI--chatterbox"
        folder.mkdir()
        recorded = {}

        def fake_ensure(**kwargs):
            recorded.update(kwargs)
            return folder

        monkeypatch.setattr("hftool.core.download.ensure_model_available", fake_ensure)

        task = VoiceoverTask(device="cpu", tts_model="chatterbox")
        task._load_tts()

        assert recorded["auto_download"] is False
        assert recorded["ignore_patterns"] == MODEL_REGISTRY["text-to-speech"]["chatterbox"].ignore_patterns
        assert from_local_calls == [(Path(folder), "cpu")]
