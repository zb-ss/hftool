"""Tests for TTS model registration and configuration."""

from pathlib import Path

import pytest



class TestTTSModelRegistry:
    """Tests for TTS entries in MODEL_REGISTRY."""

    def test_kokoro_registered(self):
        from hftool.core.models import MODEL_REGISTRY
        assert "kokoro" in MODEL_REGISTRY["text-to-speech"]

    def test_chatterbox_registered(self):
        from hftool.core.models import MODEL_REGISTRY
        assert "chatterbox" in MODEL_REGISTRY["text-to-speech"]

    def test_bark_still_registered(self):
        from hftool.core.models import MODEL_REGISTRY
        assert "bark-small" in MODEL_REGISTRY["text-to-speech"]
        assert "bark" in MODEL_REGISTRY["text-to-speech"]

    def test_kokoro_is_default(self):
        from hftool.core.models import MODEL_REGISTRY
        kokoro = MODEL_REGISTRY["text-to-speech"]["kokoro"]
        assert kokoro.is_default is True

    def test_bark_small_no_longer_default(self):
        from hftool.core.models import MODEL_REGISTRY
        bark = MODEL_REGISTRY["text-to-speech"]["bark-small"]
        assert bark.is_default is False

    def test_kokoro_model_type_custom(self):
        from hftool.core.models import MODEL_REGISTRY, ModelType
        kokoro = MODEL_REGISTRY["text-to-speech"]["kokoro"]
        assert kokoro.model_type == ModelType.CUSTOM

    def test_chatterbox_model_type_custom(self):
        from hftool.core.models import MODEL_REGISTRY, ModelType
        chatterbox = MODEL_REGISTRY["text-to-speech"]["chatterbox"]
        assert chatterbox.model_type == ModelType.CUSTOM

    def test_kokoro_repo_id(self):
        from hftool.core.models import MODEL_REGISTRY
        kokoro = MODEL_REGISTRY["text-to-speech"]["kokoro"]
        assert kokoro.repo_id == "hexgrad/Kokoro-82M"

    def test_chatterbox_repo_id(self):
        from hftool.core.models import MODEL_REGISTRY
        chatterbox = MODEL_REGISTRY["text-to-speech"]["chatterbox"]
        assert chatterbox.repo_id == "ResembleAI/chatterbox"

    def test_chatterbox_has_pip_dependencies(self):
        from hftool.core.models import MODEL_REGISTRY
        chatterbox = MODEL_REGISTRY["text-to-speech"]["chatterbox"]
        assert "chatterbox-tts>=0.1.2" in chatterbox.pip_dependencies

    def test_kokoro_has_pip_dependencies(self):
        from hftool.core.models import MODEL_REGISTRY
        kokoro = MODEL_REGISTRY["text-to-speech"]["kokoro"]
        assert any("kokoro" in dep for dep in kokoro.pip_dependencies)

    def test_chatterbox_metadata_has_defaults(self):
        from hftool.core.models import MODEL_REGISTRY
        chatterbox = MODEL_REGISTRY["text-to-speech"]["chatterbox"]
        assert chatterbox.metadata.get("exaggeration") == 0.4
        assert chatterbox.metadata.get("cfg_weight") == 0.5
        assert chatterbox.metadata.get("temperature") == 0.7

    def test_get_default_model_returns_kokoro(self):
        from hftool.core.models import get_default_model_info
        default = get_default_model_info("text-to-speech")
        assert default.repo_id == "hexgrad/Kokoro-82M"

    def test_get_model_info_by_short_name(self):
        from hftool.core.models import get_model_info
        info = get_model_info("text-to-speech", "chatterbox")
        assert info.repo_id == "ResembleAI/chatterbox"


class TestTTSTaskConfig:
    """Tests for TTS task in TASK_REGISTRY."""

    def test_tts_task_registered(self):
        from hftool.core.registry import TASK_REGISTRY
        assert "text-to-speech" in TASK_REGISTRY

    def test_tts_default_models_includes_kokoro(self):
        from hftool.core.registry import TASK_REGISTRY
        config = TASK_REGISTRY["text-to-speech"]
        assert "hexgrad/Kokoro-82M" in config.default_models

    def test_tts_default_models_includes_chatterbox(self):
        from hftool.core.registry import TASK_REGISTRY
        config = TASK_REGISTRY["text-to-speech"]
        assert "ResembleAI/chatterbox" in config.default_models

    def test_tts_library_is_custom(self):
        from hftool.core.registry import TASK_REGISTRY
        config = TASK_REGISTRY["text-to-speech"]
        assert config.library == "custom"


class TestTTSTaskFactory:
    """Tests for TextToSpeechTask creation and config."""

    def test_create_task_returns_instance(self):
        from hftool.tasks.text_to_speech import create_task
        task = create_task()
        assert task is not None
        assert task.device == "auto"

    def test_create_task_with_device(self):
        from hftool.tasks.text_to_speech import create_task
        task = create_task(device="cpu")
        assert task.device == "cpu"

    def test_model_config_kokoro(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        task = TextToSpeechTask()
        config = task._get_model_config("hexgrad/Kokoro-82M")
        assert config["sample_rate"] == 24000

    def test_model_config_chatterbox(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        task = TextToSpeechTask()
        config = task._get_model_config("ResembleAI/chatterbox")
        assert config["sample_rate"] == 24000
        assert config["exaggeration"] == 0.4
        assert config["cfg_weight"] == 0.5

    def test_detect_model_type_kokoro(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        task = TextToSpeechTask()
        assert task._detect_model_type("hexgrad/Kokoro-82M") == "kokoro"

    def test_detect_model_type_chatterbox(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        task = TextToSpeechTask()
        assert task._detect_model_type("ResembleAI/chatterbox") == "chatterbox"

    def test_detect_model_type_bark(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        task = TextToSpeechTask()
        assert task._detect_model_type("suno/bark-small") == "bark"

    def test_detect_model_type_mms(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        task = TextToSpeechTask()
        assert task._detect_model_type("facebook/mms-tts-eng") == "mms-tts"


class TestPhononTTS:
    """Phonon runs through the ptts runtime; these tests use a stand-in module."""

    @staticmethod
    def _fake_ptts(monkeypatch, calls):
        import sys
        import types

        import numpy as np

        class _FakeTTS:
            sample_rate = 24000

            def __init__(self, model=None, *, lang=None, **kwargs):
                calls.append(("init", model, lang))

            def synth(self, text, **kwargs):
                calls.append(("synth", text, kwargs))
                return np.zeros(2400, dtype=np.float32)

        module = types.ModuleType("ptts")
        module.TTS = _FakeTTS
        module.set_num_threads = lambda n: calls.append(("threads", n))
        monkeypatch.setitem(sys.modules, "ptts", module)
        monkeypatch.setattr("hftool.utils.deps.check_dependency", lambda *a, **k: None)

    def test_phonon_catalog_entry(self):
        from hftool.core.models import MODEL_REGISTRY

        phonon = MODEL_REGISTRY["text-to-speech"]["phonon"]
        assert phonon.repo_id == "gradium/phonon-31m-en"
        assert phonon.revision  # pinned so downloads are reproducible
        assert any(dep.startswith("ptts") for dep in phonon.pip_dependencies)
        assert phonon.inference_defaults["voice"] == "Hadley"
        assert phonon.commercial_use is True

    def test_detect_model_type_phonon(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        task = TextToSpeechTask()
        assert task._detect_model_type("gradium/phonon-31m-en") == "phonon"
        assert task._detect_model_type("/models/gradium--phonon-31m-en") == "phonon"

    def test_phonon_model_ref(self, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        ref = TextToSpeechTask._phonon_model_ref
        assert ref("gradium/phonon-31m-en", "abc123") == "hf://gradium/phonon-31m-en@abc123"
        assert ref("gradium/phonon-31m-en") == "hf://gradium/phonon-31m-en"
        assert ref("hf://owner/name@rev", "ignored") == "hf://owner/name@rev"
        assert ref(str(tmp_path), "ignored") == str(tmp_path)

    def test_load_sets_threads_before_model(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = []
        self._fake_ptts(monkeypatch, calls)
        task = TextToSpeechTask(device="cpu")
        pipeline = task.load_pipeline(str(tmp_path / "gradium--phonon-31m-en"), threads=1)

        assert pipeline["type"] == "phonon"
        assert calls[0] == ("threads", 1)
        assert calls[1][0] == "init" and calls[1][2] == "en"

    def test_run_passes_only_known_kwargs(self, monkeypatch):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = []
        self._fake_ptts(monkeypatch, calls)
        task = TextToSpeechTask(device="cpu")
        pipeline = task.load_pipeline("gradium/phonon-31m-en")
        result = task.run_inference(
            pipeline, "Hello there.", voice="Hadley", seed=7, sample_rate=24000, speed=1.0
        )

        assert result["sampling_rate"] == 24000
        assert len(result["audio"]) == 2400
        assert calls[-1] == ("synth", "Hello there.", {"voice": "Hadley", "seed": 7})

    def test_threads_option_reaches_model_load(self, monkeypatch, tmp_path):
        """`-- --threads 1` arrives with the inference kwargs but must size the pool first."""
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = []
        self._fake_ptts(monkeypatch, calls)
        monkeypatch.setattr("hftool.tasks.text_to_speech.save_audio", lambda *a, **k: "ok")
        task = TextToSpeechTask(device="cpu")
        task.execute(
            "gradium/phonon-31m-en",
            "Hello there.",
            str(tmp_path / "out.wav"),
            infer_kwargs={"voice": "Hadley"},
            threads=1,
            seed=3,
        )

        assert [c[0] for c in calls] == ["threads", "init", "synth"]
        assert calls[0] == ("threads", 1)
        assert calls[2][2] == {"voice": "Hadley", "seed": 3}


class TestSeedIsNotForwardedToTransformers:
    """The CLI always adds `seed`; transformers pipelines reject unused generate() args."""

    def test_asr_consumes_seed(self):
        from hftool.tasks.speech_to_text import SpeechToTextTask

        seen = {}
        task = SpeechToTextTask(device="cpu")
        task.run_inference(lambda audio, **kw: seen.update(kw) or {"text": "ok"}, "a.wav", seed=5)
        assert "seed" not in seen

    def test_generic_consumes_seed(self):
        from hftool.tasks.transformers_generic import create_task

        seen = {}
        task = create_task(task_name="text-generation", device="cpu")
        task.run_inference(lambda data, **kw: seen.update(kw) or "ok", "text", seed=5, max_new_tokens=9)
        assert seen == {"max_new_tokens": 9}

    def test_tts_transformers_path_consumes_seed(self):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        seen = {}
        task = TextToSpeechTask(device="cpu")
        task.run_inference(lambda text, **kw: seen.update(kw) or {"audio": [0.0]}, "hi", seed=5)
        assert "seed" not in seen

    def test_seed_is_applied_to_torch(self):
        import torch

        from hftool.tasks.base import consume_seed

        consume_seed({"seed": 11})
        first = torch.rand(3)
        kwargs = {"seed": 11, "other": 1}
        consume_seed(kwargs)
        assert torch.equal(first, torch.rand(3))
        assert kwargs == {"other": 1}


def _install_fake_chatterbox(monkeypatch):
    """Put fake perth and chatterbox modules in sys.modules; return the list of from_local calls."""
    import sys
    import types

    calls = []

    class FakeChatterboxTTS:
        sr = 24000

        def __init__(self):
            self.conds = "builtin"

        @classmethod
        def from_local(cls, ckpt_dir, device):
            calls.append((ckpt_dir, device))
            return cls()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise AssertionError("from_pretrained must not be used")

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
    monkeypatch.setattr("hftool.core.device.detect_device", lambda *a, **k: "cpu")
    return calls


class TestChatterboxLoadsFromCatalogFolder:
    def test_loads_the_local_folder(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = _install_fake_chatterbox(monkeypatch)
        folder = tmp_path / "ResembleAI--chatterbox"
        folder.mkdir()

        pipeline = TextToSpeechTask(device="cpu").load_pipeline(str(folder), voice_ref="voice.wav")

        assert calls == [(Path(folder), "cpu")]
        assert pipeline["type"] == "chatterbox"
        assert pipeline["model"].conds == "builtin"
        assert pipeline["voice_ref"] == "voice.wav"

    def test_a_repo_id_is_not_a_folder(self, monkeypatch):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.utils.errors import HFToolError

        calls = _install_fake_chatterbox(monkeypatch)
        with pytest.raises(HFToolError):
            TextToSpeechTask(device="cpu").load_pipeline("ResembleAI/chatterbox")
        assert calls == []

    def test_a_folder_missing_a_loader_file_is_reported(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.utils.errors import HFToolError

        _install_fake_chatterbox(monkeypatch)
        import chatterbox.tts as tts_module

        def missing_file(cls, ckpt_dir, device):
            raise FileNotFoundError("ve.safetensors")

        monkeypatch.setattr(tts_module.ChatterboxTTS, "from_local", classmethod(missing_file))
        folder = tmp_path / "ResembleAI--chatterbox"
        folder.mkdir()
        with pytest.raises(HFToolError, match="incomplete"):
            TextToSpeechTask(device="cpu").load_pipeline(str(folder))
