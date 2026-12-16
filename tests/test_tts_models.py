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


_KOKORO_DOWNLOAD_HINT = "Download it first: hftool download -t text-to-speech -m kokoro"
_KOKORO_REDOWNLOAD_HINT = "Download it again: hftool download -t text-to-speech -m kokoro -f"


def _install_fake_kokoro(monkeypatch):
    """Put a fake kokoro module in sys.modules; return the record of KModel / KPipeline constructions."""
    import sys
    import types

    import numpy as np

    calls = {"model": [], "pipeline": []}

    class FakeKModel:
        def __init__(self, repo_id=None, config=None, model=None, disable_complex=False):
            calls["model"].append({"repo_id": repo_id, "config": config, "model": model})
            self.device = None
            self.is_eval = False

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            self.is_eval = True
            return self

    class FakeKPipeline:
        def __init__(self, lang_code, repo_id=None, model=True, trf=False, en_callable=None, device=None):
            calls["pipeline"].append({"lang_code": lang_code, "repo_id": repo_id, "model": model})
            self.lang_code = lang_code
            self.loaded = []
            self.spoken = []

        def load_voice(self, voice):
            self.loaded.append(voice)

        def __call__(self, text, voice=None, speed=1):
            self.spoken.append(voice)
            yield types.SimpleNamespace(audio=np.zeros(4, dtype=np.float32))

    module = types.ModuleType("kokoro")
    module.KModel = FakeKModel
    module.KPipeline = FakeKPipeline
    monkeypatch.setitem(sys.modules, "kokoro", module)
    monkeypatch.setattr("hftool.utils.deps.check_dependency", lambda *a, **k: None)
    monkeypatch.setattr("hftool.core.device.configure_rocm_env", lambda *a, **k: None)
    monkeypatch.setattr("hftool.core.device.detect_device", lambda *a, **k: "cpu")
    return calls


def _kokoro_folder(tmp_path, voices=("af_heart", "af_bella", "af_nicole", "am_michael", "jf_alpha")):
    folder = tmp_path / "hexgrad--Kokoro-82M"
    (folder / "voices").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "kokoro-v1_0.pth").write_text("")
    for name in voices:
        (folder / "voices" / f"{name}.pt").write_text("")
    return folder


class TestKokoroLoadsFromCatalogFolder:
    def test_loads_the_local_folder(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path)

        pipeline = TextToSpeechTask(device="cpu").load_pipeline(str(folder))

        assert calls["model"] == [{
            "repo_id": "hexgrad/Kokoro-82M",
            "config": str(folder / "config.json"),
            "model": str(folder / "kokoro-v1_0.pth"),
        }]
        assert len(calls["pipeline"]) == 1
        pipe_call = calls["pipeline"][0]
        assert pipe_call["lang_code"] == "a"
        assert pipe_call["repo_id"] == "hexgrad/Kokoro-82M"
        kmodel = pipe_call["model"]
        assert kmodel.device == "cpu"
        assert kmodel.is_eval is True
        assert pipeline["type"] == "kokoro"
        assert pipeline["device"] == "cpu"
        assert pipeline["voices_dir"] == str(folder / "voices")

    def test_lang_kwarg_is_forwarded(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path)

        TextToSpeechTask(device="cpu").load_pipeline(str(folder), lang="b")

        assert calls["pipeline"][0]["lang_code"] == "b"

    @pytest.mark.parametrize("device,expected", [("cpu", "cpu"), ("cuda", "cuda"), ("cuda:1", "cuda:1"), ("mps", "cpu")])
    def test_device_mapping(self, monkeypatch, tmp_path, device, expected):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        calls = _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path)

        pipeline = TextToSpeechTask(device="cpu")._load_kokoro(str(folder), device)

        assert calls["pipeline"][0]["model"].device == expected
        assert pipeline["device"] == expected

    def test_legacy_signatures(self, monkeypatch, tmp_path):
        import sys

        from hftool.tasks.text_to_speech import TextToSpeechTask

        _install_fake_kokoro(monkeypatch)
        kokoro = sys.modules["kokoro"]
        model_calls = []
        pipe_calls = []

        class LegacyKModel:
            def __init__(self, config=None, model=None):
                model_calls.append({"config": config, "model": model})

            def to(self, device):
                return self

            def eval(self):
                return self

        class LegacyKPipeline:
            def __init__(self, lang, model=True):
                pipe_calls.append({"lang": lang, "model": model})

        monkeypatch.setattr(kokoro, "KModel", LegacyKModel)
        monkeypatch.setattr(kokoro, "KPipeline", LegacyKPipeline)
        folder = _kokoro_folder(tmp_path)

        TextToSpeechTask(device="cpu").load_pipeline(str(folder))

        assert model_calls == [{"config": str(folder / "config.json"), "model": str(folder / "kokoro-v1_0.pth")}]
        assert len(pipe_calls) == 1
        assert pipe_calls[0]["lang"] == "a"
        assert isinstance(pipe_calls[0]["model"], LegacyKModel)

    def test_a_repo_id_is_not_a_folder(self, monkeypatch):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.utils.errors import HFToolError

        calls = _install_fake_kokoro(monkeypatch)
        with pytest.raises(HFToolError) as excinfo:
            TextToSpeechTask(device="cpu").load_pipeline("hexgrad/Kokoro-82M")
        assert excinfo.value.suggestion == _KOKORO_DOWNLOAD_HINT
        assert calls == {"model": [], "pipeline": []}

    @pytest.mark.parametrize("removed", ["config.json", "kokoro-v1_0.pth", "voices"])
    def test_an_incomplete_folder_is_reported(self, monkeypatch, tmp_path, removed):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.utils.errors import HFToolError

        calls = _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path)
        if removed == "voices":
            for voice_file in (folder / "voices").glob("*.pt"):
                voice_file.unlink()
        else:
            (folder / removed).unlink()

        with pytest.raises(HFToolError, match="incomplete") as excinfo:
            TextToSpeechTask(device="cpu").load_pipeline(str(folder))
        assert excinfo.value.suggestion == _KOKORO_REDOWNLOAD_HINT
        assert calls == {"model": [], "pipeline": []}


class TestKokoroVoicesResolveToLocalFiles:
    @staticmethod
    def _load(monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path)
        task = TextToSpeechTask(device="cpu")
        pipeline = task.load_pipeline(str(folder))
        return task, pipeline, pipeline["pipeline"], folder

    def test_default_voice(self, monkeypatch, tmp_path):
        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)

        result = task.run_inference(pipeline, "Hello.")

        assert fake.spoken == [str(folder / "voices" / "af_heart.pt")]
        assert result["sampling_rate"] == 24000

    def test_single_voice_name(self, monkeypatch, tmp_path):
        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)

        task.run_inference(pipeline, "Hello.", voice="am_michael")

        assert fake.spoken == [str(folder / "voices" / "am_michael.pt")]

    def test_blend(self, monkeypatch, tmp_path):
        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)

        task.run_inference(pipeline, "Hello.", voice="af_bella,af_nicole")

        voices = folder / "voices"
        assert fake.spoken == [",".join([str(voices / "af_bella.pt"), str(voices / "af_nicole.pt")])]

    def test_explicit_pt_paths_are_kept(self, monkeypatch, tmp_path):
        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)
        custom = tmp_path / "my_voice.pt"
        custom.write_text("")

        task.run_inference(pipeline, "Hello.", voice=str(custom))
        task.run_inference(pipeline, "Hello.", voice=f"af_bella,{custom}")

        assert fake.spoken == [str(custom), f"{folder / 'voices' / 'af_bella.pt'},{custom}"]

    def test_unknown_voice_at_inference(self, monkeypatch, tmp_path):
        from hftool.utils.errors import HFToolError

        task, pipeline, fake, _folder = self._load(monkeypatch, tmp_path)

        with pytest.raises(HFToolError, match="nope") as excinfo:
            task.run_inference(pipeline, "Hello.", voice="nope")

        assert "af_bella" in excinfo.value.suggestion
        assert "am_michael" in excinfo.value.suggestion
        assert fake.spoken == []

    def test_check_voice_known(self, monkeypatch, tmp_path):
        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)

        task.check_voice(pipeline, "af_bella")

        assert fake.loaded == [str(folder / "voices" / "af_bella.pt")]

    def test_check_voice_unknown(self, monkeypatch, tmp_path):
        from hftool.utils.errors import HFToolError

        task, pipeline, fake, _folder = self._load(monkeypatch, tmp_path)

        with pytest.raises(HFToolError, match="nope") as excinfo:
            task.check_voice(pipeline, "nope")

        assert "af_bella" in excinfo.value.suggestion
        assert "am_michael" in excinfo.value.suggestion
        assert fake.loaded == []

    def test_comma_in_folder_path_passes_loaded_pack(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask

        _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path / "models,fast")
        task = TextToSpeechTask(device="cpu")
        pipeline = task.load_pipeline(str(folder))
        loaded = []
        monkeypatch.setattr(
            TextToSpeechTask, "_load_kokoro_voice_pack", staticmethod(lambda paths: loaded.append(paths) or "PACK")
        )

        task.run_inference(pipeline, "Hello.", voice="af_bella,af_nicole")

        voices = folder / "voices"
        assert loaded == [[str(voices / "af_bella.pt"), str(voices / "af_nicole.pt")]]
        assert pipeline["pipeline"].spoken == ["PACK"]

    def test_existing_pt_path_is_kept(self, monkeypatch, tmp_path):
        task, pipeline, fake, _folder = self._load(monkeypatch, tmp_path)
        custom = tmp_path / "my_voice.pt"
        custom.write_text("")

        task.run_inference(pipeline, "Hello.", voice=str(custom))

        assert fake.spoken == [str(custom)]

    def test_bare_pt_name_resolves_to_folder_file(self, monkeypatch, tmp_path):
        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)

        task.run_inference(pipeline, "Hello.", voice="af_bella.pt")

        assert fake.spoken == [str(folder / "voices" / "af_bella.pt")]

    def test_missing_pt_path_is_reported(self, monkeypatch, tmp_path):
        from hftool.utils.errors import HFToolError

        task, pipeline, fake, _folder = self._load(monkeypatch, tmp_path)

        with pytest.raises(HFToolError, match="voice file 'af_nope.pt' was not found") as excinfo:
            task.run_inference(pipeline, "Hello.", voice="typo/af_nope.pt")

        assert "existing file" in excinfo.value.suggestion
        assert "af_bella, af_heart" in excinfo.value.suggestion
        assert fake.spoken == []

    def test_other_language_voice_prints_one_note(self, monkeypatch, tmp_path, capsys):
        task, pipeline, _fake, _folder = self._load(monkeypatch, tmp_path)

        task.run_inference(pipeline, "Hello.", voice="jf_alpha,jf_alpha,af_heart")

        err = capsys.readouterr().err
        assert err.count("Kokoro voice 'jf_alpha' is for another language than this pipeline ('a')") == 1
        assert "af_heart" not in err

    def test_matching_language_voice_prints_nothing(self, monkeypatch, tmp_path, capsys):
        task, pipeline, _fake, _folder = self._load(monkeypatch, tmp_path)

        task.run_inference(pipeline, "Hello.", voice="af_heart")

        assert capsys.readouterr().err == ""

    def test_explicit_pt_path_prints_no_language_note(self, monkeypatch, tmp_path, capsys):
        task, pipeline, _fake, _folder = self._load(monkeypatch, tmp_path)
        custom = tmp_path / "jf_custom.pt"
        custom.write_text("")

        task.run_inference(pipeline, "Hello.", voice=str(custom))

        assert capsys.readouterr().err == ""

    def test_pipeline_without_lang_code_prints_nothing(self, monkeypatch, tmp_path, capsys):
        task, pipeline, fake, _folder = self._load(monkeypatch, tmp_path)
        del fake.lang_code

        task.run_inference(pipeline, "Hello.", voice="jf_alpha")

        assert capsys.readouterr().err == ""

    def test_unloadable_folder_voice_suggests_redownload(self, monkeypatch, tmp_path):
        from hftool.utils.errors import HFToolError

        task, pipeline, fake, folder = self._load(monkeypatch, tmp_path)

        def broken(voice):
            raise RuntimeError("truncated")

        fake.load_voice = broken

        for voice in ("af_bella", "af_bella.pt"):
            with pytest.raises(HFToolError, match=f"'{voice}'") as excinfo:
                task.check_voice(pipeline, voice)
            assert "hftool download -t text-to-speech -m kokoro -f" in excinfo.value.suggestion
            assert str(folder) not in str(excinfo.value)

    def test_unloadable_explicit_pt_path_suggests_checking_the_file(self, monkeypatch, tmp_path):
        from hftool.utils.errors import HFToolError

        task, pipeline, fake, _folder = self._load(monkeypatch, tmp_path)
        custom = tmp_path / "my_voice.pt"
        custom.write_text("")

        def broken(voice):
            raise RuntimeError("truncated")

        fake.load_voice = broken

        with pytest.raises(HFToolError, match="my_voice.pt") as excinfo:
            task.check_voice(pipeline, str(custom))

        assert "voice file" in excinfo.value.suggestion
        assert "download" not in excinfo.value.suggestion

    def test_comma_in_folder_path_with_corrupt_voice_file_raises_hftool_error(self, monkeypatch, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.utils.errors import HFToolError

        pytest.importorskip("torch")
        _install_fake_kokoro(monkeypatch)
        folder = _kokoro_folder(tmp_path / "models,fast")
        (folder / "voices" / "af_bella.pt").write_bytes(b"not a torch file")
        task = TextToSpeechTask(device="cpu")
        pipeline = task.load_pipeline(str(folder))

        with pytest.raises(HFToolError, match="'af_bella.pt' could not be loaded") as check_error:
            task.check_voice(pipeline, "af_bella")
        with pytest.raises(HFToolError, match="'af_bella.pt' could not be loaded"):
            task.run_inference(pipeline, "Hello.", voice="af_bella")

        assert "hftool download -t text-to-speech -m kokoro -f" in check_error.value.suggestion
        assert str(folder) not in str(check_error.value)
        assert pipeline["pipeline"].spoken == []

    def test_voice_pack_loader_reports_a_missing_file(self, tmp_path):
        from hftool.tasks.text_to_speech import TextToSpeechTask
        from hftool.utils.errors import HFToolError

        pytest.importorskip("torch")

        with pytest.raises(HFToolError, match="'gone.pt' could not be loaded") as excinfo:
            TextToSpeechTask._load_kokoro_voice_pack([str(tmp_path / "models,fast" / "gone.pt")])

        assert "-m kokoro -f" in excinfo.value.suggestion
