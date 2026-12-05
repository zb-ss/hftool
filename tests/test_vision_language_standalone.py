"""Stand-alone vision-language task: dispatch, input validation, execution paths."""

import json

import pytest

from hftool.core.executor import TaskRequest, create_task_handler, execute_task
from hftool.core.models import get_catalog_runtime_config
from hftool.core.registry import get_task_config
from hftool.tasks.vision_language import VisionLanguageTask


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "pic.png"
    path.write_bytes(b"not-a-real-png")
    return str(path)


@pytest.fixture
def default_prompt():
    return get_catalog_runtime_config("vision_language")["default_prompt"]


def test_dispatcher_returns_vision_language_task():
    handler = create_task_handler("vision-language", get_task_config("vision-language"), "cpu", None)
    assert isinstance(handler, VisionLanguageTask)


def test_registry_default_models_are_catalog_ids():
    config = get_task_config("vlm")
    assert config.default_models[0] == "Qwen/Qwen3-VL-8B-Instruct"


class TestValidateInput:
    def setup_method(self):
        self.task = VisionLanguageTask(device="cpu")

    def test_json_string(self, image_file):
        out = self.task.validate_input(json.dumps({"image": image_file, "prompt": "What is this?"}))
        assert out == {"image_path": image_file, "prompt": "What is this?"}

    def test_dict_image_path_and_text_keys(self, image_file):
        out = self.task.validate_input({"image_path": image_file, "text": "Hi"})
        assert out == {"image_path": image_file, "prompt": "Hi"}

    def test_list_uses_first_element(self, image_file):
        out = self.task.validate_input({"image": [image_file, "other.png"], "prompt": "x"})
        assert out["image_path"] == image_file

    def test_image_without_prompt_uses_default(self, image_file, default_prompt):
        out = self.task.validate_input(json.dumps({"image": image_file}))
        assert out == {"image_path": image_file, "prompt": default_prompt}

    def test_bare_image_path(self, image_file, default_prompt):
        out = self.task.validate_input(image_file)
        assert out == {"image_path": image_file, "prompt": default_prompt}

    def test_bare_text_prompt(self):
        out = self.task.validate_input("Tell me a story")
        assert out == {"image_path": None, "prompt": "Tell me a story"}

    def test_missing_image(self, tmp_path):
        missing = str(tmp_path / "missing.png")
        with pytest.raises(ValueError, match="Image not found"):
            self.task.validate_input({"image": missing, "prompt": "x"})

    @pytest.mark.parametrize("value", ["", "   ", "{}"])
    def test_empty_input(self, value):
        with pytest.raises(ValueError):
            self.task.validate_input(value)


def _patch_task(monkeypatch, seen):
    monkeypatch.setattr(VisionLanguageTask, "load_pipeline", lambda self, model, **kw: {"model": model})

    def fake_inference(self, pipeline, input_data, **kw):
        seen.append(input_data)
        return {"text": "a cat on a mat"}

    monkeypatch.setattr(VisionLanguageTask, "run_inference", fake_inference)


def test_execute_task_writes_text(tmp_path, image_file, monkeypatch):
    import hftool.core.download as download

    monkeypatch.setattr(download, "ensure_model_available", lambda *a, **k: "dummy-model-path")
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    seen = []
    _patch_task(monkeypatch, seen)
    out = tmp_path / "out.txt"

    result = execute_task(
        TaskRequest(
            task_name="vlm",
            input_data=json.dumps({"image": image_file, "prompt": "Describe"}),
            output_path=str(out),
            device="cpu",
            embed_metadata=False,
        )
    )

    assert result.success, result.error
    assert out.read_text() == "a cat on a mat"
    assert seen == [{"image_path": image_file, "prompt": "Describe"}]


def test_cli_run_task_builds_vision_language_task(tmp_path, image_file, monkeypatch):
    from hftool.cli.commands.task import _run_task

    built = []

    def fake_execute(self, **kwargs):
        built.append(self)
        return "ok"

    monkeypatch.setattr(VisionLanguageTask, "execute", fake_execute)
    result = _run_task(
        "vision-language",
        get_task_config("vision-language"),
        "dummy-model",
        image_file,
        str(tmp_path / "o.txt"),
        "cpu",
        None,
        False,
    )
    assert result == "ok"
    assert isinstance(built[0], VisionLanguageTask)
