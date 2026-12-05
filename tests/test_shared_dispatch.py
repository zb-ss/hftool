"""Batch and benchmark go through the shared dispatcher and environment branch."""

import pytest

from hftool.core import batch, benchmark
from hftool.core.config import Config


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("HFTOOL_CONFIG", str(config_dir))
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path / "models"))
    Config.reset()
    yield
    Config.reset()


class FakeHandler:
    def __init__(self):
        self.calls = []

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        return "ok"


def _patch_dispatcher(monkeypatch):
    handler = FakeHandler()
    created = []

    def fake_create(task_name, task_config, device, dtype):
        created.append(task_name)
        return handler

    monkeypatch.setattr("hftool.core.executor.create_task_handler", fake_create)
    return handler, created


def _patch_environment(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "hftool.core.download.ensure_model_available",
        lambda **kwargs: tmp_path / "snapshot",
    )
    monkeypatch.setattr(
        "hftool.core.environments.run_task_in_environment",
        lambda env_name, **kwargs: calls.append((env_name, kwargs)) or "done",
    )
    return calls


def _run_batch(task, model, inputs, tmp_path):
    return batch.process_batch(
        task=task,
        inputs=[str(p) for p in inputs],
        model=model,
        device="cpu",
        dtype=None,
        output_dir=str(tmp_path / "out"),
        output_extension=".txt",
        extra_kwargs={"_internal": 1, "max_tokens": 5},
        verbose=False,
    )


def test_batch_vision_language_uses_shared_dispatcher(monkeypatch, tmp_path):
    handler, created = _patch_dispatcher(monkeypatch)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    inputs = [tmp_path / "a.png", tmp_path / "b.png"]

    _, ok, failed = _run_batch("vision-language", str(model_dir), inputs, tmp_path)

    assert created == ["vision-language"]
    assert len(handler.calls) == 2
    assert (ok, failed) == (2, 0)


def test_batch_environment_model_uses_environment(monkeypatch, tmp_path):
    handler, created = _patch_dispatcher(monkeypatch)
    calls = _patch_environment(monkeypatch, tmp_path)
    inputs = [tmp_path / "a.txt"]

    _, ok, failed = _run_batch("text-to-speech", "ming-tts-0.5b", inputs, tmp_path)

    assert (ok, failed) == (1, 0)
    assert created == []
    assert handler.calls == []
    assert len(calls) == 1
    env_name, kwargs = calls[0]
    assert env_name == "ming-tts"
    assert kwargs["task_name"] == "text-to-speech"
    assert kwargs["extra_kwargs"] == {"max_tokens": 5}


def test_benchmark_vision_language_uses_shared_dispatcher(monkeypatch, tmp_path):
    handler, created = _patch_dispatcher(monkeypatch)
    monkeypatch.setattr(benchmark, "measure_vram", lambda: None)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    benchmark.run_benchmark("vision-language", str(model_dir), device="cpu", verbose=False)

    assert created == ["vision-language"]
    assert len(handler.calls) == 1


def test_benchmark_environment_model_uses_environment(monkeypatch, tmp_path):
    handler, created = _patch_dispatcher(monkeypatch)
    calls = _patch_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(benchmark, "measure_vram", lambda: None)

    benchmark.run_benchmark("text-to-speech", "ming-tts-0.5b", device="cpu", verbose=False)

    assert created == []
    assert handler.calls == []
    assert len(calls) == 1
    assert calls[0][0] == "ming-tts"
    assert calls[0][1]["task_name"] == "text-to-speech"
