"""execute_task resolves -m through the shared resolver: a catalog key beats a same-named local path."""
import pytest

from hftool.core import executor
from hftool.core.models import get_model_info

SENTINEL = "stop after download request"
TASK = "text-to-speech"


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)
    return tmp_path


def _stub_download(monkeypatch):
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        raise RuntimeError(SENTINEL)

    monkeypatch.setattr("hftool.core.download.ensure_model_available", fake)
    return calls


def _request(model):
    return executor.TaskRequest(task_name=TASK, model=model, input_data="hi", device="cpu")


def test_catalog_key_wins_over_same_named_folder(env, monkeypatch, capsys):
    (env / "chatterbox").mkdir()
    calls = _stub_download(monkeypatch)
    result = executor.execute_task(_request("chatterbox"))
    info = get_model_info(TASK, "chatterbox")
    assert len(calls) == 1
    assert calls[0]["repo_id"] == info.repo_id
    assert calls[0]["revision"] == info.revision
    assert calls[0]["ignore_patterns"] == info.ignore_patterns
    assert SENTINEL in str(result.error)
    assert "pass ./chatterbox to load it instead" in capsys.readouterr().err


def test_explicit_path_loads_local_folder(env, monkeypatch, capsys):
    (env / "chatterbox").mkdir()

    def fail_download(**kwargs):
        pytest.fail("ensure_model_available must not be called for a local path")

    monkeypatch.setattr("hftool.core.download.ensure_model_available", fail_download)
    seen = []

    def fake_handler(request, model_info, resolved_task, task_config, model_to_load, *args, **kwargs):
        seen.append((model_info, model_to_load))
        raise RuntimeError(SENTINEL)

    monkeypatch.setattr(executor, "_run_task_handler", fake_handler)
    result = executor.execute_task(_request("./chatterbox"))
    assert seen == [(None, "./chatterbox")]
    assert SENTINEL in str(result.error)
    assert capsys.readouterr().err == ""


def test_unknown_name_without_local_path_is_a_hub_repo_id(env, monkeypatch):
    calls = _stub_download(monkeypatch)
    executor.execute_task(_request("no-such-model-xyz"))
    assert [c["repo_id"] for c in calls] == ["no-such-model-xyz"]
