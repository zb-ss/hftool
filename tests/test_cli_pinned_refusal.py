"""The CLI refuses a pinned GPU that is not visible, exactly as the executor does."""
from types import SimpleNamespace

from click.testing import CliRunner

from hftool.cli.commands import task as task_module
from hftool.core import executor

MESSAGE = "No GPU detected for the requested index."


def _unselectable(monkeypatch):
    selection = SimpleNamespace(gpu=None, adequate=False, format_message=lambda: MESSAGE)
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD", raising=False)
    monkeypatch.delenv("HFTOOL_MULTI_GPU", raising=False)


def _run(tmp_path, gpu):
    args = ["-t", "text-to-video", "-m", "hunyuanvideo-1.5-480p", "-i", "a cat",
            "-o", str(tmp_path / "o.mp4"), "-g", gpu]
    return CliRunner().invoke(task_module.run_command, args, obj={})


def test_cli_refuses_an_unselectable_pinned_gpu(monkeypatch, tmp_path):
    _unselectable(monkeypatch)
    downloads = []
    monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda **kw: downloads.append(kw))
    result = _run(tmp_path, "7")
    assert result.exit_code != 0
    assert MESSAGE in result.output
    assert downloads == []
    assert "HFTOOL_CPU_OFFLOAD" not in __import__("os").environ


def test_cli_and_executor_give_the_same_refusal(monkeypatch, tmp_path):
    _unselectable(monkeypatch)
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)
    result = executor.execute_task(
        executor.TaskRequest(task_name="text-to-video", model="hunyuanvideo-1.5-480p", input_data="a cat", gpu="7")
    )
    assert MESSAGE in str(result.error)
    assert MESSAGE in _run(tmp_path, "7").output
