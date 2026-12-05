"""Pinned-GPU fallback for video models: model CPU offload instead of a refusal."""

import os

import pytest

from hftool.core.device import escalate_placement_after_oom
from hftool.core.executor import apply_pinned_video_offload


@pytest.mark.parametrize("task", ["text-to-video", "image-to-video"])
def test_video_task_gets_model_offload(task):
    assert apply_pinned_video_offload(task, False, False) is True
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "1"
    assert os.environ["HFTOOL_AUTO_PLACEMENT"] == "1"


@pytest.mark.parametrize(
    "task,adequate,multi",
    [
        ("text-to-image", False, False),
        ("image-to-image", False, False),
        ("text-to-video", True, False),
        ("text-to-video", None, False),
        ("text-to-video", False, True),
    ],
)
def test_helper_leaves_environment_alone(task, adequate, multi):
    assert apply_pinned_video_offload(task, adequate, multi) is False
    assert "HFTOOL_CPU_OFFLOAD" not in os.environ
    assert "HFTOOL_AUTO_PLACEMENT" not in os.environ


@pytest.mark.parametrize("value", ["0", "1", "2"])
def test_explicit_offload_value_is_respected(monkeypatch, value):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", value)
    assert apply_pinned_video_offload("text-to-video", False, False) is False
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == value
    assert "HFTOOL_AUTO_PLACEMENT" not in os.environ


def test_oom_ladder_goes_sequential_without_multi_gpu():
    assert apply_pinned_video_offload("text-to-video", False, False)
    escalate_placement_after_oom(RuntimeError("CUDA out of memory"))
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "2"
    assert "HFTOOL_MULTI_GPU" not in os.environ


def test_mark_gpu_pinned_only_for_a_single_user_pin(monkeypatch):
    from hftool.core.executor import GPU_PINNED_ENV, mark_gpu_pinned

    monkeypatch.delenv(GPU_PINNED_ENV, raising=False)
    for value in (None, "", "auto", "all", "0,1"):
        assert mark_gpu_pinned(value) is False
        assert GPU_PINNED_ENV not in os.environ
    assert mark_gpu_pinned("1") is True
    assert os.environ[GPU_PINNED_ENV] == "1"


def test_execute_task_restores_placement_variables_after_oom_escalation(monkeypatch, tmp_path):
    from hftool.core import executor
    from hftool.core.executor import TaskRequest, execute_task

    for name in ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD", "HFTOOL_AUTO_PLACEMENT", "HFTOOL_GPU_PINNED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")

    class FakeHandler:
        def execute(self, **kwargs):
            os.environ["HFTOOL_AUTO_PLACEMENT"] = "1"
            os.environ["HFTOOL_MULTI_GPU"] = "1"
            os.environ["HFTOOL_CPU_OFFLOAD"] = "2"
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)
    monkeypatch.setattr(executor, "create_task_handler", lambda *a, **k: FakeHandler())
    result = execute_task(
        TaskRequest(task_name="text-to-video", model=str(tmp_path), input_data="a cat", gpu="1", device="auto")
    )
    assert result.success is False
    assert "out of memory" in result.error.lower()
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "0"
    assert "HFTOOL_MULTI_GPU" not in os.environ
    assert "HFTOOL_AUTO_PLACEMENT" not in os.environ
    assert "HFTOOL_GPU_PINNED" not in os.environ


def _preview_with_inadequate_pinned_gpu(monkeypatch, task="text-to-video"):
    from types import SimpleNamespace

    from hftool.core import executor
    from hftool.core.executor import TaskRequest, preview_task

    gpu = SimpleNamespace(index=1)
    selection = SimpleNamespace(gpu=gpu, adequate=False, format_message=lambda: "GPU 1 is too small.")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD", raising=False)
    monkeypatch.delenv("HFTOOL_AUTO_PLACEMENT", raising=False)
    return preview_task(TaskRequest(task_name=task, model="hunyuanvideo-1.5-480p", gpu="1", device="auto"))


def test_cli_applies_the_preview_plan_for_a_pinned_video_gpu(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from hftool.cli.commands import task as task_module

    preview = _preview_with_inadequate_pinned_gpu(monkeypatch)
    assert preview.gpu_adequate is True and preview.pinned_offload is True
    assert preview.as_dict()["pinned_offload"] is True
    monkeypatch.setattr("hftool.core.executor.preview_task", lambda request: preview)

    def stop(**kwargs):
        raise SystemExit(3)

    monkeypatch.setattr("hftool.core.download.ensure_model_available", stop)
    out = str(tmp_path / "o.mp4")
    args = ["-t", "text-to-video", "-m", "hunyuanvideo-1.5-480p", "-i", "a cat", "-o", out, "-g", "1"]
    result = CliRunner().invoke(task_module.run_command, args, obj={})
    assert result.exit_code == 3, result.output
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "1"
    assert os.environ["HFTOOL_GPU_PINNED"] == "1"


@pytest.mark.parametrize("value", ["1", "2"])
def test_preview_allows_a_pinned_video_gpu_with_explicit_offload(monkeypatch, value):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", value)
    from types import SimpleNamespace

    from hftool.core import executor
    from hftool.core.executor import TaskRequest, preview_task

    selection = SimpleNamespace(gpu=SimpleNamespace(index=1), adequate=False, format_message=lambda: "too small")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    preview = preview_task(TaskRequest(task_name="text-to-video", model="hunyuanvideo-1.5-480p", gpu="1"))
    assert preview.gpu_adequate is True
    assert preview.pinned_offload is False


def test_pinned_gpu_that_is_not_visible_is_a_clear_refusal(monkeypatch):
    from types import SimpleNamespace

    from hftool.core import executor
    from hftool.core.executor import TaskRequest, preview_task

    selection = SimpleNamespace(gpu=None, adequate=False, format_message=lambda: "No GPU detected.")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    preview = preview_task(TaskRequest(task_name="text-to-video", model="hunyuanvideo-1.5-480p", gpu="7"))
    assert preview.gpu_adequate is False and preview.pinned_offload is False
    assert "HFTOOL_CPU_OFFLOAD" not in os.environ


def test_run_refuses_a_pinned_gpu_that_is_not_visible(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from hftool.core import executor
    from hftool.core.executor import TaskRequest, execute_task

    selection = SimpleNamespace(gpu=None, adequate=False, format_message=lambda: "No GPU detected.")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)
    result = execute_task(
        TaskRequest(task_name="text-to-video", model="hunyuanvideo-1.5-480p", input_data="a cat", gpu="7")
    )
    assert result.success is False
    assert "AttributeError" not in str(result.error) and "No GPU detected" in str(result.error)


def test_unregistered_model_pin_is_marked_and_has_no_up_front_offload_plan(monkeypatch, tmp_path):
    """Without a catalog entry the size is unknown: the run stays pinned and the OOM ladder offloads."""
    from click.testing import CliRunner

    from hftool.cli.commands import task as task_module

    monkeypatch.setattr("hftool.core.executor.preview_task", lambda request: pytest.fail("no catalog entry"))
    monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **k: None)
    monkeypatch.setattr(task_module, "_run_task", lambda **kwargs: (_ for _ in ()).throw(SystemExit(4)))
    args = ["-t", "text-to-video", "-m", str(tmp_path), "-i", "a cat", "-o", str(tmp_path / "o.mp4"), "-g", "1"]
    result = CliRunner().invoke(task_module.run_command, args, obj={})
    assert result.exit_code == 4, result.output
    assert os.environ["HFTOOL_GPU_PINNED"] == "1"
    assert "HFTOOL_CPU_OFFLOAD" not in os.environ


def test_preview_does_not_plan_offload_when_user_disabled_it(monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    from hftool.core import executor
    from types import SimpleNamespace
    from hftool.core.executor import TaskRequest, preview_task

    selection = SimpleNamespace(gpu=SimpleNamespace(index=1), adequate=False, format_message=lambda: "too small")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    preview = preview_task(TaskRequest(task_name="text-to-video", model="hunyuanvideo-1.5-480p", gpu="1"))
    assert preview.gpu_adequate is False
    assert preview.pinned_offload is False
