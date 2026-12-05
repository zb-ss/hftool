"""The placement value helpers and their torch-free import."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from hftool.utils import placement_env

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("value", ["1", "true", "YES", " balanced "])
def test_multi_gpu_on_values(value):
    assert placement_env.is_multi_gpu_value(value)


@pytest.mark.parametrize("value", [None, "", "0", "2", "false", "on"])
def test_multi_gpu_off_or_unknown_values(value):
    assert not placement_env.is_multi_gpu_value(value)


@pytest.mark.parametrize("value", ["1", "2", "true", " Yes "])
def test_cpu_offload_on_values(value):
    assert placement_env.is_cpu_offload_value(value)


@pytest.mark.parametrize("value", [None, "", "0", "false", "balanced", "on"])
def test_cpu_offload_not_requested_values(value):
    assert not placement_env.is_cpu_offload_value(value)


def test_off_value_and_validity():
    assert placement_env.is_off_value(" No ")
    assert not placement_env.is_off_value("")
    assert placement_env.is_valid_cpu_offload_setting("2")
    assert not placement_env.is_valid_cpu_offload_setting("balanced")
    assert placement_env.is_valid_multi_gpu_setting("balanced")
    assert not placement_env.is_valid_multi_gpu_setting("2")


def test_environment_readers(monkeypatch):
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "0")
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "2")
    assert placement_env.is_multi_gpu_disabled()
    assert not placement_env.is_multi_gpu_requested()
    assert placement_env.is_cpu_offload_requested()
    assert not placement_env.is_cpu_offload_disabled()
    monkeypatch.delenv("HFTOOL_MULTI_GPU")
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD")
    assert not placement_env.is_multi_gpu_disabled()
    assert not placement_env.is_cpu_offload_disabled()


def test_device_module_reexports_helpers():
    from hftool.core import device

    assert device.is_multi_gpu_value is placement_env.is_multi_gpu_value
    assert device.is_cpu_offload_value is placement_env.is_cpu_offload_value
    assert device.is_multi_gpu_disabled is placement_env.is_multi_gpu_disabled
    assert device.is_cpu_offload_disabled is placement_env.is_cpu_offload_disabled
    assert device.is_cpu_offload_requested is placement_env.is_cpu_offload_requested


@pytest.mark.parametrize("module", ["hftool.utils.placement_env", "hftool.utils.docker"])
def test_module_import_does_not_load_torch(module):
    code = (
        "import sys; import {m}; "
        "bad = [n for n in ('torch', 'diffusers', 'transformers') if n in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    ).format(m=module)
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_no_inline_placement_value_sets_remain():
    pattern = re.compile(
        r'[\{\(]\s*"1",\s*"2",\s*"true",\s*"yes"'
        r'|[\{\(]\s*"1",\s*"true",\s*"yes",\s*"balanced"'
        r'|\{"0",\s*"false",\s*"no"\}'
    )
    offenders = []
    for path in (REPO_ROOT / "hftool").rglob("*.py"):
        if path.name == "placement_env.py":
            continue
        if pattern.search(path.read_text(encoding="utf-8")):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_gpu_pinned_env_single_definition():
    from hftool.core import device, executor
    from hftool.utils import placement_env

    assert device.GPU_PINNED_ENV is placement_env.GPU_PINNED_ENV
    assert executor.GPU_PINNED_ENV is placement_env.GPU_PINNED_ENV


def test_ladder_sharding_step_sets_and_clears_planned_marker(monkeypatch):
    from hftool.core import device

    for name in ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD", "HFTOOL_GPU_PINNED", "HFTOOL_PLANNED_MULTI_GPU"):
        monkeypatch.setenv(name, "x")  # registers the restore for variables the ladder sets
        monkeypatch.delenv(name)
    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    monkeypatch.setattr(device, "count_discrete_gpus", lambda: 2)
    error = RuntimeError("CUDA out of memory")
    assert "sharded" in device.escalate_placement_after_oom(error)
    assert os.environ["HFTOOL_PLANNED_MULTI_GPU"] == "1"
    assert "offloaded" in device.escalate_placement_after_oom(error)
    assert "HFTOOL_PLANNED_MULTI_GPU" not in os.environ
    assert "HFTOOL_MULTI_GPU" not in os.environ


def test_ladder_strips_cpu_offload_value(monkeypatch):
    from hftool.core import device

    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", " 2 ")
    monkeypatch.delenv("HFTOOL_MULTI_GPU", raising=False)
    monkeypatch.setattr(device, "count_discrete_gpus", lambda: 1)
    assert device.escalate_placement_after_oom(RuntimeError("out of memory")) is None


def test_cli_and_executor_share_public_pinned_gpu_helper():
    import inspect

    from hftool.cli.commands import task
    from hftool.core import executor

    assert callable(executor.select_gpu_for_model)
    assert "select_gpu_for_model" in inspect.getsource(task._resolve_pinned_gpu)
