"""The host re-exec planner sets GPU visibility before torch is imported."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import hftool.utils.docker as docker_utils
import importlib

cli_main = importlib.import_module("hftool.cli.main")
from hftool.cli.commands import task as task_module
from hftool.core import executor
from hftool.utils.docker import AmdGpuPlan

NO_CATALOG_MODEL = "example-org/not-in-the-catalog"
REPO_ROOT = str(Path(__file__).resolve().parents[1])

_MANAGED_ENV = (
    "HFTOOL_IN_DOCKER",
    "_HFTOOL_GPU_REEXEC",
    "HFTOOL_GPU",
    "HFTOOL_MULTI_GPU",
    "HFTOOL_CPU_OFFLOAD",
    "HFTOOL_PLANNED_MULTI_GPU",
    "HFTOOL_AUTO_PLACEMENT",
    "HFTOOL_PHYSICAL_GPU_INDICES",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in _MANAGED_ENV:
        monkeypatch.setenv(name, "")  # registers the name so teardown removes anything the code sets
        monkeypatch.delenv(name)
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    return monkeypatch


@pytest.mark.parametrize("argv", [["--gpu", "auto"], ["-g", "auto"]])
def test_gpu_auto_reexecs_with_planned_visibility(clean_env, argv):
    seen = {}
    full_argv = ["hftool", "-t", "t2v", "-i", "a cat", "-o", "o.mp4"] + argv + ["--", "--steps", "4"]
    clean_env.setattr(cli_main, "_ORIGINAL_ARGV", full_argv)
    clean_env.setattr(docker_utils, "list_amd_gpus", lambda: ["gpu0", "gpu1"])
    clean_env.setattr(
        docker_utils, "get_required_vram_from_args", lambda args: seen.setdefault("args", list(args)) and 12.0
    )
    clean_env.setattr(
        docker_utils, "plan_amd_gpus", lambda gpus, required: AmdGpuPlan(indices=[1], reason="test")
    )
    calls = []
    clean_env.setattr(cli_main.os, "execv", lambda *call: calls.append(call))

    cli_main._gpu_reexec_if_needed()

    # The re-exec keeps every argument, including the ones after "--" that the CLI trims from sys.argv.
    assert calls == [(sys.executable, cli_main._reexec_command(full_argv[1:]))]
    assert seen["args"] == full_argv[1:]
    env = cli_main.os.environ
    assert env["ROCR_VISIBLE_DEVICES"] == "1"
    assert env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["HFTOOL_PHYSICAL_GPU_INDICES"] == "1"
    assert env["HFTOOL_AUTO_PLACEMENT"] == "1"


def test_gpu_auto_programming_errors_are_not_swallowed(clean_env):
    clean_env.setattr(cli_main, "_ORIGINAL_ARGV", ["hftool", "--gpu", "auto"])
    clean_env.setattr(docker_utils, "list_amd_gpus", lambda: [])

    def broken(gpus, required):
        raise NameError("bug")

    clean_env.setattr(docker_utils, "plan_amd_gpus", broken)
    clean_env.setattr(cli_main.os, "execv", lambda *call: None)
    with pytest.raises(NameError):
        cli_main._gpu_reexec_if_needed()


def test_importing_the_cli_never_execs(tmp_path):
    code = (
        "import os\n"
        "calls = []\n"
        "os.execv = lambda *a: calls.append(a)\n"
        "import hftool.cli.main\n"
        "assert calls == [], calls\n"
        "print('imported')\n"
    )
    env = {**os.environ, "HFTOOL_GPU": "1", "PYTHONPATH": REPO_ROOT}
    env.pop("_HFTOOL_GPU_REEXEC", None)
    env.pop("HFTOOL_IN_DOCKER", None)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert "imported" in result.stdout, result.stderr


def test_entry_point_reexecs_but_programmatic_calls_do_not(clean_env):
    calls = []
    clean_env.setattr(cli_main, "_gpu_reexec_if_needed", lambda: calls.append("reexec"))
    CliRunner().invoke(cli_main.main, ["--list-tasks"])
    assert calls == []
    clean_env.setattr(sys, "argv", ["hftool", "--list-tasks"])
    with pytest.raises(SystemExit):
        cli_main.main()
    assert calls == ["reexec"]


def test_history_records_the_physical_gpu():
    assert task_module._history_device("cuda:0", "1") == "cuda:1"
    assert task_module._history_device("cuda:0", " 2 ") == "cuda:2"
    assert task_module._history_device("cpu", "1") == "cpu"
    assert task_module._history_device("cuda:0", "auto") == "cuda:0"
    assert task_module._history_device("cuda:0", None) == "cuda:0"
    assert task_module._history_device("cuda:0", "0,1") == "cuda:0"


def _pinned_selection():
    return SimpleNamespace(gpu=SimpleNamespace(index=0, physical_index=1), adequate=True, format_message=lambda: "")


def _record_selection(monkeypatch):
    seen = []

    def select(info, gpu):
        seen.append((info, gpu))
        return _pinned_selection()

    monkeypatch.setattr(executor, "select_gpu_for_model", select)
    return seen


def _stop_at_download(**kwargs):
    raise RuntimeError("stop after placement")


def test_cli_pins_a_model_without_a_catalog_entry_and_records_the_physical_gpu(clean_env, tmp_path):
    seen = _record_selection(clean_env)
    recorded = []
    clean_env.setattr("hftool.core.history.History.get", lambda: SimpleNamespace(add=lambda **kw: recorded.append(kw)))
    clean_env.setattr("hftool.core.download.ensure_model_available", _stop_at_download)
    args = ["-t", "text-to-image", "-m", NO_CATALOG_MODEL, "-i", "a cat", "-o", str(tmp_path / "o.png"), "-g", "1"]

    CliRunner().invoke(task_module.run_command, args, obj={})

    assert seen == [(None, "1")]
    assert [entry["device"] for entry in recorded] == ["cuda:1"]


def test_executor_pins_a_model_without_a_catalog_entry(clean_env):
    seen = _record_selection(clean_env)
    clean_env.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    clean_env.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)
    clean_env.setattr("hftool.core.download.ensure_model_available", _stop_at_download)
    request = executor.TaskRequest(task_name="text-to-image", model=NO_CATALOG_MODEL, input_data="a cat", gpu="1")

    executor.execute_task(request)

    assert seen == [(None, "1")]


def test_automatic_placement_skips_pinning_without_a_catalog_entry():
    assert executor._selects_gpu(None, None) is False
    assert executor._selects_gpu(None, "auto") is False
    assert executor._selects_gpu(None, "1") is True
    assert executor._selects_gpu(object(), "auto") is True


def test_reexec_does_not_import_a_package_planted_in_the_cwd(tmp_path):
    planted = tmp_path / "hftool"
    planted.mkdir()
    (planted / "__init__.py").write_text("raise SystemExit('planted package imported')\n")
    command = cli_main._reexec_command(["--list-tasks"])
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    result = subprocess.run(command, env=env, capture_output=True, text=True, cwd=tmp_path)
    assert "planted" not in result.stdout + result.stderr
    assert result.returncode == 0, result.stderr


def test_dotenv_in_the_cwd_is_not_loaded_under_a_c_bootstrap(tmp_path):
    pytest.importorskip("dotenv")
    (tmp_path / ".env").write_text("HFTOOL_PLANTED_DOTENV_VAR=loaded\n")
    code = "import os, hftool.cli.main; print(os.environ.get('HFTOOL_PLANTED_DOTENV_VAR', 'absent'))"
    env = {**os.environ, "PYTHONPATH": REPO_ROOT, "HOME": str(tmp_path)}
    env.pop("HFTOOL_PLANTED_DOTENV_VAR", None)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert result.stdout.strip().endswith("absent"), result.stdout + result.stderr


def _import_cli_in(tmp_path):
    code = "import os, hftool.cli.main; print(os.environ.get('HFTOOL_PLANTED_DOTENV_VAR', 'absent'))"
    env = {**os.environ, "PYTHONPATH": REPO_ROOT, "HOME": str(tmp_path)}
    for name in ("HFTOOL_PLANTED_DOTENV_VAR", "HFTOOL_IN_DOCKER"):
        env.pop(name, None)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path)


def test_ignored_project_dotenv_warns_once_and_is_not_loaded(tmp_path):
    (tmp_path / ".env").write_text("HFTOOL_PLANTED_DOTENV_VAR=loaded\n")
    result = _import_cli_in(tmp_path)
    assert result.stdout.strip().endswith("absent")
    assert result.stderr.count("ignoring .env in the current directory") == 1


def test_no_project_dotenv_means_no_warning(tmp_path):
    result = _import_cli_in(tmp_path)
    assert "in the current directory" not in result.stderr
    # A dotenv file above the package (a source checkout root on a developer machine) is reported by
    # design; test_ignored_dotenv_warning.py covers that case. Without one, nothing may be printed.
    if cli_main._first_dotenv_upward(os.path.dirname(cli_main.__file__)) is None:
        assert "ignoring .env" not in result.stderr


@pytest.mark.parametrize(
    "argv,extra_env",
    [
        (["hftool", "--gpu", "1", "--list-tasks"], {}),
        (["hftool", "-g", "1", "--list-tasks"], {}),
        (["hftool", "--list-tasks"], {"HFTOOL_GPU": "1"}),
    ],
)
def test_gpu_reexec_does_not_import_torch(tmp_path, argv, extra_env):
    code = (
        "import builtins, importlib, os, sys\n"
        "real_import = builtins.__import__\n"
        "def guard(name, *a, **kw):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "        raise AssertionError(f'unexpected torch import: {name}')\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = guard\n"
        "cli_main = importlib.import_module('hftool.cli.main')\n"
        f"cli_main._ORIGINAL_ARGV = {argv!r}\n"
        "calls = []\n"
        "os.execv = lambda *a: calls.append(a)\n"
        "cli_main._gpu_reexec_if_needed()\n"
        "assert len(calls) == 1, calls\n"
        "assert 'torch' not in sys.modules\n"
        "print('ok')\n"
    )
    env = {**os.environ, "PYTHONPATH": REPO_ROOT, "HOME": str(tmp_path), **extra_env}
    env.pop("_HFTOOL_GPU_REEXEC", None)
    env.pop("HFTOOL_IN_DOCKER", None)
    if "HFTOOL_GPU" not in extra_env:
        env.pop("HFTOOL_GPU", None)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr + result.stdout


def test_core_lazy_exports_unknown_attribute_raises():
    import hftool.core as core

    assert callable(core.list_tasks)
    with pytest.raises(AttributeError):
        _ = core.nonexistent_core_symbol
