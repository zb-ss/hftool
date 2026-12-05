"""Isolated runtime environments: venv builder, subprocess worker, executor routing."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hftool.core import environments
from hftool.core.models import EnvironmentSpec
from hftool.utils.errors import HFToolError


def _spec(requirements=("pkg-a==1",), name="demo"):
    return EnvironmentSpec(
        name=name,
        description="test",
        requirements=list(requirements),
        torch_requirements=[],
        pip_index_url=None,
        source_url=None,
        source_subdir=None,
    )


@pytest.fixture(autouse=True)
def _config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "cfg"))


@pytest.fixture
def spec(monkeypatch):
    value = _spec()
    monkeypatch.setattr(environments, "get_environment_spec", lambda name: value)
    return value


def test_fingerprint_changes_with_requirements():
    assert environments.environment_fingerprint(_spec(("a",))) != environments.environment_fingerprint(_spec(("b",)))
    assert environments.environment_fingerprint(_spec(("a",))) == environments.environment_fingerprint(_spec(("a",)))


def test_environment_lives_under_config_dir(spec, tmp_path):
    assert environments.get_environment_path(spec).parent == tmp_path / "cfg" / "envs"


def test_environment_shadows_parent_and_imports_hftool(spec, tmp_path, monkeypatch):
    extra_parent = tmp_path / "parent_extra"
    extra_parent.mkdir()
    (extra_parent / "shadowed_mod.py").write_text("WHERE = 'parent'\n")
    monkeypatch.setattr(environments, "_pip_install", lambda *a, **k: None)
    monkeypatch.setattr(
        environments, "_parent_site_dirs", lambda: [str(extra_parent), *environments.site.getsitepackages()]
    )

    env_python = environments.ensure_environment("demo")
    purelib = environments._env_purelib(env_python)
    (purelib / "shadowed_mod.py").write_text("WHERE = 'env'\n")

    code = "import shadowed_mod, hftool; print(shadowed_mod.WHERE)"
    out = subprocess.run([str(env_python), "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "env"


def test_second_call_reuses_environment(spec, monkeypatch):
    calls = []
    monkeypatch.setattr(environments, "_pip_install", lambda *a, **k: calls.append(a))
    first = environments.ensure_environment("demo")
    count = len(calls)
    assert count >= 1
    assert environments.ensure_environment("demo") == first
    assert len(calls) == count


def test_failed_install_raises_and_leaves_no_marker(spec, monkeypatch):
    def boom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["pip"])

    monkeypatch.setattr(environments, "_pip_install", boom)
    with pytest.raises(HFToolError):
        environments.ensure_environment("demo")
    path = environments.get_environment_path(spec)
    assert not (path / environments.READY_MARKER).exists()
    assert not path.exists()


def _fake_environment(monkeypatch, tmp_path, script_body):
    script = tmp_path / "fake_worker.py"
    script.write_text(script_body)
    monkeypatch.setattr(environments, "ensure_environment", lambda name, log=None: tmp_path / "py")
    monkeypatch.setattr(
        environments,
        "_worker_command",
        lambda env_python, request_path, result_path: [
            sys.executable, str(script), str(request_path), str(result_path)
        ],
    )


def _run(log):
    return environments.run_task_in_environment(
        "demo", task_name="t", model="m", input_data="hi", output_path=None, device="cpu", dtype=None,
        load_kwargs={}, infer_kwargs={}, extra_kwargs={}, log=log,
    )


def test_run_task_returns_text_and_forwards_output(spec, tmp_path, monkeypatch):
    _fake_environment(
        monkeypatch,
        tmp_path,
        "import json, sys\n"
        "req = json.load(open(sys.argv[1]))\n"
        "print('worker says hello')\n"
        "json.dump({'success': True, 'text': req['input_data'] + '!'}, open(sys.argv[2], 'w'))\n",
    )
    lines = []
    assert _run(lines.append) == "hi!"
    assert "worker says hello" in lines


def test_run_task_failure_raises_with_output(spec, tmp_path, monkeypatch):
    _fake_environment(monkeypatch, tmp_path, "import sys\nprint('kaboom')\nsys.exit(1)\n")
    with pytest.raises(RuntimeError, match="kaboom"):
        _run(lambda line: None)


def test_failure_output_tail_length_comes_from_runtime_setting(spec, tmp_path, monkeypatch):
    _fake_environment(
        monkeypatch, tmp_path, "import sys\nfor n in range(6):\n    print('line%d' % n)\nsys.exit(1)\n"
    )
    monkeypatch.setenv("HFTOOL_ENVIRONMENT_RUNNER_LOG_TAIL_LINES", "2")
    with pytest.raises(RuntimeError) as excinfo:
        _run(lambda line: None)
    message = str(excinfo.value)
    assert "line5" in message and "line4" in message
    assert "line3" not in message


def test_worker_main_writes_success_result(tmp_path, monkeypatch):
    from hftool.core import env_worker, executor

    class FakeHandler:
        def execute(self, **kwargs):
            assert kwargs["model"] == "m"
            assert kwargs["seed"] == 3
            return {"text": "done"}

    monkeypatch.setattr(executor, "create_task_handler", lambda *a, **k: FakeHandler())
    request = tmp_path / "request.json"
    result = tmp_path / "result.json"
    request.write_text(json.dumps({
        "task_name": "text-to-speech", "model": "m", "input_data": "x", "output_path": None,
        "device": "cpu", "dtype": None, "load_kwargs": {}, "infer_kwargs": {},
        "extra_kwargs": {"seed": 3}, "sys_path": [],
    }))
    assert env_worker.main([str(request), str(result)]) == 0
    assert json.loads(result.read_text()) == {"success": True, "text": "done"}


def test_execute_task_routes_environment_models(tmp_path, monkeypatch):
    import hftool.core.download as download
    import hftool.core.models as models
    from hftool.core import executor

    info = models.ModelInfo(
        repo_id="org/iso", name="Iso", model_type=models.ModelType.CUSTOM, size_gb=1.0, environment="demo",
    )
    monkeypatch.setattr(models, "get_model_info", lambda task, model: info)
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)
    seen = {}

    def fake_ensure(**kwargs):
        seen["pip_dependencies"] = kwargs.get("pip_dependencies")
        return "local-path"

    monkeypatch.setattr(download, "ensure_model_available", lambda **k: fake_ensure(**k))
    monkeypatch.setattr(
        download, "install_pip_dependencies", lambda *a, **k: pytest.fail("parent pip must not run")
    )
    monkeypatch.setattr(executor, "apply_auto_placement", lambda *a, **k: ("cuda:1", "single"))
    calls = []
    monkeypatch.setattr(
        environments, "run_task_in_environment", lambda env, **kwargs: calls.append((env, kwargs)) or "text"
    )

    result = executor.execute_task(
        executor.TaskRequest(
            task_name="tts", input_data="hello", model="iso", output_path=str(tmp_path / "o.wav"),
            device="cuda", embed_metadata=False,
        )
    )

    assert result.success, result.error
    assert len(calls) == 1
    env, kwargs = calls[0]
    assert env == "demo"
    assert kwargs["device"] == "cuda:1"
    assert kwargs["model"] == "local-path"
    assert seen["pip_dependencies"] is None


def test_worker_command_is_isolated(tmp_path):
    request, result = tmp_path / "req.json", tmp_path / "res.json"
    command = environments._worker_command(Path("/env/bin/python"), request, result)
    assert command[0] == "/env/bin/python"
    assert "-I" in command and "-u" in command
    assert command.index("-I") < command.index("-m")
    assert command.index("-u") < command.index("-m")
    assert command[-2:] == [str(request), str(result)]


def test_worker_ignores_planted_cwd_module(tmp_path):
    sentinel = tmp_path / "sentinel"
    planted = tmp_path / "cwd"
    (planted / "hftool").mkdir(parents=True)
    (planted / "hftool" / "__init__.py").write_text(f"open({str(sentinel)!r}, 'w').close()\n")
    request, result = tmp_path / "req.json", tmp_path / "res.json"
    request.write_text("not json")

    proc = subprocess.run(
        environments._worker_command(Path(sys.executable), request, result),
        cwd=planted, env={**os.environ, "PYTHONPATH": str(planted)},
        capture_output=True, text=True, timeout=120,
    )

    assert not sentinel.exists()
    assert proc.returncode == 1, proc.stderr
    assert json.loads(result.read_text())["success"] is False


def test_build_helpers_ignore_planted_cwd_module(tmp_path):
    command = environments._pip_command(Path("/env/bin/python"), ["pkg"])
    assert command.index("-I") < command.index("-m")

    planted = tmp_path / "cwd"
    planted.mkdir()
    sentinel = tmp_path / "sentinel"
    (planted / "sysconfig.py").write_text(f"open({str(sentinel)!r}, 'w').close()\n")
    proc = subprocess.run(
        [sys.executable, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        cwd=planted, env={**os.environ, "PYTHONPATH": str(planted)},
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert not sentinel.exists()
