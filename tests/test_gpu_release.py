"""A GPU is never left held after a failure or an interrupt: Docker launcher, in-process runs, env worker."""

import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from hftool.core import environments, executor
from hftool.core.config import Config
from hftool.utils import docker as dk
from hftool.utils import docker_launch as launch
from hftool.utils.docker import GPUPlatform, HardwareInfo

NAME = "hftool-1-abcd"
CMD = ["docker", "run", "--rm", "--init", "--name", NAME, "--label", launch.LAUNCHER_LABEL, "-i", "img", "tui"]


class FakeClient:
    """Stands in for the docker client process; ``on_wait`` simulates what happens while it runs."""

    def __init__(self, on_wait=None):
        self.on_wait = on_wait
        self.returncode = None
        self.terminated = False
        self.killed = False

    def wait(self, timeout=None):
        action, self.on_wait = self.on_wait, None  # only the first wait is the one that gets interrupted
        if action is not None:
            action(self)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -signal.SIGTERM

    def kill(self):
        self.killed = True
        self.returncode = -signal.SIGKILL


@pytest.fixture
def docker_calls(monkeypatch):
    """Record `docker` subprocess.run calls; `docker inspect` reports the container as running."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        stdout = "true\n" if cmd[1] == "inspect" else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    monkeypatch.delenv("HFTOOL_DOCKER_STOP_TIMEOUT_SECONDS", raising=False)
    Config.reset()
    return calls


def _start(monkeypatch, client):
    monkeypatch.setattr(launch.subprocess, "Popen", lambda cmd, **kwargs: client)
    return client


def _stops(calls):
    return [c for c in calls if c[1] == "stop"]


def _signal_self(signum):
    return lambda client: os.kill(os.getpid(), signum)


# --- command ---------------------------------------------------------------------------------------------------

def _built_command(monkeypatch, tty):
    monkeypatch.setattr(dk, "_fix_hf_cache_permissions", lambda *_: None)
    monkeypatch.setattr(dk, "list_amd_gpus", lambda *a, **k: [])
    hardware = HardwareInfo(
        platform=GPUPlatform.CPU, gpu_name=None, gpu_available=False, docker_available=True,
        docker_compose_available=True, image_available=True, recommended_image="img:x",
    )
    return dk.get_docker_run_command(hardware, ["--help"], tty=tty)


@pytest.mark.parametrize("tty", [True, False])
def test_command_has_init_unique_name_and_label(monkeypatch, tty):
    first = _built_command(monkeypatch, tty)
    second = _built_command(monkeypatch, tty)
    assert "--init" in first
    assert first[first.index("--label") + 1] == "hftool.launcher=1"
    assert "-it" in first if tty else "-i" in first
    name = launch.container_name_of(first)
    assert name.startswith(f"hftool-{os.getpid()}-")
    assert name != launch.container_name_of(second)


def test_container_name_of_command_without_name():
    assert launch.container_name_of(["docker", "run", "img"]) is None


# --- launcher --------------------------------------------------------------------------------------------------

def test_normal_exit_returns_code_and_stops_nothing(monkeypatch, docker_calls):
    client = _start(monkeypatch, FakeClient(lambda c: setattr(c, "returncode", 7)))
    assert launch.run_container(CMD) == 7
    assert docker_calls == [] and not client.terminated


@pytest.mark.parametrize("signum,code", [
    (signal.SIGTERM, 143), (signal.SIGHUP, 129), (signal.SIGINT, 130),
])
def test_signal_without_tty_stops_the_container(monkeypatch, docker_calls, signum, code):
    client = _start(monkeypatch, FakeClient(_signal_self(signum)))
    assert launch.run_container(CMD, tty=False) == code
    assert _stops(docker_calls) == [["docker", "stop", "-t", "10", NAME]]
    assert not client.terminated  # the stop ends the client; it is only terminated when no container was found


def test_keyboard_interrupt_stops_the_container(monkeypatch, docker_calls):
    def interrupt(client):
        raise KeyboardInterrupt

    _start(monkeypatch, FakeClient(interrupt))
    assert launch.run_container(CMD) == 130
    assert _stops(docker_calls) == [["docker", "stop", "-t", "10", NAME]]


def test_exception_stops_the_container_and_is_reraised(monkeypatch, docker_calls):
    def fail(client):
        raise RuntimeError("boom")

    _start(monkeypatch, FakeClient(fail))
    with pytest.raises(RuntimeError, match="boom"):
        launch.run_container(CMD)
    assert len(_stops(docker_calls)) == 1


def test_grace_period_comes_from_the_setting(monkeypatch, docker_calls):
    monkeypatch.setenv("HFTOOL_DOCKER_STOP_TIMEOUT_SECONDS", "3")
    Config.reset()
    _start(monkeypatch, FakeClient(_signal_self(signal.SIGTERM)))
    launch.run_container(CMD)
    assert _stops(docker_calls) == [["docker", "stop", "-t", "3", NAME]]
    Config.reset()


def test_invalid_grace_setting_falls_back_to_the_catalog_default(monkeypatch):
    monkeypatch.setenv("HFTOOL_DOCKER_STOP_TIMEOUT_SECONDS", "soon")
    Config.reset()
    assert launch.stop_timeout_seconds() == 10
    Config.reset()


def test_gone_container_is_not_stopped_but_the_client_is_terminated(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=1, stdout="", stderr="No such object")

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    client = _start(monkeypatch, FakeClient(_signal_self(signal.SIGTERM)))
    assert launch.run_container(CMD) == 143
    assert _stops(calls) == [] and client.terminated


def test_signal_handlers_are_restored(monkeypatch, docker_calls):
    names = ("SIGINT", "SIGTERM", "SIGHUP")
    before = {n: signal.getsignal(getattr(signal, n)) for n in names}
    _start(monkeypatch, FakeClient(_signal_self(signal.SIGTERM)))
    launch.run_container(CMD)
    _start(monkeypatch, FakeClient())
    launch.run_container(CMD)
    assert {n: signal.getsignal(getattr(signal, n)) for n in names} == before


def test_tty_first_sigint_is_left_to_the_container_second_stops_it(monkeypatch, docker_calls):
    _start(monkeypatch, FakeClient(_signal_self(signal.SIGINT)))
    assert launch.run_container(CMD, tty=True) == 0  # client exited on its own after one ^C
    assert docker_calls == []

    def twice(client):
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGINT)

    _start(monkeypatch, FakeClient(twice))
    assert launch.run_container(CMD, tty=True) == 130
    assert len(_stops(docker_calls)) == 1


def test_tty_sigterm_stops_the_container(monkeypatch, docker_calls):
    _start(monkeypatch, FakeClient(_signal_self(signal.SIGTERM)))
    assert launch.run_container(CMD, tty=True) == 143
    assert len(_stops(docker_calls)) == 1


def test_client_killed_by_a_signal_stops_the_container(monkeypatch, docker_calls):
    _start(monkeypatch, FakeClient(lambda c: setattr(c, "returncode", -9)))
    assert launch.run_container(CMD) == -9
    assert len(_stops(docker_calls)) == 1


def test_run_in_docker_uses_the_launcher(monkeypatch):
    seen = {}
    monkeypatch.setattr(dk, "get_docker_run_command", lambda *a, **k: list(CMD))
    monkeypatch.setattr(dk, "run_container", lambda cmd, tty=False: seen.update(cmd=cmd, tty=tty) or 130)
    hardware = HardwareInfo(
        platform=GPUPlatform.ROCM, gpu_name="g", gpu_available=True, docker_available=True,
        docker_compose_available=True, image_available=True, recommended_image="img:x",
    )
    assert dk.run_in_docker(["--help"], hardware=hardware, tty=True)[0] == 130
    assert seen == {"cmd": CMD, "tty": True}


# --- cleanup command -------------------------------------------------------------------------------------------

@pytest.fixture
def cleanup_env(monkeypatch):
    from hftool.cli.commands import docker as cli_docker

    stopped = []
    monkeypatch.setattr(launch, "list_launcher_containers", lambda: [(NAME, "img:x", "Up 2 minutes")])
    monkeypatch.setattr(launch, "stop_containers", lambda names: stopped.append(list(names)) or True)
    return cli_docker.docker_cleanup, stopped


def test_cleanup_stops_only_after_confirmation(cleanup_env):
    command, stopped = cleanup_env
    result = CliRunner().invoke(command, input="n\n")
    assert NAME in result.output and stopped == []
    result = CliRunner().invoke(command, input="y\n")
    assert stopped == [[NAME]]


def test_cleanup_yes_does_not_ask(cleanup_env):
    command, stopped = cleanup_env
    CliRunner().invoke(command, ["--yes"])
    assert stopped == [[NAME]]


def test_cleanup_without_containers_stops_nothing(cleanup_env, monkeypatch):
    command, stopped = cleanup_env
    monkeypatch.setattr(launch, "list_launcher_containers", lambda: [])
    result = CliRunner().invoke(command, ["--yes"])
    assert stopped == [] and "No running" in result.output


def test_listing_filters_on_the_label(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout=f"{NAME}\timg:x\tUp 1 minute\n", stderr="")

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    assert launch.list_launcher_containers() == [(NAME, "img:x", "Up 1 minute")]
    assert f"label={launch.LAUNCHER_LABEL}" in seen["cmd"]


# --- in-process runs -------------------------------------------------------------------------------------------

class Handler:
    def __init__(self, error=None):
        self.error = error
        self.cleaned = 0
        self.pipeline = object()

    def execute(self, **kwargs):
        pipeline = self.pipeline  # a local that the traceback would keep alive
        if self.error:
            raise self.error
        return pipeline

    def cleanup(self):
        self.cleaned += 1
        self.pipeline = None


@pytest.fixture
def run_handler(monkeypatch):
    released = []
    monkeypatch.setattr("hftool.core.device.release_gpu_memory", lambda: released.append(True))

    def run(handler):
        monkeypatch.setattr(executor, "create_task_handler", lambda *a, **k: handler)
        request = SimpleNamespace(input_data="x", progress_callback=None)
        return executor._run_task_handler(request, None, "t", None, "m", "out", "cpu", None, {}, {}, {})

    return run, released


def test_success_cleans_up_and_releases(run_handler):
    run, released = run_handler
    handler = Handler()
    assert run(handler) is not None
    assert handler.cleaned == 1 and released == [True]


def test_failure_cleans_up_releases_and_reraises_the_same_error(run_handler):
    run, released = run_handler
    error = ValueError("bad input")
    handler = Handler(error)
    with pytest.raises(ValueError, match="bad input") as caught:
        run(handler)
    assert caught.value is error
    assert handler.cleaned == 1 and released == [True]


def test_failure_clears_the_traceback_locals(run_handler):
    run, _ = run_handler
    handler = Handler(RuntimeError("x"))
    with pytest.raises(RuntimeError) as caught:
        run(handler)
    execute_frames = [
        tb.tb_frame for tb in _walk(caught.value.__traceback__) if tb.tb_frame.f_code.co_name == "execute"
    ]
    assert execute_frames and all("pipeline" not in frame.f_locals for frame in execute_frames)


def _walk(tb):
    while tb is not None:
        yield tb
        tb = tb.tb_next


def test_failing_cleanup_does_not_hide_the_result(run_handler):
    run, released = run_handler
    handler = Handler()
    handler.cleanup = lambda: (_ for _ in ()).throw(RuntimeError("cleanup"))
    assert run(handler) is not None and released == [True]


def test_release_skips_empty_cache_when_torch_was_never_imported(monkeypatch):
    from hftool.core.device import release_gpu_memory

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    release_gpu_memory()  # must not import torch
    assert "torch" not in sys.modules


def test_release_empties_the_cache_only_when_cuda_was_initialised(monkeypatch):
    from hftool.core.device import release_gpu_memory

    calls = []
    for initialised in (False, True):
        cuda = SimpleNamespace(is_initialized=lambda v=initialised: v, empty_cache=lambda: calls.append(1))
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        release_gpu_memory()
    assert calls == [1]


def test_video_handler_release_uses_the_shared_helper(monkeypatch):
    pytest.importorskip("torch")
    from hftool.tasks.text_to_video import TextToVideoTask

    calls = []
    monkeypatch.setattr("hftool.core.device.release_gpu_memory", lambda: calls.append(1))
    TextToVideoTask._release_gpu_memory()
    assert calls == [1]


def test_tui_runner_keeps_no_error_or_handler(monkeypatch):
    from hftool.tui.runner import TaskRunner

    seen = {}
    monkeypatch.setattr("hftool.tui.runner.execute_task", lambda request: seen.setdefault("r", request) and "done")
    runner = TaskRunner(SimpleNamespace(progress_callback=None))
    assert runner.execute() == "done"
    assert set(vars(runner)) == {"request", "bridge"}


# --- isolated environment worker -------------------------------------------------------------------------------

class FakeWorker:
    def __init__(self, lines, error=None, ignores_sigterm=False):
        self.lines = lines
        self.error = error
        self.ignores_sigterm = ignores_sigterm
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.stdout = self._stream()

    def _stream(self):
        for line in self.lines:
            yield line + "\n"
        if self.error:
            raise self.error

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        if not self.ignores_sigterm:
            self.returncode = -signal.SIGTERM

    def kill(self):
        self.killed = True
        self.returncode = -signal.SIGKILL

    def wait(self, timeout=None):
        if self.returncode is None:
            if self.ignores_sigterm and not self.killed:
                raise subprocess.TimeoutExpired("worker", timeout)
            self.returncode = 0
        return self.returncode


def _stream(worker, log):
    return environments._stream_worker(worker, log)


def test_worker_finishing_normally_is_left_alone():
    worker = FakeWorker(["a", "b"])
    tail, code = _stream(worker, lambda line: None)
    assert (tail, code) == (["a", "b"], 0) and not worker.terminated


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(143), RuntimeError("log failed")])
def test_worker_is_terminated_on_interrupt_or_failure(error):
    worker = FakeWorker(["a"], error=error)
    with pytest.raises(type(error)):
        _stream(worker, lambda line: None)
    assert worker.terminated and not worker.killed


def test_worker_is_killed_when_it_ignores_sigterm(monkeypatch):
    monkeypatch.setattr(launch, "stop_timeout_seconds", lambda: 2)
    worker = FakeWorker(["a"], error=KeyboardInterrupt(), ignores_sigterm=True)
    with pytest.raises(KeyboardInterrupt):
        _stream(worker, lambda line: None)
    assert worker.terminated and worker.killed


def test_sigterm_of_the_parent_ends_the_run_and_the_worker():
    def sigterm_while_streaming(line):
        os.kill(os.getpid(), signal.SIGTERM)

    before = signal.getsignal(signal.SIGTERM)
    worker = FakeWorker(["a", "b"])
    with pytest.raises(SystemExit) as caught:
        with environments._exit_on_termination_signals():
            _stream(worker, sigterm_while_streaming)
    assert caught.value.code == 128 + signal.SIGTERM
    assert worker.terminated
    assert signal.getsignal(signal.SIGTERM) == before
