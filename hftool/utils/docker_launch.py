"""Start hftool containers so that no failure or interrupt leaves one holding a GPU.

Every container gets a unique name and a label. While the docker client runs, SIGINT, SIGTERM and SIGHUP on
the host (and any exception) stop the container by name; ``hftool docker cleanup`` removes leftovers of a
launcher that was killed outright.
"""

import os
import secrets
import signal
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

LAUNCHER_LABEL_KEY = "hftool.launcher"
LAUNCHER_LABEL = f"{LAUNCHER_LABEL_KEY}=1"

_INTERRUPT_SIGNAL_NAMES = ("SIGINT", "SIGTERM", "SIGHUP")


def new_container_name() -> str:
    """A unique container name that stays recognisable in ``docker ps``."""
    return f"hftool-{os.getpid()}-{secrets.token_hex(4)}"


def wants_tty(tty: Optional[bool]) -> bool:
    """Whether to allocate a pseudo-TTY; None means "when stdin and stdout are terminals"."""
    if tty is None:
        return sys.stdin.isatty() and sys.stdout.isatty()
    return tty


def run_command_prefix(tty: bool) -> List[str]:
    """The start of a ``docker run`` command: removal, init process, unique name, label and stdin/TTY.

    ``--init`` matters because the container's main process would otherwise be PID 1, which ignores SIGTERM
    and SIGHUP unless it installs handlers itself, so a stop request would only end in a SIGKILL.
    """
    return [
        "docker", "run", "--rm", "--init",
        "--name", new_container_name(),
        "--label", LAUNCHER_LABEL,
        "-it" if tty else "-i",
    ]


def container_name_of(cmd: Sequence[str]) -> Optional[str]:
    """The ``--name`` value of a docker run command, if it has one."""
    try:
        return cmd[list(cmd).index("--name") + 1]
    except (ValueError, IndexError):
        return None


def stop_timeout_seconds() -> int:
    """Seconds a container gets to exit after SIGTERM before Docker kills it (catalog ``[runtime.docker]``)."""
    from hftool.core.config import get_runtime_setting
    from hftool.core.models import get_catalog_runtime_config

    default = int(get_catalog_runtime_config("docker")["stop_timeout_seconds"])
    raw = get_runtime_setting("docker", "stop_timeout_seconds", user_only=True)
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


class _Interrupted(BaseException):
    """Raised by the signal handler to leave the wait for the docker client."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


class _SignalGuard:
    """Route SIGINT, SIGTERM and SIGHUP to ``_Interrupted`` and restore the previous handlers on exit.

    With a TTY the docker client runs in raw mode and passes Ctrl-C to the program in the container
    itself, so the first SIGINT (for example from a ``kill -INT``) is not acted on; a second one is.
    Handlers can only be installed from the main thread; elsewhere the guard does nothing.
    """

    def __init__(self, tty: bool) -> None:
        self._tty = tty
        self._seen_sigint = False
        self._previous: Dict[int, Any] = {}

    def __enter__(self) -> "_SignalGuard":
        if threading.current_thread() is not threading.main_thread():
            return self
        for name in _INTERRUPT_SIGNAL_NAMES:
            signum = getattr(signal, name, None)  # SIGHUP does not exist on Windows
            if signum is not None:
                self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)

    def _handle(self, signum: int, frame: Any) -> None:
        if signum == signal.SIGINT and self._tty and not self._seen_sigint:
            self._seen_sigint = True
            return
        raise _Interrupted(signum)

    def ignore_signals(self) -> None:
        """Let the container stop finish even when the user presses Ctrl-C again."""
        for signum in self._previous:
            signal.signal(signum, signal.SIG_IGN)


def _is_running(name: str) -> bool:
    """Whether the container exists and runs; True when that cannot be told, so a stop is still tried."""
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return result.returncode == 0 and result.stdout.strip() == "true"


def stop_container(name: str, grace: int) -> bool:
    """``docker stop -t <grace> <name>`` when the container still runs; False when there was nothing to stop."""
    if not _is_running(name):
        return False
    try:
        subprocess.run(
            ["docker", "stop", "-t", str(grace), name], capture_output=True, timeout=max(grace, 1) * 2 + 30
        )
    except (OSError, subprocess.SubprocessError):
        pass  # the client is terminated next; `hftool docker cleanup` removes a survivor
    return True


def _reap_client(proc: "subprocess.Popen[Any]", grace: int) -> None:
    """Wait for the docker client to exit; terminate, then kill it after the grace period."""
    try:
        proc.wait(timeout=max(grace, 1))
        return
    except subprocess.TimeoutExpired:
        proc.terminate()
    try:
        proc.wait(timeout=max(grace, 1))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _shut_down(proc: Optional["subprocess.Popen[Any]"], name: Optional[str]) -> None:
    """Stop the container, then make sure the docker client is gone."""
    grace = stop_timeout_seconds()
    found = stop_container(name, grace) if name else False
    if proc is None:
        return
    if not found and proc.poll() is None:
        proc.terminate()  # no container yet (still being created) or already gone: do not let the client start it
    _reap_client(proc, grace)


def _exit_code_for(error: BaseException) -> Optional[int]:
    if isinstance(error, _Interrupted):
        return 128 + error.signum
    if isinstance(error, KeyboardInterrupt):
        return 128 + signal.SIGINT
    return None


def run_container(cmd: List[str], tty: bool = False) -> int:
    """Run a ``docker run`` command and return its exit code; the container never outlives an interrupt.

    On SIGINT, SIGTERM or SIGHUP the container is stopped by name with the grace period from
    ``[runtime.docker] stop_timeout_seconds``, the docker client is reaped and 130, 143 or 129 is returned.
    Any other exception stops the container too and is re-raised. The previous signal handlers are restored.
    """
    name = container_name_of(cmd)
    proc: Optional["subprocess.Popen[Any]"] = None
    with _SignalGuard(tty) as guard:
        try:
            proc = subprocess.Popen(cmd)
            code = proc.wait()
            if code < 0 and name:  # the client was killed by a signal; the container may live on
                _shut_down(proc, name)
            return code
        except BaseException as error:
            guard.ignore_signals()
            _shut_down(proc, name)
            interrupted_code = _exit_code_for(error)
            if interrupted_code is None:
                raise
            return interrupted_code


def list_launcher_containers() -> List[Tuple[str, str, str]]:
    """Running containers started by the hftool launcher as (name, image, status) tuples.

    Raises RuntimeError when Docker cannot be queried.
    """
    try:
        result = subprocess.run(
            ["docker", "ps", "--filter", f"label={LAUNCHER_LABEL}", "--format", "{{.Names}}\t{{.Image}}\t{{.Status}}"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(str(error)) from error
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "docker ps failed")
    rows = [line.split("\t") for line in result.stdout.splitlines() if line.strip()]
    return [(row[0], row[1] if len(row) > 1 else "", row[2] if len(row) > 2 else "") for row in rows]


def stop_containers(names: Sequence[str]) -> bool:
    """Stop the named containers with the configured grace period; True when docker reported success."""
    grace = stop_timeout_seconds()
    result = subprocess.run(
        ["docker", "stop", "-t", str(grace), *names],
        capture_output=True, timeout=max(grace, 1) * 2 * len(names) + 30,
    )
    return result.returncode == 0
