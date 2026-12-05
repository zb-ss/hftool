"""Isolated runtime environments for models whose dependencies conflict with the main image.

An environment is a venv without its own pip and without system site packages.
A ``.pth`` file layers the parent's site directories *after* the environment's own,
so packages installed in the environment shadow the parent's while hftool and the
image's torch build stay importable. Tasks run through a subprocess worker
(``hftool.core.env_worker``).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import shutil
import signal
import site
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
import venv
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

try:
    import fcntl
except ImportError:  # Windows: no advisory locking, builds are not serialised.
    fcntl = None  # type: ignore[assignment]

from hftool.core.config import get_config_dir, get_runtime_setting
from hftool.core.models import EnvironmentSpec, get_environment_spec
from hftool.utils.errors import HFToolError

READY_MARKER = ".hftool-env-ready"
PARENT_PTH = "_hftool_parent.pth"
LOCK_SUFFIX = ".lock"
# States that ``env remove --stale`` may delete; ``ready`` and ``unknown`` are kept.
STALE_STATES = ("stale", "incomplete")

LogFn = Callable[[str], None]


def get_envs_dir() -> Path:
    """Directory holding all isolated environments (inside the mounted config dir)."""
    return get_config_dir() / "envs"


def _torch_version() -> str:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _spec_payload(spec: EnvironmentSpec) -> Dict[str, Any]:
    return {
        "requirements": list(spec.requirements),
        "torch_requirements": list(spec.torch_requirements),
        "pip_index_url": spec.pip_index_url,
        "source_url": spec.source_url,
        "source_subdir": spec.source_subdir,
        "source_sha256": spec.source_sha256,
    }


def _hash_payload(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def environment_spec_hash(spec: EnvironmentSpec) -> str:
    """Hash only the catalog spec, independent of the interpreter that asks."""
    return _hash_payload(_spec_payload(spec))


def environment_fingerprint(spec: EnvironmentSpec) -> str:
    """Hash the spec plus the interpreter; names the directory, since a venv is bound to its Python."""
    payload = {
        **_spec_payload(spec),
        "python": list(sys.version_info[:2]),
        "executable": os.path.realpath(sys.executable),
        "torch": _torch_version(),
    }
    return _hash_payload(payload)


def get_environment_path(spec: EnvironmentSpec) -> Path:
    return get_envs_dir() / f"{spec.name}-{environment_fingerprint(spec)[:12]}"


def _env_python(path: Path) -> Path:
    if os.name == "nt":
        return path / "Scripts" / "python.exe"
    return path / "bin" / "python"


def _parent_site_dirs() -> List[str]:
    dirs = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        user_site = site.getusersitepackages()
        if user_site and os.path.isdir(user_site) and user_site not in dirs:
            dirs.append(user_site)
    return dirs


def _env_purelib(env_python: Path) -> Path:
    out = subprocess.run(
        [str(env_python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        capture_output=True, text=True, check=True, cwd=str(env_python.parent),
    )
    return Path(out.stdout.strip())


def _write_parent_pth(env_python: Path) -> None:
    purelib = _env_purelib(env_python)
    purelib.mkdir(parents=True, exist_ok=True)
    lines = [f"import site; site.addsitedir({d!r})" for d in _parent_site_dirs()]
    (purelib / PARENT_PTH).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pip_command(
    env_python: Path, requirements: List[str], extra_args: Optional[List[str]] = None,
) -> List[str]:
    return [
        sys.executable, "-I", "-m", "pip", "--python", str(env_python), "install",
        "--disable-pip-version-check", *(extra_args or []), *requirements,
    ]


def _pip_install(
    env_python: Path,
    requirements: List[str],
    env: Dict[str, str],
    log: Optional[LogFn],
    extra_args: Optional[List[str]] = None,
) -> None:
    """Run the parent's pip against the environment, streaming output to ``log``."""
    cmd = _pip_command(env_python, requirements, extra_args)
    # -I and a neutral cwd keep a planted module in the caller's directory out of sys.path.
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        cwd=str(env_python.parent),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if log:
            log(line.rstrip())
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _safe_extract(archive: tarfile.TarFile, dest: Path) -> None:
    try:
        archive.extractall(dest, filter="data")
        return
    except TypeError:
        pass  # Python without extraction filters: validate by hand below.
    root = dest.resolve()
    for member in archive.getmembers():
        target = (dest / member.name).resolve()
        parts = Path(member.name).parts
        if (
            os.path.isabs(member.name)
            or ".." in parts
            or member.issym()
            or member.islnk()
            or not target.is_relative_to(root)
        ):
            raise HFToolError(f"Unsafe path in source archive: {member.name}")
    archive.extractall(dest)


def _download_source(spec: EnvironmentSpec, path: Path) -> Path:
    url = spec.source_url or ""
    if not url.startswith("https://"):
        raise HFToolError("Environment source URL must use https.")
    timeout = float(get_runtime_setting("download", "source_timeout_seconds"))
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (https enforced above)
        data = response.read()
    if spec.source_sha256:
        actual = hashlib.sha256(data).hexdigest()
        if actual != spec.source_sha256.lower():
            raise HFToolError(
                f"Checksum mismatch for the environment source archive: expected {spec.source_sha256}, got {actual}.",
                suggestion="The archive changed upstream or was tampered with; nothing was unpacked.",
            )
    src = path / "src"
    src.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        _safe_extract(archive, src)
    tops = [p for p in src.iterdir() if p.is_dir()]
    root = tops[0] if len(tops) == 1 else src
    return root / spec.source_subdir if spec.source_subdir else root


def _build_environment(spec: EnvironmentSpec, path: Path, log: Optional[LogFn]) -> None:
    venv.EnvBuilder(system_site_packages=False, with_pip=False, symlinks=(os.name != "nt")).create(path)
    env_python = _env_python(path)
    _write_parent_pth(env_python)

    if spec.torch_requirements:
        torch_env = {k: v for k, v in os.environ.items() if k != "PIP_CONSTRAINT"}
        extra = ["--index-url", spec.pip_index_url] if spec.pip_index_url else None
        _pip_install(env_python, list(spec.torch_requirements), torch_env, log, extra)
    if spec.requirements:
        _pip_install(env_python, list(spec.requirements), dict(os.environ), log)

    src_path = _download_source(spec, path) if spec.source_url else None
    _write_marker(path, spec, src_path)


def _write_marker(path: Path, spec: EnvironmentSpec, src_path: Optional[Path]) -> None:
    (path / READY_MARKER).write_text(
        json.dumps({
            "name": spec.name,
            "fingerprint": environment_fingerprint(spec),
            "spec_hash": environment_spec_hash(spec),
            "src_path": str(src_path) if src_path else None,
        }),
        encoding="utf-8",
    )


def _read_marker(path: Path) -> Dict[str, Any]:
    try:
        return json.loads((path / READY_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _add_spec_hash(path: Path, spec: EnvironmentSpec) -> bool:
    """Rewrite a marker lacking ``spec_hash``; return True when a rewrite was needed.

    The directory name already encodes the spec, so a matching name proves the spec matches.
    An unreadable marker is left alone so its ``src_path`` is never lost.
    """
    marker = _read_marker(path)
    if not marker or "spec_hash" in marker:
        return False
    marker["spec_hash"] = environment_spec_hash(spec)
    try:
        (path / READY_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    except OSError:
        pass
    return True


def _upgrade_marker(name: str, path: Path, spec: EnvironmentSpec) -> None:
    """Upgrade an old marker, taking the environment lock only when a rewrite is needed."""
    marker = _read_marker(path)
    if marker and "spec_hash" not in marker:
        with environment_lock(name):
            _add_spec_hash(path, spec)


@contextlib.contextmanager
def environment_lock(name: str, log: Optional[LogFn] = None) -> Iterator[None]:
    """Hold an exclusive per-environment lock so only one process builds or removes it."""
    envs_dir = get_envs_dir()
    envs_dir.mkdir(parents=True, exist_ok=True)
    with open(envs_dir / f"{name}{LOCK_SUFFIX}", "a+") as handle:
        if fcntl is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                if log:
                    log(f"Waiting for another process using the '{name}' environment...")
                fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_UN)


def ensure_environment(name: str, log: Optional[LogFn] = None) -> Path:
    """Return the environment's python, building the environment on first use."""
    spec = get_environment_spec(name)
    path = get_environment_path(spec)
    if (path / READY_MARKER).exists():
        _upgrade_marker(name, path, spec)
        return _env_python(path)
    with environment_lock(name, log):
        # Another process may have finished the build while this one waited.
        if (path / READY_MARKER).exists():
            _add_spec_hash(path, spec)
            return _env_python(path)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        try:
            _build_environment(spec, path, log)
        except (subprocess.CalledProcessError, OSError, tarfile.TarError, HFToolError) as exc:
            shutil.rmtree(path, ignore_errors=True)
            if log:
                log(f"Environment build failed: {exc}")
            raise HFToolError(
                f"Could not prepare the '{name}' environment",
                suggestion="Check the network connection and the log, then try again.",
            ) from exc
    return _env_python(path)


def _directory_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for file_name in files:
            try:
                total += os.lstat(os.path.join(root, file_name)).st_size
            except OSError:
                continue
    return total


def _current_spec_hash(name: str) -> Optional[str]:
    try:
        return environment_spec_hash(get_environment_spec(name))
    except ValueError:
        return None


def is_stale_entry(entry: Dict[str, Any]) -> bool:
    """True when ``env remove --stale`` may delete the listed environment."""
    return entry["state"] in STALE_STATES


def list_environments() -> List[Dict[str, Any]]:
    """Describe every environment directory: name, fingerprint suffix, size and state.

    The state never depends on the interpreter running the listing. It is ``incomplete``
    (no ready marker, e.g. an interrupted build), ``stale`` (name no longer in the catalog,
    or the marker's ``spec_hash`` differs from the current catalog spec), ``unknown``
    (marker written before ``spec_hash`` existed; kept until its builder upgrades it) or
    ``ready`` (``spec_hash`` matches the current catalog spec).
    """
    envs_dir = get_envs_dir()
    if not envs_dir.is_dir():
        return []
    entries: List[Dict[str, Any]] = []
    for path in sorted(p for p in envs_dir.iterdir() if p.is_dir()):
        name, _, short = path.name.rpartition("-")
        if not name:
            name, short = path.name, ""
        if not (path / READY_MARKER).exists():
            state = "incomplete"
        else:
            current = _current_spec_hash(name)
            recorded = _read_marker(path).get("spec_hash")
            if current is None:
                state = "stale"
            elif not recorded:
                state = "unknown"
            else:
                state = "ready" if recorded == current else "stale"
        entries.append({
            "name": name,
            "fingerprint": short,
            "path": path,
            "size_bytes": _directory_size(path),
            "state": state,
        })
    return entries


def remove_environment(name: str, *, only_stale: bool = False) -> List[Path]:
    """Delete the directories of environment ``name``; return the removed paths.

    With ``only_stale`` only stale or incomplete directories go; ready and unknown stay.
    """
    removed: List[Path] = []
    with environment_lock(name):
        for entry in list_environments():
            if entry["name"] != name or (only_stale and not is_stale_entry(entry)):
                continue
            shutil.rmtree(entry["path"], ignore_errors=True)
            removed.append(entry["path"])
    return removed


def _log_tail_lines() -> int:
    return max(int(get_runtime_setting("environment_runner", "log_tail_lines")), 1)


def _worker_command(env_python: Path, request_path: Path, result_path: Path) -> List[str]:
    # -I keeps the working directory and user site off sys.path and ignores PYTHON* variables, while the
    # venv's site-packages and its .pth files still load. -u/-B restore what -I drops from the environment
    # (the images set PYTHONUNBUFFERED) so log lines keep streaming.
    flags = ["-I", "-u"] + (["-B"] if sys.dont_write_bytecode else [])
    return [str(env_python), *flags, "-m", "hftool.core.env_worker", str(request_path), str(result_path)]


def _default_log(line: str) -> None:
    print(line, file=sys.stderr)


@contextlib.contextmanager
def _exit_on_termination_signals() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP into SystemExit while a worker runs, so the cleanup in ``finally`` blocks happens.

    Handlers can only be set from the main thread; in a worker thread (the TUI) this does nothing.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def leave(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    previous = {
        signum: signal.signal(signum, leave)
        for signum in (getattr(signal, name, None) for name in ("SIGTERM", "SIGHUP"))
        if signum is not None
    }
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _terminate_worker(proc: "subprocess.Popen[str]") -> None:
    """Stop a worker that still runs: SIGTERM, then SIGKILL once the Docker stop grace period has passed."""
    from hftool.utils.docker_launch import stop_timeout_seconds

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=max(stop_timeout_seconds(), 1))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdout is not None:
        proc.stdout.close()


def _stream_worker(proc: "subprocess.Popen[str]", log: LogFn) -> Tuple[List[str], int]:
    """Forward the worker's output to ``log`` and return (output tail, exit code).

    Whatever ends this early (a failing log callback, KeyboardInterrupt, SystemExit) also ends the worker,
    so it cannot keep the GPU after hftool has given up on it.
    """
    tail: List[str] = []
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            line = raw.rstrip()
            tail = (tail + [line])[-_log_tail_lines():]
            log(line)
        return tail, proc.wait()
    finally:
        _terminate_worker(proc)


def _run_worker(env_python: Any, request: Dict[str, Any], log: LogFn) -> Tuple[int, List[str], Dict[str, Any]]:
    """Run the worker subprocess for one request; return (exit code, output tail, parsed result)."""
    with tempfile.TemporaryDirectory(prefix="hftool-env-") as tmp:
        request_path = Path(tmp) / "request.json"
        result_path = Path(tmp) / "result.json"
        request_path.write_text(json.dumps(request, default=str), encoding="utf-8")

        # No cwd= here: relative input/output paths in the request must resolve against the user's directory.
        proc = subprocess.Popen(
            _worker_command(env_python, request_path, result_path),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        with _exit_on_termination_signals():
            tail, code = _stream_worker(proc, log)

        result: Dict[str, Any] = {}
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except ValueError:
                result = {}
    return code, tail, result


def run_task_in_environment(
    env_name: str,
    *,
    task_name: str,
    model: str,
    input_data: Any,
    output_path: Optional[str],
    device: str,
    dtype: Optional[str],
    load_kwargs: Dict[str, Any],
    infer_kwargs: Dict[str, Any],
    extra_kwargs: Dict[str, Any],
    log: Optional[LogFn] = None,
) -> Any:
    """Run one task through the environment's subprocess worker; return its text result."""
    log = log or _default_log
    spec = get_environment_spec(env_name)
    path = get_environment_path(spec)
    if not (path / READY_MARKER).exists():
        log(f"Preparing the isolated environment {env_name} (first run only)...")
    env_python = ensure_environment(env_name, log=log)
    src_path = _read_marker(path).get("src_path")

    request = {
        "task_name": task_name,
        "model": model,
        "input_data": input_data,
        "output_path": output_path,
        "device": device,
        "dtype": dtype,
        "load_kwargs": load_kwargs,
        "infer_kwargs": infer_kwargs,
        "extra_kwargs": extra_kwargs,
        "sys_path": [src_path] if src_path else [],
    }
    code, tail, result = _run_worker(env_python, request, log)
    if code != 0 or not result.get("success"):
        detail = result.get("error") or "\n".join(tail)
        raise RuntimeError(f"Task failed in environment '{env_name}': {detail}")
    return result.get("text")
