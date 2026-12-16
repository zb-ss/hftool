"""Model download manager for hftool.

Handles downloading models from HuggingFace Hub with:
- Configurable storage location (HFTOOL_MODELS_DIR or ~/.hftool/models/)
- Progress bar support
- Interactive prompts
- Model caching and verification
"""

import contextlib
import functools
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, Callable, List, Dict

import click


_REVISION_MARKER = ".hftool-revision"
# Written when a download finished but the Hub would not tell its commit. It marks the folder complete, never
# equals a pinned commit and reads as "installed revision unknown" to the update check.
_UNKNOWN_REVISION = "unknown"


def _revision_matches(model_path: Path, revision: Optional[str]) -> bool:
    """Return whether a local model directory matches a pinned revision."""
    if revision is None:
        return True
    try:
        return (model_path / _REVISION_MARKER).read_text(encoding="utf-8").strip() == revision
    except OSError:
        return False


def _snapshot_recorded(model_path: Path) -> bool:
    """Whether a finished download recorded its revision here; the marker is written only after a download completes."""
    return (model_path / _REVISION_MARKER).is_file()


def _record_revision(model_path: Path, revision: Optional[str]) -> None:
    """Record the immutable catalog revision after a successful download."""
    if revision is not None:
        (model_path / _REVISION_MARKER).write_text(f"{revision}\n", encoding="utf-8")


def get_installed_revision(repo_id: str) -> Optional[str]:
    """Return the commit recorded for a downloaded model, or None when unknown."""
    try:
        text = (get_model_path(repo_id) / _REVISION_MARKER).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return None if text in ("", _UNKNOWN_REVISION) else text


def _resolve_head_revision(repo_id: str, token: Optional[str]) -> Optional[str]:
    """Best effort lookup of the upstream head commit; any failure yields None."""
    try:
        from huggingface_hub import HfApi

        return HfApi(token=token).model_info(repo_id).sha
    except Exception:  # noqa: BLE001 - Hub, network and auth errors must not block a download
        return None


_warned_project_models_dir = False


def _warn_project_models_dir_once() -> None:
    """Print the ignored project ``models_dir`` warning once per process."""
    global _warned_project_models_dir
    if _warned_project_models_dir:
        return
    _warned_project_models_dir = True
    print("Warning: ignoring models_dir from the project config; set it in the user config.", file=sys.stderr)


def _configured_models_dir() -> Optional[Path]:
    """The ``models_dir`` setting from the config file, if any."""
    from hftool.core.config import Config

    config = Config.get()
    # user_only: a project-level config must not choose the directory that is read and cleaned.
    config_dir = config.get_value("models_dir", default=None, env_var="HFTOOL_MODELS_DIR", user_only=True)
    if os.environ.get("HFTOOL_MODELS_DIR") is None:
        project_dir = config.get_value("models_dir", default=None)
        if project_dir and project_dir != config_dir:
            _warn_project_models_dir_once()
    if isinstance(config_dir, str) and config_dir.strip():
        return Path(config_dir).expanduser().resolve()
    return None


def get_models_dir() -> Path:
    """Get the models directory path.
    
    Priority:
    1. HFTOOL_MODELS_DIR environment variable
    2. ``models_dir`` from the config file
    3. ~/.hftool/models/
    
    Returns:
        Path to models directory
    """
    env_dir = os.environ.get("HFTOOL_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    return _configured_models_dir() or Path.home() / ".hftool" / "models"


def get_model_path(repo_id: str) -> Path:
    """Get the local path for a model.
    
    Args:
        repo_id: HuggingFace repository ID (e.g., "openai/whisper-large-v3")
    
    Returns:
        Path where the model should be stored
    """
    models_dir = get_models_dir()
    # Convert repo_id to path-safe format
    safe_name = repo_id.replace("/", "--")
    return models_dir / safe_name


def is_model_downloaded(repo_id: str, revision: Optional[str] = None) -> bool:
    """Check if a model has been downloaded completely.

    Args:
        repo_id: HuggingFace repository ID

    Returns:
        True if model exists locally with a config file, or (for repositories without one, such as
        Chatterbox) with the revision marker a finished download leaves behind
    """
    model_path = get_model_path(repo_id)

    if not model_path.exists():
        return False
    if not _revision_matches(model_path, revision):
        return False

    # Check for common model files - at least one must exist for a valid download
    config_files = ["config.json", "model_index.json", "tokenizer_config.json"]
    for config_file in config_files:
        if (model_path / config_file).exists():
            return True

    # No config file: only a finished download (revision marker present) counts; otherwise re-download
    return _snapshot_recorded(model_path)


def get_download_status(repo_id: str, revision: Optional[str] = None) -> str:
    """Get download status string for display.
    
    Args:
        repo_id: HuggingFace repository ID
    
    Returns:
        Status string: "downloaded", "partial", or "not downloaded". A folder without a config file reads
        "downloaded" when the revision marker of a finished download is present.
    """
    model_path = get_model_path(repo_id)
    
    if not model_path.exists():
        return "not downloaded"
    if not _revision_matches(model_path, revision):
        return "partial"
    
    # Check for config file (indicates complete download)
    config_files = ["config.json", "model_index.json"]
    for config_file in config_files:
        if (model_path / config_file).exists():
            return "downloaded"
    if _snapshot_recorded(model_path):
        return "downloaded"

    # Directory exists but may be incomplete
    try:
        if any(model_path.iterdir()):
            return "partial"
    except OSError:
        pass
    
    return "not downloaded"


def get_partial_downloads() -> List[Dict[str, str]]:
    """Get list of partially downloaded models.
    
    Returns:
        List of dicts with repo_id and path for partial downloads
    """
    models_dir = get_models_dir()
    
    if not models_dir.exists():
        return []
    
    partial = []
    for path in models_dir.iterdir():
        if path.is_dir():
            repo_id = path.name.replace("--", "/")
            status = get_download_status(repo_id)
            
            if status == "partial":
                partial.append({
                    "repo_id": repo_id,
                    "path": str(path),
                })
    
    return partial


# Only ignore root-level documentation files
# DO NOT ignore *.txt - tokenizers need merges.txt
# DO NOT ignore *.safetensors.index.json - sharded models need these
DEFAULT_IGNORE_PATTERNS = ("README.md", "LICENSE*", ".gitattributes")


def get_hf_token() -> Optional[str]:
    """Get HuggingFace token for authentication.

    Checks in order:
    1. HF_TOKEN environment variable
    2. HUGGINGFACE_TOKEN environment variable
    3. huggingface_hub cached token (from `hf auth login`)

    Returns:
        Token string or None if not found
    """
    # Check environment variables first
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token

    # Check huggingface_hub cached token
    try:
        from huggingface_hub import HfFolder
        token = HfFolder.get_token()
        if token:
            return token
    except Exception:
        pass

    return None


def _directory_bytes(path: Path) -> int:
    """Return the bytes on disk under *path*, including in-flight .incomplete files."""
    total = 0
    stack = [str(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _safe_progress_call(callback: Callable[[int, int], None], current: int, total: int) -> None:
    """Invoke a progress callback, swallowing any error it raises."""
    try:
        callback(current, total)
    except Exception:
        pass


def _poll_download_progress(
    model_path: Path,
    total: int,
    callback: Callable[[int, int], None],
    stop: threading.Event,
) -> None:
    """Report on-disk size of *model_path* until *stop* is set."""
    from hftool.core.config import get_runtime_setting
    from hftool.core.models import get_catalog_runtime_config

    try:
        interval = float(get_runtime_setting("download", "progress_poll_seconds"))
    except (TypeError, ValueError):
        interval = float(get_catalog_runtime_config("download")["progress_poll_seconds"])
    interval = max(interval, 0.001)

    last = 0
    while not stop.wait(interval):
        current = max(_directory_bytes(model_path), last)
        if total > 0:
            current = min(current, total)
        last = current
        _safe_progress_call(callback, current, total)


def _gated_access_error(repo_id: str) -> RuntimeError:
    """The error shown when a model needs a license acceptance or an access token."""
    return RuntimeError(
        f"Access denied to gated model: {repo_id}\n\n"
        f"This model requires accepting the license agreement and authentication.\n\n"
        f"To fix this:\n"
        f"  1. Visit https://huggingface.co/{repo_id} and accept the license terms\n"
        f"  2. Create an access token at https://huggingface.co/settings/tokens\n"
        f"  3. Run: hf auth login\n"
        f"     Or set: export HF_TOKEN=your_token_here\n"
    )


@contextlib.contextmanager
def _progress_polling(model_path: Path, expected_bytes: Optional[int], callback: Optional[Callable[[int, int], None]]):
    """Report the on-disk size from a background thread while the body runs (no-op without a callback)."""
    if callback is None:
        yield
        return
    stop = threading.Event()
    poller = threading.Thread(
        target=_poll_download_progress, args=(model_path, expected_bytes or 0, callback, stop), daemon=True
    )
    poller.start()
    try:
        yield
    finally:
        stop.set()
        poller.join()


def _report_final_progress(
    model_path: Path, expected_bytes: Optional[int], callback: Optional[Callable[[int, int], None]]
) -> None:
    """Send the closing progress update once a download has finished."""
    if callback is None:
        return
    total = expected_bytes or 0
    _safe_progress_call(callback, total if total > 0 else _directory_bytes(model_path), total)


def download_model(
    repo_id: str,
    revision: Optional[str] = None,
    ignore_patterns: Optional[List[str]] = None,
    force: bool = False,
    resume: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    expected_bytes: Optional[int] = None,
) -> Path:
    """Download a model from HuggingFace Hub.

    Args:
        repo_id: HuggingFace repository ID
        revision: Specific revision/commit to download
        ignore_patterns: File patterns to exclude from download
        force: Re-download even if already exists
        resume: Resume partial downloads (default: True)
        progress_callback: Optional callback for progress updates (current, total)
        expected_bytes: Expected download size in bytes (reported as total; 0 if unknown)

    Returns:
        Path to downloaded model

    Raises:
        ImportError: If huggingface_hub is not installed
        Exception: If download fails

    Authentication:
        For gated models (requiring license acceptance), set HF_TOKEN environment
        variable or run `hf auth login` first.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required for downloading models. "
            "Install with: pip install huggingface_hub"
        )

    model_path = get_model_path(repo_id)

    # Check if already downloaded
    if not force and is_model_downloaded(repo_id, revision):
        return model_path

    # Create models directory
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Set up ignore patterns
    patterns = [*(ignore_patterns or []), *DEFAULT_IGNORE_PATTERNS]

    # Get authentication token for gated models
    token = get_hf_token()

    # Pin unversioned downloads to the head commit so the installed revision is exact.
    revision = revision or _resolve_head_revision(repo_id, token)

    try:
        # Download with huggingface_hub
        # resume_download is enabled by default in huggingface_hub
        with _progress_polling(model_path, expected_bytes, progress_callback):
            downloaded_path = snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(model_path),
                ignore_patterns=patterns if patterns else None,
                resume_download=resume,  # Enable resume capability
                token=token,  # Pass token for gated models
            )
    except Exception as e:
        error_str = str(e).lower()
        # Check for gated model access errors
        if any(x in error_str for x in ["gated", "access", "401", "403", "forbidden", "unauthorized"]):
            raise _gated_access_error(repo_id) from e
        raise

    resolved_path = Path(downloaded_path)
    # A finished download always leaves a marker, or folders without config files would read as partial forever.
    revision = revision or _resolve_head_revision(repo_id, token) or _UNKNOWN_REVISION
    _record_revision(resolved_path, revision)
    _report_final_progress(model_path, expected_bytes, progress_callback)
    return resolved_path


def check_dependency_satisfied(dep: str) -> bool:
    """Check if a dependency requirement is already satisfied.

    Args:
        dep: Dependency spec like "diffusers>=0.36.0" or git URL

    Returns:
        True if requirement is satisfied
    """
    import importlib.metadata

    # Git URLs - extract package name and check if installed
    # We can't check exact version but can check if package exists
    if dep.startswith("git+") or dep.startswith("https://"):
        # Extract package name from git URL
        # e.g., "git+https://github.com/huggingface/diffusers" -> "diffusers"
        url = dep.replace("git+", "").rstrip("/")
        package_name = url.split("/")[-1].replace(".git", "")

        try:
            # Check if package is installed
            importlib.metadata.version(package_name)
            # Package is installed - assume git version is satisfied
            # (User can force reinstall with --force if needed)
            return True
        except importlib.metadata.PackageNotFoundError:
            return False

    try:
        from packaging.requirements import Requirement
        from packaging.version import Version

        req = Requirement(dep)
        try:
            installed_version = Version(importlib.metadata.version(req.name))
            # prereleases=True so dev/pre-release builds (e.g. diffusers
            # "0.38.0.dev0" installed from git main in the Docker image)
            # satisfy a ">=" spec. Without it, packaging excludes
            # pre-releases by default and we'd wrongly attempt a reinstall.
            return req.specifier.contains(installed_version, prereleases=True)
        except importlib.metadata.PackageNotFoundError:
            return False
    except (ImportError, Exception):
        # packaging not available or parse error, assume not satisfied to be safe
        return False


def _clear_dependency_cache():
    """Clear the dependency check cache after installing new packages."""
    try:
        from hftool.utils.deps import _DEPENDENCY_CACHE
        _DEPENDENCY_CACHE.clear()
    except (ImportError, AttributeError):
        pass


def _running_in_pipx_hftool_env() -> bool:
    """Return True when current Python belongs to pipx-managed hftool venv."""
    exe_parts = [part.lower() for part in Path(sys.executable).resolve().parts]
    prefix_parts = [part.lower() for part in Path(sys.prefix).resolve().parts]

    def _looks_like_pipx_hftool(parts: List[str]) -> bool:
        return "pipx" in parts and "venvs" in parts and "hftool" in parts

    return _looks_like_pipx_hftool(exe_parts) or _looks_like_pipx_hftool(prefix_parts)


def install_pip_dependencies(dependencies: List[str], use_pipx: bool = True, force: bool = False) -> bool:
    """Install or upgrade pip dependencies for a model.
    
    Args:
        dependencies: List of pip package specs to install (e.g., "diffusers>=0.36.0")
        use_pipx: If True, try to inject into pipx venv first
        force: If True, install even if already satisfied
    
    Returns:
        True if installation succeeded
    """
    import subprocess
    import shutil
    
    if not dependencies:
        return True
    
    # Filter out already satisfied dependencies
    if not force:
        unsatisfied = [dep for dep in dependencies if not check_dependency_satisfied(dep)]
        if not unsatisfied:
            return True
        dependencies = unsatisfied
    
    click.echo(f"Installing/upgrading dependencies: {', '.join(dependencies)}")
    
    # Try pipx inject first only when this process is running inside pipx's hftool venv.
    # Otherwise pipx may install into a different environment than the active interpreter.
    should_use_pipx = use_pipx and shutil.which("pipx") and _running_in_pipx_hftool_env()

    if should_use_pipx:
        try:
            failed_deps = []
            for dep in dependencies:
                click.echo(f"  Upgrading {dep} via pipx...")
                install_cmd = ["pipx", "runpip", "hftool", "install", "--upgrade", dep]
                # flash-attn needs special handling
                if "flash-attn" in dep:
                    install_cmd.extend(["--no-build-isolation"])

                proc = subprocess.run(install_cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    failed_deps.append(dep)
                    click.echo(f"    Warning: Failed to install {dep}: {proc.stderr}", err=True)
                else:
                    click.echo(f"    Installed {dep}")

            if not failed_deps:
                _clear_dependency_cache()
                return True

            click.echo(
                f"  pipx install failed for: {', '.join(failed_deps)}; falling back to pip",
                err=True,
            )
            dependencies = failed_deps
        except Exception as e:
            click.echo(f"  pipx injection failed: {e}, falling back to pip", err=True)
    elif use_pipx and shutil.which("pipx") and not _running_in_pipx_hftool_env():
        click.echo("  pipx detected but current runtime is not pipx hftool; using pip", err=True)

    # Fall back to regular pip via subprocess (more reliable than pip.main)
    constraints_file = _write_torch_constraints()
    try:
        failed_deps = []
        for dep in dependencies:
            click.echo(f"  Upgrading {dep} via pip...")
            install_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", dep]
            if constraints_file:
                install_cmd.extend(["-c", constraints_file])
            if "flash-attn" in dep:
                install_cmd.append("--no-build-isolation")
            proc = subprocess.run(install_cmd, capture_output=True, text=True)

            # Debian/Ubuntu externally-managed Python (PEP 668): retry explicitly, and keep
            # the flag for every pip command of the fallback below.
            extra_pip_args: list[str] = []
            if (
                proc.returncode != 0
                and "externally-managed-environment" in (proc.stderr or "").lower()
            ):
                click.echo(
                    "    Externally managed Python detected, retrying with --break-system-packages...",
                    err=True,
                )
                extra_pip_args = ["--break-system-packages"]
                proc = subprocess.run(install_cmd + extra_pip_args, capture_output=True, text=True)

            # The final constrained install failed: the package wants a different torch, or
            # pip backtracked into a release that cannot be built here. Install it with
            # --no-deps so PyTorch stays, then add its other sub-dependencies separately.
            if proc.returncode != 0 and constraints_file:
                click.echo(
                    f"    Install failed with PyTorch pinned — installing {dep} "
                    f"without replacing PyTorch...",
                    err=True,
                )
                proc = _install_with_torch_protection(dep, constraints_file, extra_pip_args)

            if proc.returncode != 0:
                failed_deps.append(dep)
                click.echo(f"    Warning: Failed to install {dep}: {proc.stderr}", err=True)
            else:
                click.echo(f"    Installed {dep}")

        if failed_deps:
            click.echo(
                f"  Failed to install required dependencies: {', '.join(failed_deps)}",
                err=True,
            )
            click.echo(
                f"  Please install manually: pip install --upgrade {' '.join(failed_deps)}",
                err=True,
            )
            return False

        # Clear dependency cache so check_dependency re-checks after install
        _clear_dependency_cache()
        return True
    except Exception as e:
        click.echo(f"  pip installation failed: {e}", err=True)
        click.echo(f"  Please install manually: pip install --upgrade {' '.join(dependencies)}")
        return False
    finally:
        if constraints_file:
            try:
                os.remove(constraints_file)
            except OSError:
                pass


_TORCH_FAMILY = ("torch", "torchaudio", "torchvision", "triton")


def _write_torch_constraints() -> Optional[str]:
    """Create a temporary pip constraints file that pins the current PyTorch.

    When installing model dependencies at runtime (e.g., ``chatterbox-tts``),
    pip may try to replace the existing ROCm PyTorch with a CUDA build from
    PyPI.  A constraints file tells pip "these packages must stay at their
    current versions", preventing silent overwrites.

    Returns:
        Path to the temporary constraints file, or None if torch isn't
        installed (nothing to protect).
    """
    import importlib.metadata
    import tempfile

    pins: list[str] = []
    for pkg in ("torch", "torchaudio", "torchvision"):
        try:
            version = importlib.metadata.version(pkg)
            pins.append(f"{pkg}=={version}")
        except importlib.metadata.PackageNotFoundError:
            pass

    if not pins:
        return None

    fd, path = tempfile.mkstemp(prefix="hftool_torch_constraints_", suffix=".txt")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(pins) + "\n")
    return path


def _write_installed_constraints() -> Optional[str]:
    """Create a temporary pip constraints file pinning every installed distribution.

    Used by the torch-safe fallback: a sub-dependency that is missing gets installed under
    these pins, so pip cannot upgrade or downgrade any package that is already present
    (for example to satisfy that sub-dependency's own exact pins). A sub-dependency whose
    pins conflict with an installed package then fails the constrained install and is
    retried with ``--no-deps``. The torch family is always pinned explicitly.

    Each project appears once (canonical name), at the version Python imports
    (``importlib.metadata.version``), even when several copies are on ``sys.path``.

    Returns:
        Path to the temporary constraints file, or None when nothing is installed.
    """
    import importlib.metadata
    import tempfile

    from packaging.utils import canonicalize_name

    pins: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        raw_name = dist.metadata["Name"]
        if not raw_name:
            continue
        name = canonicalize_name(raw_name)
        if name in pins:
            continue
        version = _installed_version(raw_name)
        if version:
            pins[name] = version

    for pkg in _TORCH_FAMILY:
        version = _installed_version(pkg)
        if version:
            pins[pkg] = version

    if not pins:
        return None

    fd, path = tempfile.mkstemp(prefix="hftool_installed_constraints_", suffix=".txt")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(f"{name}=={version}" for name, version in sorted(pins.items())) + "\n")
    return path


def _parse_requirement(req_str: str) -> Optional[tuple[str, str]]:
    """Return ``(name, pip_spec)`` for a requirement that applies to this interpreter.

    ``name`` is the normalized project name and ``pip_spec`` the requirement without its
    environment marker. Returns None when the marker rules the requirement out here
    (another Python version or platform, or an optional extra).
    """
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    try:
        req = Requirement(req_str)
    except InvalidRequirement:
        # Not PEP 508 (for example a bare URL): keep the text before any marker.
        spec = req_str.split(";")[0].strip()
        return (spec.lower(), spec) if spec else None

    if req.marker is not None and not req.marker.evaluate({"extra": ""}):
        return None

    name = canonicalize_name(req.name)
    if req.url:
        return name, f"{req.name} @ {req.url}"
    extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
    return name, f"{req.name}{extras}{req.specifier}"


def _install_with_torch_protection(
    dep: str,
    constraints_file: str,
    extra_pip_args: Optional[list[str]] = None,
) -> subprocess.CompletedProcess:
    """Install a package without letting it replace PyTorch.

    Strategy:
    1. Install the main package with ``--no-deps``
    2. Read its declared dependencies from package metadata
    3. Install missing non-torch dependencies, constrained to every installed package at its
       current version (the new package included), so pip never changes an installed package
       to satisfy a sub-dependency's own pins; a sub-dependency that conflicts with an
       installed pin is retried with ``--no-deps``
    4. If a sub-dependency could not be installed, uninstall the package again so
       the next run retries, and report failure

    Args:
        dep: Package spec to install (e.g., "chatterbox-tts")
        constraints_file: Torch-only constraints file; only used for the sub-dependency
            installs when the all-installed constraints file cannot be written
        extra_pip_args: Flags added to every pip command (e.g. ``--break-system-packages``)

    Returns:
        CompletedProcess from the final install step; non-zero when a
        sub-dependency failed (stderr names the failed specs)
    """
    import importlib.metadata

    extra = list(extra_pip_args or [])

    # Step 1: install main package without any dependencies
    nodeps_cmd = [sys.executable, "-m", "pip", "install", *extra, "--no-deps", dep]
    proc = subprocess.run(nodeps_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return proc

    # Step 2: discover its declared sub-dependencies
    parsed_dep = _parse_requirement(dep)
    pkg_name = parsed_dep[0] if parsed_dep else dep
    try:
        requires = importlib.metadata.requires(pkg_name) or []
    except importlib.metadata.PackageNotFoundError:
        # Package installed but metadata not found — best effort
        return proc

    # Step 3: filter out torch ecosystem packages
    _torch_pkgs = frozenset({
        "torch", "torchaudio", "torchvision", "triton",
        "nvidia-cublas-cu12", "nvidia-cuda-cupti-cu12",
        "nvidia-cuda-nvrtc-cu12", "nvidia-cuda-runtime-cu12",
        "nvidia-cudnn-cu12", "nvidia-cufft-cu12", "nvidia-curand-cu12",
        "nvidia-cusolver-cu12", "nvidia-cusparse-cu12",
        "nvidia-cusparselt-cu12", "nvidia-nccl-cu12",
        "nvidia-nvjitlink-cu12", "nvidia-nvtx-cu12",
    })

    safe_deps: list[str] = []
    for req_str in requires:
        parsed = _parse_requirement(req_str)
        if parsed is None:
            continue
        name, spec = parsed
        if name in _torch_pkgs or name.startswith("nvidia-"):
            continue
        safe_deps.append(spec)

    if not safe_deps:
        return proc

    click.echo(f"    Installing {len(safe_deps)} sub-dependencies (torch protected)...")

    # Written after the --no-deps install so the new package itself is pinned too.
    installed_constraints = _write_installed_constraints()
    try:
        failed = _install_deps_recursive(
            safe_deps, installed_constraints or constraints_file, _torch_pkgs, extra_pip_args=extra
        )
    finally:
        if installed_constraints:
            try:
                os.remove(installed_constraints)
            except OSError:
                pass
    if not failed:
        return proc

    # Without its dependencies the package would count as satisfied and never be retried.
    click.echo(
        f"    Warning: could not install: {', '.join(failed)}. Removing {pkg_name} so the next run retries.",
        err=True,
    )
    uninstall_cmd = [sys.executable, "-m", "pip", "uninstall", "-y", *extra, pkg_name]
    subprocess.run(uninstall_cmd, capture_output=True, text=True)
    return subprocess.CompletedProcess(
        nodeps_cmd, 1, stdout="", stderr=f"Could not install dependencies of {pkg_name}: {', '.join(failed)}"
    )


def _installed_version(name: str) -> Optional[str]:
    """Return the installed version of *name*, or None when its metadata is absent."""
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _applicable_requirements(requires: list[str], protected_pkgs: frozenset) -> list[tuple[str, str]]:
    """Return ``(name, spec)`` for requirements that apply here and are not torch-protected."""
    applicable: list[tuple[str, str]] = []
    for req_str in requires:
        parsed = _parse_requirement(req_str)
        if parsed is None:
            continue
        name, spec = parsed
        if name in protected_pkgs or name.startswith("nvidia-"):
            continue
        applicable.append((name, spec))
    return applicable


def _ensure_requirement(
    name: str,
    spec: str,
    constraints_file: str,
    extra: list[str],
    reported_kept: set[str],
    failed: list[str],
) -> bool:
    """Make sure one requirement is present; return True when its own requirements should be walked.

    An installed package is kept as is (replacing packages other models rely on with one
    package's exact pins would break them). A missing one is installed under the constraints
    file (every installed package pinned, so none can change) first; when its own pins
    conflict with an installed package that fails, and it is retried with ``--no-deps``.
    When both fail the spec is added to *failed*, but a partial install (metadata left behind) is still walked.
    """
    installed_version = _installed_version(name)
    if installed_version is not None:
        if name not in reported_kept and not check_dependency_satisfied(spec):
            reported_kept.add(name)
            click.echo(f"    Keeping installed {name} {installed_version} (requested: {spec})", err=True)
        return True

    constrained_cmd = [sys.executable, "-m", "pip", "install", *extra, "-c", constraints_file, spec]
    if subprocess.run(constrained_cmd, capture_output=True, text=True).returncode == 0:
        return True

    retry_cmd = [sys.executable, "-m", "pip", "install", *extra, "--no-deps", spec]
    if subprocess.run(retry_cmd, capture_output=True, text=True).returncode == 0:
        return True

    failed.append(spec)
    return _installed_version(name) is not None


def _install_deps_recursive(
    deps: list[str],
    constraints_file: str,
    protected_pkgs: frozenset,
    extra_pip_args: Optional[list[str]] = None,
    max_packages: int = 1000,
) -> list[str]:
    """Install *deps* and walk their whole requirement tree.

    Each distinct package (keyed by canonical project name) is visited once, so cycles
    terminate. For every applicable requirement (marker true, not torch-protected):

    1. Installed: keep it (noting a version outside the request) and walk its requirements.
    2. Missing: try ``pip install spec -c constraints`` (the constraints pin installed
       packages, so a conflict with one fails this attempt instead of changing it), then
       ``pip install --no-deps spec``; on success walk its requirements.
    3. Both attempts failed: record the spec as failed; if the package left metadata behind
       (a partial install, for example a console script that could not be written), still
       walk its requirements so their missing packages are found too.

    Args:
        max_packages: Safety cap on distinct packages visited; specs still unvisited when
            it is reached are reported as failed.

    Returns:
        Specs that could not be installed, plus specs left unvisited at the cap.
        Empty when everything that was needed is present.
    """
    import importlib.metadata
    from collections import deque

    extra = list(extra_pip_args or [])
    queue = deque(_applicable_requirements(deps, protected_pkgs))
    visited: set[str] = set()
    failed: list[str] = []
    reported_kept: set[str] = set()

    while queue:
        name, spec = queue.popleft()
        if name in visited:
            continue
        if len(visited) >= max_packages:
            unvisited = [spec] + [s for n, s in queue if n not in visited]
            failed.extend(s for s in dict.fromkeys(unvisited) if s not in failed)
            break
        visited.add(name)

        if not _ensure_requirement(name, spec, constraints_file, extra, reported_kept, failed):
            continue
        try:
            children = importlib.metadata.requires(name) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        queue.extend(_applicable_requirements(children, protected_pkgs))

    return failed


def get_model_file_path(repo_id: str, filename: str) -> Path:
    """Return a safe local path for one repository file."""
    relative_path = Path(filename)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Unsafe model filename: {filename}")
    return get_model_path(repo_id) / relative_path


def get_model_file_status(
    repo_id: str,
    filename: str,
    revision: Optional[str] = None,
) -> str:
    """Return download status for one exact adapter or profile file."""
    file_path = get_model_file_path(repo_id, filename)
    if (
        file_path.is_file()
        and file_path.stat().st_size > 0
        and _revision_matches(get_model_path(repo_id), revision)
    ):
        return "downloaded"
    if file_path.exists() or file_path.parent.exists():
        return "partial"
    return "not downloaded"


def get_model_download_status(model_info) -> str:
    """Return one status for a base model and any exact profile adapter."""
    base_status = get_download_status(model_info.repo_id, model_info.revision)
    if model_info.adapter is None:
        return base_status

    adapter_status = get_model_file_status(
        model_info.adapter.repo_id,
        model_info.adapter.weight_name,
        model_info.adapter.revision,
    )
    if base_status == "downloaded" and adapter_status == "downloaded":
        return "downloaded"
    if base_status == "not downloaded" and adapter_status == "not downloaded":
        return "not downloaded"
    return "partial"


def download_model_file_with_progress(
    repo_id: str,
    filename: str,
    size_gb: float,
    revision: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Download one exact repository file without fetching sibling checkpoints."""
    destination = get_model_file_path(repo_id, filename)
    if not force and get_model_file_status(repo_id, filename, revision) == "downloaded":
        click.echo(f"Model file already downloaded: {repo_id}/{filename}")
        return destination

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError(
            "huggingface_hub is required for downloading model adapters. "
            "Install with: pip install huggingface_hub"
        ) from error

    destination.parent.mkdir(parents=True, exist_ok=True)
    click.echo(f"Downloading profile file: {repo_id}/{filename}")
    click.echo(f"Size: ~{size_gb:.2f} GB")
    try:
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(get_model_path(repo_id)),
            force_download=force,
            token=get_hf_token(),
        )
    except Exception as error:
        error_text = str(error).lower()
        if any(code in error_text for code in ("401", "403", "gated", "forbidden")):
            raise RuntimeError(
                f"Access denied to profile file {repo_id}/{filename}. "
                "Accept its license and authenticate with `hf auth login` or set `HF_TOKEN`."
            ) from error
        raise
    resolved_path = Path(downloaded_path)
    _record_revision(get_model_path(repo_id), revision)
    return resolved_path


def ensure_model_file_available(
    repo_id: str,
    filename: str,
    size_gb: float,
    task_name: str,
    model_name: str,
    auto_download: bool = False,
    revision: Optional[str] = None,
) -> Path:
    """Ensure one exact profile file exists, prompting before a large download."""
    if get_model_file_status(repo_id, filename, revision) == "downloaded":
        return get_model_file_path(repo_id, filename)

    auto_download = _configured_auto_download(auto_download)

    if not auto_download:
        _require_terminal_for_download(task_name, model_name)
        click.echo("")
        click.echo(f"Profile adapter not found: {model_name}")
        click.echo(f"  Repo: {repo_id}")
        click.echo(f"  File: {filename}")
        click.echo(f"  Size: ~{size_gb:.2f} GB")
        if not click.confirm("Download this adapter now?", default=True):
            raise RuntimeError(
                f"Adapter download cancelled. Run 'hftool download -t {task_name} "
                f"-m {model_name}' before generation."
            )

    return download_model_file_with_progress(
        repo_id=repo_id,
        filename=filename,
        size_gb=size_gb,
        revision=revision,
    )


def _download_quietly(fetch, repo_id: str, revision: Optional[str], force: bool, size_gb: float, callback) -> Path:
    """Download with byte-count progress reported to ``callback`` and nothing printed (used by the TUI)."""
    if not force and is_model_downloaded(repo_id, revision):
        return get_model_path(repo_id)
    return fetch(progress_callback=callback, expected_bytes=int(size_gb * 1024 ** 3))


def download_model_with_progress(
    repo_id: str,
    size_gb: float,
    revision: Optional[str] = None,
    ignore_patterns: Optional[List[str]] = None,
    force: bool = False,
    resume: bool = True,
    pip_dependencies: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download a model with progress display.
    
    Args:
        repo_id: HuggingFace repository ID
        size_gb: Approximate size in GB (for display)
        revision: Specific revision/commit to download
        ignore_patterns: File patterns to exclude
        force: Re-download even if already exists
        resume: Resume partial downloads (default: True)
        pip_dependencies: Additional pip packages to install
        progress_callback: If given, report (current_bytes, total_bytes) to it
            and skip all console output (used by the TUI)
    
    Returns:
        Path to downloaded model
    """
    # Install pip dependencies first (before download)
    if pip_dependencies:
        if not install_pip_dependencies(pip_dependencies):
            raise RuntimeError(
                f"Failed to install required dependencies for {repo_id}: {', '.join(pip_dependencies)}"
            )

    fetch = functools.partial(
        download_model, repo_id=repo_id, revision=revision, ignore_patterns=ignore_patterns, force=force, resume=resume
    )
    if progress_callback is not None:
        return _download_quietly(fetch, repo_id, revision, force, size_gb, progress_callback)

    # Check if already downloaded
    if not force and is_model_downloaded(repo_id, revision):
        click.echo(f"Model already downloaded: {repo_id}")
        return get_model_path(repo_id)
    
    model_path = get_model_path(repo_id)
    
    # Check if resuming partial download
    status = get_download_status(repo_id, revision)
    if status == "partial" and resume:
        click.echo(f"Resuming download: {repo_id}")
    else:
        click.echo(f"Downloading: {repo_id}")
    
    click.echo(f"Size: ~{size_gb:.1f} GB")
    click.echo(f"Location: {model_path}")
    click.echo("")
    
    try:
        # Try to use rich for better progress display
        try:
            from rich.progress import (
                BarColumn, DownloadColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn,
            )
            from rich.console import Console
            
            console = Console()
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"Downloading {repo_id}...", total=None)
                
                path = fetch()
                
                progress.update(task, completed=True)
            
            click.echo(f"\nDownload complete: {path}")
            return path
            
        except ImportError:
            # Fall back to simple progress
            if status == "partial" and resume:
                click.echo("Resuming download (this may take a while)...")
            else:
                click.echo("Downloading (this may take a while)...")
            
            path = fetch()
            click.echo(f"Download complete: {path}")
            return path
            
    except KeyboardInterrupt:
        click.echo("\nDownload cancelled.", err=True)
        raise
    except Exception as e:
        click.echo(f"\nDownload failed: {e}", err=True)
        raise


def prompt_download(
    repo_id: str,
    size_gb: float,
    task_name: str,
    model_name: str,
    pip_dependencies: Optional[List[str]] = None,
    gated: bool = False,
    revision: Optional[str] = None,
    ignore_patterns: Optional[List[str]] = None,
) -> Optional[Path]:
    """Prompt user to download a model interactively.

    Args:
        repo_id: HuggingFace repository ID
        size_gb: Approximate size in GB
        task_name: Task name for display
        model_name: Model name for display
        pip_dependencies: Additional pip packages to install
        gated: Whether the model requires license acceptance and HF token

    Returns:
        Path to downloaded model, or None if user cancelled
    """
    click.echo("")
    click.echo("=" * 60)
    click.echo(f"Model not found: {model_name}")
    click.echo("=" * 60)
    click.echo("")
    click.echo(f"  Task:     {task_name}")
    click.echo(f"  Model:    {model_name}")
    click.echo(f"  Repo:     {repo_id}")
    click.echo(f"  Size:     ~{size_gb:.1f} GB")
    click.echo(f"  Location: {get_model_path(repo_id)}")
    if pip_dependencies:
        click.echo(f"  Requires: {', '.join(pip_dependencies)}")

    # Show gated model warning and check for token
    if gated:
        click.echo("")
        click.echo(click.style("  ⚠ GATED MODEL - Requires authentication", fg="yellow"))

        token = get_hf_token()
        if token:
            click.echo(click.style("  ✓ HuggingFace token found", fg="green"))
        else:
            click.echo(click.style("  ✗ No HuggingFace token found", fg="red"))
            click.echo("")
            click.echo("  This model requires:")
            click.echo(f"    1. Accept license at: https://huggingface.co/{repo_id}")
            click.echo("    2. Login with: hf auth login")
            click.echo("       Or set: export HF_TOKEN=your_token_here")
            click.echo("")

            if not click.confirm("Continue anyway?", default=False):
                click.echo("")
                click.echo("To authenticate:")
                click.echo("  1. Create a token at https://huggingface.co/settings/tokens")
                click.echo("  2. Run: hf auth login")
                click.echo(f"  3. Then retry: hftool download -t {task_name}")
                return None

    click.echo("")

    try:
        if click.confirm("Download this model now?", default=True):
            return download_model_with_progress(
                repo_id=repo_id,
                size_gb=size_gb,
                revision=revision,
                ignore_patterns=ignore_patterns,
                pip_dependencies=pip_dependencies,
            )
        else:
            click.echo("")
            click.echo("Download cancelled. To download manually, run:")
            click.echo(f"  hftool download -t {task_name}")
            click.echo("")
            click.echo("Or set HFTOOL_MODELS_DIR to use a custom location.")
            return None
    except KeyboardInterrupt:
        click.echo("\n\nDownload cancelled.")
        return None


_FULL_SCREEN_UI_ACTIVE = False


def set_full_screen_ui_active(active: bool) -> None:
    """Record that a full-screen UI owns the terminal, so console prompts cannot be answered."""
    global _FULL_SCREEN_UI_ACTIVE
    _FULL_SCREEN_UI_ACTIVE = active


def _can_prompt() -> bool:
    """A download question can only be answered on a terminal that no full-screen UI owns."""
    if _FULL_SCREEN_UI_ACTIVE:
        return False
    try:
        stdin = sys.stdin
        return stdin is not None and stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _require_terminal_for_download(task_name: str, model_name: str) -> None:
    """Raise a clear error instead of prompting when stdin is not a terminal."""
    if _can_prompt():
        return
    from hftool.utils.errors import HFToolError

    raise HFToolError(
        f"{model_name} is not downloaded, and the download cannot be confirmed here (no interactive terminal). "
        f"Set HFTOOL_AUTO_DOWNLOAD=1 to download without asking, or download it first with "
        f"'hftool download -t {task_name} -m <model>' or the TUI Models screen.",
        suggestion=(
            "Set HFTOOL_AUTO_DOWNLOAD=1 (or auto_download = true in the user config), "
            f"or run: hftool download -t {task_name} -m <model>"
        ),
    )


def _configured_auto_download(auto_download: bool) -> bool:
    """Environment first, then the user config's ``[defaults] auto_download``, else the argument.

    user_only: a project config must not switch off the download confirmation.
    """
    from hftool.core.config import Config

    configured = Config.get().get_value("auto_download", default=None, user_only=True)
    return configured if isinstance(configured, bool) else auto_download


def ensure_model_available(
    repo_id: str,
    size_gb: float,
    task_name: str,
    model_name: str,
    auto_download: bool = False,
    pip_dependencies: Optional[List[str]] = None,
    gated: bool = False,
    revision: Optional[str] = None,
    ignore_patterns: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Ensure a model is available, prompting to download if needed.

    Args:
        repo_id: HuggingFace repository ID
        size_gb: Approximate size in GB
        task_name: Task name for display
        model_name: Model name for display
        auto_download: If True, download without prompting
        pip_dependencies: Additional pip packages to install
        gated: Whether the model requires license acceptance and HF token

    Returns:
        Path to model

    Raises:
        SystemExit: If model not available and user cancelled download
        HFToolError: If the model is missing, auto-download is off and there is no terminal to ask on
    """
    # Check if already downloaded
    if is_model_downloaded(repo_id, revision):
        # Still need to install pip dependencies even if model is downloaded
        if pip_dependencies:
            if not install_pip_dependencies(pip_dependencies):
                raise RuntimeError(
                    f"Failed to install required dependencies for {model_name}: "
                    f"{', '.join(pip_dependencies)}"
                )
        return get_model_path(repo_id)

    auto_download = _configured_auto_download(auto_download)

    # For gated models with auto-download, check for token first
    if auto_download and gated:
        token = get_hf_token()
        if not token:
            click.echo(click.style("Warning: Gated model requires HuggingFace authentication.", fg="yellow"))
            click.echo("  Run: hf auth login")
            click.echo("  Or set: export HF_TOKEN=your_token_here")
            click.echo(f"  Accept license at: https://huggingface.co/{repo_id}")
            click.echo("")

    if auto_download:
        return download_model_with_progress(
            repo_id=repo_id,
            size_gb=size_gb,
            revision=revision,
            ignore_patterns=ignore_patterns,
            pip_dependencies=pip_dependencies,
            progress_callback=progress_callback,
        )

    _require_terminal_for_download(task_name, model_name)

    # Interactive prompt
    result = prompt_download(
        repo_id=repo_id,
        size_gb=size_gb,
        task_name=task_name,
        model_name=model_name,
        pip_dependencies=pip_dependencies,
        gated=gated,
        revision=revision,
        ignore_patterns=ignore_patterns,
    )

    if result is None:
        # User cancelled - provide helpful instructions
        click.echo("")
        click.echo("To use this task, you need to download the model first.")
        click.echo("")
        click.echo("Options:")
        click.echo(f"  1. Run: hftool download -t {task_name}")
        click.echo("  2. Set HFTOOL_AUTO_DOWNLOAD=1 to auto-download")
        click.echo("  3. Use a custom model path with -m /path/to/model")
        if gated:
            click.echo("")
            click.echo("For gated models, also ensure you have:")
            click.echo(f"  - Accepted the license at https://huggingface.co/{repo_id}")
            click.echo("  - Run: hf auth login")
        click.echo("")
        sys.exit(1)

    return result


def delete_model(repo_id: str) -> bool:
    """Delete a downloaded model.
    
    Args:
        repo_id: HuggingFace repository ID
    
    Returns:
        True if model was deleted, False if not found
    """
    import shutil
    
    model_path = get_model_path(repo_id)
    
    if not model_path.exists():
        return False
    
    shutil.rmtree(model_path)
    return True


def list_downloaded_models() -> List[str]:
    """List all downloaded models.
    
    Returns:
        List of repo_ids for downloaded models
    """
    models_dir = get_models_dir()
    
    if not models_dir.exists():
        return []
    
    models = []
    for path in models_dir.iterdir():
        if path.is_dir():
            # Convert path-safe name back to repo_id
            repo_id = path.name.replace("--", "/")
            if is_model_downloaded(repo_id):
                models.append(repo_id)
    
    return sorted(models)


def get_models_disk_usage() -> dict:
    """Get disk usage information for downloaded models.
    
    Returns:
        Dictionary with 'total_bytes', 'total_str', and 'models' (list of dicts)
    """
    models_dir = get_models_dir()
    
    if not models_dir.exists():
        return {"total_bytes": 0, "total_str": "0 B", "models": []}
    
    def get_dir_size(path: Path) -> int:
        total = 0
        try:
            for entry in path.rglob("*"):
                if entry.is_file():
                    total += entry.stat().st_size
        except OSError:
            pass
        return total
    
    def format_size(size_bytes: int) -> str:
        size = float(size_bytes)
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size = size / 1024
        return f"{size:.1f} PB"
    
    models = []
    total_bytes = 0
    
    for path in models_dir.iterdir():
        if path.is_dir():
            repo_id = path.name.replace("--", "/")
            size = get_dir_size(path)
            total_bytes += size
            models.append({
                "repo_id": repo_id,
                "path": str(path),
                "size_bytes": size,
                "size_str": format_size(size),
            })
    
    return {
        "total_bytes": total_bytes,
        "total_str": format_size(total_bytes),
        "models": sorted(models, key=lambda x: x["size_bytes"], reverse=True),
    }
