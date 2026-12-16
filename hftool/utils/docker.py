"""Docker integration for hftool.

Provides seamless container-based execution with automatic hardware detection
and first-run setup experience.
"""

import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from hftool.utils.docker_launch import run_command_prefix, run_container, wants_tty
from hftool.utils.placement_env import (
    PLANNED_MULTI_GPU_ENV,
    is_cpu_offload_disabled,
    is_cpu_offload_requested,
    is_multi_gpu_disabled,
    is_multi_gpu_value,
    is_valid_cpu_offload_setting,
    is_valid_multi_gpu_setting,
)

# Exit code the in-container TUI returns to ask the host launcher to update the image.
IMAGE_UPDATE_EXIT_CODE = 75


class GPUPlatform(Enum):
    """Supported GPU platforms."""
    ROCM = "rocm"
    CUDA = "cuda"
    MPS = "mps"  # Apple Silicon - native only, no Docker
    CPU = "cpu"


@dataclass
class HardwareInfo:
    """Detected hardware information."""
    platform: GPUPlatform
    gpu_name: Optional[str]
    gpu_available: bool
    docker_available: bool
    docker_compose_available: bool
    image_available: bool
    recommended_image: str

    @property
    def can_use_docker(self) -> bool:
        """Check if Docker execution is possible."""
        # MPS (Apple Silicon) doesn't work well with Docker for GPU
        return self.docker_available and self.platform != GPUPlatform.MPS


@dataclass
class GPUInfo:
    """Information about a detected GPU."""
    index: int
    name: str
    render_device: str  # e.g., /dev/dri/renderD128
    card_device: str  # e.g., /dev/dri/card0
    vram_gb: Optional[float] = None
    free_vram_gb: Optional[float] = None
    is_display_gpu: bool = False
    pci_bus: Optional[str] = None

    @property
    def live_free_vram_gb(self) -> float:
        """Return live free VRAM when available, otherwise total VRAM."""
        if self.free_vram_gb is not None:
            return self.free_vram_gb
        return self.vram_gb or 0.0

    @property
    def is_integrated(self) -> bool:
        """True for an APU/iGPU whose dedicated VRAM is only a small system-RAM carve-out."""
        return self.vram_gb is not None and self.vram_gb < _gpu_policy()["integrated_max_vram_gb"]


def _gpu_policy() -> Dict[str, float]:
    """GPU placement policy from the packaged catalog's runtime defaults."""
    defaults = {
        "safety_reserve_gb": 2.0,
        "display_penalty_gb": 4.0,
        "integrated_max_vram_gb": 2.0,
    }
    try:
        from hftool.core.models import get_catalog_runtime_config

        configured = get_catalog_runtime_config("gpu_selection")
    except (ImportError, ValueError):  # missing or malformed catalog: built-in defaults
        return defaults
    return {key: float(configured.get(key, value)) for key, value in defaults.items()}


def list_amd_gpus(include_integrated: bool = False) -> List[GPUInfo]:
    """Detect AMD GPUs and their render device paths.

    Uses /sys/class/drm to enumerate GPUs and map them to /dev/dri/renderD* devices.
    The mapping is done by matching PCI device paths between card* and renderD* entries.

    Args:
        include_integrated: Also return integrated GPUs when a discrete GPU exists.
            They are skipped by default: their shared memory looks large to PyTorch,
            but they are far slower than a discrete card and often unsupported by ROCm.

    Returns:
        List of GPUInfo for each detected AMD GPU
    """
    gpus = []
    drm_path = Path("/sys/class/drm")

    if not drm_path.exists():
        return gpus

    # Build a map of PCI device path -> renderD* device
    render_devices_map = {}
    for entry in drm_path.iterdir():
        if entry.name.startswith("renderD"):
            try:
                pci_path = (entry / "device").resolve()
                render_devices_map[str(pci_path)] = f"/dev/dri/{entry.name}"
            except Exception:
                continue

    # Find all card* entries (not renderD* or card*-connectors)
    card_entries = sorted([
        d for d in drm_path.iterdir()
        if d.name.startswith("card") and d.name[4:].isdigit()
    ], key=lambda x: int(x.name[4:]))

    gpu_index = 0  # Assign sequential indices for user-facing selection
    for card_dir in card_entries:
        device_path = card_dir / "device"
        vendor_path = device_path / "vendor"

        # Check if this is an AMD device (vendor 0x1002)
        if not vendor_path.exists():
            continue

        try:
            vendor = vendor_path.read_text().strip()
            if vendor != "0x1002":
                continue
        except Exception:
            continue

        card_device = f"/dev/dri/{card_dir.name}"

        # Find the corresponding renderD* device by matching PCI device path
        try:
            pci_path = str(device_path.resolve())
            render_device = render_devices_map.get(pci_path)
        except Exception:
            render_device = None

        # Verify the render device exists
        if not render_device or not os.path.exists(render_device):
            continue

        # Try to get GPU name
        gpu_name = f"AMD GPU {gpu_index}"
        try:
            # Try rocm-smi first for better names (use gpu_index as rocm-smi device number)
            result = subprocess.run(
                ["rocm-smi", "-d", str(gpu_index), "--showproductname"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    if "Card series" in line:
                        parts = line.split(":")
                        if len(parts) >= 2:
                            gpu_name = parts[-1].strip()
                            break
        except (OSError, subprocess.TimeoutExpired):
            # Fallback: try to read from uevent
            try:
                uevent_path = device_path / "uevent"
                if uevent_path.exists():
                    uevent = uevent_path.read_text()
                    for line in uevent.splitlines():
                        if line.startswith("PCI_ID="):
                            pci_id = line.split("=")[1]
                            gpu_name = f"AMD GPU ({pci_id})"
                            break
            except Exception:
                pass

        # Read total and live-used VRAM from amdgpu sysfs. Unlike process-local
        # allocator counters, this accounts for desktop and gaming pressure.
        vram_gb = None
        free_vram_gb = None
        try:
            total_path = device_path / "mem_info_vram_total"
            used_path = device_path / "mem_info_vram_used"
            if total_path.exists():
                total_bytes = int(total_path.read_text().strip())
                vram_gb = round(total_bytes / (1024**3), 1)
                if used_path.exists():
                    used_bytes = int(used_path.read_text().strip())
                    free_vram_gb = round(max(0, total_bytes - used_bytes) / (1024**3), 1)
        except Exception:
            pass

        try:
            pci_bus = device_path.resolve().name
        except Exception:
            pci_bus = None

        # Check if this GPU is being used for display
        # A GPU driving a display typically has active connectors
        is_display = False
        try:
            for entry in card_dir.iterdir():
                if entry.name.startswith(card_dir.name + "-"):
                    # This is a connector (e.g., card0-DP-1)
                    status_path = entry / "status"
                    if status_path.exists():
                        status = status_path.read_text().strip()
                        if status == "connected":
                            is_display = True
                            break
        except Exception:
            pass

        gpus.append(GPUInfo(
            index=gpu_index,
            name=gpu_name,
            render_device=render_device,
            card_device=card_device,
            vram_gb=vram_gb,
            free_vram_gb=free_vram_gb,
            is_display_gpu=is_display,
            pci_bus=pci_bus,
        ))
        gpu_index += 1

    if not include_integrated and any(not gpu.is_integrated for gpu in gpus):
        gpus = [gpu for gpu in gpus if not gpu.is_integrated]
    return gpus


# Cache GPU list for repeated lookups
_cached_gpu_list: Optional[List[GPUInfo]] = None


def get_render_devices_for_gpus(gpu_indices: List[int]) -> List[str]:
    """Get the /dev/dri/renderD* paths for specific GPU indices.

    Args:
        gpu_indices: List of GPU indices (0, 1, 2, etc. as shown in interactive selection)

    Returns:
        List of render device paths (e.g., ["/dev/dri/renderD128", "/dev/dri/renderD129"])
    """
    global _cached_gpu_list
    if _cached_gpu_list is None:
        _cached_gpu_list = list_amd_gpus()

    # Build index-to-render-device map
    gpu_map = {gpu.index: gpu.render_device for gpu in _cached_gpu_list}

    devices = []
    for idx in gpu_indices:
        if idx in gpu_map:
            devices.append(gpu_map[idx])
    return devices


def detect_rocm_gpu() -> Tuple[bool, Optional[str]]:
    """Detect AMD ROCm GPU without importing torch.

    Returns:
        Tuple of (gpu_found, gpu_name)
    """
    # Check if /dev/kfd exists (ROCm compute interface)
    if not os.path.exists("/dev/kfd"):
        return False, None

    # Try to get GPU name from rocm-smi
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            # Parse output for GPU name
            for line in result.stdout.splitlines():
                if "Card series" in line or "GPU" in line:
                    parts = line.split(":")
                    if len(parts) >= 2:
                        return True, parts[-1].strip()
            # If we found /dev/kfd but can't parse name
            return True, "AMD GPU (unknown model)"
    except (OSError, subprocess.TimeoutExpired):
        pass

    # Fallback: check /sys for AMD GPU
    try:
        drm_path = Path("/sys/class/drm")
        if drm_path.exists():
            for card in drm_path.iterdir():
                device_path = card / "device" / "vendor"
                if device_path.exists():
                    vendor = device_path.read_text().strip()
                    if vendor == "0x1002":  # AMD vendor ID
                        # Try to get name from uevent
                        uevent_path = card / "device" / "uevent"
                        if uevent_path.exists():
                            uevent = uevent_path.read_text()
                            for line in uevent.splitlines():
                                if line.startswith("PCI_ID="):
                                    return True, f"AMD GPU ({line.split('=')[1]})"
                        return True, "AMD GPU"
    except Exception:
        pass

    # /dev/kfd exists but couldn't identify GPU
    return os.path.exists("/dev/kfd"), "AMD GPU (ROCm device detected)"


def detect_nvidia_gpu() -> Tuple[bool, Optional[str]]:
    """Detect NVIDIA GPU without importing torch.

    Returns:
        Tuple of (gpu_found, gpu_name)
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            gpu_name = result.stdout.strip().split("\n")[0]
            return True, gpu_name
    except (OSError, subprocess.TimeoutExpired):
        pass

    return False, None


def detect_apple_silicon() -> Tuple[bool, Optional[str]]:
    """Detect Apple Silicon Mac.

    Returns:
        Tuple of (is_apple_silicon, chip_name)
    """
    if sys.platform != "darwin":
        return False, None

    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            chip = result.stdout.strip()
            if "Apple" in chip:
                return True, chip
    except (OSError, subprocess.TimeoutExpired):
        pass

    return False, None


def check_docker() -> Tuple[bool, bool]:
    """Check if Docker and Docker Compose are available.

    Returns:
        Tuple of (docker_available, compose_available)
    """
    docker_ok = shutil.which("docker") is not None
    compose_ok = False

    if docker_ok:
        # Check if docker compose (v2) is available
        try:
            result = subprocess.run(
                ["docker", "compose", "version"],
                capture_output=True,
                timeout=5,
            )
            compose_ok = result.returncode == 0
        except (subprocess.TimeoutExpired, Exception):
            pass

    return docker_ok, compose_ok


def check_image_available(image_name: str) -> bool:
    """Check if a Docker image is available locally.

    Args:
        image_name: Docker image name (e.g., a local tag or registry reference)

    Returns:
        True if image exists locally
    """
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", image_name],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


def get_image_version_label(image_name: str) -> Optional[str]:
    """Return the ``org.opencontainers.image.version`` label for a local image, if set."""
    try:
        result = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                '{{index .Config.Labels "org.opencontainers.image.version"}}',
                image_name,
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            label = result.stdout.strip()
            if label and label != "<no value>":
                return label
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class ImageChoice:
    """The Docker image to use and where the choice came from."""

    name: str
    source: str  # "override" | "registry" | "local"


def _docker_setting(key: str) -> str:
    from hftool.core.config import get_runtime_setting

    # user_only: a project-level config must not be able to pick the image we run.
    value = get_runtime_setting("docker", key, user_only=True)
    return str(value).strip() if value else ""


def get_local_image_name(platform: GPUPlatform) -> str:
    """Tag of the image built from a source checkout."""
    return _docker_setting("local_image_template").format(platform=platform.value)


def get_registry_image_name(platform: GPUPlatform) -> str:
    """Registry reference (image:tag) of the published image for this version."""
    from hftool import __version__

    tag = _docker_setting("registry_tag_template").format(
        platform=platform.value, version=__version__
    )
    return f"{_docker_setting('registry_image')}:{tag}"


def has_source_checkout() -> bool:
    """True when the docker/ build files sit next to the package (a source checkout)."""
    docker_dir = Path(__file__).parent.parent.parent / "docker"
    return docker_dir.is_dir() and any(docker_dir.glob("Dockerfile.*"))


def is_platform_published(platform: GPUPlatform) -> bool:
    """True when the catalog lists a published registry image for this platform."""
    from hftool.core.models import get_catalog_runtime_config

    published = get_catalog_runtime_config("docker").get("published_platforms") or []
    return platform.value in published


_is_published = is_platform_published


def resolve_image(platform: GPUPlatform) -> ImageChoice:
    """Pick the image: explicit override, else registry or local per ``image_source``."""
    override = _docker_setting("image")
    if override:
        return ImageChoice(override, "override")

    source = _docker_setting("image_source").lower() or "auto"
    if source == "auto":
        source = "local" if has_source_checkout() or not _is_published(platform) else "registry"
    if source == "local":
        return ImageChoice(get_local_image_name(platform), "local")
    return ImageChoice(get_registry_image_name(platform), "registry")


def detect_hardware() -> HardwareInfo:
    """Detect available hardware and Docker setup.

    Returns:
        HardwareInfo with detected configuration
    """
    docker_ok, compose_ok = check_docker()

    # Check for ROCm first (AMD-first priority)
    rocm_found, rocm_name = detect_rocm_gpu()
    if rocm_found:
        image = resolve_image(GPUPlatform.ROCM).name
        return HardwareInfo(
            platform=GPUPlatform.ROCM,
            gpu_name=rocm_name,
            gpu_available=True,
            docker_available=docker_ok,
            docker_compose_available=compose_ok,
            image_available=check_image_available(image) if docker_ok else False,
            recommended_image=image,
        )

    # Check for NVIDIA
    nvidia_found, nvidia_name = detect_nvidia_gpu()
    if nvidia_found:
        image = resolve_image(GPUPlatform.CUDA).name
        return HardwareInfo(
            platform=GPUPlatform.CUDA,
            gpu_name=nvidia_name,
            gpu_available=True,
            docker_available=docker_ok,
            docker_compose_available=compose_ok,
            image_available=check_image_available(image) if docker_ok else False,
            recommended_image=image,
        )

    # Check for Apple Silicon
    apple_found, apple_name = detect_apple_silicon()
    if apple_found:
        return HardwareInfo(
            platform=GPUPlatform.MPS,
            gpu_name=apple_name,
            gpu_available=True,
            docker_available=docker_ok,
            docker_compose_available=compose_ok,
            image_available=False,  # No Docker for MPS
            recommended_image="",  # Native only
        )

    # CPU fallback
    image = resolve_image(GPUPlatform.CPU).name
    return HardwareInfo(
        platform=GPUPlatform.CPU,
        gpu_name=None,
        gpu_available=False,
        docker_available=docker_ok,
        docker_compose_available=compose_ok,
        image_available=check_image_available(image) if docker_ok else False,
        recommended_image=image,
    )


def translate_output_path_for_docker(
    output_path: str,
    user_home: str,
) -> Tuple[str, Optional[str], str]:
    """Translate a host output path to a container path, with mount info.

    Handles:
    - ~/path -> /output/path (mounts ~/path's parent)
    - /absolute/path -> /output/filename (mounts parent directory)
    - relative/path -> /workspace/relative/path (uses existing mount)

    Args:
        output_path: Path specified by user (may contain ~)
        user_home: User's home directory on host

    Returns:
        Tuple of (container_path, volume_mount_string_or_None, host_path)
    """
    # Expand ~ to actual home path
    expanded_path = os.path.expanduser(output_path)

    # Get parent directory and filename
    parent_dir = os.path.dirname(os.path.abspath(expanded_path))
    filename = os.path.basename(expanded_path)

    # Check if path is under home directory
    if expanded_path.startswith(user_home):
        # Path is under home - mount output directory as read-write
        # Container path: /output/<filename>
        container_path = f"/output/{filename}"
        volume_mount = f"{parent_dir}:/output"
        return container_path, volume_mount, expanded_path

    # Check if path is absolute (outside home and cwd)
    if os.path.isabs(expanded_path):
        # Absolute path - mount parent directory
        container_path = f"/output/{filename}"
        volume_mount = f"{parent_dir}:/output"
        return container_path, volume_mount, expanded_path

    # Relative path - will be relative to /workspace in container
    container_path = f"/workspace/{output_path}"
    return container_path, None, os.path.join(os.getcwd(), output_path)


def process_docker_args(
    args: List[str],
    user_home: str,
) -> Tuple[List[str], Optional[str], Optional[str]]:
    """Process hftool args to handle output paths for Docker.

    Finds -o/--output-file arguments, translates paths for container,
    and returns mount information.

    Args:
        args: Original hftool arguments
        user_home: User's home directory on host

    Returns:
        Tuple of (modified_args, volume_mount_or_None, host_output_path_or_None)
    """
    new_args = list(args)
    volume_mount = None
    host_output_path = None

    for i, arg in enumerate(new_args):
        if arg in ("-o", "--output-file") and i + 1 < len(new_args):
            output_path = new_args[i + 1]
            container_path, volume_mount, host_output_path = translate_output_path_for_docker(
                output_path, user_home
            )
            # Update the arg with container path
            new_args[i + 1] = container_path
            break

    return new_args, volume_mount, host_output_path


def _fix_hf_cache_permissions(hf_home: str) -> None:
    """Fix HuggingFace cache files with wrong ownership.

    When Docker previously ran as root (or without --user), it creates
    model cache dirs owned by root:root. Now that we run with --user,
    the container can't write to those dirs. Use a quick Docker run
    as root to chown the entire HF cache to the current user.
    """
    hub_dir = os.path.join(hf_home, "hub")
    if not os.path.isdir(hub_dir):
        return

    try:
        uid = os.getuid()
        gid = os.getgid()
    except (AttributeError, OSError):
        return  # Windows

    # Scan top-level hub entries for any owned by a different user
    needs_fix = False
    try:
        for entry in os.scandir(hub_dir):
            stat = entry.stat(follow_symlinks=False)
            if stat.st_uid != uid:
                needs_fix = True
                break
    except PermissionError:
        needs_fix = True

    if not needs_fix:
        return

    # Use Docker as root to fix ownership of the entire HF cache
    import subprocess
    try:
        subprocess.run(
            [
                "docker", "run", "--rm",
                "-v", f"{hf_home}:/data/hf",
                "alpine:3.20",
                "chown", "-R", f"{uid}:{gid}", "/data/hf",
            ],
            capture_output=True,
            timeout=120,
        )
    except Exception:
        pass  # Best-effort — user will see the permission error if this fails


_NUMERIC_PLACEMENT_NAME = re.compile(r"^HFTOOL_(OFFLOAD_MEMORY|VIDEO_PLACEMENT)_[A-Z0-9_]+$")


def _is_valid_number(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


_BOOLEAN_ENV_VALUES = ("1", "true", "yes", "0", "false", "no")


def _auto_download_env_args(environ: Optional[Dict[str, str]] = None) -> List[str]:
    """Docker ``-e`` arguments that forward the user's own HFTOOL_AUTO_DOWNLOAD setting.

    The setting is forwarded only with a recognised boolean value. Otherwise nothing is passed,
    so the container uses the mounted user config and asks before downloading by default.
    """
    source = os.environ if environ is None else environ
    value = source.get("HFTOOL_AUTO_DOWNLOAD", "").strip().lower()
    if value in _BOOLEAN_ENV_VALUES:
        return ["-e", f"HFTOOL_AUTO_DOWNLOAD={value}"]
    return []


def _input_literal_env_args(environ: Optional[Dict[str, str]] = None) -> List[str]:
    """Docker ``-e`` arguments that forward the user's own HFTOOL_INPUT_LITERAL setting.

    Any non-empty value is forwarded (stripped, lower case), even an unrecognised one: the container
    then rejects it exactly as a native run does, so this safety switch never fails open by being dropped.
    """
    source = os.environ if environ is None else environ
    value = source.get("HFTOOL_INPUT_LITERAL", "").strip().lower()
    if value:
        return ["-e", f"HFTOOL_INPUT_LITERAL={value}"]
    return []


def collect_explicit_placement_env(environ: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The user's explicit placement settings that a container run must see.

    Only HFTOOL_CPU_OFFLOAD, HFTOOL_MULTI_GPU and the numeric HFTOOL_OFFLOAD_MEMORY_* and
    HFTOOL_VIDEO_PLACEMENT_* tunables are forwarded, and only with a valid value; other
    variables are never passed on.
    """
    source = os.environ if environ is None else environ
    forwarded: Dict[str, str] = {}
    # The host re-exec sets HFTOOL_MULTI_GPU together with the planner marker: that sharding is the planner's.
    planner_marked = source.get(PLANNED_MULTI_GPU_ENV, "").strip() == "1"
    for name, raw in source.items():
        value = raw.strip().lower()
        if name == "HFTOOL_CPU_OFFLOAD" and is_valid_cpu_offload_setting(value):
            forwarded[name] = value
        elif name == "HFTOOL_MULTI_GPU" and is_valid_multi_gpu_setting(value):
            if not (planner_marked and is_multi_gpu_value(value)):
                forwarded[name] = value
        elif _NUMERIC_PLACEMENT_NAME.match(name) and _is_valid_number(value):
            forwarded[name] = value
    return forwarded


def _user_models_dir() -> Optional[str]:
    """Host models directory to bind-mount, from the environment or user config only.

    A project-level ``models_dir`` is ignored (with a warning) so a checked-out
    project cannot choose which host directory the container can write to.
    """
    from hftool.core.config import Config

    config = Config.get()
    models_dir = config.get_value("models_dir", default=None, user_only=True)
    if os.environ.get("HFTOOL_MODELS_DIR") is None:
        project_dir = config.get_value("models_dir", default=None)
        if project_dir and project_dir != models_dir:
            print(
                "Warning: ignoring models_dir from the project config for the Docker mount; "
                "set it in the user config or HFTOOL_MODELS_DIR.",
                file=sys.stderr,
            )
    return os.path.expanduser(str(models_dir)) if models_dir else None


def _container_env_args(
    image: str,
    host_models_dir: str,
    extra_env: Optional[Dict[str, str]],
    multi_gpu: bool,
    cpu_offload: bool,
    auto_placement: bool,
) -> List[str]:
    """``-e`` arguments for image identity, caller extras and GPU placement settings."""
    args: List[str] = []
    # Let the in-container TUI know which image it runs in and where models live on the host.
    args.extend(["-e", f"HFTOOL_DOCKER_IMAGE={image}"])
    args.extend(["-e", f"HFTOOL_HOST_MODELS_DIR={host_models_dir}"])
    for env_key, env_value in (extra_env or {}).items():
        args.extend(["-e", f"{env_key}={env_value}"])

    # Shard across GPUs only when asked: a container that merely *sees* several GPUs
    # picks one per model (and spills over by itself when a model does not fit).
    # The user's own explicit placement settings go in first; the planner never overrides them.
    placement_env = collect_explicit_placement_env()
    planner_sharded = multi_gpu and auto_placement and "HFTOOL_MULTI_GPU" not in placement_env
    if multi_gpu:
        placement_env["HFTOOL_MULTI_GPU"] = "1"
    if cpu_offload:
        placement_env.setdefault("HFTOOL_CPU_OFFLOAD", "1")
    for env_key, env_value in sorted(placement_env.items()):
        args.extend(["-e", f"{env_key}={env_value}"])
    if auto_placement:
        # Lets a task that runs out of VRAM retry on more GPUs, then with CPU offload.
        args.extend(["-e", "HFTOOL_AUTO_PLACEMENT=1"])
    if planner_sharded:
        # Tells the container the sharding is the planner's choice, not the user's request.
        args.extend(["-e", f"{PLANNED_MULTI_GPU_ENV}=1"])
    return args


def get_docker_run_command(
    hardware: HardwareInfo,
    hftool_args: List[str],
    workdir: Optional[str] = None,
    hf_token: Optional[str] = None,
    extra_volumes: Optional[List[str]] = None,
    gpu_indices: Optional[List[int]] = None,
    mount_home: bool = True,
    output_volume: Optional[str] = None,
    tty: Optional[bool] = None,
    multi_gpu: bool = False,
    cpu_offload: bool = False,
    auto_placement: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Build the docker run command for the detected hardware.

    Args:
        hardware: Detected hardware info
        hftool_args: Arguments to pass to hftool inside container
        workdir: Working directory (default: current directory)
        hf_token: HuggingFace token (optional)
        extra_volumes: Additional volume mounts
        gpu_indices: Specific GPU indices to use (None = all GPUs)
        mount_home: Mount user's home directory for file browsing (default: True)
        output_volume: Volume mount for output directory (from process_docker_args)
        tty: Allocate a pseudo-TTY (``docker run -t``). When None (default),
            auto-detected from whether stdin/stdout are TTYs so headless/CI
            invocations don't fail with "the input device is not a TTY".
        multi_gpu: Shard models across the passed GPUs (HFTOOL_MULTI_GPU=1).
        cpu_offload: Offload model parts to system RAM (HFTOOL_CPU_OFFLOAD=1).
        auto_placement: Allow out-of-memory fallback to more GPUs, then CPU offload.
        extra_env: Additional KEY=VALUE environment variables for the container.

    Returns:
        List of command arguments for subprocess
    """
    workdir = workdir or os.getcwd()
    user_home = os.path.expanduser("~")
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    hftool_config = os.environ.get("HFTOOL_CONFIG", os.path.expanduser("~/.hftool"))

    # Fix HF cache lock permissions before running — earlier root-mode Docker
    # runs may have created .locks/ subdirs owned by root, which become
    # inaccessible when running with --user (non-root).
    _fix_hf_cache_permissions(hf_home)

    # Support custom model directory (e.g., HFTOOL_MODELS_DIR=/data3/.hftool/models/)
    models_dir = _user_models_dir()
    host_models_dir = models_dir or os.path.join(hftool_config, "models")

    # Decide on TTY allocation. An interactive terminal gets "-it" (keeps the
    # rich progress UI and lets the wizard read input); a headless/CI run gets
    # "-i" only, because "-t" without a real TTY makes Docker abort with
    # "the input device is not a TTY". stdin is still attached so piped input
    # works either way.
    cmd = run_command_prefix(wants_tty(tty))

    # Run as current user to avoid permission issues with created files
    # This ensures output files are owned by the host user, not root
    try:
        uid = os.getuid()
        gid = os.getgid()
        cmd.extend(["--user", f"{uid}:{gid}"])
    except (AttributeError, OSError):
        pass  # Windows doesn't have getuid/getgid

    # Platform-specific GPU flags with optional GPU selection
    if hardware.platform == GPUPlatform.ROCM:
        # /dev/kfd is always required for ROCm compute
        cmd.extend([
            "--device=/dev/kfd",
            "--security-opt", "seccomp=unconfined",
        ])

        if not gpu_indices:
            # No explicit selection: expose every discrete GPU (not an iGPU, which
            # PyTorch would rank first by its shared system RAM), preferred GPU first.
            plan = plan_amd_gpus(list_amd_gpus())
            gpu_indices = plan.indices if plan is not None else None

        # GPU device passthrough: pass only specific render devices if selected
        if gpu_indices:
            ordered = list(dict.fromkeys(gpu_indices))  # caller's preference order
            by_pci = sorted(ordered)
            render_devices = get_render_devices_for_gpus(by_pci)
            for device in render_devices:
                cmd.extend(["--device", device])
            # The container only sees the passed render nodes, which ROCr numbers from 0
            # in PCI order; a host index here would hide the GPU and silently run on the
            # CPU. HIP_VISIBLE_DEVICES then lists them in preference order, so the
            # preferred GPU is cuda:0 for every task. The host identity is kept for display.
            rocr_indices = ",".join(str(i) for i in range(len(by_pci)))
            hip_indices = ",".join(str(by_pci.index(index)) for index in ordered)
            physical_indices = ",".join(str(index) for index in ordered)
            cmd.extend(["-e", f"HIP_VISIBLE_DEVICES={hip_indices}"])
            cmd.extend(["-e", f"ROCR_VISIBLE_DEVICES={rocr_indices}"])
            cmd.extend(["-e", f"HFTOOL_PHYSICAL_GPU_INDICES={physical_indices}"])
        else:
            # No AMD GPU detected through sysfs: fall back to all of /dev/dri
            cmd.extend(["--device=/dev/dri"])

        # Use numeric GIDs instead of group names for --user compatibility
        # Group names inside container may not match host GIDs
        added_gids = set()
        try:
            kfd_gid = os.stat("/dev/kfd").st_gid
            cmd.extend(["--group-add", str(kfd_gid)])
            added_gids.add(kfd_gid)
        except OSError:
            cmd.extend(["--group-add", "render"])
        try:
            # Get video group from render device(s)
            devices_to_check = get_render_devices_for_gpus(gpu_indices) if gpu_indices else []
            if not devices_to_check:
                # Fallback to any render device
                for entry in os.listdir("/dev/dri"):
                    if entry.startswith("renderD"):
                        devices_to_check.append(f"/dev/dri/{entry}")
                        break
            for device in devices_to_check:
                try:
                    dri_gid = os.stat(device).st_gid
                    if dri_gid not in added_gids:
                        cmd.extend(["--group-add", str(dri_gid)])
                        added_gids.add(dri_gid)
                except OSError:
                    pass
        except OSError:
            cmd.extend(["--group-add", "video"])

        # Pass through HSA_OVERRIDE_GFX_VERSION if set
        gfx_version = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
        if gfx_version:
            cmd.extend(["-e", f"HSA_OVERRIDE_GFX_VERSION={gfx_version}"])

        # Suppress MIOpen workspace warnings (harmless but noisy)
        # Level 4 = errors only (0=all, 1=info, 2=warnings, 4=errors, 5=fatal)
        cmd.extend(["-e", "MIOPEN_LOG_LEVEL=4"])

    elif hardware.platform == GPUPlatform.CUDA:
        # For NVIDIA, use --gpus flag with device selection
        if gpu_indices:
            device_str = ",".join(str(i) for i in gpu_indices)
            cmd.extend(["--gpus", f'"device={device_str}"'])
            container_indices = ",".join(str(i) for i in range(len(gpu_indices)))
            cmd.extend(["-e", f"CUDA_VISIBLE_DEVICES={container_indices}"])
            cmd.extend(["-e", f"HFTOOL_PHYSICAL_GPU_INDICES={device_str}"])
        else:
            cmd.extend(["--gpus", "all"])

    # Shared memory for PyTorch DataLoader
    cmd.extend(["--shm-size", "16g"])

    # Volume mounts (use /data paths that work for any user)
    cmd.extend([
        "-v", f"{hf_home}:/data/huggingface",
        "-v", f"{hftool_config}:/data/hftool",
        "-v", f"{workdir}:/workspace",
    ])

    # Mount user's home directory for file browsing in interactive mode
    # This allows the file picker to access files outside the working directory
    if mount_home:
        cmd.extend(["-v", f"{user_home}:/home/host"])
        cmd.extend(["-e", "HFTOOL_HOST_HOME=/home/host"])
        cmd.extend(["-e", f"HFTOOL_REAL_HOME={user_home}"])

    # Mount output directory if specified (for paths outside workspace)
    if output_volume:
        cmd.extend(["-v", output_volume])

    # Mark that we're running in Docker (for file picker path handling)
    cmd.extend(["-e", "HFTOOL_IN_DOCKER=1"])

    # Tell tools where to find their data (works for any user, including non-root)
    cmd.extend([
        "-e", "HF_HOME=/data/huggingface",
        "-e", "HFTOOL_CONFIG=/data/hftool",
    ])

    # Mount custom models directory if set
    if models_dir:
        # Mount to a predictable path inside container
        cmd.extend(["-v", f"{models_dir}:/models"])
        # Tell hftool inside container to use this path
        cmd.extend(["-e", "HFTOOL_MODELS_DIR=/models"])
    else:
        # The image default lives in the container's own filesystem, so with --rm every run
        # would download hftool-managed models again. Use the mounted config dir instead,
        # which is also where native runs keep them (~/.hftool/models).
        cmd.extend(["-e", "HFTOOL_MODELS_DIR=/data/hftool/models"])

    if extra_volumes:
        for vol in extra_volumes:
            cmd.extend(["-v", vol])

    # Download confirmation: pass on only the user's own setting. Unset, the container reads
    # auto_download from the mounted user config and asks before downloading a missing model.
    cmd.extend(_auto_download_env_args())
    # Literal text input: pass on only the user's own setting.
    cmd.extend(_input_literal_env_args())

    cmd.extend(_container_env_args(
        hardware.recommended_image, host_models_dir, extra_env, multi_gpu, cpu_offload, auto_placement
    ))

    # Secrets are passed by name: docker copies the value from this process's environment,
    # so it never appears in the docker command line (visible to other users via ps).
    if hf_token:
        cmd.extend(["-e", f"HF_TOKEN={hf_token}"])
    elif os.environ.get("HF_TOKEN"):
        cmd.extend(["-e", "HF_TOKEN"])

    # Pass through HuggingFace Hub settings (from ~/.hftool/.env or environment)
    hf_passthrough_vars = [
        "HF_XET_HIGH_PERFORMANCE",
        "HF_HUB_ENABLE_HF_TRANSFER",  # Legacy; kept for compatibility with older huggingface_hub
        "HF_HUB_DISABLE_PROGRESS_BARS",
        "HF_HUB_DISABLE_SYMLINKS_WARNING",
        "HF_HUB_OFFLINE",
        "HUGGINGFACE_HUB_CACHE",
    ]
    for var in hf_passthrough_vars:
        value = os.environ.get(var)
        if value:
            cmd.extend(["-e", f"{var}={value}"])
    for key, value in sorted(os.environ.items()):
        if key.startswith("HF_XET_") and key not in hf_passthrough_vars and key != "HF_XET_CACHE" and value:
            cmd.extend(["-e", f"{key}={value}"])

    # Pass through API keys for cloud VLM providers (voiceover pipeline)
    for api_var in ("OPENAI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(api_var):
            cmd.extend(["-e", api_var])

    # Pass through debug and logging settings
    if os.environ.get("HFTOOL_DEBUG"):
        cmd.extend(["-e", f"HFTOOL_DEBUG={os.environ['HFTOOL_DEBUG']}"])

    if os.environ.get("HFTOOL_LOG_FILE"):
        # Log file needs special handling - mount the directory and map the path
        log_file = os.path.expanduser(os.environ["HFTOOL_LOG_FILE"])
        log_dir = os.path.dirname(log_file)
        log_name = os.path.basename(log_file)
        if log_dir:
            cmd.extend(["-v", f"{log_dir}:/var/log/hftool"])
            cmd.extend(["-e", f"HFTOOL_LOG_FILE=/var/log/hftool/{log_name}"])

    # Working directory
    cmd.extend(["-w", "/workspace"])

    # Image and command
    cmd.append(hardware.recommended_image)
    cmd.extend(hftool_args)

    return cmd


def pull_image(image_name: str, quiet: bool = False) -> bool:
    """Pull a Docker image.

    Args:
        image_name: Image to pull
        quiet: Suppress output

    Returns:
        True if successful
    """
    cmd = ["docker", "pull", image_name]

    try:
        if quiet:
            result = subprocess.run(cmd, capture_output=True)
            return result.returncode == 0
        else:
            result = subprocess.run(cmd)
            return result.returncode == 0
    except Exception:
        return False


def build_image(
    platform: GPUPlatform,
    project_root: Optional[str] = None,
    quiet: bool = False,
    no_cache: bool = False,
) -> bool:
    """Build the hftool Docker image for a platform.

    Args:
        platform: Target platform (rocm, cuda, cpu)
        project_root: Path to hftool project (for Dockerfile)
        quiet: Suppress output
        no_cache: Disable Docker cache (rebuilds from scratch)

    Returns:
        True if successful
    """
    if project_root is None:
        # Try to find docker directory relative to this file
        project_root = str(Path(__file__).parent.parent.parent)

    dockerfile = f"docker/Dockerfile.{platform.value}"
    dockerfile_path = Path(project_root) / dockerfile

    if not dockerfile_path.exists():
        return False

    # Get version from hftool package
    try:
        from hftool import __version__
        version = __version__
    except ImportError:
        version = "0.6.0"

    image_name = get_local_image_name(platform)
    cmd = [
        "docker", "build",
        "-f", dockerfile,
        "-t", image_name,
        "--build-arg", f"HFTOOL_VERSION={version}",
    ]
    if no_cache:
        cmd.append("--no-cache")
    cmd.append(".")

    try:
        kwargs = {"cwd": project_root}
        if quiet:
            kwargs["capture_output"] = True

        result = subprocess.run(cmd, **kwargs)
        return result.returncode == 0
    except Exception:
        return False


def _build_missing_image(hardware: HardwareInfo) -> bool:
    """Build the local image for ``hardware`` from the source checkout."""
    name = get_local_image_name(hardware.platform)
    print(f"Building {name}...")
    if not build_image(hardware.platform, str(Path(__file__).parent.parent.parent)):
        print(f"Failed to build {name}")
        return False
    return True


def update_image(hardware: HardwareInfo) -> bool:
    """Refresh the image: rebuild a local one, pull a registry or override one."""
    choice = resolve_image(hardware.platform)
    if choice.source == "local":
        return build_image(hardware.platform)
    return pull_image(choice.name)


def _ensure_image(hardware: HardwareInfo) -> bool:
    """Build or pull the missing image; may switch ``hardware`` to a local fallback image."""
    if resolve_image(hardware.platform).source == "local":
        return _build_missing_image(hardware)
    print(f"Pulling {hardware.recommended_image} (first run only, this is a large download)...")
    if pull_image(hardware.recommended_image):
        return True
    local_name = get_local_image_name(hardware.platform)
    if check_image_available(local_name):
        print(f"Pull failed; using the local image {local_name}.")
        hardware.recommended_image = local_name
        return True
    if has_source_checkout():
        print(f"Pull failed; building {local_name} locally instead.")
        hardware.recommended_image = local_name
        return _build_missing_image(hardware)
    print(f"Error: could not pull {hardware.recommended_image}.")
    print("Check the network, run 'docker pull "
          f"{hardware.recommended_image}' yourself, or set HFTOOL_DOCKER_IMAGE "
          "to an image you already have.")
    return False


def run_in_docker(
    hftool_args: List[str],
    hardware: Optional[HardwareInfo] = None,
    auto_setup: bool = True,
    gpu_indices: Optional[List[int]] = None,
    tty: Optional[bool] = None,
    multi_gpu: bool = False,
    cpu_offload: bool = False,
    auto_placement: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, Optional[str]]:
    """Run hftool command in Docker container.

    Args:
        hftool_args: Arguments to pass to hftool
        hardware: Pre-detected hardware (will detect if None)
        auto_setup: Automatically build/pull image if missing
        gpu_indices: Specific GPU indices to use (None = all GPUs)
        tty: Force/forbid TTY allocation (None = auto-detect from the terminal)

    Returns:
        Tuple of (exit_code, host_output_path_or_None)
    """
    user_home = os.path.expanduser("~")
    if hardware is None:
        hardware = detect_hardware()

    if not hardware.docker_available:
        print("Error: Docker is not installed or not running.")
        print("Install Docker: https://docs.docker.com/get-docker/")
        return 1, None

    if hardware.platform == GPUPlatform.MPS:
        print("Note: Docker GPU passthrough is not supported on Apple Silicon.")
        print("Running natively is recommended for MPS devices.")
        return 1, None

    # Build or pull image if needed
    if not hardware.image_available and auto_setup and not _ensure_image(hardware):
        return 1, None

    # Process output paths - translate ~/path to container paths and get mount info
    processed_args, output_volume, host_output_path = process_docker_args(
        hftool_args, user_home
    )

    cmd = get_docker_run_command(
        hardware,
        processed_args,
        gpu_indices=gpu_indices,
        output_volume=output_volume,
        tty=tty,
        multi_gpu=multi_gpu,
        cpu_offload=cpu_offload,
        auto_placement=auto_placement,
        extra_env=extra_env,
    )

    try:
        return run_container(cmd, tty=wants_tty(tty)), host_output_path
    except Exception as e:
        print(f"Error running Docker: {e}")
        return 1, None


# Configuration file for Docker mode preference
def _get_config_dir() -> Path:
    """Get the hftool config directory, respecting HFTOOL_CONFIG env var."""
    config_dir = os.environ.get("HFTOOL_CONFIG")
    if config_dir:
        return Path(config_dir)
    return Path.home() / ".hftool"

def _get_docker_config_file() -> Path:
    """Get the Docker preference config file path."""
    return _get_config_dir() / "docker.conf"


def get_docker_preference() -> Optional[str]:
    """Get the user's Docker mode preference.

    Returns:
        "docker", "native", or None if not set
    """
    config_file = _get_docker_config_file()
    if config_file.exists():
        try:
            content = config_file.read_text().strip()
            if content in ("docker", "native"):
                return content
        except Exception:
            pass
    return None


def set_docker_preference(mode: str) -> None:
    """Set the user's Docker mode preference.

    Args:
        mode: "docker" or "native"
    """
    config_dir = _get_config_dir()
    config_dir.mkdir(parents=True, exist_ok=True)
    _get_docker_config_file().write_text(mode)


def should_use_docker(hardware: Optional[HardwareInfo] = None) -> bool:
    """Determine if Docker should be used based on preference and hardware.

    Args:
        hardware: Pre-detected hardware (will detect if None)

    Returns:
        True if Docker should be used
    """
    pref = get_docker_preference()

    if pref == "native":
        return False

    if pref == "docker":
        if hardware is None:
            hardware = detect_hardware()
        return hardware.can_use_docker

    # No preference set - will trigger first-run wizard
    return False


def interactive_gpu_select(platform: GPUPlatform = GPUPlatform.ROCM) -> Optional[List[int]]:
    """Interactive GPU selection for Docker mode.

    Detects available GPUs and presents a menu for selection.

    Args:
        platform: GPU platform (currently only ROCM supported)

    Returns:
        List of selected GPU indices, or None if cancelled
    """
    if platform == GPUPlatform.ROCM:
        gpus = list_amd_gpus()
    else:
        # For other platforms, return None (use all GPUs)
        return None

    if not gpus:
        print("No AMD GPUs detected.")
        return None

    if len(gpus) == 1:
        # Only one GPU, select it automatically
        gpu = gpus[0]
        display_note = " (display)" if gpu.is_display_gpu else ""
        vram_str = f", {gpu.vram_gb}GB" if gpu.vram_gb else ""
        print(f"  Using GPU 0: {gpu.name}{vram_str}{display_note}")
        return [0]

    # Multiple GPUs - show selection menu
    print("\n  Available GPUs:")
    for gpu in gpus:
        display_note = " (display)" if gpu.is_display_gpu else ""
        vram_str = f", {gpu.vram_gb}GB" if gpu.vram_gb else ""
        print(f"    [{gpu.index}] {gpu.name}{vram_str}{display_note}")

    # Find non-display GPU as default recommendation
    non_display_gpus = [g for g in gpus if not g.is_display_gpu]
    if non_display_gpus:
        default = str(non_display_gpus[0].index)
        default_hint = f" [default: {default}]"
    else:
        default = "0"
        default_hint = " [default: 0]"

    print(f"\n  Enter GPU number(s), comma-separated for multi-GPU{default_hint}")
    print("  Press Enter for default, 'all' for all GPUs, 'q' to cancel")

    try:
        choice = input("  GPU> ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n  Cancelled.")
        return None

    if choice == "q":
        return None

    if choice == "" or choice == "auto":
        return [int(default)]

    if choice == "all":
        return [g.index for g in gpus]

    # Parse comma-separated indices
    try:
        indices = [int(x.strip()) for x in choice.split(",")]
        valid_indices = [g.index for g in gpus]
        for idx in indices:
            if idx not in valid_indices:
                print(f"  Invalid GPU index: {idx}")
                return None
        return indices
    except ValueError:
        print(f"  Invalid input: {choice}")
        return None


def select_amd_gpu(
    gpus: List[GPUInfo],
    required_vram_gb: Optional[float] = None,
    safety_reserve_gb: float = 2.0,
    display_penalty_gb: float = 4.0,
) -> Optional[GPUInfo]:
    """Choose one physical AMD GPU from live memory and display pressure."""
    if not gpus:
        return None

    def adequate(gpu: GPUInfo) -> bool:
        if required_vram_gb is None:
            return True
        return gpu.live_free_vram_gb >= required_vram_gb + safety_reserve_gb

    def score(gpu: GPUInfo) -> tuple[float, float, float]:
        display_cost = display_penalty_gb if gpu.is_display_gpu else 0.0
        return (
            gpu.live_free_vram_gb - display_cost,
            gpu.live_free_vram_gb,
            gpu.vram_gb or 0.0,
        )

    adequate_gpus = [gpu for gpu in gpus if adequate(gpu)]
    return max(adequate_gpus or gpus, key=score)


@dataclass
class AmdGpuPlan:
    """Where one run goes: the GPUs the process may use and how it uses them."""

    indices: List[int]
    multi_gpu: bool = False
    cpu_offload: bool = False
    reason: str = ""


def _sharding_allowed() -> bool:
    """False when the user turned sharding off (HFTOOL_MULTI_GPU=0) or asked for CPU offload."""
    return not (is_multi_gpu_disabled() or is_cpu_offload_requested())


def _with_offload_choice(single: AmdGpuPlan, required_vram_gb: float) -> AmdGpuPlan:
    """Mark the single-GPU plan as offloading to RAM unless HFTOOL_CPU_OFFLOAD=0 forbids it."""
    single.cpu_offload = not is_cpu_offload_disabled()
    if single.cpu_offload:
        single.reason += f"; needs {required_vram_gb:.0f} GB, so parts are offloaded to system RAM"
    else:
        single.reason += f"; needs {required_vram_gb:.0f} GB, but HFTOOL_CPU_OFFLOAD=0 rules out offload"
    return single


def plan_amd_gpus(
    gpus: List[GPUInfo],
    required_vram_gb: Optional[float] = None,
) -> Optional[AmdGpuPlan]:
    """Place a model: best single GPU, else shard across GPUs, else offload to CPU.

    The best single GPU is the one with the most live free VRAM after a penalty for
    driving displays, so a secondary (headless) card is preferred. Without a known
    VRAM requirement the model simply goes to that GPU.
    """
    policy = _gpu_policy()
    reserve = policy["safety_reserve_gb"]
    display_penalty = policy["display_penalty_gb"]
    best = select_amd_gpu(gpus, required_vram_gb, reserve, display_penalty)
    if best is None:
        return None

    role = "display" if best.is_display_gpu else "no display"
    # The preferred GPU comes first; the others stay available for spill-over.
    others = sorted(gpu.index for gpu in gpus if gpu.index != best.index)
    single = AmdGpuPlan([best.index, *others], reason=f"GPU {best.index} ({role}, "
                        f"{best.live_free_vram_gb:.1f} GB free) first")
    if required_vram_gb is None or best.live_free_vram_gb >= required_vram_gb + reserve:
        return single

    def headroom(gpu: GPUInfo) -> float:
        penalty = display_penalty if gpu.is_display_gpu else 0.0
        return max(0.0, gpu.live_free_vram_gb - reserve - penalty)

    combined = sum(headroom(gpu) for gpu in gpus)
    if len(gpus) > 1 and combined >= required_vram_gb and _sharding_allowed():
        return AmdGpuPlan(
            sorted(gpu.index for gpu in gpus),
            multi_gpu=True,
            reason=(f"needs {required_vram_gb:.0f} GB; sharding across GPUs "
                    f"{', '.join(str(g.index) for g in sorted(gpus, key=lambda g: g.index))} "
                    f"({combined:.1f} GB usable)"),
        )
    return _with_offload_choice(single, required_vram_gb)


def get_required_vram_from_args(args: List[str]) -> Optional[float]:
    """Resolve a catalog model's minimum VRAM from hftool CLI arguments."""
    task_name = None
    model_name = None
    for index, argument in enumerate(args):
        if argument in {"--task", "-t"} and index + 1 < len(args):
            task_name = args[index + 1]
        elif argument.startswith("--task="):
            task_name = argument.split("=", 1)[1]
        elif argument in {"--model", "-m"} and index + 1 < len(args):
            model_name = args[index + 1]
        elif argument.startswith("--model="):
            model_name = argument.split("=", 1)[1]

    if not task_name:
        return None

    try:
        from hftool.core.models import get_default_model_info, get_model_info
        from hftool.core.registry import TASK_ALIASES

        resolved_task = TASK_ALIASES.get(task_name, task_name)
        info = (
            get_model_info(resolved_task, model_name)
            if model_name
            else get_default_model_info(resolved_task)
        )
        return info.min_vram_gb
    except (ImportError, ValueError):
        return None


def parse_gpu_arg(
    gpu_arg: Optional[str],
    platform: GPUPlatform = GPUPlatform.ROCM,
    required_vram_gb: Optional[float] = None,
) -> Optional[List[int]]:
    """Parse --gpu argument value into GPU indices.

    Args:
        gpu_arg: Value from --gpu argument (e.g., "1", "0,1", "all", "auto", None)
        platform: GPU platform

    Returns:
        List of GPU indices, or None to use all GPUs
    """
    if gpu_arg is None:
        return None

    gpu_arg = gpu_arg.strip().lower()

    if gpu_arg == "all":
        return None  # None means all GPUs

    if gpu_arg == "auto":
        if platform == GPUPlatform.ROCM:
            plan = plan_amd_gpus(list_amd_gpus(), required_vram_gb)
            if plan is not None:
                return plan.indices[:1]  # one GPU; plan_amd_gpus gives the full order
        return None

    # Parse comma-separated indices
    try:
        indices = [int(x.strip()) for x in gpu_arg.split(",")]
        return indices
    except ValueError:
        return None
