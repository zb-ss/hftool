"""Pure placement helpers for video pipelines: mode resolution, shard budgets, RAM guard.

All inputs are injectable so the decisions can be tested without GPUs. Tunable
thresholds come from the catalog ``[runtime]`` tables (env > config > catalog).
"""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from hftool.core.device import GPUInfo
from hftool.utils.errors import HFToolError
from hftool.utils.placement_env import PLANNED_MULTI_GPU_ENV, is_cpu_offload_value, is_multi_gpu_value

MODE_SINGLE = "single"
MODE_MULTI_GPU = "multi_gpu"
MODE_MODEL_OFFLOAD = "model_offload"
MODE_SEQUENTIAL_OFFLOAD = "sequential_offload"

_BYTES_PER_GIB = 1024 ** 3
_PRIMARY_WEIGHT_SUFFIXES = (".safetensors",)
_FALLBACK_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt")
# Weight files each library loads, in the order it checks them (the first present one wins), by the
# library named in model_index.json. Neither library is told use_safetensors, so both prefer safetensors.
# diffusers checks the shard index first (ModelMixin.from_pretrained); transformers the single file first.
# With use_safetensors unset diffusers never reads a .bin index, so none is listed.
_LOADER_WEIGHT_FILES = {
    "diffusers": ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors",
                  "diffusion_pytorch_model.bin"),
    "transformers": ("model.safetensors", "model.safetensors.index.json",
                     "pytorch_model.bin", "pytorch_model.bin.index.json"),
}


@dataclass(frozen=True)
class SystemMemory:
    """Available system RAM and free swap, in GB."""

    available_gb: float
    swap_free_gb: float
    swap_total_gb: float = 0.0

    @property
    def swap_used_gb(self) -> float:
        return max(0.0, self.swap_total_gb - self.swap_free_gb)


@dataclass(frozen=True)
class OffloadMemoryPolicy:
    """Thresholds for refusing a CPU-offload run that would spill into swap."""

    model_ram_factor: float
    min_available_after_load_gb: float
    max_swap_spill_gb: float


def read_system_memory(meminfo_path: str = "/proc/meminfo") -> Optional[SystemMemory]:
    """Parse MemAvailable, SwapFree and SwapTotal; return None when unavailable (non-Linux)."""
    try:
        with open(meminfo_path, "r", encoding="ascii") as handle:
            lines = handle.read().splitlines()
        values: Dict[str, float] = {}
        for line in lines:
            name, _, rest = line.partition(":")
            if name in ("MemAvailable", "SwapFree", "SwapTotal"):
                values[name] = float(rest.split()[0]) / (1024 ** 2)
        if "MemAvailable" not in values or "SwapFree" not in values:
            return None
    except (OSError, ValueError, IndexError):
        return None
    return SystemMemory(
        available_gb=values["MemAvailable"],
        swap_free_gb=values["SwapFree"],
        swap_total_gb=values.get("SwapTotal", values["SwapFree"]),
    )


def _runtime_float(section: str, key: str) -> float:
    """Resolve a safety threshold from env, user config or the catalog.

    The project-level config is ignored: an untrusted working directory must not be able to
    relax the memory guards. Malformed values raise HFToolError naming the setting and source.
    """
    from hftool.core.config import get_runtime_setting

    env_name = f"HFTOOL_{section.upper()}_{key.upper()}"
    raw = get_runtime_setting(section, key, user_only=True)
    source = f"environment variable {env_name}" if env_name in os.environ else "user config or catalog"
    if raw is None:
        raise HFToolError(f"Missing runtime setting {section}.{key}", suggestion=f"Set {env_name} to a number.")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise HFToolError(
            f"Invalid value {raw!r} for runtime setting {section}.{key} (from {source}).",
            suggestion=f"Use a non-negative number, for example by fixing {env_name} or [{section}] {key} "
            "in ~/.hftool/config.toml.",
        )
    return value


def offload_memory_policy() -> OffloadMemoryPolicy:
    """Resolve the offload memory thresholds from env, config or the catalog."""
    return OffloadMemoryPolicy(
        model_ram_factor=_runtime_float("offload_memory", "model_ram_factor"),
        min_available_after_load_gb=_runtime_float("offload_memory", "min_available_after_load_gb"),
        max_swap_spill_gb=_runtime_float("offload_memory", "max_swap_spill_gb"),
    )


def shard_working_reserve_gb() -> float:
    """VRAM kept free per GPU for latents and VAE decode when sharding."""
    return _runtime_float("video_placement", "shard_working_reserve_gb")


def shard_min_budget_gb() -> float:
    """Smallest per-GPU weight budget worth sharding onto; smaller GPUs are dropped."""
    return _runtime_float("video_placement", "shard_min_budget_gb")


def decode_min_tile_px() -> int:
    """Smallest VAE tile edge in pixels that the decode out-of-memory retry may fall back to."""
    return int(_runtime_float("video_placement", "decode_min_tile_px"))


def check_offload_memory(
    model_weights_gb: Optional[float],
    *,
    memory: Optional[SystemMemory] = None,
    policy: Optional[OffloadMemoryPolicy] = None,
) -> None:
    """Raise HFToolError when a CPU-offload run would spill too far into swap."""
    if memory is None:
        memory = read_system_memory()
    if policy is None:
        policy = offload_memory_policy()
    if model_weights_gb is None or model_weights_gb <= 0 or memory is None:
        return
    need = model_weights_gb * policy.model_ram_factor
    usable = memory.available_gb - policy.min_available_after_load_gb
    spill = max(0.0, need - usable)
    if spill > min(policy.max_swap_spill_gb, memory.swap_free_gb):
        raise HFToolError(
            f"Not enough system RAM for CPU offload: this model needs about {need:.0f} GB, "
            f"{memory.available_gb:.0f} GB is available and {policy.min_available_after_load_gb:.0f} GB "
            f"must stay free, so about {spill:.0f} GB would spill to swap.",
            suggestion="Choose a smaller model, lower the resolution or frame count, or use a distilled "
            "or quantized variant. Closing other applications frees RAM.",
        )


def check_memory_after_load(
    before: Optional[SystemMemory],
    after: Optional[SystemMemory],
    *,
    policy: Optional[OffloadMemoryPolicy] = None,
) -> None:
    """Raise HFToolError when loading the weights left too little RAM or pushed too much into swap."""
    if before is None or after is None:
        return
    if policy is None:
        policy = offload_memory_policy()
    # Same rule as check_offload_memory: falling short of the free-RAM floor is allowed only
    # up to the permitted swap spill, which the swap that was free before loading must cover.
    allowed_spill = min(policy.max_swap_spill_gb, before.swap_free_gb)
    shortfall = max(0.0, policy.min_available_after_load_gb - after.available_gb)
    swap_growth = after.swap_used_gb - before.swap_used_gb
    if shortfall <= allowed_spill and swap_growth <= policy.max_swap_spill_gb:
        return
    raise HFToolError(
        f"Not enough system RAM for CPU offload: after loading the weights only {after.available_gb:.0f} GB "
        f"is available ({policy.min_available_after_load_gb:.0f} GB must stay free, "
        f"up to {allowed_spill:.0f} GB may spill to swap) and swap use grew by "
        f"{max(0.0, swap_growth):.0f} GB.",
        suggestion="Choose a smaller model, lower the resolution or frame count, or use a distilled "
        "or quantized variant. Closing other applications frees RAM.",
    )


def offload_weights_gb(sizes: Mapping[str, float], catalog_gb: Optional[float] = None) -> float:
    """Total weight size for the offload RAM pre-check; never zero.

    An empty or all-zero size map falls back to the catalog size, and refuses when that is unknown,
    so the pre-check cannot be passed silently.
    """
    total = sum(sizes.values())
    if total > 0:
        return total
    if catalog_gb is not None and catalog_gb > 0:
        return float(catalog_gb)
    raise HFToolError(
        "Cannot tell how much system RAM this model needs for CPU offload.",
        suggestion="Check the model folder and its model_index.json, or use a model from the catalog, "
        "whose size is known.",
    )


def resolve_video_placement_mode(environ: Mapping[str, str], gpu_count: int) -> str:
    """Map the placement environment variables to one of the MODE_* constants."""
    multi_gpu = environ.get("HFTOOL_MULTI_GPU", "").strip().lower()
    cpu_offload = environ.get("HFTOOL_CPU_OFFLOAD", "").strip().lower()
    explicit_offload = is_cpu_offload_value(cpu_offload)
    # A multi-GPU setting the planner chose itself never overrides the user's explicit offload.
    planner_choice = environ.get(PLANNED_MULTI_GPU_ENV) == "1"
    if is_multi_gpu_value(multi_gpu) and gpu_count > 1 and not (planner_choice and explicit_offload):
        return MODE_MULTI_GPU
    if cpu_offload == "2":
        return MODE_SEQUENTIAL_OFFLOAD
    if explicit_offload:
        return MODE_MODEL_OFFLOAD
    return MODE_SINGLE


def shard_gpu_budgets(
    gpus: Sequence[GPUInfo],
    *,
    safety_reserve_gb: float,
    display_penalty_gb: float,
    working_reserve_gb: float,
) -> Dict[int, float]:
    """Per-GPU weight budget (GB) for sharding; GPUs below the minimum budget are dropped."""
    budgets: Dict[int, float] = {}
    min_budget_gb = shard_min_budget_gb()
    for gpu in gpus:
        free = gpu.free_vram_gb if gpu.free_vram_gb is not None else gpu.vram_gb
        budget = free - safety_reserve_gb - (display_penalty_gb if gpu.has_display else 0.0) - working_reserve_gb
        if budget >= min_budget_gb:
            budgets[gpu.index] = budget
    return budgets


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # sanity bound against corrupt length prefixes
_SAFETENSORS_FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})


def read_safetensors_param_count(path: Path) -> Optional[int]:
    """Parameter count of a floating-point .safetensors file from its header, else None.

    The header is an 8-byte little-endian length followed by JSON mapping tensor names to
    dtype and shape. Files holding non-float tensors (quantized or integer) return None so
    callers keep the file size, which is then the better estimate.
    """
    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            length = int.from_bytes(prefix, "little")
            if length <= 0 or length > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            header = json.loads(handle.read(length).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict):
        return None
    total = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict) or entry.get("dtype") not in _SAFETENSORS_FLOAT_DTYPES:
            return None
        shape = entry.get("shape")
        if not isinstance(shape, list) or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            return None
        count = 1
        for dim in shape:
            count *= dim
        total += count
    return total


def _index_weight_files(folder: Path, index_file: Path) -> Optional[List[Path]]:
    """Distinct shard files named by a *.safetensors.index.json weight_map, else None.

    None also means the index cannot be trusted as a whole: a shard name that is not a plain file
    name inside the folder, or a shard missing on disk, would otherwise lower the size estimate.
    A symlinked shard (a cache snapshot) is read through the link.
    """
    try:
        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    values = list(weight_map.values())
    if not all(isinstance(n, str) and n not in ("", ".", "..") and Path(n).name == n for n in values):
        return None
    names = set(values)
    files = [folder / name for name in sorted(names)]
    return files if all(f.is_file() for f in files) else None


def _direct_weight_files(folder: Path) -> Optional[List[Path]]:
    """Regular files directly inside the folder, following symlinks (e.g. HF cache snapshots).

    Returns None when a weight-suffixed entry is a dangling or cyclic symlink so a broken file
    cannot silently lower the scanned total.
    """
    weight_suffixes = _PRIMARY_WEIGHT_SUFFIXES + _FALLBACK_WEIGHT_SUFFIXES
    files: List[Path] = []
    for entry in sorted(folder.iterdir()):
        try:
            target = entry.resolve(strict=True)
        except (OSError, RuntimeError):
            if entry.suffix in weight_suffixes:
                return None
            continue
        if target.is_file():
            files.append(entry)
    return files


def _scan_weight_files(folder: Path) -> Optional[List[Path]]:
    """Every direct weight file of the folder, the conservative choice when no index is trusted."""
    files = _direct_weight_files(folder)
    if files is None:
        return None
    chosen = [f for f in files if f.suffix in _PRIMARY_WEIGHT_SUFFIXES]
    return chosen or [f for f in files if f.suffix in _FALLBACK_WEIGHT_SUFFIXES]


def _library_weight_set(folder: Path, names: Sequence[str]) -> Optional[List[Path]]:
    """The file set one library loads: its first present name; [] when none, None when an index is refused."""
    first = next((folder / n for n in names if (folder / n).is_file()), None)
    if first is None:
        return []
    if first.name.endswith(".index.json"):
        return _index_weight_files(folder, first)
    return [first]


def _loader_weight_sets(folder: Path, library: str) -> List[List[Path]]:
    """Candidate weight file sets the component's loader may read; the largest is counted, [] if refused.

    A known library reads exactly its own names, first present one wins. An unknown library may be
    either loader, so each library's pick is a candidate. A refused index leaves the component
    unsizable (empty list): no other file can stand in for the shards the loader would read.
    """
    libraries = [library] if library in _LOADER_WEIGHT_FILES else list(_LOADER_WEIGHT_FILES)
    picks = [_library_weight_set(folder, _LOADER_WEIGHT_FILES[lib]) for lib in libraries]
    if any(pick is None for pick in picks):
        return []
    candidates = [pick for pick in picks if pick]
    if candidates:
        return candidates
    scanned = _scan_weight_files(folder)
    return [scanned] if scanned else []


def _weight_file_bytes(weight_file: Path, bytes_per_param: Optional[int]) -> Optional[float]:
    """Bytes the file loads as, or None when it cannot be read (the component is then unsizable)."""
    params = None
    if bytes_per_param and weight_file.suffix == ".safetensors":
        params = read_safetensors_param_count(weight_file)
    if params is not None:
        return float(params * bytes_per_param)
    try:
        return float(weight_file.stat().st_size)
    except OSError:
        return None


def _folder_weight_gb(folder: Path, bytes_per_param: Optional[int] = None, library: str = "diffusers") -> float:
    """Weight GiB of the folder: its largest candidate file set, 0.0 (unsizable) when a file is unreadable."""
    totals = []
    weight_sets = _loader_weight_sets(folder, library)
    if not weight_sets:
        return 0.0
    for files in weight_sets:
        sizes = [_weight_file_bytes(f, bytes_per_param) for f in files]
        if any(size is None for size in sizes):
            return 0.0
        totals.append(sum(size for size in sizes if size is not None))
    return max(totals, default=0.0) / _BYTES_PER_GIB


def _resolve_component(root: Path, name: str) -> Tuple[Optional[Path], bool]:
    """(folder, escaped): the component directory when inside the model directory.

    escaped is True when the name resolves outside the model directory (a '../' or a symlink).
    """
    folder = (root / name).resolve()
    if folder != root and not folder.is_relative_to(root):
        return None, True
    return (folder if folder != root and folder.is_dir() else None), False


def _has_weight_entries(folder: Path) -> bool:
    """True when the folder holds any weight index or weight-suffixed entry, even a broken link."""
    suffixes = _PRIMARY_WEIGHT_SUFFIXES + _FALLBACK_WEIGHT_SUFFIXES
    try:
        names = [entry.name for entry in folder.iterdir()]
    except OSError:
        return True
    return any(name.endswith(".index.json") or Path(name).suffix in suffixes for name in names)


def _classify_components(root: Path, bytes_per_param: Optional[int]) -> Tuple[Dict[str, float], List[str]]:
    """(sizes of the sized in-root components, names that could not be sized).

    Unsized: components escaping the model directory, and contained folders that hold weight
    entries the sizer refused. A contained folder with no weight entries (tokenizer, scheduler,
    guider) is weightless and appears in neither.
    """
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    sizes: Dict[str, float] = {}
    unsized: List[str] = []
    if not isinstance(index, dict):
        return sizes, unsized
    for name, value in index.items():
        if not (isinstance(value, list) and len(value) == 2):
            continue
        folder, is_escaped = _resolve_component(root, str(name))
        if is_escaped:
            unsized.append(name)
        elif folder is not None:
            size = _folder_weight_gb(folder, bytes_per_param, str(value[0]))
            if size > 0:
                sizes[name] = size
            elif _has_weight_entries(folder):
                unsized.append(name)
    return sizes, unsized


def _local_component_sizes(model_path: str, bytes_per_param: Optional[int]) -> Tuple[Dict[str, float], List[str]]:
    root = Path(model_path).resolve()
    try:
        if not (root / "model_index.json").is_file():
            return {}, []
        return _classify_components(root, bytes_per_param)
    except (OSError, ValueError):
        return {}, []


def pipeline_component_sizes_gb(model_path: str, bytes_per_param: Optional[int] = None) -> Dict[str, float]:
    """Weight size in GiB per component of a local diffusers folder, else {}.

    Each component is sized from the files its loader reads (the index weight_map, or the one
    weights file), so duplicate shard sets and root checkpoints are not counted. With
    bytes_per_param (the load dtype's byte width) sizes are parameters x bytes when the
    safetensors headers are readable, since float32 files load as 16-bit; otherwise file size.
    Folders without any weight entries (tokenizer, scheduler) are left out. A component that
    escapes the model directory, or whose weights were refused, counts as the largest component
    found here; pipeline_unsizable_components names them so the RAM guard can refuse instead.
    """
    sizes, unsized = _local_component_sizes(model_path, bytes_per_param)
    largest = max(sizes.values(), default=0.0)
    for name in unsized:
        sizes[name] = largest
    return sizes


def pipeline_unsizable_components(model_path: str) -> List[str]:
    """Components of a local diffusers folder whose weight size could not be determined."""
    return _local_component_sizes(model_path, None)[1]


def catalog_size_gb(model: str) -> Optional[float]:
    """Catalog download size (GB) of a model given as a repo id or its local folder, else None."""
    from hftool.core.custom_models import load_custom_models
    from hftool.core.download import get_model_path
    from hftool.core.models import MODEL_REGISTRY

    wanted = Path(model).resolve()
    for registry in (MODEL_REGISTRY, load_custom_models()):
        for models in registry.values():
            for info in models.values():
                if info.repo_id.lower() == model.lower() or get_model_path(info.repo_id).resolve() == wanted:
                    return float(info.size_gb) if info.size_gb and info.size_gb > 0 else None
    return None


def offload_precheck_gb(
    model_path: str,
    bytes_per_param: Optional[int],
    *,
    exclude: Sequence[str] = (),
    catalog_gb: Optional[float] = None,
) -> Optional[float]:
    """Weight GiB the offload RAM pre-check must cover, None for a model that is not a local folder.

    Refuses (HFToolError) when a component cannot be sized and no catalog size is known, and when a
    local pipeline sizes to nothing; a known catalog size stands in for what cannot be sized, so a
    crafted index cannot pass the check silently. A non-local path answers the catalog size, else None.
    With exclude (components that stay on GPUs) an all-zero remainder is a valid answer.
    """
    sizes = pipeline_component_sizes_gb(model_path, bytes_per_param)
    unsized = [name for name in pipeline_unsizable_components(model_path) if name not in exclude]
    if not sizes and not (Path(model_path) / "model_index.json").is_file():
        return float(catalog_gb) if catalog_gb and not exclude else None
    if unsized and not catalog_gb:
        raise HFToolError(
            f"Cannot tell how much system RAM this model needs for CPU offload: "
            f"the weights of {', '.join(sorted(unsized))} cannot be sized.",
            suggestion="Keep every component folder inside the model directory with its weight files, "
            "or choose a catalog model.",
        )
    kept = {name: size for name, size in sizes.items() if name not in exclude}
    if unsized:
        return max(float(catalog_gb), sum(kept.values()))
    return sum(kept.values()) if exclude else offload_weights_gb(kept, catalog_gb)
