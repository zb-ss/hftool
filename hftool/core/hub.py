"""Live Hugging Face Hub search (never mixed into the packaged model catalog).

Results carry an estimated VRAM requirement and a fit classification computed
through ``plan_gpu_placement``, so the GPU placement policy stays the single
source of truth. ``trust_remote_code`` is never passed or enabled here.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from hftool.core.config import get_runtime_setting
from hftool.core.device import GPUInfo, plan_gpu_placement
from hftool.core.registry import TASK_REGISTRY
from hftool.utils.errors import HFToolError

# Hub pipeline tags whose hftool task has a different name.
HUB_TAG_ALIASES: Dict[str, str] = {
    "image-text-to-text": "vision-language",
    "text-to-audio": "text-to-speech",
}

# hftool tasks that have no Hub pipeline tag of their own name.
_TASKS_WITHOUT_NATIVE_TAG = frozenset({"vision-language", "voiceover"})

_GIB = 1024 ** 3
_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")

_DTYPE_BYTES: Dict[str, int] = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
}

_LIST_EXPAND = [
    "pipeline_tag", "tags", "downloads", "likes", "gated",
    "library_name", "sha", "safetensors", "usedStorage",
]

_FIT_VALUES_THAT_FIT = ("single_gpu", "multi_gpu")


@dataclass(frozen=True)
class HubModel:
    """One Hub repository with the derived size, VRAM and fit information."""

    repo_id: str
    pipeline_tag: Optional[str]
    task: Optional[str]
    license: Optional[str]
    size_gb: Optional[float]
    estimated_vram_gb: Optional[float]
    fit: str
    downloads: int
    likes: int
    gated: bool
    library: Optional[str]
    sha: Optional[str]
    # None when unknown (search listings do not carry file names).
    has_safetensors: Optional[bool] = None


def infer_task(pipeline_tag: Optional[str]) -> Optional[str]:
    """Map a Hub pipeline tag to an hftool task name, or None."""
    if not pipeline_tag:
        return None
    if pipeline_tag in HUB_TAG_ALIASES:
        return HUB_TAG_ALIASES[pipeline_tag]
    return pipeline_tag if pipeline_tag in TASK_REGISTRY else None


def hub_tags_for_task(task: str) -> List[str]:
    """Hub pipeline tags that map to an hftool task (reverse of infer_task)."""
    tags = [tag for tag, name in HUB_TAG_ALIASES.items() if name == task]
    if task in TASK_REGISTRY and task not in _TASKS_WITHOUT_NATIVE_TAG:
        tags.append(task)
    return tags


def _string_list(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value else []
    return [str(item) for item in value or []]


def has_safetensors_weights(file_names: Sequence[str]) -> bool:
    """Whether a file list contains safetensors weights."""
    return any(name.lower().endswith(".safetensors") for name in file_names)


def hub_ignore_patterns(has_safetensors: Optional[bool], allow_pickle: bool = False) -> List[str]:
    """Download ignore patterns for a Hub-installed model.

    Alternative formats are always skipped. Pickle weights are skipped too when
    safetensors exist, or when the user did not explicitly allow them.
    """
    patterns = _string_list(get_runtime_setting("hub", "ignore_patterns", user_only=True))
    if has_safetensors or not allow_pickle:
        patterns += _string_list(get_runtime_setting("hub", "pickle_patterns", user_only=True))
    return patterns


def estimate_vram_gb(weights_gb: float) -> float:
    """Estimate VRAM needed from the weight size, with the configured overhead."""
    return weights_gb * float(get_runtime_setting("hub", "vram_overhead_factor"))


def classify_fit(
    required_vram_gb: Optional[float],
    gpus: Optional[Sequence[GPUInfo]] = None,
) -> str:
    """Classify how a model fits: unknown, no_gpu, single_gpu, multi_gpu, cpu_offload."""
    if required_vram_gb is None:
        return "unknown"
    placement = plan_gpu_placement(required_vram_gb, gpus=gpus)
    if placement.selection.gpu is None:
        return "no_gpu"
    return {
        "single": "single_gpu",
        "multi_gpu": "multi_gpu",
        "cpu_offload": "cpu_offload",
    }.get(placement.mode, "unknown")


def _network_errors() -> tuple:
    errors: List[type] = [OSError]
    try:
        import httpx

        errors.append(httpx.HTTPError)
    except ImportError:
        pass
    try:
        from huggingface_hub.errors import HfHubHTTPError

        errors.append(HfHubHTTPError)
    except ImportError:
        pass
    return tuple(errors)


def _unreachable(error: Exception) -> HFToolError:
    return HFToolError(
        "Could not reach the Hugging Face Hub",
        suggestion="Check your network connection and HF_HUB_OFFLINE.",
        original_error=error,
    )


def _default_api() -> Any:
    from huggingface_hub import HfApi

    from hftool.core.download import get_hf_token

    return HfApi(token=get_hf_token())


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _safetensors_gb(item: Any) -> Optional[float]:
    """Weight size in GiB from safetensors parameter counts, or None."""
    safetensors = _field(item, "safetensors")
    parameters = _field(safetensors, "parameters") if safetensors else None
    if not parameters:
        return None
    total = sum(count * _DTYPE_BYTES.get(str(dtype).upper(), 2) for dtype, count in parameters.items())
    return total / _GIB if total > 0 else None


def _license_from_tags(tags: Optional[Sequence[str]]) -> Optional[str]:
    for tag in tags or []:
        if tag.startswith("license:"):
            return tag[len("license:"):]
    return None


def _build_model(item: Any, size_gb: Optional[float], gpus: Optional[Sequence[GPUInfo]]) -> HubModel:
    weights_gb = _safetensors_gb(item)
    if weights_gb is None:
        weights_gb = size_gb
    vram = estimate_vram_gb(weights_gb) if weights_gb is not None else None
    pipeline_tag = _field(item, "pipeline_tag")
    return HubModel(
        repo_id=_field(item, "id") or _field(item, "modelId"),
        pipeline_tag=pipeline_tag,
        task=infer_task(pipeline_tag),
        license=_license_from_tags(_field(item, "tags")),
        size_gb=size_gb,
        estimated_vram_gb=vram,
        fit=classify_fit(vram, gpus),
        downloads=int(_field(item, "downloads") or 0),
        likes=int(_field(item, "likes") or 0),
        gated=bool(_field(item, "gated")),
        library=_field(item, "library_name"),
        sha=_field(item, "sha"),
    )


def _list_models(api: Any, **kwargs: Any) -> List[Any]:
    """Call api.list_models, dropping usedStorage if the installed version rejects it."""
    try:
        return list(api.list_models(expand=list(_LIST_EXPAND), **kwargs))
    except (TypeError, ValueError):
        reduced = [name for name in _LIST_EXPAND if name != "usedStorage"]
        return list(api.list_models(expand=reduced, **kwargs))


def _collect_listings(api: Any, tags: List[Optional[str]], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """One Hub listing per pipeline tag, merged by model id."""
    merged: Dict[str, Any] = {}
    for tag in tags:
        call_kwargs = dict(kwargs)
        if tag:
            call_kwargs["pipeline_tag"] = tag
        for item in _list_models(api, **call_kwargs):
            merged.setdefault(_field(item, "id") or _field(item, "modelId"), item)
    return merged


def search_hub(
    query: str = "",
    task: Optional[str] = None,
    license: Optional[str] = None,
    max_size_gb: Optional[float] = None,
    fits_vram_only: bool = False,
    limit: Optional[int] = None,
    api: Any = None,
    gpus: Optional[Sequence[GPUInfo]] = None,
) -> List[HubModel]:
    """Search the live Hub, filtered by task, licence, size and VRAM fit."""
    if limit is None:
        limit = int(get_runtime_setting("hub", "search_limit"))
    tags: List[Optional[str]] = hub_tags_for_task(task) if task else [None]
    if task and not tags:
        return []
    kwargs: Dict[str, Any] = {"search": query or None, "sort": "downloads", "limit": limit}
    if license:
        kwargs["filter"] = f"license:{license}"

    try:
        merged = _collect_listings(api if api is not None else _default_api(), tags, kwargs)
    except _network_errors() as error:
        raise _unreachable(error) from error

    ranked = sorted(merged.values(), key=lambda item: int(_field(item, "downloads") or 0), reverse=True)
    results: List[HubModel] = []
    for item in ranked[:limit]:
        used = _field(item, "used_storage")
        if used is None:
            used = _field(item, "usedStorage")
        size_gb = used / _GIB if used else _safetensors_gb(item)
        model = _build_model(item, size_gb, gpus)
        if max_size_gb is not None and (model.size_gb is None or model.size_gb > max_size_gb):
            continue
        if fits_vram_only and model.fit not in _FIT_VALUES_THAT_FIT:
            continue
        results.append(model)
    return results


def get_hub_model(repo_id: str, api: Any = None, gpus: Optional[Sequence[GPUInfo]] = None) -> HubModel:
    """Fetch one repository with its pinned commit sha and total file size."""
    if not _REPO_ID_PATTERN.match(repo_id or "") or ".." in repo_id:
        raise ValueError(f"Invalid Hugging Face repo id: {repo_id!r}")
    try:
        api = api if api is not None else _default_api()
        info = api.model_info(repo_id, files_metadata=True)
    except _network_errors() as error:
        raise _unreachable(error) from error

    total_bytes = sum(_field(sibling, "size") or 0 for sibling in _field(info, "siblings") or [])
    size_gb = total_bytes / _GIB if total_bytes else None
    model = _build_model(info, size_gb, gpus)
    names = [_field(sibling, "rfilename") or "" for sibling in _field(info, "siblings") or []]
    fields = {**model.__dict__, "has_safetensors": has_safetensors_weights(names)}
    if not model.repo_id:
        fields["repo_id"] = repo_id
    return HubModel(**fields)
