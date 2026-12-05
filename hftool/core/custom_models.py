"""User-local registry of Hub models installed outside the packaged catalog.

The file lives at ``<config dir>/custom-models.json`` and is user state; the
packaged catalog is never loaded from anywhere else. Entries are exposed as
``ModelInfo`` objects keyed by repo id and merged into model lookup by
``hftool.core.models``.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from hftool.core.config import get_config_dir, get_runtime_setting
from hftool.core.hub import hub_ignore_patterns
from hftool.core.models import MODEL_REGISTRY, ModelInfo, ModelType
from hftool.core.registry import TASK_REGISTRY

CUSTOM_MODELS_FILENAME = "custom-models.json"
_FORMAT_VERSION = 1
# Display precision, not a tunable: the floor is the smallest value one decimal can show,
# so a non-zero estimate never renders as "0+ GB".
_VRAM_DECIMALS = 1
_DESCRIPTION = "Installed from the Hugging Face Hub (not in the hftool catalog)"

_cache: Dict[str, Any] = {"signature": None, "models": {}}


def get_custom_models_path() -> Path:
    """Return the path of the custom models file."""
    return get_config_dir() / CUSTOM_MODELS_FILENAME


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)


def _read_document(path: Path) -> Dict[str, Dict[str, Any]]:
    """Return the raw ``models`` mapping, or {} when missing or malformed."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        models = document["models"]
        if not isinstance(models, dict) or not all(isinstance(v, dict) for v in models.values()):
            raise ValueError("'models' must map repo ids to objects")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError) as error:
        _warn(f"ignoring malformed custom models file {path}: {error}")
        return {}
    return models


def _round_vram(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(max(float(value), 10 ** -_VRAM_DECIMALS), _VRAM_DECIMALS)


def _min_size_gb() -> float:
    return float(get_runtime_setting("custom_models", "min_size_gb"))


def _to_model_info(repo_id: str, entry: Dict[str, Any]) -> ModelInfo:
    library = entry.get("library")
    return ModelInfo(
        repo_id=repo_id,
        name=repo_id.split("/")[-1],
        model_type=ModelType.DIFFUSERS if library == "diffusers" else ModelType.TRANSFORMERS,
        size_gb=max(float(entry.get("size_gb") or 0.0), _min_size_gb()),
        description=_DESCRIPTION,
        revision=entry.get("revision"),
        gated=bool(entry.get("gated", False)),
        status="experimental",
        license=entry.get("license"),
        commercial_use=None,
        min_vram_gb=_round_vram(entry.get("min_vram_gb")),
        use_case="Hub model",
        ignore_patterns=hub_ignore_patterns(entry.get("has_safetensors"), bool(entry.get("allow_pickle", False))),
    )


def _signature(path: Path) -> Optional[Tuple[str, int, int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path), stat.st_mtime_ns, stat.st_size)


def load_custom_models() -> Dict[str, Dict[str, ModelInfo]]:
    """Return task -> repo id -> ModelInfo; identical objects while the file is unchanged."""
    path = get_custom_models_path()
    signature = _signature(path)
    if signature is None:
        _cache.update(signature=None, models={})
        return {}
    if _cache["signature"] == signature:
        return _cache["models"]

    result: Dict[str, Dict[str, ModelInfo]] = {}
    for repo_id, entry in _read_document(path).items():
        task = entry.get("task")
        if task not in TASK_REGISTRY:
            _warn(f"ignoring custom model '{repo_id}' with unknown task '{task}'")
            continue
        try:
            result.setdefault(task, {})[repo_id] = _to_model_info(repo_id, entry)
        except (TypeError, ValueError) as error:
            _warn(f"ignoring custom model '{repo_id}': {error}")
    _cache.update(signature=signature, models=result)
    return result


def _write_models(models: Dict[str, Dict[str, Any]]) -> None:
    path = get_custom_models_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"version": _FORMAT_VERSION, "models": models}, indent=2, sort_keys=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".custom-models-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _lookup_entry(models: Dict[str, Dict[str, Any]], repo_id: str) -> Optional[str]:
    lowered = repo_id.lower()
    return next((key for key in models if key.lower() == lowered), None)


def _find_catalog_entry(repo_id: str) -> Optional[Tuple[str, str]]:
    """Find a repo in the packaged catalog only (custom models excluded)."""
    lowered = repo_id.lower()
    for task, models in MODEL_REGISTRY.items():
        for key, info in models.items():
            if info.repo_id.lower() == lowered:
                return task, key
    return None


def _check_registrable(hub_model: Any, task: str, allow_pickle: bool) -> None:
    """Raise ValueError unless the Hub model may be registered for the task."""
    if task not in TASK_REGISTRY:
        raise ValueError(f"Unknown task: '{task}'")
    if not getattr(hub_model, "sha", None):
        raise ValueError(f"Hub model '{hub_model.repo_id}' has no commit sha to pin")
    if getattr(hub_model, "has_safetensors", None) is False and not allow_pickle:
        raise ValueError(
            f"'{hub_model.repo_id}' has no safetensors weights; pickle weights can execute code when loaded"
        )
    existing = _find_catalog_entry(hub_model.repo_id)
    if existing is not None:
        raise ValueError(
            f"'{hub_model.repo_id}' is already in the catalog as '{existing[1]}' for task '{existing[0]}'"
        )


def _custom_entry(hub_model: Any, task: str, allow_pickle: bool) -> Dict[str, Any]:
    """The custom-models document entry that pins a Hub model for a task."""
    return {
        "task": task,
        "revision": hub_model.sha,
        "size_gb": hub_model.size_gb,
        "min_vram_gb": _round_vram(hub_model.estimated_vram_gb),
        "license": hub_model.license,
        "gated": bool(hub_model.gated),
        "pipeline_tag": hub_model.pipeline_tag,
        "library": hub_model.library,
        "has_safetensors": getattr(hub_model, "has_safetensors", None),
        "allow_pickle": bool(allow_pickle),
        "added": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def add_custom_model(hub_model: Any, task: str, allow_pickle: bool = False) -> ModelInfo:
    """Register a Hub model for a task and return its ModelInfo.

    A repository known to have no safetensors weights is refused unless
    ``allow_pickle`` is set, because pickle weights execute code when loaded.
    """
    _check_registrable(hub_model, task, allow_pickle)
    models = _read_document(get_custom_models_path())
    stale_key = _lookup_entry(models, hub_model.repo_id)
    if stale_key is not None:
        del models[stale_key]
    models[hub_model.repo_id] = _custom_entry(hub_model, task, allow_pickle)
    _write_models(models)
    return load_custom_models()[task][hub_model.repo_id]


def remove_custom_model(repo_id: str) -> bool:
    """Forget a custom model; return whether it was registered."""
    models = _read_document(get_custom_models_path())
    key = _lookup_entry(models, repo_id)
    if key is None:
        return False
    del models[key]
    _write_models(models)
    return True


def set_custom_model_revision(repo_id: str, revision: str) -> None:
    """Record a new pinned revision for a custom model."""
    models = _read_document(get_custom_models_path())
    key = _lookup_entry(models, repo_id)
    if key is None:
        raise ValueError(f"'{repo_id}' is not a custom model")
    models[key]["revision"] = revision
    _write_models(models)


def is_custom_model(repo_id: str) -> bool:
    """Whether a repo id is registered as a custom model."""
    return _lookup_entry(_read_document(get_custom_models_path()), repo_id) is not None
