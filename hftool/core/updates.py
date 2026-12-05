"""Check installed models for newer upstream revisions and apply updates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional

from hftool.core.custom_models import is_custom_model, set_custom_model_revision
from hftool.core.download import (
    download_model_with_progress,
    get_download_status,
    get_hf_token,
    get_installed_revision,
)
from hftool.core.models import get_all_models

STATE_CURRENT = "current"
STATE_UPDATE_AVAILABLE = "update_available"
STATE_UNKNOWN = "unknown"
STATE_ERROR = "error"


@dataclass(frozen=True)
class ModelUpdateStatus:
    """Update state of one installed model."""

    task: str
    key: str
    repo_id: str
    installed_revision: Optional[str]
    target_revision: Optional[str]
    upstream_revision: Optional[str]
    state: str
    pinned: bool
    message: str = ""


def _default_api() -> Any:
    from huggingface_hub import HfApi

    return HfApi(token=get_hf_token())


def _evaluate(task: str, key: str, info: Any, api: Any) -> ModelUpdateStatus:
    repo_id = info.repo_id
    installed = get_installed_revision(repo_id)
    custom = is_custom_model(repo_id)
    pinned = bool(info.revision) and not custom
    try:
        upstream = api.model_info(repo_id).sha
    except Exception as exc:  # noqa: BLE001 - report per model, keep checking the rest
        return ModelUpdateStatus(task, key, repo_id, installed, info.revision if pinned else None,
                                 None, STATE_ERROR, pinned, str(exc))

    target = info.revision if pinned else upstream
    if pinned:
        state = STATE_CURRENT if installed == target else STATE_UPDATE_AVAILABLE
    elif installed is None:
        state = STATE_UNKNOWN
    else:
        state = STATE_CURRENT if installed == upstream else STATE_UPDATE_AVAILABLE
    messages = {
        STATE_CURRENT: "Up to date",
        STATE_UPDATE_AVAILABLE: "Update available",
        STATE_UNKNOWN: "Installed revision unknown",
    }
    return ModelUpdateStatus(task, key, repo_id, installed, target, upstream, state, pinned, messages[state])


def check_model_updates(api: Any = None) -> List[ModelUpdateStatus]:
    """Compare every installed model with its target revision."""
    results: List[ModelUpdateStatus] = []
    client = api
    for task, models in get_all_models().items():
        for key, info in models.items():
            if get_download_status(info.repo_id) == "not downloaded":
                continue
            if client is None:
                client = _default_api()
            results.append(_evaluate(task, key, info, client))
    return results


@dataclass(frozen=True)
class UpdateCheckSummary:
    """Human-readable outcome of an update check; severity uses Textual's names."""

    total: int
    updates: int
    errors: int
    message: str
    severity: str


def summarize_update_check(statuses: List[ModelUpdateStatus]) -> UpdateCheckSummary:
    """Summarize check results so failed lookups are never reported as up to date."""
    total = len(statuses)
    updates = sum(1 for s in statuses if s.state == STATE_UPDATE_AVAILABLE)
    failed = [s for s in statuses if s.state == STATE_ERROR]
    errors = len(failed)

    if total == 0:
        return UpdateCheckSummary(0, 0, 0, "No downloaded models to check", "information")
    if errors == total:
        first = failed[0].message or "unknown error"
        return UpdateCheckSummary(
            total, 0, errors, f"Update check failed for all {total} models: {first}", "error"
        )
    if updates and errors:
        message = f"{updates} updates available; {errors} models could not be checked"
        return UpdateCheckSummary(total, updates, errors, message, "warning")
    if updates:
        return UpdateCheckSummary(total, updates, 0, f"{updates} updates available", "information")
    if errors:
        message = f"{errors} models could not be checked; the others are up to date"
        return UpdateCheckSummary(total, 0, errors, message, "warning")
    return UpdateCheckSummary(total, 0, 0, "All models are up to date", "information")


def apply_model_update(
    status: ModelUpdateStatus,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download the target revision of a model (only changed files are fetched)."""
    if status.target_revision is None:
        raise ValueError(f"No target revision known for {status.repo_id}")
    info = get_all_models().get(status.task, {}).get(status.key)
    if info is None:
        raise ValueError(f"Unknown model: {status.task}/{status.key}")
    path = download_model_with_progress(
        repo_id=status.repo_id,
        size_gb=info.size_gb,
        revision=status.target_revision,
        ignore_patterns=info.ignore_patterns,
        force=True,
        progress_callback=progress_callback,
    )
    if is_custom_model(status.repo_id):
        set_custom_model_revision(status.repo_id, status.target_revision)
    return path
