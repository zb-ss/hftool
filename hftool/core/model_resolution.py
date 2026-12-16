"""Resolve a ``-m <model>`` argument to a catalog entry, a local path or a Hub repo id.

Rule: explicit path syntax (leading ``.`` or ``~``, or an absolute path) is a local path.
Otherwise a catalog match wins, even when a same-named local path exists. A name that
matches no catalog entry is a local path only when it exists on disk.
"""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Set, Tuple

import click

from hftool.utils.errors import HFToolError, sanitize_path

if TYPE_CHECKING:
    from hftool.core.models import ModelInfo


@dataclass(frozen=True)
class ResolvedModel:
    """Result of resolving a model argument.

    Attributes:
        reference: Catalog or Hub repo id, or the ``~``-expanded local path.
        info: Catalog entry; None for a local path or an unknown Hub repo id.
        is_local: True means load ``reference`` from disk and never download.
    """

    reference: str
    info: Optional["ModelInfo"]
    is_local: bool


def is_explicit_path(model: str) -> bool:
    """Return True when the value is written as a filesystem path."""
    return model.startswith((".", "~")) or os.path.isabs(model)


def shadowed_path_note(model: str) -> str:
    """One-line note shown when a catalog entry wins over a same-named local path."""
    return (
        f"Note: '{model}' is a catalog model, so the catalog entry is used. "
        f"A local path with the same name exists; pass ./{model} to load it instead."
    )


def local_path_note(model: str) -> str:
    """One-line note shown when a bare name that is not a catalog model loads a local path."""
    return f"Note: '{model}' is not a catalog model, so the local path with that name is loaded."


# Notes already printed by this process; batch runs resolve the same model once per entry.
_printed_notes: Set[Tuple[str, str, str]] = set()


def _reset_printed_notes() -> None:
    """Forget which notes were printed (for tests)."""
    _printed_notes.clear()


def _note_once(kind: str, model: str, local_path: str, message: str) -> None:
    key = (kind, model, os.path.abspath(local_path))
    if key in _printed_notes:
        return
    _printed_notes.add(key)
    click.echo(message, err=True)


def _lookup_catalog(task: str, model: str) -> Optional["ModelInfo"]:
    """Catalog lookup that also accepts a different letter case (case-insensitive file systems)."""
    # Imported here so tests that patch hftool.core.models.get_model_info take effect.
    from hftool.core.models import get_model_info

    try:
        return get_model_info(task, model)
    except ValueError:
        pass
    lowered = model.lower()
    if lowered == model:
        return None
    try:
        return get_model_info(task, lowered)
    except ValueError:
        return None


def resolve_model_argument(task: str, model: str) -> ResolvedModel:
    """Resolve a model argument for a task.

    Prints a one-time note to stderr when a catalog entry wins over a same-named local path,
    or when a name that is not in the catalog loads a local path.

    Args:
        task: Task name used for the catalog lookup.
        model: Raw ``-m`` value.
    """
    local_path = os.path.expanduser(model)
    exists_locally = os.path.exists(local_path)

    if is_explicit_path(model):
        if exists_locally:
            return ResolvedModel(local_path, None, True)
        raise HFToolError(
            f"Model path not found: {sanitize_path(local_path)}",
            suggestion="Check the path, or pass a catalog model name (hftool models -t <task>).",
            sanitize=False,
        )

    info = _lookup_catalog(task, model)
    if info is None:
        if exists_locally:
            _note_once("local", model, local_path, local_path_note(model))
            return ResolvedModel(local_path, None, True)
        return ResolvedModel(model, None, False)

    if exists_locally:
        _note_once("shadowed", model, local_path, shadowed_path_note(model))
    return ResolvedModel(info.repo_id, info, False)
