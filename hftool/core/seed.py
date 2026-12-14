"""Seed resolution shared by the CLI and the frontend-agnostic executor."""

import random
from typing import Any, Dict, Optional

from hftool.utils.errors import HFToolError

MAX_SEED = 2**32 - 1


def _coerce_seed(value: Any) -> int:
    """Convert a user-provided seed to an int, rejecting anything that is not integral."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise HFToolError(
        f"Seed must be an integer, got {value!r}",
        suggestion="Pass a whole number, for example --seed 42",
    )


def resolve_run_seed(seed: Optional[Any], extra_kwargs: Dict[str, Any]) -> int:
    """Return the seed for a run and store it in ``extra_kwargs["seed"]``.

    The top-level ``seed`` wins over ``extra_kwargs["seed"]``; without either a random seed is
    drawn. ``generator_seed`` is never used as the reported seed, and the ``seed`` key is not
    added when the caller supplied ``generator_seed`` alone.
    """
    chosen = seed if seed is not None else extra_kwargs.get("seed")
    resolved = random.randint(0, MAX_SEED) if chosen is None else _coerce_seed(chosen)
    if "seed" in extra_kwargs or "generator_seed" not in extra_kwargs:
        extra_kwargs["seed"] = resolved
    return resolved
