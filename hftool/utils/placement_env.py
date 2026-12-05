"""Interpretation of the placement environment variables, with no torch or diffusers import.

HFTOOL_MULTI_GPU and HFTOOL_CPU_OFFLOAD are read by the CLI, the executor, the task handlers
and the Docker launcher. This module is the single place that knows which values mean what, so
the Docker launcher can use it without loading torch. hftool.core.device re-exports the helpers.
"""

import os
from typing import Optional

_MULTI_GPU_ON = frozenset({"1", "true", "yes", "balanced"})
_CPU_OFFLOAD_ON = frozenset({"1", "2", "true", "yes"})
_OFF = frozenset({"0", "false", "no"})

# Every value a setting may carry (on or off); anything else is not forwarded to containers.
CPU_OFFLOAD_VALID_VALUES = _CPU_OFFLOAD_ON | _OFF
MULTI_GPU_VALID_VALUES = _MULTI_GPU_ON | _OFF

# Set to "1" only by hftool's own planner when it chose multi-GPU sharding, never by the user.
# Without it, HFTOOL_MULTI_GPU=1 is the user's explicit request and wins over an explicit offload.
PLANNED_MULTI_GPU_ENV = "HFTOOL_PLANNED_MULTI_GPU"

# Set while a run is pinned to one GPU by the user; the OOM ladder must not widen such a run.
GPU_PINNED_ENV = "HFTOOL_GPU_PINNED"


def _normalize(value: Optional[str]) -> str:
    return (value or "").strip().lower()


def cpu_offload_setting(value: Optional[str]) -> str:
    """The HFTOOL_CPU_OFFLOAD value, trimmed and lower-cased ("" when unset)."""
    return _normalize(value)


def is_multi_gpu_value(value: Optional[str]) -> bool:
    """True when an HFTOOL_MULTI_GPU value asks for sharding (1, true, yes or balanced)."""
    return _normalize(value) in _MULTI_GPU_ON


def is_cpu_offload_value(value: Optional[str]) -> bool:
    """True when an HFTOOL_CPU_OFFLOAD value asks for model (1) or sequential (2) offload."""
    return _normalize(value) in _CPU_OFFLOAD_ON


def is_off_value(value: Optional[str]) -> bool:
    """True when a placement setting value is an explicit 0, false or no."""
    return _normalize(value) in _OFF


def is_multi_gpu_disabled() -> bool:
    """True when the user explicitly set HFTOOL_MULTI_GPU to 0, false or no."""
    return is_off_value(os.environ.get("HFTOOL_MULTI_GPU"))


def is_cpu_offload_disabled() -> bool:
    """True when the user explicitly set HFTOOL_CPU_OFFLOAD to 0, false or no."""
    return is_off_value(os.environ.get("HFTOOL_CPU_OFFLOAD"))


def is_multi_gpu_requested() -> bool:
    """True when HFTOOL_MULTI_GPU in the environment asks for sharding."""
    return is_multi_gpu_value(os.environ.get("HFTOOL_MULTI_GPU"))


def is_cpu_offload_requested() -> bool:
    """True when HFTOOL_CPU_OFFLOAD in the environment asks for model (1) or sequential (2) offload."""
    return is_cpu_offload_value(os.environ.get("HFTOOL_CPU_OFFLOAD"))


def is_valid_cpu_offload_setting(value: Optional[str]) -> bool:
    """True when a value is a recognised HFTOOL_CPU_OFFLOAD setting."""
    return _normalize(value) in CPU_OFFLOAD_VALID_VALUES


def is_valid_multi_gpu_setting(value: Optional[str]) -> bool:
    """True when a value is a recognised HFTOOL_MULTI_GPU setting."""
    return _normalize(value) in MULTI_GPU_VALID_VALUES
