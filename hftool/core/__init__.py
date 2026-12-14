"""Core module for hftool - device detection, registry, and pipeline management."""

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

if TYPE_CHECKING:  # static analysers only; the runtime imports stay lazy (see _EXPORTS)
    from hftool.core.batch import BatchResult, load_batch_inputs, load_batch_json, process_batch
    from hftool.core.benchmark import BenchmarkResult, load_benchmarks, run_benchmark, save_benchmark
    from hftool.core.device import detect_device, get_device_info, get_optimal_dtype
    from hftool.core.download import (
        download_model,
        download_model_with_progress,
        ensure_model_available,
        get_model_path,
        get_models_dir,
        is_model_downloaded,
    )
    from hftool.core.metadata import create_metadata, embed_metadata, read_metadata
    from hftool.core.models import (
        MODEL_REGISTRY,
        ModelInfo,
        ModelType,
        get_default_model_info,
        get_model_info,
        get_models_for_task,
    )
    from hftool.core.registry import TASK_REGISTRY, TaskConfig, get_task_config, list_tasks

# Resolved lazily via __getattr__ so importing lightweight submodules (such as
# hftool.core.completion during CLI startup) does not eagerly pull in
# hftool.core.device and torch before GPU visibility re-exec.
_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Device
    "detect_device": ("hftool.core.device", "detect_device"),
    "get_optimal_dtype": ("hftool.core.device", "get_optimal_dtype"),
    "get_device_info": ("hftool.core.device", "get_device_info"),
    # Registry
    "TASK_REGISTRY": ("hftool.core.registry", "TASK_REGISTRY"),
    "TaskConfig": ("hftool.core.registry", "TaskConfig"),
    "get_task_config": ("hftool.core.registry", "get_task_config"),
    "list_tasks": ("hftool.core.registry", "list_tasks"),
    # Models
    "MODEL_REGISTRY": ("hftool.core.models", "MODEL_REGISTRY"),
    "ModelInfo": ("hftool.core.models", "ModelInfo"),
    "ModelType": ("hftool.core.models", "ModelType"),
    "get_models_for_task": ("hftool.core.models", "get_models_for_task"),
    "get_model_info": ("hftool.core.models", "get_model_info"),
    "get_default_model_info": ("hftool.core.models", "get_default_model_info"),
    # Download
    "get_models_dir": ("hftool.core.download", "get_models_dir"),
    "get_model_path": ("hftool.core.download", "get_model_path"),
    "is_model_downloaded": ("hftool.core.download", "is_model_downloaded"),
    "download_model": ("hftool.core.download", "download_model"),
    "download_model_with_progress": ("hftool.core.download", "download_model_with_progress"),
    "ensure_model_available": ("hftool.core.download", "ensure_model_available"),
    # Metadata
    "embed_metadata": ("hftool.core.metadata", "embed_metadata"),
    "read_metadata": ("hftool.core.metadata", "read_metadata"),
    "create_metadata": ("hftool.core.metadata", "create_metadata"),
    # Benchmark
    "run_benchmark": ("hftool.core.benchmark", "run_benchmark"),
    "BenchmarkResult": ("hftool.core.benchmark", "BenchmarkResult"),
    "load_benchmarks": ("hftool.core.benchmark", "load_benchmarks"),
    "save_benchmark": ("hftool.core.benchmark", "save_benchmark"),
    # Batch
    "process_batch": ("hftool.core.batch", "process_batch"),
    "load_batch_inputs": ("hftool.core.batch", "load_batch_inputs"),
    "load_batch_json": ("hftool.core.batch", "load_batch_json"),
    "BatchResult": ("hftool.core.batch", "BatchResult"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
