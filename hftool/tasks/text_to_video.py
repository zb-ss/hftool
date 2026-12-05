"""Text-to-video task handler.

Supports HunyuanVideo-1.5, CogVideoX, Wan2.2, LTX-2, and other diffusers-based video models.
"""

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple
from hftool.tasks.base import BaseTask, TextInputMixin
from hftool.io.output_handler import save_video
from hftool.utils.progress import console


class TextToVideoTask(TextInputMixin, BaseTask):
    """Handler for text-to-video generation using diffusers.

    Supported models:
    - HunyuanVideo-1.5 (hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-*)
    - CogVideoX (THUDM/CogVideoX-5b, THUDM/CogVideoX-5b-I2V)
    - Wan2.1/2.2 (Wan-AI/Wan2.1-T2V-*)
    - LTX-2 (Lightricks/LTX-2) - 19B audio-video foundation model (legacy, superseded by LTX-2.5)
    - And other diffusers-compatible video models
    """
    
    # Model-specific default configurations
    MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
        "HunyuanVideo-1.5": {
            "num_frames": 61,  # ~2.5 seconds at 24fps
            "num_inference_steps": 50,
            "guidance_scale": 6.0,
            "height": 480,
            "width": 848,  # 16:9 aspect ratio
        },
        "HunyuanVideo": {
            "num_frames": 61,
            "num_inference_steps": 50,
            "guidance_scale": 6.0,
        },
        "CogVideoX": {
            "num_frames": 49,
            "num_inference_steps": 50,
            "guidance_scale": 6.0,
        },
        "Wan2": {
            "num_frames": 81,
            "num_inference_steps": 50,
            "guidance_scale": 5.0,
        },
        "LTX-2": {
            "num_frames": 97,  # ~4 seconds at 24fps
            "num_inference_steps": 50,
            "guidance_scale": 3.0,
            "height": 512,
            "width": 768,  # Must be divisible by 32
        },
    }
    
    def __init__(
        self,
        device: str = "auto",
        dtype: Optional[str] = None,
        mode: str = "t2v"  # "t2v" for text-to-video, "i2v" for image-to-video
    ):
        super().__init__(device, dtype)
        self._model_name: Optional[str] = None
        self.mode = mode
    
    def _get_model_config(self, model: str) -> Dict[str, Any]:
        """Get default config for a specific model."""
        model_lower = model.lower()
        
        for key, config in self.MODEL_CONFIGS.items():
            if key.lower() in model_lower:
                return config.copy()
        
        # Default config for unknown models
        return {
            "num_frames": 49,
            "num_inference_steps": 50,
            "guidance_scale": 6.0,
        }
    
    def load_pipeline(self, model: str, **kwargs) -> Any:
        """Load a diffusers pipeline for text-to-video.

        Args:
            model: HuggingFace model name or local path
            **kwargs: Additional arguments for from_pretrained

        Returns:
            Loaded diffusers pipeline

        Environment Variables:
            HFTOOL_MULTI_GPU: Shard the pipeline across the discrete GPUs
                - "1", "true", "yes", "balanced": use device_map="balanced" with live per-GPU budgets
                - unset, "0", "false", "no": do not shard
            HFTOOL_CPU_OFFLOAD: CPU offload level
                - "0" or unset: load the whole model on the GPU
                - "1": model CPU offload
                - "2": sequential CPU offload (slowest; chosen only explicitly or after
                  out-of-memory retries)
            Before either offload mode the available system RAM and swap are checked,
            and the run is refused when it would spill too far into swap.
        """
        from hftool.core.video_decode import install_decode_fallback

        pipe = self._load_placed_pipeline(model, **kwargs)
        install_decode_fallback(pipe)
        return pipe

    def _load_placed_pipeline(self, model: str, **kwargs) -> Any:
        """Check dependencies, resolve the placement and load the pipeline on it."""
        from hftool.utils.deps import check_dependencies, check_ffmpeg
        check_dependencies(["diffusers", "torch", "accelerate"], extra="with_video")
        check_ffmpeg()

        from hftool.core.video_placement import MODE_MULTI_GPU

        device, dtype, gpus, mode = self._prepare_load(model)
        self._check_offload_ram(mode, model, dtype)

        load_kwargs = {"torch_dtype": dtype, **kwargs}
        if mode == MODE_MULTI_GPU:
            pipe, device = self._load_multi_gpu_or_fallback(model, dtype, gpus, load_kwargs, device)
            if pipe is not None:
                return pipe
            mode = self._single_gpu_mode(model, dtype)
        return self._load_and_place(model, dtype, mode, device, load_kwargs)

    def _prepare_load(self, model: str) -> Tuple[str, Any, List[Any], str]:
        """Resolve device, dtype, visible GPUs and the placement mode for a load."""
        import os
        from hftool.core.device import detect_device, get_all_gpus, configure_rocm_env
        from hftool.core.video_placement import resolve_video_placement_mode

        # Configure ROCm optimizations early (before any GPU operations)
        configure_rocm_env()

        device = self.device if self.device != "auto" else detect_device()
        dtype = self._resolve_dtype(device)
        self._model_name = model

        # A failed earlier attempt may still hold weights; free them so the budgets and the
        # RAM guard measure memory as it really is.
        self._release_gpu_memory()

        gpus = get_all_gpus() if str(device).startswith("cuda") else []
        self._enable_ladder_for_unplanned_runs(os)
        mode = resolve_video_placement_mode(os.environ, len(gpus))
        return self._concrete_device(device, gpus), dtype, gpus, mode

    def _single_gpu_mode(self, model: str, dtype: Any) -> str:
        """Placement mode after sharding was dropped; keeps the explicit offload setting and RAM guard."""
        import os
        from hftool.core.video_placement import resolve_video_placement_mode

        single_env = {k: v for k, v in os.environ.items() if k != "HFTOOL_MULTI_GPU"}
        mode = resolve_video_placement_mode(single_env, 1)
        self._check_offload_ram(mode, model, dtype)
        return mode

    def _resolve_dtype(self, device: str) -> Any:
        """The torch dtype requested for this task, or the best one for the device."""
        import torch
        from hftool.core.device import get_optimal_dtype

        if not self.dtype:
            return get_optimal_dtype(device)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return dtype_map.get(self.dtype, torch.bfloat16)

    def _check_offload_ram(self, mode: str, model: str, dtype: Any) -> None:
        """Refuse an offload mode whose model would not fit in the free system RAM."""
        from hftool.core.video_placement import catalog_size_gb, check_offload_memory, offload_precheck_gb

        if self._is_offload_mode(mode):
            check_offload_memory(offload_precheck_gb(model, dtype.itemsize, catalog_gb=catalog_size_gb(model)))

    @staticmethod
    def _is_offload_mode(mode: str) -> bool:
        from hftool.core.video_placement import MODE_MODEL_OFFLOAD, MODE_SEQUENTIAL_OFFLOAD

        return mode in (MODE_MODEL_OFFLOAD, MODE_SEQUENTIAL_OFFLOAD)

    def _load_multi_gpu_or_fallback(
        self, model: str, dtype, gpus: List[Any], load_kwargs: Dict[str, Any], device: str
    ) -> Any:
        """Shard when two GPUs have headroom; otherwise return (None, device of the single GPU to use)."""
        budgets = self._shard_budgets(gpus)
        if len(budgets) >= 2:
            pipe = self._load_sharded(model, dtype, budgets, load_kwargs)
            self._enable_vae_savings(pipe)
            return pipe, device
        console.info("Fewer than two GPUs have usable headroom; loading on a single GPU.")
        if budgets:
            device = f"cuda:{next(iter(budgets))}"
        return None, device

    def _load_and_place(self, model: str, dtype, mode: str, device: str, load_kwargs: Dict[str, Any]) -> Any:
        """Load the pipeline on one device, re-checking RAM after an offload-mode load."""
        from hftool.core.video_placement import check_memory_after_load, read_system_memory
        from hftool.utils.errors import HFToolError

        offloading = self._is_offload_mode(mode)
        memory_before = read_system_memory() if offloading else None
        pipe = self._load_family_pipeline(model, dtype, **load_kwargs)
        if offloading:
            try:
                check_memory_after_load(memory_before, read_system_memory())
            except HFToolError:
                # Drop the weights before the error propagates so the OOM ladder or caller starts clean.
                pipe = None
                self._release_gpu_memory()
                raise
        self._enable_vae_savings(pipe)
        self._apply_placement(pipe, mode, device)
        return pipe

    @staticmethod
    def _enable_ladder_for_unplanned_runs(os_module: Any) -> None:
        """Let an out-of-memory error walk the placement ladder when nothing planned the run.

        Local paths and unregistered repo ids skip the catalog-based planner, so no placement
        variable is set; without this an OOM on the default single-GPU load would simply fail.
        A run the user pinned to one GPU (marked by the executor or CLI) gets the ladder too;
        escalate_placement_after_oom skips the sharding step for it, so it ends at CPU offload
        on that GPU.
        """
        from hftool.utils.placement_env import is_off_value

        environ = os_module.environ
        placement_vars = ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD", "HFTOOL_AUTO_PLACEMENT")
        # An explicit HFTOOL_MULTI_GPU=0 only rules out sharding; the offload steps stay available.
        is_set = [bool(environ.get(name)) for name in placement_vars]
        if is_off_value(environ.get("HFTOOL_MULTI_GPU")):
            is_set[0] = False
        if not any(is_set):
            environ["HFTOOL_AUTO_PLACEMENT"] = "1"

    @staticmethod
    def _concrete_device(device: str, gpus: List[Any]) -> str:
        """Turn a bare "cuda" into "cuda:N" for the GPU with the most usable headroom.

        Without an index, PyTorch and the offload helpers use GPU 0, which may be the display GPU.
        """
        from hftool.core.device import select_compute_gpu

        if str(device) != "cuda" or not gpus:
            return device
        index = select_compute_gpu(gpus=gpus).visible_index
        return device if index is None else f"cuda:{index}"

    @staticmethod
    def _shard_budgets(gpus: List[Any]) -> Dict[int, float]:
        """Per-GPU weight budgets (GB) for sharding, after the safety and working reserves."""
        from hftool.core.device import _selection_policy
        from hftool.core.video_placement import shard_gpu_budgets, shard_working_reserve_gb

        reserve_gb, display_penalty_gb = _selection_policy()
        return shard_gpu_budgets(
            gpus,
            safety_reserve_gb=reserve_gb,
            display_penalty_gb=display_penalty_gb,
            working_reserve_gb=shard_working_reserve_gb(),
        )

    @staticmethod
    def _does_not_fit_error(detail: str) -> Any:
        """The out-of-memory error that makes the OOM ladder continue to CPU offload."""
        import os

        from hftool.core.device import is_cpu_offload_disabled, is_multi_gpu_value
        from hftool.utils.errors import HFToolError

        if is_cpu_offload_disabled():
            suggestion = "HFTOOL_CPU_OFFLOAD=0 rules out offloading; unset it (or set 1) to offload model parts " \
                "to system RAM, or choose a smaller model."
        elif is_multi_gpu_value(os.environ.get("HFTOOL_MULTI_GPU")):
            suggestion = "Multi-GPU is still requested, so offload is ignored: unset HFTOOL_MULTI_GPU (or pick " \
                "one GPU with --gpu) and set HFTOOL_CPU_OFFLOAD=1 to offload model parts to system RAM, " \
                "or choose a smaller model."
        else:
            suggestion = "Set HFTOOL_CPU_OFFLOAD=1 to offload model parts to system RAM, or choose a smaller model."
        return HFToolError(
            f"Out of memory: the model does not fit across the visible GPUs ({detail}).",
            suggestion=suggestion,
        )

    def _load_sharded(self, model: str, dtype, budgets: Dict[int, float], load_kwargs: Dict[str, Any]) -> Any:
        """Load across GPUs: pipeline-level balanced map first, then a split transformer.

        Raises an out-of-memory HFToolError when neither arrangement keeps the weights on GPUs.
        """
        from hftool.core.video_placement import (
            catalog_size_gb, check_offload_memory, offload_precheck_gb, pipeline_component_sizes_gb,
        )

        sizes = pipeline_component_sizes_gb(model, bytes_per_param=dtype.itemsize)
        transformer_gb = sizes.get("transformer")
        too_big_for_one_gpu = transformer_gb is not None and transformer_gb > max(budgets.values())

        off_gpu: List[str] = ["transformer"] if too_big_for_one_gpu else []
        if not too_big_for_one_gpu:
            pipe, off_gpu = self._load_balanced(model, dtype, budgets, load_kwargs)
            if pipe is not None:
                return pipe

        if "transformer" not in sizes or "transformer_2" in sizes:
            raise self._does_not_fit_error(f"not placed on a GPU: {', '.join(off_gpu)}")

        # The other components wait in system RAM and move to a GPU on demand: a CPU-offload layout.
        check_offload_memory(offload_precheck_gb(
            model, dtype.itemsize, exclude=("transformer",), catalog_gb=catalog_size_gb(model),
        ))
        return self._load_split_transformer(model, dtype, budgets, load_kwargs)

    def _load_balanced(
        self, model: str, dtype, budgets: Dict[int, float], load_kwargs: Dict[str, Any]
    ) -> Any:
        """Pipeline-level balanced attempt: (pipe, []) when all on GPUs, else (None, components off GPU)."""
        balanced_kwargs = {
            **load_kwargs,
            "device_map": "balanced",
            # diffusers ignores a "cpu" key for the balanced strategy, so only GPUs are listed.
            "max_memory": {index: f"{int(budget)}GB" for index, budget in budgets.items()},
        }
        with self._hub_kernels_disabled():
            pipe = self._load_family_pipeline(model, dtype, **balanced_kwargs)
        off_gpu = self._components_off_gpu(pipe)
        if not off_gpu:
            console.log(f"Model distributed across GPUs: {getattr(pipe, 'hf_device_map', None)}")
            return pipe, []
        pipe = None
        self._release_gpu_memory()
        return None, off_gpu

    @staticmethod
    @contextmanager
    def _hub_kernels_disabled() -> Iterator[None]:
        """Turn off transformers' hub-kernel step while a pipeline-level device map loads.

        diffusers hands each component an integer-valued map ({"": 0}); transformers' kernelize
        step then reads the integer as a device object and fails with "'int' object has no attribute
        'type'". The kernels only swap in optional faster layers, so skipping them is safe.
        """
        name = "USE_HUB_KERNELS"
        previous = os.environ.get(name)
        os.environ[name] = "NO"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous

    def _load_split_transformer(
        self, model: str, dtype, budgets: Dict[int, float], load_kwargs: Dict[str, Any]
    ) -> Any:
        console.info("Splitting the transformer across the GPUs; other components move to a GPU on demand.")
        transformer = self._load_transformer_across_gpus(model, dtype, budgets)
        pipe = self._load_family_pipeline(model, dtype, **{**load_kwargs, "transformer": transformer})
        try:
            self._attach_offload_hooks(pipe, transformer, budgets)
        except Exception:
            pipe = None
            transformer = None
            self._release_gpu_memory()
            raise
        return pipe

    @staticmethod
    def _release_gpu_memory() -> None:
        from hftool.core.device import release_gpu_memory

        release_gpu_memory()

    def _load_transformer_across_gpus(self, model: str, dtype, budgets: Dict[int, float]) -> Any:
        """Load only the transformer with a model-level device map over the GPUs."""
        from diffusers import AutoModel

        max_memory = {index: f"{int(budget)}GB" for index, budget in budgets.items()}
        try:
            transformer = AutoModel.from_pretrained(
                model, subfolder="transformer", torch_dtype=dtype, device_map="auto", max_memory=max_memory
            )
        except ValueError as error:
            if "offload" in str(error).lower():
                raise self._does_not_fit_error("the transformer needs more than the GPUs can hold") from error
            raise
        spilled = sorted(
            {str(place) for place in (getattr(transformer, "hf_device_map", None) or {}).values()
             if place in ("cpu", "disk")}
        )
        if spilled:
            raise self._does_not_fit_error(f"transformer parts placed on {', '.join(spilled)}")
        console.log(f"Transformer distributed: {getattr(transformer, 'hf_device_map', None)}")
        return transformer

    @staticmethod
    def _module_size_gb(module: Any) -> float:
        return sum(param.numel() * param.element_size() for param in module.parameters()) / 1024 ** 3

    @staticmethod
    def _transformer_used_gb(transformer: Any) -> Dict[int, float]:
        """GB of transformer weights resident on each CUDA device."""
        used_gb: Dict[int, float] = {}
        for param in transformer.parameters():
            if param.device.type == "cuda":
                used_gb[param.device.index] = used_gb.get(param.device.index, 0.0) + (
                    param.numel() * param.element_size() / 1024 ** 3
                )
        return used_gb

    def _check_components_fit(
        self, modules: Dict[str, Any], budgets: Dict[int, float], used_gb: Dict[int, float], target: int
    ) -> None:
        """Raise the does-not-fit error when the largest other component cannot sit beside its shard."""
        from hftool.core.video_placement import shard_working_reserve_gb

        if not modules:
            return
        largest_gb = max(self._module_size_gb(module) for module in modules.values())
        room_gb = budgets[target] - used_gb.get(target, 0.0) + shard_working_reserve_gb()
        if largest_gb > room_gb:
            raise self._does_not_fit_error(
                f"the largest other component needs {largest_gb:.1f} GB but cuda:{target} has "
                f"{room_gb:.1f} GB left beside its transformer shard"
            )

    @staticmethod
    def _split_offload_sequence(pipe: Any, transformer: Any, modules: Dict[str, Any]) -> Any:
        """Names of the modules that run before and after the transformer."""
        components = getattr(pipe, "components", None) or {}
        sequence = [name.strip() for name in (getattr(pipe, "model_cpu_offload_seq", None) or "").split("->")]
        split_at = next((i for i, name in enumerate(sequence) if components.get(name) is transformer), None)
        if split_at is None:
            return list(modules), []
        before = [name for name in sequence[:split_at] if name in modules]
        before += [name for name in modules if name not in sequence]
        after = [name for name in sequence[split_at + 1:] if name in modules]
        return before, after

    @staticmethod
    def _chain_offload_hooks(modules: Dict[str, Any], groups: Tuple[List[str], ...], device: Any) -> List[Any]:
        """Offload each group of modules as a chain onto the device; returns every hook."""
        from accelerate import cpu_offload_with_hook

        hooks: List[Any] = []
        for names in groups:
            hook = None
            for name in names:
                _, hook = cpu_offload_with_hook(modules[name], device, prev_module_hook=hook)
                hooks.append(hook)
        return hooks

    def _attach_offload_hooks(self, pipe: Any, transformer: Any, budgets: Dict[int, float]) -> None:
        """Keep the non-transformer modules in RAM and move each to a GPU while it runs.

        Uses accelerate hooks rather than enable_model_cpu_offload, which conflicts with a
        transformer that already carries a device map. The chain follows the pipeline's
        model_cpu_offload_seq; a pre-hook on the transformer releases the components that ran
        before it (text encoders) and the one that ran after it (VAE of a previous run), so
        only the transformer shards occupy the GPUs while denoising.
        """
        import torch

        used_gb = self._transformer_used_gb(transformer)
        target = max(budgets, key=lambda i: budgets[i] - used_gb.get(i, 0.0))
        target_device = torch.device(f"cuda:{target}")

        components = getattr(pipe, "components", None) or {}
        modules = {
            name: component for name, component in components.items()
            if component is not transformer and isinstance(component, torch.nn.Module)
        }
        self._check_components_fit(modules, budgets, used_gb, target)
        before, after = self._split_offload_sequence(pipe, transformer, modules)

        hooks = self._chain_offload_hooks(modules, (before, after), target_device)
        if hooks:
            def release_other_components(module: Any, args: Any, kwargs: Any) -> None:
                # Every hook, not only the chain tails: a component that ran out of sequence order
                # (or twice) may still sit on the target GPU, and offload() on a resting one is cheap.
                for hook in hooks:
                    hook.offload()

            transformer.register_forward_pre_hook(release_other_components, with_kwargs=True)
        pipe._hftool_offload_hooks = hooks  # keep references alive for the pipeline's lifetime
        console.log(f"Non-transformer components offloaded to RAM, running on {target_device}")

    def _load_family_pipeline(self, model: str, dtype, **load_kwargs) -> Any:
        """Dispatch to the loader for the model family."""
        model_lower = model.lower()
        if "hunyuanvideo" in model_lower:
            return self._load_hunyuanvideo(model, dtype, **load_kwargs)
        if "cogvideo" in model_lower:
            return self._load_cogvideox(model, dtype, **load_kwargs)
        if "wan" in model_lower:
            return self._load_wan(model, dtype, **load_kwargs)
        if "ltx" in model_lower:
            return self._load_ltx2(model, dtype, **load_kwargs)
        from diffusers import DiffusionPipeline
        return DiffusionPipeline.from_pretrained(model, **load_kwargs)

    def _enable_vae_savings(self, pipe: Any) -> None:
        """Enable VAE tiling and slicing so decoding does not spike memory."""
        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
                console.log("VAE tiling enabled")
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
                console.log("VAE slicing enabled")
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

    @staticmethod
    def _components_off_gpu(pipe: Any) -> List[str]:
        """Names of pipeline components that did not land on a CUDA device."""
        import torch

        off_gpu = set()
        device_map = getattr(pipe, "hf_device_map", None) or {}
        for name, location in device_map.items():
            if location in ("cpu", "disk"):
                off_gpu.add(name)
        for name, component in (getattr(pipe, "components", None) or {}).items():
            if not isinstance(component, torch.nn.Module):
                continue
            first_param = next(component.parameters(), None)
            if first_param is not None and first_param.device.type != "cuda":
                off_gpu.add(name)
        return sorted(off_gpu)

    def _apply_placement(self, pipe: Any, mode: str, device: str) -> None:
        """Place the loaded pipeline according to the resolved mode."""
        from hftool.core.video_placement import MODE_MODEL_OFFLOAD, MODE_SEQUENTIAL_OFFLOAD

        # Sharded loads never reach this method: load_pipeline returns them after _load_sharded.
        device_kwargs = {"device": device} if str(device).startswith("cuda") else {}
        if mode == MODE_SEQUENTIAL_OFFLOAD:
            if hasattr(pipe, "enable_sequential_cpu_offload"):
                console.log(f"Enabling sequential CPU offload on {device} (slowest, lowest memory)...")
                pipe.enable_sequential_cpu_offload(**device_kwargs)
            else:
                self._apply_placement(pipe, MODE_MODEL_OFFLOAD, device)
        elif mode == MODE_MODEL_OFFLOAD:
            if hasattr(pipe, "enable_model_cpu_offload"):
                console.log(f"Enabling model CPU offload on {device}...")
                pipe.enable_model_cpu_offload(**device_kwargs)
            else:
                pipe.to(device)
        else:
            console.log(f"Loading model fully on {device}...")
            pipe.to(device)

    def _load_hunyuanvideo(self, model: str, dtype, **kwargs) -> Any:
        """Load HunyuanVideo-1.5 pipeline (kwargs may carry device_map and max_memory)."""
        if "torch_dtype" not in kwargs:
            kwargs["torch_dtype"] = dtype

        pipeline_name = "HunyuanVideo15ImageToVideoPipeline" if self.mode == "i2v" else "HunyuanVideo15Pipeline"
        import diffusers

        pipeline_class = getattr(diffusers, pipeline_name, None)
        if pipeline_class is None:
            # Older diffusers without the class: let the generic loader resolve it from the model index.
            pipeline_class = diffusers.DiffusionPipeline
        # Called once and outside any except clause, so loading errors propagate.
        return pipeline_class.from_pretrained(model, **kwargs)

    def _load_cogvideox(self, model: str, dtype, **kwargs) -> Any:
        """Load CogVideoX pipeline."""
        if "torch_dtype" not in kwargs:
            kwargs["torch_dtype"] = dtype
        if self.mode == "i2v":
            from diffusers import CogVideoXImageToVideoPipeline
            pipe = CogVideoXImageToVideoPipeline.from_pretrained(model, **kwargs)
        else:
            from diffusers import CogVideoXPipeline
            pipe = CogVideoXPipeline.from_pretrained(model, **kwargs)
        return pipe
    
    def _load_wan(self, model: str, dtype, **kwargs) -> Any:
        """Load Wan2.x pipeline."""
        if "torch_dtype" not in kwargs:
            kwargs["torch_dtype"] = dtype

        if self.mode == "i2v":
            from diffusers import WanImageToVideoPipeline
            pipe = WanImageToVideoPipeline.from_pretrained(model, **kwargs)
        else:
            from diffusers import WanPipeline
            pipe = WanPipeline.from_pretrained(model, **kwargs)
        return pipe

    def _load_ltx2(self, model: str, dtype, **kwargs) -> Any:
        """Load LTX-2 pipeline.

        LTX-2 is a video generation model from Lightricks. LTX2Pipeline ships in released
        diffusers (0.37.0 and later); nothing is installed automatically when it is missing.

        See: https://huggingface.co/Lightricks/LTX-2
        """
        from hftool.utils.errors import HFToolError

        if "torch_dtype" not in kwargs:
            kwargs["torch_dtype"] = dtype

        is_i2v = self.mode == "i2v"
        pipeline_name = "LTX2ImageToVideoPipeline" if is_i2v else "LTX2Pipeline"
        try:
            if is_i2v:
                from diffusers import LTX2ImageToVideoPipeline as LTXPipeline
            else:
                from diffusers import LTX2Pipeline as LTXPipeline
        except (ImportError, AttributeError) as exc:
            import diffusers

            raise HFToolError(
                f"{pipeline_name} is not available in the installed "
                f"diffusers {diffusers.__version__}.",
                suggestion=(
                    "Upgrade to a diffusers release that includes it (pip install -U diffusers), "
                    "or rebuild the image with: hftool docker build"
                ),
            ) from exc

        console.log(f"Loading {pipeline_name}...")
        pipe = LTXPipeline.from_pretrained(model, **kwargs)
        return pipe
    
    def get_default_kwargs(self) -> Dict[str, Any]:
        """Get default inference kwargs based on loaded model."""
        if self._model_name:
            return self._get_model_config(self._model_name)
        return {}
    
    def run_inference(self, pipeline: Any, prompt: str, **kwargs) -> List[Any]:
        """Run text-to-video inference.
        
        Args:
            pipeline: Loaded diffusers pipeline
            prompt: Text prompt for video generation
            **kwargs: Additional inference arguments
                - num_frames: Number of frames to generate
                - num_inference_steps: Number of denoising steps
                - guidance_scale: CFG scale (handled via guider for HunyuanVideo1.5)
                - height: Video height
                - width: Video width
                - negative_prompt: Negative prompt
                - seed: Random seed
                - image: Input image for I2V mode
        
        Returns:
            List of PIL.Image frames
        """
        kwargs = self._seed_to_generator(kwargs)
        # Model-specific defaults merged with the caller's kwargs
        inference_kwargs = {**self.get_default_kwargs(), **kwargs}
        self._apply_guider_scale(pipeline, inference_kwargs)

        result = pipeline(prompt=prompt, **inference_kwargs)
        return self._normalise_frames(self._extract_frames(result))

    @staticmethod
    def _seed_to_generator(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Turn a seed kwarg into a CPU torch generator unless one was passed."""
        import torch

        seed = kwargs.pop("seed", None)
        if seed is not None and "generator" not in kwargs:
            kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
        return kwargs

    @staticmethod
    def _apply_guider_scale(pipeline: Any, inference_kwargs: Dict[str, Any]) -> None:
        """Move guidance_scale onto the guider for pipelines that use one (HunyuanVideo1.5).

        These pipelines do not accept guidance_scale at runtime.
        """
        guidance_scale = inference_kwargs.pop("guidance_scale", None)
        if guidance_scale is not None and hasattr(pipeline, "guider"):
            try:
                pipeline.guider = pipeline.guider.new(guidance_scale=guidance_scale)
            except Exception:
                pass  # If guider doesn't support this, ignore

    @staticmethod
    def _extract_frames(result: Any) -> Any:
        """Pull frames out of the different return formats of video pipelines."""
        if hasattr(result, "frames"):
            return result.frames
        if hasattr(result, "images"):
            return result.images
        return result

    @staticmethod
    def _normalise_frames(frames: Any) -> Any:
        """Convert tensors and batched arrays into a flat list of frames."""
        import numpy as np

        if hasattr(frames, "cpu"):
            frames = frames.cpu().numpy()
        if isinstance(frames, np.ndarray):
            # Diffusers returns (batch, num_frames, H, W, C) or (batch, num_frames, C, H, W)
            if frames.ndim == 5:
                frames = frames[0]
            if frames.ndim == 4:
                frames = [frames[i] for i in range(frames.shape[0])]
        elif isinstance(frames, list) and len(frames) > 0 and isinstance(frames[0], list):
            frames = frames[0]  # nested list: [[frame1, frame2, ...]]
        return frames

    def save_output(self, result: List[Any], output_path: str, **kwargs) -> str:
        """Save generated video to file.
        
        Args:
            result: List of PIL.Image frames
            output_path: Path to save video
            **kwargs: Additional save arguments
                - fps: Frames per second (default: 24)
        
        Returns:
            Path to saved file
        """
        fps = kwargs.pop("fps", 24)
        return save_video(result, output_path, fps=fps, **kwargs)


class ImageToVideoTask(TextToVideoTask):
    """Handler for image-to-video generation.
    
    Inherits from TextToVideoTask but handles image input.
    """
    
    def __init__(self, device: str = "auto", dtype: Optional[str] = None):
        super().__init__(device, dtype, mode="i2v")
    
    @staticmethod
    def _split_image_prompt(input_data: Any) -> Tuple[Any, str]:
        """Split dict or (image, prompt) input into its two parts."""
        if isinstance(input_data, dict):
            return input_data.get("image"), input_data.get("prompt", "")
        if isinstance(input_data, (list, tuple)) and len(input_data) == 2:
            return input_data[0], input_data[1]
        raise ValueError(
            "I2V input must be a dict with 'image' and 'prompt' keys, "
            "or a tuple of (image_path, prompt)"
        )

    def validate_input(self, input_data: Any) -> Any:
        """Validate image input for I2V.

        Args:
            input_data: Tuple of (image_path, prompt), dict with 'image' and 'prompt',
                       or JSON string containing the dict

        Returns:
            Dict with 'image' and 'prompt' keys
        """
        import json
        from hftool.io.input_loader import load_image

        # Handle JSON string input (from interactive mode)
        if isinstance(input_data, str):
            try:
                input_data = json.loads(input_data)
            except json.JSONDecodeError:
                raise ValueError(
                    "I2V input must be a dict with 'image' and 'prompt' keys, "
                    "a tuple of (image_path, prompt), or a JSON string. "
                    f"Got string: {input_data[:50]}..."
                )

        image, prompt = self._split_image_prompt(input_data)

        # Load image if it's a path
        if isinstance(image, str):
            image = load_image(image)
        
        return {"image": image, "prompt": prompt}
    
    def run_inference(self, pipeline: Any, input_data: Any, **kwargs) -> List[Any]:
        """Run image-to-video inference."""
        validated = self.validate_input(input_data)
        kwargs["image"] = validated["image"]
        return super().run_inference(pipeline, validated["prompt"], **kwargs)


def create_task(
    device: str = "auto",
    dtype: Optional[str] = None,
    mode: str = "t2v"
) -> TextToVideoTask:
    """Factory function to create a video generation task.
    
    Args:
        device: Device to run on ("auto", "cuda", "mps", "cpu")
        dtype: Data type ("bfloat16", "float16", "float32")
        mode: "t2v" for text-to-video, "i2v" for image-to-video
    
    Returns:
        Configured task instance
    """
    if mode == "i2v":
        return ImageToVideoTask(device=device, dtype=dtype)
    return TextToVideoTask(device=device, dtype=dtype, mode=mode)
