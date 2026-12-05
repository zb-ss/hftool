"""Placement behaviour of the video handler (no GPU or diffusers weights needed)."""

import os
from pathlib import Path

import pytest

pytest.importorskip("torch")

from hftool.core.device import GPUInfo, is_out_of_memory  # noqa: E402
from hftool.core.video_placement import SystemMemory  # noqa: E402
from hftool.tasks.text_to_video import ImageToVideoTask, TextToVideoTask  # noqa: E402
from hftool.utils.errors import HFToolError  # noqa: E402


def _gpu(index, free=24.0, *, display=False):
    return GPUInfo(
        index=index,
        name=f"GPU {index}",
        vram_gb=24.0,
        free_vram_gb=free,
        pci_bus=f"0000:0{index}:00.0",
        has_display=display,
        render_device=f"/dev/dri/renderD{128 + index}",
        is_rocm=True,
    )


class FakePipeline:
    def __init__(self):
        self.calls = []
        self.vae = object()
        self.components = {}

    def to(self, device):
        self.calls.append(("to", device))
        return self

    def enable_model_cpu_offload(self, device=None):
        self.calls.append(("model_offload", device))

    def enable_sequential_cpu_offload(self, device=None):
        self.calls.append(("sequential_offload", device))


@pytest.fixture
def harness(monkeypatch):
    import hftool.core.device as device_module
    import hftool.core.video_placement as placement
    import hftool.utils.deps as deps

    for name in ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD", "HFTOOL_AUTO_PLACEMENT"):
        monkeypatch.setenv(name, "x")  # records the undo, so a value the handler sets is removed afterwards
        monkeypatch.delenv(name)
    monkeypatch.setattr(deps, "check_dependencies", lambda *a, **k: None)
    monkeypatch.setattr(deps, "check_ffmpeg", lambda *a, **k: None)
    monkeypatch.setattr(device_module, "configure_rocm_env", lambda: None)
    monkeypatch.setattr(device_module, "get_all_gpus", lambda: [_gpu(0, display=True), _gpu(1)])
    monkeypatch.setattr(device_module, "_selection_policy", lambda: (2.0, 4.0))
    monkeypatch.setattr(placement, "shard_working_reserve_gb", lambda: 4.0)
    monkeypatch.setattr(
        placement, "pipeline_component_sizes_gb", lambda model, bytes_per_param=None: {"transformer": 10.0}
    )
    monkeypatch.setattr(placement, "read_system_memory", lambda *a, **k: SystemMemory(100.0, 64.0))
    monkeypatch.setattr(placement, "offload_memory_policy", lambda: placement.OffloadMemoryPolicy(1.2, 8.0, 4.0))

    state = {"pipe": FakePipeline(), "kwargs": None, "loads": 0}

    def fake_loader(self, model, dtype, **kwargs):
        state["kwargs"] = kwargs
        state["loads"] += 1
        return state["pipe"]

    monkeypatch.setattr(TextToVideoTask, "_load_wan", fake_loader)
    state["monkeypatch"] = monkeypatch
    return state


def _load(task_cls=TextToVideoTask):
    return task_cls(device="cuda:1").load_pipeline("wan-fake")


def test_default_loads_fully_on_device(harness):
    _load()
    assert harness["pipe"].calls == [("to", "cuda:1")]
    assert "device_map" not in harness["kwargs"]


def test_model_offload(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    _load()
    assert harness["pipe"].calls == [("model_offload", "cuda:1")]


def test_sequential_offload(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "2")
    _load()
    assert harness["pipe"].calls == [("sequential_offload", "cuda:1")]


def test_offload_disabled_keeps_model_on_gpu(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    _load()
    assert harness["pipe"].calls == [("to", "cuda:1")]


def test_sharded_uses_balanced_map_over_discrete_gpus(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    _load()
    kwargs = harness["kwargs"]
    assert kwargs["device_map"] == "balanced"
    assert set(kwargs["max_memory"]) == {0, 1}
    assert kwargs["max_memory"][1] == "18GB"  # 24 - 2 reserve - 4 working
    assert kwargs["max_memory"][0] == "14GB"  # display penalty applied
    assert harness["pipe"].calls == []


def test_balanced_load_runs_with_hub_kernels_disabled_and_restores_env(harness, monkeypatch):
    # An integer-valued per-component map makes transformers' kernelize step fail on "'int'.type".
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    seen = []

    def fake_loader(self, model, dtype, **kwargs):
        seen.append((kwargs.get("device_map"), os.environ.get("USE_HUB_KERNELS")))
        return harness["pipe"]

    monkeypatch.setattr(TextToVideoTask, "_load_wan", fake_loader)
    _load()
    assert seen == [("balanced", "NO")]
    assert os.environ["USE_HUB_KERNELS"] == "YES"


def test_hub_kernels_switch_is_removed_when_unset_and_on_error(monkeypatch):
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    with pytest.raises(RuntimeError):
        with TextToVideoTask._hub_kernels_disabled():
            assert os.environ["USE_HUB_KERNELS"] == "NO"
            raise RuntimeError("boom")
    assert "USE_HUB_KERNELS" not in os.environ


def test_sharded_component_left_on_cpu_is_out_of_memory(harness, monkeypatch):
    import torch

    import hftool.core.video_placement as placement

    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    monkeypatch.setattr(
        placement, "pipeline_component_sizes_gb",
        lambda model, bytes_per_param=None: {"transformer": 10.0, "transformer_2": 10.0}
    )
    harness["pipe"].components = {"transformer": torch.nn.Linear(1, 1)}
    with pytest.raises(HFToolError) as raised:
        _load()
    assert is_out_of_memory(raised.value)


def test_sharded_with_one_usable_gpu_falls_back_to_single(harness, monkeypatch):
    import hftool.core.device as device_module

    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    monkeypatch.setattr(device_module, "get_all_gpus", lambda: [_gpu(0, free=3.0), _gpu(1)])
    _load()
    assert "device_map" not in harness["kwargs"]
    assert harness["pipe"].calls == [("to", "cuda:1")]


def test_ram_refusal_happens_before_loading(harness, monkeypatch):
    import hftool.core.video_placement as placement

    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    monkeypatch.setattr(
        placement, "pipeline_component_sizes_gb", lambda model, bytes_per_param=None: {"transformer": 60.0}
    )
    monkeypatch.setattr(placement, "read_system_memory", lambda *a, **k: SystemMemory(30.0, 64.0))
    with pytest.raises(HFToolError) as raised:
        _load()
    assert harness["loads"] == 0
    assert not is_out_of_memory(raised.value)


def _memory_sequence(monkeypatch, readings):
    import hftool.core.video_placement as placement

    items = list(readings)
    monkeypatch.setattr(placement, "read_system_memory", lambda *a, **k: items.pop(0))


def test_post_load_low_available_ram_refuses(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    # pre-load guard, just-before-load, after-load
    _memory_sequence(monkeypatch, [SystemMemory(100.0, 64.0, 64.0)] * 2 + [SystemMemory(3.0, 64.0, 64.0)])
    with pytest.raises(HFToolError, match="Not enough system RAM for CPU offload") as raised:
        _load()
    assert harness["pipe"].calls == []
    assert not is_out_of_memory(raised.value)


def test_post_load_swap_growth_refuses(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "2")
    _memory_sequence(
        monkeypatch,
        [SystemMemory(100.0, 64.0, 64.0)] * 2 + [SystemMemory(50.0, 55.0, 64.0)],
    )
    with pytest.raises(HFToolError, match="swap use grew by 9 GB"):
        _load()
    assert harness["pipe"].calls == []


def test_post_load_healthy_memory_applies_offload(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    _memory_sequence(
        monkeypatch,
        [SystemMemory(100.0, 64.0, 64.0)] * 2 + [SystemMemory(60.0, 62.0, 64.0)],
    )
    _load()
    assert harness["pipe"].calls == [("model_offload", "cuda:1")]


def test_post_load_check_skipped_without_offload(harness, monkeypatch):
    _memory_sequence(monkeypatch, [])  # any read would raise IndexError
    _load()
    assert harness["pipe"].calls == [("to", "cuda:1")]


def test_image_to_video_follows_same_placement(harness, monkeypatch):
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    _load(ImageToVideoTask)
    assert harness["pipe"].calls == [("model_offload", "cuda:1")]


def test_sequential_default_log_text_is_gone():
    source = Path(TextToVideoTask.load_pipeline.__code__.co_filename).read_text(encoding="utf-8")
    assert "required for large video models" not in source


@pytest.fixture
def split(harness, monkeypatch):
    """Sharded mode with the split-transformer private methods replaced by recorders."""
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    record = {"split_calls": [], "hook_calls": 0}

    def fake_split(self, model, dtype, budgets):
        record["split_calls"].append(dict(budgets))
        return object()

    def fake_hooks(self, pipe, transformer, budgets):
        record["hook_calls"] += 1

    monkeypatch.setattr(TextToVideoTask, "_load_transformer_across_gpus", fake_split)
    monkeypatch.setattr(TextToVideoTask, "_attach_offload_hooks", fake_hooks)
    harness["record"] = record
    return harness


def test_oversized_transformer_skips_pipeline_level_load(split, monkeypatch):
    import hftool.core.video_placement as placement

    monkeypatch.setattr(
        placement, "pipeline_component_sizes_gb", lambda model, bytes_per_param=None: {"transformer": 30.0, "vae": 1.0}
    )
    _load()
    assert split["loads"] == 1  # only the family load with transformer=..., no balanced attempt
    assert "device_map" not in split["kwargs"]
    assert "transformer" in split["kwargs"]
    assert [set(call) for call in split["record"]["split_calls"]] == [{0, 1}]
    assert split["record"]["hook_calls"] == 1


def test_component_left_off_gpu_triggers_split_once(split):
    import torch

    split["pipe"].components = {"text_encoder": torch.nn.Linear(1, 1)}
    _load()
    assert split["loads"] == 2  # balanced attempt, then the load with the split transformer
    assert len(split["record"]["split_calls"]) == 1


def test_transformer_2_never_splits(split, monkeypatch):
    import torch

    import hftool.core.video_placement as placement

    monkeypatch.setattr(
        placement, "pipeline_component_sizes_gb",
        lambda model, bytes_per_param=None: {"transformer": 30.0, "transformer_2": 30.0}
    )
    split["pipe"].components = {"transformer": torch.nn.Linear(1, 1)}
    with pytest.raises(HFToolError) as raised:
        _load()
    assert is_out_of_memory(raised.value)
    assert split["record"]["split_calls"] == []


def test_split_checks_ram_for_non_transformer_components(split, monkeypatch):
    import hftool.core.video_placement as placement

    monkeypatch.setattr(
        placement, "pipeline_component_sizes_gb",
        lambda model, bytes_per_param=None: {"transformer": 30.0, "vae": 1.5, "t5": 9.0}
    )
    seen = []

    def refuse(size):
        seen.append(size)
        raise HFToolError("Not enough system RAM for CPU offload")

    monkeypatch.setattr(placement, "check_offload_memory", refuse)
    with pytest.raises(HFToolError, match="Not enough system RAM"):
        _load()
    assert seen == [10.5]
    assert split["record"]["split_calls"] == []
    assert split["loads"] == 0


def test_missing_ltx_pipeline_class_raises_without_installing(harness, monkeypatch):
    import sys
    import types

    import hftool.core.download as download

    installs = []
    monkeypatch.setattr(download, "install_pip_dependencies", lambda *a, **k: installs.append(a) or True)
    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.__version__ = "0.0.1"
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    task = TextToVideoTask()
    with pytest.raises(HFToolError, match="LTX2Pipeline is not available in the installed diffusers 0.0.1") as raised:
        task._load_ltx2("Lightricks/LTX-2", None)
    assert "pip install -U diffusers" in raised.value.suggestion
    assert not is_out_of_memory(raised.value)
    assert installs == []


def test_bare_cuda_device_resolves_to_gpu_with_headroom(harness, monkeypatch):
    import hftool.core.device as device_module

    monkeypatch.setattr(device_module, "get_all_gpus", lambda: [_gpu(0, free=10.0, display=True), _gpu(1)])
    TextToVideoTask(device="cuda").load_pipeline("wan-fake")
    assert harness["pipe"].calls == [("to", "cuda:1")]


def test_sharded_fallback_uses_the_gpu_with_headroom(harness, monkeypatch):
    import hftool.core.device as device_module

    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    monkeypatch.setattr(device_module, "get_all_gpus", lambda: [_gpu(0, free=3.0), _gpu(1)])
    TextToVideoTask(device="cuda").load_pipeline("wan-fake")
    assert harness["pipe"].calls == [("to", "cuda:1")]


def test_unplanned_run_enables_the_oom_ladder(harness):
    import os

    TextToVideoTask(device="auto").load_pipeline("wan-fake")
    assert os.environ.get("HFTOOL_AUTO_PLACEMENT") == "1"


def test_pinned_gpu_run_enables_the_oom_ladder(harness, monkeypatch):
    import os

    monkeypatch.setenv("HFTOOL_GPU_PINNED", "1")
    _load()
    assert os.environ.get("HFTOOL_AUTO_PLACEMENT") == "1"


def test_pinned_oom_ends_at_model_offload_on_that_gpu(harness, monkeypatch):
    import os

    from hftool.core.device import escalate_placement_after_oom

    monkeypatch.setenv("HFTOOL_GPU_PINNED", "1")
    _load()
    monkeypatch.setattr("torch.cuda.device_count", lambda: 2)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    message = escalate_placement_after_oom(RuntimeError("CUDA out of memory"))
    assert message is not None and "sharded" not in message
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "1"
    assert "HFTOOL_MULTI_GPU" not in os.environ


def test_explicit_placement_does_not_enable_the_ladder(harness, monkeypatch):
    import os

    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    _load()
    assert "HFTOOL_AUTO_PLACEMENT" not in os.environ


def test_failed_attempt_memory_is_released_before_measuring(harness, monkeypatch):
    order = []
    monkeypatch.setattr(TextToVideoTask, "_release_gpu_memory", staticmethod(lambda: order.append("release")))
    import hftool.core.device as device_module

    monkeypatch.setattr(device_module, "get_all_gpus", lambda: order.append("measure") or [_gpu(0), _gpu(1)])
    _load()
    assert order[:2] == ["release", "measure"]


class _FakeHook:
    def __init__(self, name, prev):
        self.name, self.prev, self.offloaded = name, prev, 0

    def offload(self):
        self.offloaded += 1


@pytest.fixture
def fake_accelerate(monkeypatch):
    import sys
    import types

    created = {}

    def cpu_offload_with_hook(module, device, prev_module_hook=None):
        hook = _FakeHook(module.name, prev_module_hook)
        created[module.name] = hook
        return module, hook

    fake = types.ModuleType("accelerate")
    fake.cpu_offload_with_hook = cpu_offload_with_hook
    monkeypatch.setitem(sys.modules, "accelerate", fake)
    return created


def _split_pipe():
    import torch

    def module(name):
        layer = torch.nn.Linear(1, 1)
        layer.name = name
        return layer

    pipe = FakePipeline()
    transformer = module("transformer")
    pipe.components = {
        "text_encoder": module("text_encoder"), "transformer": transformer, "vae": module("vae"),
        "text_encoder_2": module("text_encoder_2"),
    }
    pipe.model_cpu_offload_seq = "text_encoder->transformer->vae"
    return pipe, transformer


def test_offload_hooks_release_encoders_when_transformer_runs(harness, fake_accelerate):
    import torch

    pipe, transformer = _split_pipe()
    TextToVideoTask()._attach_offload_hooks(pipe, transformer, {0: 14.0, 1: 18.0})
    assert fake_accelerate["text_encoder"].prev is None
    assert fake_accelerate["text_encoder_2"].prev is fake_accelerate["text_encoder"]
    assert fake_accelerate["vae"].prev is None
    assert fake_accelerate["text_encoder_2"].offloaded == 0
    transformer(torch.zeros(1, 1))
    # every hook is released, including text_encoder, which is not the tail of its chain
    assert all(hook.offloaded == 1 for hook in fake_accelerate.values())


def test_offload_hooks_refuse_when_component_does_not_fit(harness, fake_accelerate, monkeypatch):
    monkeypatch.setattr(TextToVideoTask, "_module_size_gb", staticmethod(lambda module: 50.0))
    pipe, transformer = _split_pipe()
    with pytest.raises(HFToolError) as raised:
        TextToVideoTask()._attach_offload_hooks(pipe, transformer, {0: 14.0, 1: 18.0})
    assert is_out_of_memory(raised.value)


def test_unpinned_indexed_device_keeps_the_full_ladder(harness, monkeypatch):
    import os

    from hftool.core.device import escalate_placement_after_oom

    monkeypatch.delenv("HFTOOL_GPU_PINNED", raising=False)
    TextToVideoTask(device="cuda:0").load_pipeline("wan-fake")
    assert os.environ.get("HFTOOL_AUTO_PLACEMENT") == "1"
    monkeypatch.setattr("torch.cuda.device_count", lambda: 2)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert escalate_placement_after_oom(RuntimeError("CUDA out of memory")) is not None
    assert os.environ["HFTOOL_MULTI_GPU"] == "1"


def test_pinned_run_that_hits_oom_never_shards(harness, monkeypatch):
    import os

    from hftool.core.device import escalate_placement_after_oom

    monkeypatch.setenv("HFTOOL_GPU_PINNED", "1")
    TextToVideoTask(device="auto").load_pipeline("wan-fake")
    escalate_placement_after_oom(RuntimeError("CUDA out of memory"))
    assert "HFTOOL_MULTI_GPU" not in os.environ


def test_does_not_fit_suggestion_matches_active_settings(monkeypatch):
    for name in ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD"):
        monkeypatch.delenv(name, raising=False)
    plain = TextToVideoTask._does_not_fit_error("x")
    assert "HFTOOL_CPU_OFFLOAD=1" in plain.suggestion and "MULTI_GPU" not in plain.suggestion
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    sharded = TextToVideoTask._does_not_fit_error("x")
    assert "unset HFTOOL_MULTI_GPU" in sharded.suggestion
    monkeypatch.delenv("HFTOOL_MULTI_GPU")
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    disabled = TextToVideoTask._does_not_fit_error("x")
    assert "rules out offloading" in disabled.suggestion


def test_apply_placement_has_no_multi_gpu_branch(harness):
    import inspect

    assert "MODE_MULTI_GPU" not in inspect.getsource(TextToVideoTask._apply_placement)


def test_explicit_offload_off_blocks_ladder_offload_steps(monkeypatch):
    import hftool.core.device as device_module

    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    monkeypatch.delenv("HFTOOL_MULTI_GPU", raising=False)
    monkeypatch.setattr(device_module, "_TORCH_AVAILABLE", True)
    monkeypatch.setattr(device_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device_module.torch.cuda, "device_count", lambda: 2)
    oom = RuntimeError("CUDA out of memory")
    assert "sharded" in device_module.escalate_placement_after_oom(oom)  # sharding is not offload
    assert device_module.escalate_placement_after_oom(oom) is None
    import os

    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "0"


def test_auto_placement_honours_explicit_offload_off(monkeypatch):
    import types

    import hftool.core.device as device_module
    from hftool.core.executor import apply_auto_placement

    selection = types.SimpleNamespace(gpu=_gpu(1), adequate=False)
    placement = device_module.GPUPlacement("cpu_offload", selection)
    monkeypatch.setattr(device_module, "plan_gpu_placement", lambda required: placement)
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    monkeypatch.delenv("HFTOOL_AUTO_PLACEMENT", raising=False)
    apply_auto_placement(types.SimpleNamespace(min_vram_gb=40.0), "cuda", {})
    import os

    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "0"
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD")
    apply_auto_placement(types.SimpleNamespace(min_vram_gb=40.0), "cuda", {})
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "1"
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD")


def test_pinned_run_with_preset_auto_placement_never_shards(monkeypatch):
    import os

    from hftool.core.device import escalate_placement_after_oom
    from hftool.core.executor import GPU_PINNED_ENV

    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    monkeypatch.setenv(GPU_PINNED_ENV, "1")
    monkeypatch.delenv("HFTOOL_MULTI_GPU", raising=False)
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD", raising=False)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 2)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    message = escalate_placement_after_oom(RuntimeError("CUDA out of memory"))
    assert message is not None and "sharded" not in message
    assert "HFTOOL_MULTI_GPU" not in os.environ
    assert os.environ["HFTOOL_CPU_OFFLOAD"] == "1"
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    assert escalate_placement_after_oom(RuntimeError("CUDA out of memory")) is None
    assert "HFTOOL_MULTI_GPU" not in os.environ


def test_pinned_env_name_matches_between_executor_and_device():
    from hftool.core import device, executor

    assert device.GPU_PINNED_ENV == executor.GPU_PINNED_ENV


def test_preview_reports_model_offload_for_pinned_video_gpu(monkeypatch):
    from types import SimpleNamespace

    from hftool.core import executor

    selection = SimpleNamespace(gpu=SimpleNamespace(index=1), adequate=False, format_message=lambda: "GPU too small.")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda info, gpu: selection)
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD", raising=False)
    monkeypatch.delenv("HFTOOL_MULTI_GPU", raising=False)
    request = executor.TaskRequest(task_name="text-to-video", model="wan2.2-5b", gpu="1")
    preview = executor.preview_task(request)
    assert preview.gpu_adequate is True and "offload" in preview.gpu_message
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    assert executor.preview_task(request).gpu_adequate is False


def _install_fake_wan(monkeypatch):
    import sys
    import types

    chosen = []

    def make(name):
        class Fake:
            @classmethod
            def from_pretrained(cls, model, **kwargs):
                chosen.append(name)
                return object()

        return Fake

    module = types.ModuleType("diffusers")
    module.WanPipeline = make("WanPipeline")
    module.WanImageToVideoPipeline = make("WanImageToVideoPipeline")
    monkeypatch.setitem(sys.modules, "diffusers", module)
    return chosen


@pytest.mark.parametrize(
    "task_class, repo_id, expected",
    [
        (TextToVideoTask, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "WanPipeline"),
        (ImageToVideoTask, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "WanImageToVideoPipeline"),
        (ImageToVideoTask, "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "WanImageToVideoPipeline"),
        (TextToVideoTask, "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "WanPipeline"),
    ],
)
def test_wan_pipeline_class_follows_task_mode(monkeypatch, task_class, repo_id, expected):
    chosen = _install_fake_wan(monkeypatch)
    task_class(device="cpu")._load_wan(repo_id, None)
    assert chosen == [expected]


@pytest.mark.parametrize(
    "task_class, expected",
    [
        (TextToVideoTask, "HunyuanVideo15Pipeline"),
        (ImageToVideoTask, "HunyuanVideo15ImageToVideoPipeline"),
    ],
)
def test_hunyuan_pipeline_class_follows_task_mode(monkeypatch, task_class, expected):
    import sys
    import types

    chosen = []

    def make(name):
        class Fake:
            @classmethod
            def from_pretrained(cls, model, **kwargs):
                chosen.append(name)
                return object()

        return Fake

    module = types.ModuleType("diffusers")
    module.HunyuanVideo15Pipeline = make("HunyuanVideo15Pipeline")
    module.HunyuanVideo15ImageToVideoPipeline = make("HunyuanVideo15ImageToVideoPipeline")
    monkeypatch.setitem(sys.modules, "diffusers", module)
    task_class(device="cpu")._load_hunyuanvideo("hunyuanvideo-community/example", None)
    assert chosen == [expected]


def _fake_hunyuan_module(monkeypatch, calls, *, include_classes=True, error=None):
    import sys
    import types

    def make(name):
        class Fake:
            @classmethod
            def from_pretrained(cls, model, **kwargs):
                calls.append(name)
                if error is not None:
                    raise error
                return object()

        return Fake

    module = types.ModuleType("diffusers")
    module.DiffusionPipeline = make("DiffusionPipeline")
    if include_classes:
        module.HunyuanVideo15Pipeline = make("HunyuanVideo15Pipeline")
        module.HunyuanVideo15ImageToVideoPipeline = make("HunyuanVideo15ImageToVideoPipeline")
    monkeypatch.setitem(sys.modules, "diffusers", module)


def test_hunyuan_attribute_error_propagates_and_loads_once(monkeypatch):
    calls = []
    _fake_hunyuan_module(monkeypatch, calls, error=AttributeError("kernelize"))
    with pytest.raises(AttributeError, match="kernelize"):
        ImageToVideoTask(device="cpu")._load_hunyuanvideo("hunyuanvideo-community/example", None)
    assert calls == ["HunyuanVideo15ImageToVideoPipeline"]


@pytest.mark.parametrize("task_class", [TextToVideoTask, ImageToVideoTask])
def test_hunyuan_missing_class_falls_back_to_generic_pipeline(monkeypatch, task_class):
    calls = []
    _fake_hunyuan_module(monkeypatch, calls, include_classes=False)
    task_class(device="cpu")._load_hunyuanvideo("hunyuanvideo-community/example", None)
    assert calls == ["DiffusionPipeline"]


def test_sharding_fallback_keeps_explicit_offload_and_ram_guard(harness, monkeypatch):
    import hftool.core.device as device_module
    import hftool.core.video_placement as placement

    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "2")
    monkeypatch.setattr(device_module, "get_all_gpus", lambda: [_gpu(0, free=3.0), _gpu(1)])
    _load()
    assert harness["pipe"].calls == [("sequential_offload", "cuda:1")]

    harness["loads"] = 0
    big_sizes = lambda model, bytes_per_param=None: {"t": 60.0}  # noqa: E731
    monkeypatch.setattr(placement, "pipeline_component_sizes_gb", big_sizes)
    monkeypatch.setattr(placement, "read_system_memory", lambda *a, **k: SystemMemory(30.0, 64.0))
    with pytest.raises(HFToolError):
        _load()
    assert harness["loads"] == 0


def test_offload_ram_check_passes_catalog_size(harness, monkeypatch):
    import hftool.core.video_placement as placement

    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    seen = {}

    def fake_precheck(model, bytes_per_param, **kwargs):
        seen.update(kwargs)
        return 1.0

    monkeypatch.setattr(placement, "catalog_size_gb", lambda model: 42.0)
    monkeypatch.setattr(placement, "offload_precheck_gb", fake_precheck)
    monkeypatch.setattr(placement, "check_offload_memory", lambda size: None)
    _load()
    assert seen["catalog_gb"] == 42.0
