"""Pure tests for video placement decisions and the system-memory guard."""

import json
import os
import types

import pytest


def _gpu(index, free, *, display=False, physical=None):
    from hftool.core.device import GPUInfo

    return GPUInfo(
        index=index,
        name=f"GPU {index}",
        vram_gb=24.0,
        free_vram_gb=free,
        pci_bus=f"0000:0{index}:00.0",
        has_display=display,
        render_device=f"/dev/dri/renderD{128 + index}",
        is_rocm=True,
        physical_index=physical,
    )


def _policy():
    from hftool.core.video_placement import OffloadMemoryPolicy

    return OffloadMemoryPolicy(1.2, 8.0, 4.0)


def test_read_system_memory(tmp_path):
    from hftool.core.video_placement import read_system_memory

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {64 * 1024 ** 2} kB\nSwapFree: {8 * 1024 ** 2} kB\n")
    memory = read_system_memory(str(meminfo))
    assert memory.available_gb == pytest.approx(64.0)
    assert memory.swap_free_gb == pytest.approx(8.0)
    assert read_system_memory(str(tmp_path / "missing")) is None


def test_check_offload_memory_passes_when_model_fits():
    from hftool.core.video_placement import SystemMemory, check_offload_memory

    check_offload_memory(30.0, memory=SystemMemory(64.0, 8.0), policy=_policy())


def test_check_offload_memory_refuses_large_spill():
    from hftool.core.video_placement import SystemMemory, check_offload_memory
    from hftool.utils.errors import HFToolError
    from hftool.core.device import is_out_of_memory

    with pytest.raises(HFToolError) as info:
        check_offload_memory(60.0, memory=SystemMemory(64.0, 64.0), policy=_policy())
    error = info.value
    assert is_out_of_memory(error) is False
    assert "smaller model" in str(error.suggestion)
    assert "distilled or quantized" in str(error.suggestion)
    assert "spill to swap" in str(error)


def test_check_offload_memory_refuses_small_spill_without_swap():
    from hftool.core.video_placement import SystemMemory, check_offload_memory
    from hftool.utils.errors import HFToolError

    # need 48, usable 46 -> spill 2 GB but no swap is free
    with pytest.raises(HFToolError):
        check_offload_memory(40.0, memory=SystemMemory(54.0, 0.0), policy=_policy())


def test_check_offload_memory_unknown_size_returns():
    from hftool.core.video_placement import SystemMemory, check_offload_memory

    check_offload_memory(None, memory=SystemMemory(1.0, 0.0), policy=_policy())


@pytest.mark.parametrize(
    "environ,count,expected",
    [
        ({}, 2, "single"),
        ({"HFTOOL_CPU_OFFLOAD": "0"}, 2, "single"),
        ({"HFTOOL_CPU_OFFLOAD": "false"}, 2, "single"),
        ({"HFTOOL_CPU_OFFLOAD": "1"}, 2, "model_offload"),
        ({"HFTOOL_CPU_OFFLOAD": " TRUE "}, 2, "model_offload"),
        ({"HFTOOL_CPU_OFFLOAD": "2"}, 2, "sequential_offload"),
        ({"HFTOOL_MULTI_GPU": "1"}, 2, "multi_gpu"),
        ({"HFTOOL_MULTI_GPU": "balanced"}, 2, "multi_gpu"),
        ({"HFTOOL_MULTI_GPU": "1"}, 1, "single"),
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "1"}, 1, "model_offload"),
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "2"}, 2, "multi_gpu"),
        ({"HFTOOL_MULTI_GPU": "0"}, 2, "single"),
    ],
)
def test_resolve_video_placement_mode(environ, count, expected):
    from hftool.core.video_placement import resolve_video_placement_mode

    assert resolve_video_placement_mode(environ, count) == expected


@pytest.mark.parametrize(
    "required,expected,device",
    [(16.0, "single", "cuda:1"), (30.0, "multi_gpu", None), (60.0, "model_offload", None)],
)
def test_decision_chain(monkeypatch, required, expected, device):
    import hftool.core.device as device_mod
    from hftool.core.executor import apply_auto_placement
    from hftool.core.video_placement import resolve_video_placement_mode

    monkeypatch.setattr(device_mod, "_selection_policy", lambda: (2.0, 4.0))
    monkeypatch.setattr(device_mod, "get_all_gpus", lambda: [_gpu(0, 22.0, display=True), _gpu(1, 23.5)])
    returned = apply_auto_placement(types.SimpleNamespace(min_vram_gb=required), "auto", {})
    device_value = returned[0] if isinstance(returned, tuple) else returned
    assert resolve_video_placement_mode(os.environ, 2) == expected
    if device:
        assert device_value == device


def test_oom_escalation_reaches_sequential(monkeypatch):
    from hftool.core.device import escalate_placement_after_oom
    from hftool.core.video_placement import resolve_video_placement_mode

    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "1")
    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    escalate_placement_after_oom(RuntimeError("CUDA out of memory"))
    assert resolve_video_placement_mode(os.environ, 2) == "sequential_offload"


def test_shard_gpu_budgets():
    from hftool.core.video_placement import shard_gpu_budgets

    gpus = [_gpu(0, 22.0, display=True), _gpu(1, 23.0), _gpu(2, 5.0)]
    budgets = shard_gpu_budgets(gpus, safety_reserve_gb=2.0, display_penalty_gb=4.0, working_reserve_gb=4.0)
    assert budgets == {0: 12.0, 1: 17.0}
    only = shard_gpu_budgets(gpus[1:2], safety_reserve_gb=2.0, display_penalty_gb=4.0, working_reserve_gb=4.0)
    assert set(only) == {1}


def test_pipeline_component_sizes(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Pipe", "transformer": ["diffusers", "T"], "vae": ["diffusers", "V"],
                    "scheduler": ["diffusers", "S"]})
    )
    (tmp_path / "transformer").mkdir()
    with open(tmp_path / "transformer" / "a.safetensors", "wb") as handle:
        handle.truncate(2 * 1024 ** 3)
    (tmp_path / "vae").mkdir()
    with open(tmp_path / "vae" / "v.bin", "wb") as handle:
        handle.truncate(1024 ** 3)
    sizes = pipeline_component_sizes_gb(str(tmp_path))
    assert sizes == {"transformer": pytest.approx(2.0), "vae": pytest.approx(1.0)}
    assert pipeline_component_sizes_gb(str(tmp_path / "vae")) == {}


def _write_safetensors(path, tensors):
    """Write a header-only safetensors-shaped file: tensors is {name: (dtype, shape)}."""
    header = {
        name: {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]} for name, (dtype, shape) in tensors.items()
    }
    blob = json.dumps(header).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(len(blob).to_bytes(8, "little"))
        handle.write(blob)


def test_safetensors_param_count(tmp_path):
    from hftool.core.video_placement import read_safetensors_param_count

    good = tmp_path / "good.safetensors"
    _write_safetensors(good, {"a": ("F32", [4, 8]), "b": ("F32", [10])})
    assert read_safetensors_param_count(good) == 42
    quant = tmp_path / "quant.safetensors"
    _write_safetensors(quant, {"a": ("I8", [4])})
    assert read_safetensors_param_count(quant) is None
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"\xff" * 16)
    assert read_safetensors_param_count(junk) is None
    assert read_safetensors_param_count(tmp_path / "missing.safetensors") is None


def test_component_sizes_use_load_dtype(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    (tmp_path / "model_index.json").write_text(json.dumps({"transformer": ["diffusers", "T"]}))
    (tmp_path / "transformer").mkdir()
    weights = tmp_path / "transformer" / "w.safetensors"
    _write_safetensors(weights, {"a": ("F32", [1024, 1024])})
    file_gb = weights.stat().st_size / 1024 ** 3
    assert pipeline_component_sizes_gb(str(tmp_path))["transformer"] == pytest.approx(file_gb)
    sixteen_bit = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)["transformer"]
    assert sixteen_bit == pytest.approx(2 * 1024 * 1024 / 1024 ** 3)


def test_catalog_runtime_tables():
    from hftool.core.models import get_catalog_runtime_config

    offload = get_catalog_runtime_config("offload_memory")
    assert set(offload) == {"model_ram_factor", "min_available_after_load_gb", "max_swap_spill_gb"}
    assert all(v > 0 for v in offload.values())
    video = get_catalog_runtime_config("video_placement")
    assert set(video) == {
        "shard_working_reserve_gb", "shard_min_budget_gb", "decode_min_tile_px",
    }
    assert video["shard_working_reserve_gb"] > 0


def test_shard_min_budget_is_a_runtime_setting(monkeypatch):
    from hftool.core.video_placement import shard_gpu_budgets, shard_min_budget_gb

    assert shard_min_budget_gb() == pytest.approx(1.0)
    monkeypatch.setenv("HFTOOL_VIDEO_PLACEMENT_SHARD_MIN_BUDGET_GB", "50")
    assert shard_min_budget_gb() == pytest.approx(50.0)
    gpus = [_gpu(0, 24.0)]
    assert shard_gpu_budgets(gpus, safety_reserve_gb=0.0, display_penalty_gb=0.0, working_reserve_gb=0.0) == {}


def test_policy_resolves_from_catalog():
    from hftool.core.video_placement import offload_memory_policy, shard_working_reserve_gb

    policy = offload_memory_policy()
    assert policy.model_ram_factor == pytest.approx(1.2)
    assert shard_working_reserve_gb() == pytest.approx(4.0)


def test_post_load_check_uses_same_rule_as_pre_load():
    from hftool.core.video_placement import SystemMemory, check_memory_after_load, check_offload_memory
    from hftool.utils.errors import HFToolError

    policy = _policy()  # factor 1.2, 8 GB floor, 4 GB permitted spill
    before = SystemMemory(50.0, 16.0, 16.0)
    check_offload_memory(37.5, memory=before, policy=policy)  # needs 45, usable 42: 3 GB spill, accepted
    # After loading: 5 GB left (3 GB under the floor) and swap grew by 3 GB: same spill, so accepted.
    check_memory_after_load(before, SystemMemory(5.0, 13.0, 16.0), policy=policy)
    with pytest.raises(HFToolError):  # 5 GB under the floor exceeds the permitted spill
        check_memory_after_load(before, SystemMemory(3.0, 13.0, 16.0), policy=policy)
    with pytest.raises(HFToolError):  # swap grew beyond the permitted spill
        check_memory_after_load(before, SystemMemory(20.0, 10.0, 16.0), policy=policy)
    with pytest.raises(HFToolError):  # no swap was free to take a spill
        check_memory_after_load(SystemMemory(50.0, 0.0, 0.0), SystemMemory(6.0, 0.0, 0.0), policy=policy)


@pytest.mark.parametrize(
    "environ,expected",
    [
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "2", "HFTOOL_PLANNED_MULTI_GPU": "1"}, "sequential_offload"),
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "1", "HFTOOL_PLANNED_MULTI_GPU": "1"}, "model_offload"),
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "1"}, "multi_gpu"),  # the user's own request wins
        # Automatic placement alone (a launcher's HFTOOL_AUTO_PLACEMENT) does not mark it as the planner's.
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "2", "HFTOOL_AUTO_PLACEMENT": "1"}, "multi_gpu"),
        ({"HFTOOL_MULTI_GPU": "1", "HFTOOL_CPU_OFFLOAD": "0", "HFTOOL_PLANNED_MULTI_GPU": "1"}, "multi_gpu"),
    ],
)
def test_planner_multi_gpu_does_not_override_explicit_offload(environ, expected):
    from hftool.core.video_placement import resolve_video_placement_mode

    assert resolve_video_placement_mode(environ, 2) == expected


def test_explicit_multi_gpu_zero_blocks_ladder_sharding(monkeypatch):
    import hftool.core.device as device_mod

    for name in ("HFTOOL_CPU_OFFLOAD", "HFTOOL_GPU_PINNED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "0")
    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    monkeypatch.setattr(device_mod, "count_discrete_gpus", lambda: 2)
    message = device_mod.escalate_placement_after_oom(RuntimeError("CUDA out of memory"))
    assert "system RAM" in message


def test_ladder_counts_discrete_gpus_only(monkeypatch):
    import types

    import hftool.core.device as device_mod

    monkeypatch.setattr(device_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device_mod.torch.cuda, "device_count", lambda: 3)
    props = {0: False, 1: True, 2: False}
    monkeypatch.setattr(
        device_mod.torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(is_integrated=props[i])
    )
    assert device_mod.count_discrete_gpus() == 2


@pytest.mark.parametrize(
    "gpu,auto,expected",
    [(None, "1", "automatic placement"), (None, None, "explicitly requested"), ("all", "1", "explicitly requested")],
)
def test_dry_run_multi_gpu_wording(monkeypatch, gpu, auto, expected):
    from hftool.core.executor import _multi_gpu_wording

    monkeypatch.delenv("HFTOOL_PLANNED_MULTI_GPU", raising=False)
    if auto:
        monkeypatch.setenv("HFTOOL_PLANNED_MULTI_GPU", auto)
    assert expected in _multi_gpu_wording(gpu)


def test_wording_ignores_launcher_auto_placement_for_user_request(monkeypatch):
    from hftool.core.executor import _multi_gpu_wording

    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    assert "explicitly requested" in _multi_gpu_wording(None)


def test_executor_restores_planned_multi_gpu_marker(monkeypatch):
    from hftool.core.executor import TaskRequest, execute_task

    monkeypatch.delenv("HFTOOL_PLANNED_MULTI_GPU", raising=False)
    monkeypatch.setenv("HFTOOL_PLANNED_MULTI_GPU", "1")
    try:
        execute_task(TaskRequest(task_name="no-such-task", input_data="x"))
    except Exception:
        pass
    assert os.environ["HFTOOL_PLANNED_MULTI_GPU"] == "1"
    monkeypatch.delenv("HFTOOL_PLANNED_MULTI_GPU")
    try:
        execute_task(TaskRequest(task_name="no-such-task", input_data="x"))
    except Exception:
        pass
    assert "HFTOOL_PLANNED_MULTI_GPU" not in os.environ


def _fake_component(root, name, library, files):
    (root / name).mkdir(exist_ok=True)
    for filename, tensors in files.items():
        _write_safetensors(root / name / filename, tensors)
    index = json.loads((root / "model_index.json").read_text()) if (root / "model_index.json").exists() else {}
    index[name] = [library, "Cls"]
    (root / "model_index.json").write_text(json.dumps(index))


def test_component_sizes_count_duplicate_shard_set_once(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    one_gib_params = {"w": ("BF16", [1024, 1024, 512])}  # 1 GiB of 16-bit weights
    _fake_component(tmp_path, "text_encoder", "transformers", {
        "model-00001-of-00002.safetensors": one_gib_params,
        "model-00002-of-00002.safetensors": one_gib_params,
        "model-old-00001.safetensors": one_gib_params,  # duplicate set the index does not name
    })
    weight_map = {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}
    (tmp_path / "text_encoder" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    sizes = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)
    assert sizes["text_encoder"] == pytest.approx(2.0)


def test_component_sizes_single_file_not_every_file(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    tensors = {"w": ("BF16", [1024, 1024, 512])}
    _fake_component(tmp_path, "transformer", "diffusers", {
        "diffusion_pytorch_model.safetensors": tensors,
        "extra_copy.safetensors": tensors,
    })
    assert pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)["transformer"] == pytest.approx(1.0)


def test_component_index_ignores_shard_names_outside_folder(tmp_path):
    from hftool.core.video_placement import pipeline_unsizable_components

    _write_safetensors(tmp_path / "outside.safetensors", {"w": ("BF16", [1024, 1024, 512])})
    _fake_component(tmp_path, "transformer", "diffusers", {"a.safetensors": {"w": ("BF16", [1024, 1024])}})
    index = {"weight_map": {"x": "a.safetensors", "y": "../outside.safetensors"}}
    (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))
    assert pipeline_unsizable_components(str(tmp_path)) == ["transformer"]


def test_component_index_counts_symlinked_shards(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    folder = tmp_path / "snap" / "transformer"
    folder.mkdir(parents=True)
    for name in ("a.safetensors", "b.safetensors"):
        _write_safetensors(blobs / name, {"w": ("BF16", [1024, 1024, 256])})
        (folder / name).symlink_to(blobs / name)
    index = {"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "snap" / "model_index.json").write_text(json.dumps({"transformer": ["diffusers", "Cls"]}))
    sizes = pipeline_component_sizes_gb(str(tmp_path / "snap"), bytes_per_param=2)
    assert sizes["transformer"] == pytest.approx(1.0)


def test_component_outside_model_dir_counts_conservatively(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    model = tmp_path / "model"
    model.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    _write_safetensors(other / "w.safetensors", {"w": ("BF16", [4])})
    _fake_component(model, "transformer", "diffusers", {"w.safetensors": {"w": ("BF16", [1024, 1024, 512])}})
    index = json.loads((model / "model_index.json").read_text())
    index["../other"] = ["diffusers", "X"]
    (model / "model_index.json").write_text(json.dumps(index))
    sizes = pipeline_component_sizes_gb(str(model), bytes_per_param=2)
    assert sizes["transformer"] == pytest.approx(1.0)
    assert sizes["../other"] == pytest.approx(1.0)  # not read; counted as the largest component


def test_malformed_threshold_names_setting_and_source(monkeypatch):
    from hftool.core.video_placement import offload_memory_policy
    from hftool.utils.errors import HFToolError

    monkeypatch.setenv("HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR", "lots")
    with pytest.raises(HFToolError, match="offload_memory.model_ram_factor.*HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR"):
        offload_memory_policy()
    monkeypatch.setenv("HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR", "-1")
    with pytest.raises(HFToolError, match="model_ram_factor"):
        offload_memory_policy()
    monkeypatch.setenv("HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR", "nan")
    with pytest.raises(HFToolError, match="model_ram_factor"):
        offload_memory_policy()


def test_shared_truthy_helpers():
    from hftool.core.device import is_cpu_offload_value, is_multi_gpu_value

    assert is_multi_gpu_value(" Balanced ") and is_multi_gpu_value("1") and not is_multi_gpu_value("0")
    assert is_cpu_offload_value("2") and is_cpu_offload_value("YES") and not is_cpu_offload_value(None)


def _index_component(root, index_names, files):
    """A transformer folder holding `files` (1 GiB each) whose index names `index_names`."""
    one_gib = {"w": ("BF16", [1024, 1024, 512])}
    _fake_component(root, "transformer", "diffusers", {name: one_gib for name in files})
    weight_map = {f"k{i}": name for i, name in enumerate(index_names)}
    (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


@pytest.mark.parametrize("names", [
    ["../x.safetensors", "/abs/y.safetensors"],  # all refused
    ["a.safetensors", "../x.safetensors"],  # some refused
    ["a.safetensors", "gone.safetensors"],  # missing shard
])
def test_refused_or_missing_shard_never_lowers_estimate(tmp_path, names):
    from hftool.core.video_placement import pipeline_unsizable_components

    _index_component(tmp_path, names, ["a.safetensors", "b.safetensors"])
    assert pipeline_unsizable_components(str(tmp_path)) == ["transformer"]


def test_index_shard_escaping_the_folder_makes_component_unsizable(tmp_path):
    """An index naming a shard outside its folder is refused, so the component is unsizable.

    The refused index returns early; the folder scan is never reached, so this does not
    exercise how the scan treats symlinks.
    """
    from hftool.core.video_placement import pipeline_unsizable_components

    _write_safetensors(tmp_path / "outside.safetensors", {"w": ("BF16", [4])})
    _index_component(tmp_path, ["../x.safetensors"], ["a.safetensors"])
    (tmp_path / "transformer" / "link.safetensors").symlink_to(tmp_path / "outside.safetensors")
    assert pipeline_unsizable_components(str(tmp_path)) == ["transformer"]


def test_unsized_component_counts_as_largest(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    _index_component(tmp_path, ["a.safetensors"], ["a.safetensors"])
    _fake_component(tmp_path, "vae", "diffusers", {})
    index = json.loads((tmp_path / "model_index.json").read_text())
    (tmp_path / "model_index.json").write_text(json.dumps({**index, "vae": ["diffusers", "V"]}))
    (tmp_path / "vae").mkdir(exist_ok=True)
    (tmp_path / "vae" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"k": "../a.safetensors"}})
    )
    sizes = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)
    assert sizes["vae"] == pytest.approx(sizes["transformer"])


def test_offload_weights_never_zero():
    from hftool.core.video_placement import offload_weights_gb
    from hftool.utils.errors import HFToolError

    assert offload_weights_gb({"a": 1.5, "b": 2.0}) == pytest.approx(3.5)
    assert offload_weights_gb({}, catalog_gb=40.0) == pytest.approx(40.0)
    assert offload_weights_gb({"a": 0.0}, catalog_gb=12.0) == pytest.approx(12.0)
    with pytest.raises(HFToolError):
        offload_weights_gb({})
    with pytest.raises(HFToolError):
        offload_weights_gb({"a": 0.0}, catalog_gb=0)


def _real_layout(root, weightless=("tokenizer", "scheduler")):
    """A model folder with a 1 GiB transformer, a 1 GiB vae and weightless tokenizer/scheduler folders."""
    one_gib = {"w": ("BF16", [1024, 1024, 512])}
    _fake_component(root, "transformer", "diffusers", {"model.safetensors": one_gib})
    _fake_component(root, "vae", "diffusers", {"model.safetensors": one_gib})
    for name in weightless:
        (root / name).mkdir()
        (root / name / "config.json").write_text("{}")
        index = json.loads((root / "model_index.json").read_text())
        index[name] = ["transformers", "Cls"]
        (root / "model_index.json").write_text(json.dumps(index))


def test_weightless_components_are_not_counted(tmp_path):
    from hftool.core.video_placement import offload_precheck_gb, pipeline_component_sizes_gb

    _real_layout(tmp_path)
    sizes = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)
    assert sizes == {"transformer": pytest.approx(1.0), "vae": pytest.approx(1.0)}
    assert offload_precheck_gb(str(tmp_path), 2) == pytest.approx(2.0)
    assert offload_precheck_gb(str(tmp_path), 2, exclude=("transformer",)) == pytest.approx(1.0)


def test_precheck_refuses_all_escaped_components(tmp_path):
    from hftool.core.video_placement import offload_precheck_gb
    from hftool.utils.errors import HFToolError

    outside = tmp_path / "outside"
    model = tmp_path / "model"
    model.mkdir()
    outside.mkdir()
    (model / "model_index.json").write_text(json.dumps({"transformer": ["diffusers", "T"], "vae": ["diffusers", "V"]}))
    for name in ("transformer", "vae"):
        (outside / name).mkdir()
        (model / name).symlink_to(outside / name, target_is_directory=True)
    with pytest.raises(HFToolError):
        offload_precheck_gb(str(model), 2)


def test_precheck_refuses_escaped_component_beside_small_one(tmp_path):
    from hftool.core.video_placement import offload_precheck_gb
    from hftool.utils.errors import HFToolError

    _real_layout(tmp_path, weightless=())
    outside = tmp_path.parent / (tmp_path.name + "_outside")
    outside.mkdir()
    index = json.loads((tmp_path / "model_index.json").read_text())
    index["../" + outside.name] = ["diffusers", "T"]
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    with pytest.raises(HFToolError):
        offload_precheck_gb(str(tmp_path), 2)
    assert offload_precheck_gb(str(tmp_path), 2, catalog_gb=30.0) == pytest.approx(30.0)


def test_precheck_skips_non_local_model():
    from hftool.core.video_placement import offload_precheck_gb

    assert offload_precheck_gb("org/not-a-local-folder", 2) is None


def test_cli_gpu_value_from_args():
    from hftool.cli.main import _gpu_value_from_args

    assert _gpu_value_from_args(["-g", "1"], {}) == "1"
    assert _gpu_value_from_args(["--gpu=0"], {}) == "0"
    assert _gpu_value_from_args(["run"], {"HFTOOL_GPU": "1"}) == "1"
    assert _gpu_value_from_args(["run"], {}) is None


def _refused_index_beside_single(root, library, single_name, extra_files=()):
    """A component with a 1 GiB lone weights file, a decoy refused index and more real files."""
    one_gib = {"w": ("BF16", [1024, 1024, 512])}
    files = {single_name: one_gib, **{name: one_gib for name in extra_files}}
    _fake_component(root, "transformer", library, files)
    (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"k": "../x.safetensors"}})
    )


_ONE_GIB = {"w": ("BF16", [1024, 1024, 512])}


def _write_refused_index(root, name):
    (root / "transformer" / name).write_text(json.dumps({"weight_map": {"k": "../x.safetensors"}}))


@pytest.mark.parametrize("library,index_name,extra_files", [
    ("diffusers", "diffusion_pytorch_model.safetensors.index.json", ()),
    ("diffusers", "diffusion_pytorch_model.safetensors.index.json", ("shard-2.safetensors",)),
    ("transformers", "model.safetensors.index.json", ("shard-2.safetensors",)),
])
def test_refused_index_the_loader_reads_leaves_component_unsizable(tmp_path, library, index_name, extra_files):
    from hftool.core.video_placement import pipeline_unsizable_components

    _fake_component(tmp_path, "transformer", library, {name: _ONE_GIB for name in extra_files})
    _write_refused_index(tmp_path, index_name)
    assert pipeline_unsizable_components(str(tmp_path)) == ["transformer"]


@pytest.mark.parametrize("library,lone,index_name,expected_gib", [
    # diffusers: its index before the lone safetensors; model.safetensors is transformers' name.
    ("diffusers", "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.safetensors.index.json", 2.0),
    ("diffusers", "model.safetensors", "diffusion_pytorch_model.safetensors.index.json", 2.0),
    ("diffusers", "model.safetensors", "model.safetensors.index.json", 0.0),
    # transformers: model.safetensors before its index; diffusion_pytorch_model.* is diffusers' name.
    ("transformers", "model.safetensors", "model.safetensors.index.json", 1.0),
    ("transformers", "diffusion_pytorch_model.safetensors", "model.safetensors.index.json", 2.0),
    ("transformers", "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.safetensors.index.json", 0.0),
])
def test_only_the_components_own_library_file_names_count(tmp_path, library, lone, index_name, expected_gib):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    shards = {"a.safetensors": _ONE_GIB, "b.safetensors": _ONE_GIB, lone: _ONE_GIB}
    _fake_component(tmp_path, "transformer", library, shards)
    (tmp_path / "transformer" / index_name).write_text(
        json.dumps({"weight_map": {"k1": "a.safetensors", "k2": "b.safetensors"}})
    )
    sizes = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)
    if expected_gib:
        assert sizes["transformer"] == pytest.approx(expected_gib)
    else:  # no name the library loads: the folder-wide safetensors scan counts every file (3 GiB)
        assert sizes["transformer"] == pytest.approx(3.0)


def test_diffusers_folder_with_single_file_and_larger_index_is_sized_from_the_index(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    small = {"w": ("BF16", [1024, 1024, 256])}  # 0.5 GiB
    shards = {"shard-1.safetensors": _ONE_GIB, "shard-2.safetensors": _ONE_GIB}
    _fake_component(tmp_path, "transformer", "diffusers", {"diffusion_pytorch_model.safetensors": small, **shards})
    (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"k1": "shard-1.safetensors", "k2": "shard-2.safetensors"}})
    )
    sizes = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)
    assert sizes["transformer"] == pytest.approx(2.0)


@pytest.mark.parametrize("library,small,big_bin", [
    ("diffusers", "model.safetensors", "diffusion_pytorch_model.bin"),
    ("transformers", "diffusion_pytorch_model.safetensors", "pytorch_model.bin"),
])
def test_other_librarys_small_file_does_not_stand_in_for_a_large_bin(tmp_path, library, small, big_bin):
    from hftool.core.video_placement import _folder_weight_gb

    _fake_component(tmp_path, "transformer", library, {small: {"w": ("BF16", [4])}})
    (tmp_path / "transformer" / big_bin).write_bytes(b"\0" * 4096)
    assert _folder_weight_gb(tmp_path / "transformer", None, library) == pytest.approx(4096 / 1024 ** 3)


def test_bin_loads_only_when_no_safetensors_name_of_the_library_exists(tmp_path):
    from hftool.core.video_placement import _folder_weight_gb

    _fake_component(tmp_path, "transformer", "diffusers", {"diffusion_pytorch_model.safetensors": _ONE_GIB})
    (tmp_path / "transformer" / "diffusion_pytorch_model.bin").write_bytes(b"\0" * 4096)
    safetensors = tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"
    expected = safetensors.stat().st_size / 1024 ** 3
    assert _folder_weight_gb(tmp_path / "transformer", None, "diffusers") == pytest.approx(expected)


def test_unknown_library_counts_the_largest_candidate_set(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb

    shards = {"model.safetensors": _ONE_GIB, "a.safetensors": _ONE_GIB, "b.safetensors": _ONE_GIB,
              "c.safetensors": _ONE_GIB}
    _fake_component(tmp_path, "transformer", "some_other_lib", shards)
    (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"k1": "a.safetensors", "k2": "b.safetensors", "k3": "c.safetensors"}})
    )
    sizes = pipeline_component_sizes_gb(str(tmp_path), bytes_per_param=2)
    assert sizes["transformer"] == pytest.approx(3.0)  # the diffusers index beats transformers' 1 GiB file


@pytest.mark.parametrize("shard", [["a.safetensors"], {"x": 1}, 7, None])
def test_non_string_shard_name_is_a_refused_index(tmp_path, shard):
    from hftool.core.video_placement import _index_weight_files, pipeline_unsizable_components

    _fake_component(tmp_path, "transformer", "diffusers", {"a.safetensors": _ONE_GIB})
    index = tmp_path / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"k1": "a.safetensors", "k2": shard}}))
    assert _index_weight_files(tmp_path / "transformer", index) is None
    assert pipeline_unsizable_components(str(tmp_path)) == ["transformer"]


def test_unreadable_weight_file_makes_component_unsizable(tmp_path, monkeypatch):
    import hftool.core.video_placement as placement

    _fake_component(tmp_path, "transformer", "diffusers", {"model.safetensors": {"w": ("BF16", [4])}})
    monkeypatch.setattr(placement, "_weight_file_bytes", lambda weight_file, bytes_per_param: None)
    assert placement.pipeline_unsizable_components(str(tmp_path)) == ["transformer"]


def test_precheck_uses_catalog_size_for_unsizable_component(tmp_path):
    from hftool.core.video_placement import offload_precheck_gb

    _index_component(tmp_path, ["a.safetensors"], ["a.safetensors"])
    (tmp_path / "transformer" / "a.safetensors").unlink()
    assert offload_precheck_gb(str(tmp_path), 2, catalog_gb=30.0) == pytest.approx(30.0)


def test_precheck_for_non_local_path_answers_catalog_size():
    from hftool.core.video_placement import offload_precheck_gb

    assert offload_precheck_gb("org/not-local", 2, catalog_gb=12.0) == pytest.approx(12.0)
    assert offload_precheck_gb("org/not-local", 2, catalog_gb=12.0, exclude=("transformer",)) is None


def test_catalog_size_matches_repo_id_and_local_folder(monkeypatch, tmp_path):
    from hftool.core.models import MODEL_REGISTRY
    from hftool.core.video_placement import catalog_size_gb

    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path))
    info = next(i for models in MODEL_REGISTRY.values() for i in models.values())
    assert catalog_size_gb(info.repo_id) == pytest.approx(info.size_gb)
    assert catalog_size_gb(str(tmp_path / info.repo_id.replace("/", "--"))) == pytest.approx(info.size_gb)
    assert catalog_size_gb(str(tmp_path / "unknown-model")) is None


def test_scan_counts_symlinked_weight_files(tmp_path):
    from hftool.core.video_placement import pipeline_component_sizes_gb, pipeline_unsizable_components

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    _write_safetensors(blobs / "sha_blob", _ONE_GIB)
    folder = tmp_path / "snap" / "transformer"
    folder.mkdir(parents=True)
    (folder / "custom_weights.safetensors").symlink_to(blobs / "sha_blob")
    (tmp_path / "snap" / "model_index.json").write_text(json.dumps({"transformer": ["diffusers", "Cls"]}))
    assert pipeline_unsizable_components(str(tmp_path / "snap")) == []
    sizes = pipeline_component_sizes_gb(str(tmp_path / "snap"), bytes_per_param=2)
    assert sizes["transformer"] == pytest.approx(1.0)


def test_scan_dangling_weight_symlink_marks_component_unsizable(tmp_path):
    from hftool.core.video_placement import pipeline_unsizable_components

    _fake_component(tmp_path, "transformer", "diffusers", {"custom_a.safetensors": _ONE_GIB})
    (tmp_path / "transformer" / "custom_b.safetensors").symlink_to(tmp_path / "missing_blob")
    assert pipeline_unsizable_components(str(tmp_path)) == ["transformer"]
