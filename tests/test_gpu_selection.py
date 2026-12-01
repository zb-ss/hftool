"""Pure tests for live-memory selection and Docker identity mapping."""

from unittest.mock import patch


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


def test_auto_selection_uses_live_headroom_not_fixed_index():
    from hftool.core.device import select_compute_gpu

    selection = select_compute_gpu(
        gpus=[_gpu(0, 8.0), _gpu(1, 21.0)],
        safety_reserve_gb=2.0,
        display_penalty_gb=4.0,
    )
    assert selection.visible_index == 1


def test_adequate_display_gpu_beats_inadequate_compute_gpu():
    from hftool.core.device import select_compute_gpu

    selection = select_compute_gpu(
        required_vram_gb=13.0,
        gpus=[_gpu(0, 20.0, display=True), _gpu(1, 14.0)],
        safety_reserve_gb=2.0,
        display_penalty_gb=4.0,
    )
    assert selection.visible_index == 0
    assert selection.adequate is True


def test_inadequate_selection_explains_offload_requirement():
    from hftool.core.device import select_compute_gpu

    selection = select_compute_gpu(
        required_vram_gb=20.0,
        gpus=[_gpu(0, 18.0), _gpu(1, 17.0)],
        safety_reserve_gb=2.0,
        display_penalty_gb=4.0,
    )
    assert selection.adequate is False
    assert "CPU offload" in selection.reason


def test_no_gpu_path_is_actionable():
    from hftool.core.device import select_compute_gpu

    selection = select_compute_gpu(
        required_vram_gb=13.0,
        gpus=[],
        safety_reserve_gb=2.0,
        display_penalty_gb=4.0,
    )
    assert selection.gpu is None
    assert selection.adequate is False
    assert "No compatible GPU" in selection.format_message()


def test_visible_to_physical_mapping_prefers_hftool_identity(monkeypatch):
    from hftool.core.device import get_visible_physical_indices

    monkeypatch.setenv("HFTOOL_PHYSICAL_GPU_INDICES", "3,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    assert get_visible_physical_indices(2) == [3, 1]


def test_rocm_docker_mapping_renumbers_rocr_and_hip_inside_container(tmp_path):
    from hftool.utils.docker import GPUPlatform, HardwareInfo, get_docker_run_command

    hardware = HardwareInfo(
        platform=GPUPlatform.ROCM,
        gpu_name="AMD GPU",
        gpu_available=True,
        docker_available=True,
        docker_compose_available=True,
        image_available=True,
        recommended_image="hftool:rocm",
    )
    with (
        patch("hftool.utils.docker._fix_hf_cache_permissions"),
        patch(
            "hftool.utils.docker.get_render_devices_for_gpus",
            return_value=["/dev/dri/renderD129"],
        ),
    ):
        command = get_docker_run_command(
            hardware,
            ["tui", "--native"],
            workdir=str(tmp_path),
            gpu_indices=[1],
            mount_home=False,
            tty=False,
        )

    # Only renderD129 is passed in, so inside the container it is device 0 for both
    # ROCr and HIP. ROCR_VISIBLE_DEVICES=1 would hide it and run on the CPU.
    assert "ROCR_VISIBLE_DEVICES=0" in command
    assert "HIP_VISIBLE_DEVICES=0" in command
    assert "HFTOOL_PHYSICAL_GPU_INDICES=1" in command
    assert "ROCR_VISIBLE_DEVICES=1" not in command
    assert "HFTOOL_MULTI_GPU=1" not in command


def test_host_auto_selection_accounts_for_display_penalty():
    from hftool.utils.docker import GPUInfo, select_amd_gpu

    selected = select_amd_gpu(
        [
            GPUInfo(0, "display", "r0", "c0", 24.0, 22.0, True),
            GPUInfo(1, "compute", "r1", "c1", 24.0, 20.0, False),
        ],
        display_penalty_gb=4.0,
    )
    assert selected is not None
    assert selected.index == 1


def test_multi_gpu_is_only_enabled_when_explicit(tmp_path):
    from hftool.utils.docker import GPUPlatform, HardwareInfo, get_docker_run_command

    hardware = HardwareInfo(
        platform=GPUPlatform.ROCM,
        gpu_name="AMD GPU",
        gpu_available=True,
        docker_available=True,
        docker_compose_available=True,
        image_available=True,
        recommended_image="hftool:rocm",
    )
    with patch("hftool.utils.docker._fix_hf_cache_permissions"):
        default_command = get_docker_run_command(
            hardware,
            ["tui", "--native"],
            workdir=str(tmp_path),
            mount_home=False,
            tty=False,
        )
        multi_command = get_docker_run_command(
            hardware,
            ["tui", "--native"],
            workdir=str(tmp_path),
            mount_home=False,
            tty=False,
            multi_gpu=True,
        )

    assert "HFTOOL_MULTI_GPU=1" not in default_command
    assert "HFTOOL_MULTI_GPU=1" in multi_command


def _rocm_command(tmp_path, monkeypatch, env=None):
    from hftool.utils.docker import GPUPlatform, HardwareInfo, get_docker_run_command

    for name in ("HF_TOKEN", "OPENAI_API_KEY", "GOOGLE_API_KEY", "HFTOOL_MODELS_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    hardware = HardwareInfo(
        platform=GPUPlatform.ROCM,
        gpu_name="AMD GPU",
        gpu_available=True,
        docker_available=True,
        docker_compose_available=True,
        image_available=True,
        recommended_image="hftool:rocm",
    )
    with patch("hftool.utils.docker._fix_hf_cache_permissions"):
        return get_docker_run_command(
            hardware, ["--help"], workdir=str(tmp_path), mount_home=False, tty=False
        )


def test_docker_secrets_are_passed_by_name_only(tmp_path, monkeypatch):
    names = ("HF_TOKEN", "OPENAI_API_KEY", "GOOGLE_API_KEY")
    placeholders = {name: f"placeholder-{index}" for index, name in enumerate(names)}
    command = _rocm_command(tmp_path, monkeypatch, placeholders)

    assert not any("placeholder-" in part for part in command)
    for name in names:
        assert name in command


def test_docker_models_dir_defaults_to_mounted_config(tmp_path, monkeypatch):
    command = _rocm_command(tmp_path, monkeypatch)
    assert "HFTOOL_MODELS_DIR=/data/hftool/models" in command


def test_docker_custom_models_dir_is_mounted(tmp_path, monkeypatch):
    command = _rocm_command(tmp_path, monkeypatch, {"HFTOOL_MODELS_DIR": str(tmp_path)})
    assert "HFTOOL_MODELS_DIR=/models" in command
    assert f"{tmp_path}:/models" in command


def _host_gpus():
    from hftool.utils.docker import GPUInfo

    return [
        GPUInfo(0, "display", "/dev/dri/renderD128", "c0", 24.0, 22.0, True),
        GPUInfo(1, "compute", "/dev/dri/renderD129", "c1", 24.0, 23.5, False),
    ]


def test_host_plan_prefers_secondary_gpu():
    from hftool.utils.docker import plan_amd_gpus

    for required in (None, 16.0):
        plan = plan_amd_gpus(_host_gpus(), required)
        assert plan.indices == [1, 0]  # secondary first, display GPU kept for spill-over
        assert not plan.multi_gpu and not plan.cpu_offload


def test_host_plan_shards_when_one_gpu_is_too_small():
    from hftool.utils.docker import plan_amd_gpus

    plan = plan_amd_gpus(_host_gpus(), 30.0)
    assert plan.indices == [0, 1]
    assert plan.multi_gpu and not plan.cpu_offload


def test_host_plan_offloads_when_all_gpus_are_too_small():
    from hftool.utils.docker import plan_amd_gpus

    plan = plan_amd_gpus(_host_gpus(), 60.0)
    assert plan.indices[0] == 1
    assert plan.cpu_offload and not plan.multi_gpu


def test_integrated_gpu_is_classified_by_dedicated_vram():
    from hftool.utils.docker import GPUInfo

    assert GPUInfo(2, "igpu", "/dev/dri/renderD130", "c3", 0.5, 0.5, False).is_integrated
    assert not GPUInfo(1, "dgpu", "/dev/dri/renderD129", "c2", 24.0, 24.0, False).is_integrated


def test_docker_default_passes_discrete_gpus_without_sharding(tmp_path, monkeypatch):
    with patch("hftool.utils.docker.list_amd_gpus", return_value=_host_gpus()), patch(
        "hftool.utils.docker.get_render_devices_for_gpus",
        side_effect=lambda idx: [f"/dev/dri/renderD{128 + i}" for i in idx],
    ):
        command = _rocm_command(tmp_path, monkeypatch)

    assert "/dev/dri/renderD128" in command and "/dev/dri/renderD129" in command
    assert "--device=/dev/dri" not in command
    assert "HFTOOL_MULTI_GPU=1" not in command
    assert "ROCR_VISIBLE_DEVICES=0,1" in command
    # The secondary GPU (host 1) is cuda:0 inside the container.
    assert "HIP_VISIBLE_DEVICES=1,0" in command
    assert "HFTOOL_PHYSICAL_GPU_INDICES=1,0" in command


def _core_gpus():
    from hftool.core.device import GPUInfo

    return [
        GPUInfo(0, "display", 24.0, None, True, None, True, free_vram_gb=22.0),
        GPUInfo(1, "compute", 24.0, None, False, None, True, free_vram_gb=23.5),
    ]


def test_container_placement_tiers(monkeypatch):
    from hftool.core import device

    monkeypatch.setattr(device, "_selection_policy", lambda: (2.0, 4.0))
    single = device.plan_gpu_placement(16.0, gpus=_core_gpus())
    assert single.mode == "single" and single.selection.gpu.index == 1
    assert device.plan_gpu_placement(None, gpus=_core_gpus()).selection.gpu.index == 1
    assert device.plan_gpu_placement(30.0, gpus=_core_gpus()).mode == "multi_gpu"
    offload = device.plan_gpu_placement(60.0, gpus=_core_gpus())
    assert offload.mode == "cpu_offload" and offload.selection.gpu.index == 1


def test_apply_auto_placement_sets_run_environment(monkeypatch):
    from types import SimpleNamespace

    from hftool.core import device as core_device
    from hftool.core.device import GPUPlacement, GPUSelection
    from hftool.core.executor import apply_auto_placement

    gpu = _core_gpus()[1]
    model_info = SimpleNamespace(min_vram_gb=40.0)
    for mode, env_name in (("multi_gpu", "HFTOOL_MULTI_GPU"), ("cpu_offload", "HFTOOL_CPU_OFFLOAD")):
        monkeypatch.delenv("HFTOOL_MULTI_GPU", raising=False)
        monkeypatch.delenv("HFTOOL_CPU_OFFLOAD", raising=False)
        placement = GPUPlacement(mode, GPUSelection(gpu, False, 40.0, 2.0, "test"))
        monkeypatch.setattr(
            core_device, "plan_gpu_placement", lambda *a, _placement=placement, **k: _placement
        )
        extra = {}
        device, applied = apply_auto_placement(model_info, "auto", extra)

        assert applied == mode
        assert __import__("os").environ[env_name] == "1"
        if mode == "multi_gpu":
            assert device == "auto" and "_gpu_indices" not in extra
        else:
            assert device == "cuda:1" and extra["_gpu_indices"] == [1]


def test_pci_address_matching_handles_rocm_integer_bus_ids():
    from types import SimpleNamespace

    from hftool.core.device import _pci_address_matches

    rocm = SimpleNamespace(pci_bus_id=0x14, pci_domain_id=0, pci_device_id=0)
    assert _pci_address_matches(rocm, "0000:14:00.0")
    assert not _pci_address_matches(rocm, "0000:03:00.0")
    cuda = SimpleNamespace(pci_bus_id="0000:03:00.0")
    assert _pci_address_matches(cuda, "0000:03:00.0")


def test_oom_escalation_order(monkeypatch):
    from hftool.core import device

    for name in ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device.torch.cuda, "device_count", lambda: 2)
    oom = RuntimeError("HIP out of memory. Tried to allocate 2.25 GiB")

    monkeypatch.delenv("HFTOOL_AUTO_PLACEMENT", raising=False)
    assert device.escalate_placement_after_oom(oom) is None  # only when automatic

    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    assert device.escalate_placement_after_oom(ValueError("bad prompt")) is None
    assert "sharded" in device.escalate_placement_after_oom(oom)
    assert __import__("os").environ["HFTOOL_MULTI_GPU"] == "1"
    assert "system RAM" in device.escalate_placement_after_oom(oom)
    assert "HFTOOL_MULTI_GPU" not in __import__("os").environ
    assert "sequential" in device.escalate_placement_after_oom(oom)
    assert device.escalate_placement_after_oom(oom) is None


def test_task_retries_after_oom_with_next_placement(monkeypatch):
    from hftool.core import device
    from hftool.tasks.base import BaseTask

    for name in ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HFTOOL_AUTO_PLACEMENT", "1")
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: False)

    recorded_loads = []

    class _Task(BaseTask):
        loads = recorded_loads  # noqa: RUF012 - shared with the assertions below

        def load_pipeline(self, model, **kwargs):
            self.loads.append(__import__("os").environ.get("HFTOOL_CPU_OFFLOAD"))
            return object()

        def run_inference(self, pipeline, input_data, **kwargs):
            if len(self.loads) == 1:
                raise RuntimeError("CUDA out of memory")
            return "ok"

        def save_output(self, result, output_path, **kwargs):
            return output_path

        def validate_input(self, input_data):
            return input_data

    task = _Task(device="cpu")
    assert task.execute("m", "x") == "ok"
    assert task.loads == [None, "1"]  # second load ran with CPU offload


def test_drm_card_lookup_skips_connector_entries(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from hftool.core import device

    drm = tmp_path / "drm"
    for card, pci in (("card1", "0000:03:00.0"), ("card2", "0000:14:00.0")):
        pci_dir = tmp_path / "pci" / pci
        pci_dir.mkdir(parents=True)
        (drm / card).mkdir(parents=True)
        (drm / card / "device").symlink_to(pci_dir)
    (drm / "card1-DP-1").mkdir()  # connector entries sort among the cards

    real_glob = device.glob.glob
    monkeypatch.setattr(
        device.glob, "glob", lambda pattern: real_glob(pattern.replace("/sys/class/drm", str(drm)))
    )
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        device.torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(pci_bus_id=0x14, pci_domain_id=0, pci_device_id=0),
    )
    assert device._get_drm_card_for_gpu(0) == 2
