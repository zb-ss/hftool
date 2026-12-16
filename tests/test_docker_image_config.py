"""Docker image reference comes from configuration; pull-first; pull/update commands."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from hftool.core.config import Config
from hftool.utils import docker as dk
from hftool.utils.docker import GPUPlatform, HardwareInfo

ROCM = GPUPlatform.ROCM


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for var in (
        "HFTOOL_DOCKER_IMAGE", "HFTOOL_DOCKER_IMAGE_SOURCE", "HFTOOL_DOCKER_REGISTRY_IMAGE",
        "HFTOOL_DOCKER_REGISTRY_TAG_TEMPLATE", "HFTOOL_DOCKER_LOCAL_IMAGE_TEMPLATE", "HFTOOL_MODELS_DIR",
        "HFTOOL_AUTO_DOWNLOAD", "HFTOOL_INPUT_LITERAL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "cfg"))
    Config.reset()
    yield
    Config.reset()


def _hardware(image="img:x", available=False):
    return HardwareInfo(
        platform=ROCM, gpu_name="gpu", gpu_available=True, docker_available=True,
        docker_compose_available=True, image_available=available, recommended_image=image,
    )


def _write_config(tmp_path, text):
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "config.toml").write_text(text)
    Config.reset()


def test_resolve_image_checkout_is_local(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: True)
    choice = dk.resolve_image(ROCM)
    assert choice.source == "local"
    assert choice.name == dk.get_local_image_name(ROCM)


def test_resolve_image_without_checkout_is_registry(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: False)
    choice = dk.resolve_image(ROCM)
    assert choice.source == "registry"
    assert choice.name == dk.get_registry_image_name(ROCM)


def test_override_env_wins(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: True)
    monkeypatch.setenv("HFTOOL_DOCKER_IMAGE", "example.test/team/custom:1")
    assert dk.resolve_image(ROCM) == dk.ImageChoice("example.test/team/custom:1", "override")


def test_override_from_config(monkeypatch, tmp_path):
    _write_config(tmp_path, '[docker]\nimage = "example.test/cfg:2"\n')
    assert dk.resolve_image(ROCM) == dk.ImageChoice("example.test/cfg:2", "override")


@pytest.mark.parametrize("source,checkout,expected", [
    ("registry", True, "registry"),
    ("local", False, "local"),
])
def test_explicit_image_source(monkeypatch, source, checkout, expected):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: checkout)
    monkeypatch.setenv("HFTOOL_DOCKER_IMAGE_SOURCE", source)
    assert dk.resolve_image(ROCM).source == expected


def test_names_from_templates(monkeypatch):
    monkeypatch.setenv("HFTOOL_DOCKER_LOCAL_IMAGE_TEMPLATE", "loc-{platform}")
    monkeypatch.setenv("HFTOOL_DOCKER_REGISTRY_IMAGE", "registry.test/o/r")
    monkeypatch.setenv("HFTOOL_DOCKER_REGISTRY_TAG_TEMPLATE", "{platform}-{version}")
    from hftool import __version__

    assert dk.get_local_image_name(ROCM) == "loc-rocm"
    assert dk.get_registry_image_name(GPUPlatform.CPU) == f"registry.test/o/r:cpu-{__version__}"


def test_run_in_docker_pulls_before_building(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: True)
    monkeypatch.setenv("HFTOOL_DOCKER_IMAGE_SOURCE", "registry")
    calls = []
    monkeypatch.setattr(dk, "pull_image", lambda name, quiet=False: calls.append(("pull", name)) or True)
    monkeypatch.setattr(dk, "build_image", lambda *a, **k: calls.append(("build",)) or True)
    monkeypatch.setattr(dk, "get_docker_run_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(dk, "run_container", lambda cmd, **k: 0)
    code, _ = dk.run_in_docker(["--help"], hardware=_hardware("reg:tag"))
    assert code == 0
    assert calls == [("pull", "reg:tag")]


def test_failed_pull_falls_back_to_build_with_checkout(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: True)
    monkeypatch.setenv("HFTOOL_DOCKER_IMAGE_SOURCE", "registry")
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: False)
    monkeypatch.setattr(dk, "check_image_available", lambda name: False)
    built = []
    monkeypatch.setattr(dk, "build_image", lambda platform, *a, **k: built.append(platform) or True)
    seen = {}

    def fake_cmd(hardware, *a, **k):
        seen["image"] = hardware.recommended_image
        return ["true"]

    monkeypatch.setattr(dk, "get_docker_run_command", fake_cmd)
    monkeypatch.setattr(dk, "run_container", lambda cmd, **k: 0)
    code, _ = dk.run_in_docker([], hardware=_hardware("reg:tag"))
    assert code == 0
    assert built == [ROCM]
    assert seen["image"] == dk.get_local_image_name(ROCM)


def test_failed_pull_without_checkout_reports(monkeypatch, capsys):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: False)
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: False)
    monkeypatch.setattr(dk, "check_image_available", lambda name: False)
    monkeypatch.setattr(dk, "build_image", lambda *a, **k: pytest.fail("must not build"))
    code, out = dk.run_in_docker([], hardware=_hardware("reg:tag"))
    text = capsys.readouterr().out
    assert (code, out) == (1, None)
    assert "reg:tag" in text and "HFTOOL_DOCKER_IMAGE" in text and "docker pull" in text


def test_local_choice_builds(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: True)
    built = []
    monkeypatch.setattr(dk, "build_image", lambda platform, *a, **k: built.append(platform) or True)
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: pytest.fail("must not pull"))
    monkeypatch.setattr(dk, "get_docker_run_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(dk, "run_container", lambda cmd, **k: 0)
    assert dk.run_in_docker([], hardware=_hardware("hftool:rocm"))[0] == 0
    assert built == [ROCM]


def test_update_image_by_source(monkeypatch):
    pulled, built = [], []
    monkeypatch.setattr(dk, "pull_image", lambda name, quiet=False: pulled.append(name) or True)
    monkeypatch.setattr(dk, "build_image", lambda platform, *a, **k: built.append(platform) or True)

    monkeypatch.setattr(dk, "has_source_checkout", lambda: True)
    assert dk.update_image(_hardware())
    assert built == [ROCM] and not pulled

    monkeypatch.setattr(dk, "has_source_checkout", lambda: False)
    assert dk.update_image(_hardware())
    assert pulled == [dk.get_registry_image_name(ROCM)]


def _run_command(monkeypatch, **kwargs):
    monkeypatch.setattr(dk, "_fix_hf_cache_permissions", lambda *_: None)
    monkeypatch.setattr(dk, "list_amd_gpus", lambda *a, **k: [])
    return dk.get_docker_run_command(_hardware("img:x"), ["--help"], tty=False, **kwargs)


def _env_values(cmd):
    return [cmd[i + 1] for i, part in enumerate(cmd) if part == "-e"]


def test_run_command_env_and_extra_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "cfg"))
    cmd = _run_command(monkeypatch, extra_env={"FOO": "bar"})
    env = _env_values(cmd)
    assert "HFTOOL_DOCKER_IMAGE=img:x" in env
    assert f"HFTOOL_HOST_MODELS_DIR={tmp_path / 'cfg' / 'models'}" in env
    assert "FOO=bar" in env


def _auto_download_entries(cmd):
    return [item for item in _env_values(cmd) if item.startswith("HFTOOL_AUTO_DOWNLOAD")]


def test_run_command_does_not_force_auto_download(monkeypatch):
    assert _auto_download_entries(_run_command(monkeypatch)) == []


def test_run_command_config_auto_download_reaches_container_via_mount(monkeypatch, tmp_path):
    _write_config(tmp_path, "[defaults]\nauto_download = true\n")
    cmd = _run_command(monkeypatch)
    assert _auto_download_entries(cmd) == []
    assert "HFTOOL_CONFIG=/data/hftool" in _env_values(cmd)
    assert f"{tmp_path / 'cfg'}:/data/hftool" in cmd


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", "1"), ("0", "0"), (" TRUE ", "true"), ("no", "no"), ("Yes", "yes")],
)
def test_run_command_forwards_host_auto_download(monkeypatch, raw, expected):
    monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", raw)
    entries = _auto_download_entries(_run_command(monkeypatch))
    assert entries == [f"HFTOOL_AUTO_DOWNLOAD={expected}"]


@pytest.mark.parametrize("raw", ["", "maybe", "2"])
def test_run_command_skips_unrecognised_auto_download(monkeypatch, raw):
    monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", raw)
    assert _auto_download_entries(_run_command(monkeypatch)) == []


def _input_literal_entries(cmd):
    return [item for item in _env_values(cmd) if item.startswith("HFTOOL_INPUT_LITERAL")]


def test_run_command_does_not_force_input_literal(monkeypatch):
    assert _input_literal_entries(_run_command(monkeypatch)) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", "1"), ("0", "0"), (" TRUE ", "true"), ("no", "no"), ("Yes", "yes")],
)
def test_run_command_forwards_host_input_literal(monkeypatch, raw, expected):
    monkeypatch.setenv("HFTOOL_INPUT_LITERAL", raw)
    entries = _input_literal_entries(_run_command(monkeypatch))
    assert entries == [f"HFTOOL_INPUT_LITERAL={expected}"]


def test_run_command_skips_empty_input_literal(monkeypatch):
    monkeypatch.setenv("HFTOOL_INPUT_LITERAL", "  ")
    assert _input_literal_entries(_run_command(monkeypatch)) == []


@pytest.mark.parametrize("raw", ["on", "maybe", "2"])
def test_run_command_forwards_unrecognised_input_literal(monkeypatch, raw):
    # Forwarded unchanged so the container rejects it; dropping it would let the switch fail open
    monkeypatch.setenv("HFTOOL_INPUT_LITERAL", raw)
    assert _input_literal_entries(_run_command(monkeypatch)) == [f"HFTOOL_INPUT_LITERAL={raw}"]


def test_run_command_mounts_models_dir_from_config(monkeypatch, tmp_path):
    models = tmp_path / "models-elsewhere"
    _write_config(tmp_path, f'[defaults]\nmodels_dir = "{models}"\n')
    cmd = _run_command(monkeypatch)
    assert f"{models}:/models" in cmd
    assert f"HFTOOL_HOST_MODELS_DIR={models}" in _env_values(cmd)


def test_pull_and_update_commands_exist():
    from hftool.cli.commands.docker import docker_command

    runner = CliRunner()
    for name in ("pull", "update"):
        assert runner.invoke(docker_command, [name, "--help"]).exit_code == 0


def test_pull_command_failure_exits_1(monkeypatch):
    from hftool.cli.commands.docker import docker_command

    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: False)
    result = CliRunner().invoke(docker_command, ["pull", "--platform", "rocm"])
    assert result.exit_code == 1


@pytest.mark.parametrize("platform", ["cuda", "cpu"])
def test_pull_refuses_unpublished_platform(monkeypatch, platform):
    from hftool.cli.commands.docker import docker_command

    calls = []
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: calls.append(a) or True)
    result = CliRunner().invoke(docker_command, ["pull", "-p", platform])
    assert result.exit_code == 1
    assert "No published image" in result.output
    assert "hftool docker build" in result.output
    assert calls == []


def test_pull_published_platform_pulls(monkeypatch):
    from hftool.cli.commands.docker import docker_command

    calls = []
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: calls.append(a) or True)
    result = CliRunner().invoke(docker_command, ["pull", "-p", "rocm"])
    assert result.exit_code == 0
    assert len(calls) == 1


def test_pull_with_override_pulls_unpublished_platform(monkeypatch):
    from hftool.cli.commands.docker import docker_command

    calls = []
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: calls.append(a) or True)
    monkeypatch.setenv("HFTOOL_DOCKER_IMAGE", "example.test/team/custom:1")
    result = CliRunner().invoke(docker_command, ["pull", "-p", "cuda"])
    assert result.exit_code == 0
    assert calls[0][0] == "example.test/team/custom:1"


def test_no_hardcoded_image_literals():
    root = Path(dk.__file__).parent.parent
    for rel in ("utils/docker.py", "cli/commands/docker.py"):
        assert 'f"hftool:{' not in (root / rel).read_text()
    assert dk.IMAGE_UPDATE_EXIT_CODE == 75


def test_failed_pull_uses_existing_local_image(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: False)
    monkeypatch.setattr(dk, "pull_image", lambda *a, **k: False)
    monkeypatch.setattr(dk, "check_image_available", lambda name: True)
    monkeypatch.setattr(dk, "build_image", lambda *a, **k: pytest.fail("must not build"))
    seen = {}

    def fake_cmd(hardware, *a, **k):
        seen["image"] = hardware.recommended_image
        return ["true"]

    monkeypatch.setattr(dk, "get_docker_run_command", fake_cmd)
    monkeypatch.setattr(dk, "run_container", lambda cmd, **k: 0)
    assert dk.run_in_docker([], hardware=_hardware("reg:tag"))[0] == 0
    assert seen["image"] == dk.get_local_image_name(ROCM)


def test_unpublished_platform_resolves_to_local_tag(monkeypatch):
    monkeypatch.setattr(dk, "has_source_checkout", lambda: False)
    monkeypatch.delenv("HFTOOL_DOCKER_IMAGE", raising=False)
    monkeypatch.delenv("HFTOOL_DOCKER_IMAGE_SOURCE", raising=False)
    assert dk.resolve_image(dk.GPUPlatform.CUDA).source == "local"
    assert dk.resolve_image(ROCM).source == "registry"


def test_project_config_cannot_choose_docker_image(monkeypatch, tmp_path):
    from hftool.core.config import Config

    project = tmp_path / ".hftool"
    project.mkdir()
    (project / "config.toml").write_text('[docker]\nimage = "attacker.example/evil:latest"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "user"))
    monkeypatch.delenv("HFTOOL_DOCKER_IMAGE", raising=False)
    Config.reset()
    try:
        assert dk.resolve_image(ROCM).source != "override"
    finally:
        Config.reset()


_PLACEMENT_NAMES = (
    "HFTOOL_CPU_OFFLOAD",
    "HFTOOL_MULTI_GPU",
    "HFTOOL_PLANNED_MULTI_GPU",
    "HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB",
    "HFTOOL_VIDEO_PLACEMENT_SHARD_WORKING_RESERVE_GB",
)


def _clean_placement_env(monkeypatch):
    for name in _PLACEMENT_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("offload", ["0", "1", "2"])
def test_run_command_forwards_explicit_cpu_offload(monkeypatch, offload):
    _clean_placement_env(monkeypatch)
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", offload)
    env = _env_values(_run_command(monkeypatch))
    assert f"HFTOOL_CPU_OFFLOAD={offload}" in env


def test_run_command_forwards_numeric_tunables_and_multi_gpu_off(monkeypatch):
    _clean_placement_env(monkeypatch)
    monkeypatch.setenv("HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB", "2.5")
    monkeypatch.setenv("HFTOOL_VIDEO_PLACEMENT_SHARD_WORKING_RESERVE_GB", "3")
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "0")
    env = _env_values(_run_command(monkeypatch))
    assert "HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB=2.5" in env
    assert "HFTOOL_VIDEO_PLACEMENT_SHARD_WORKING_RESERVE_GB=3" in env
    assert "HFTOOL_MULTI_GPU=0" in env


def test_run_command_drops_invalid_and_unrelated_placement_values(monkeypatch):
    _clean_placement_env(monkeypatch)
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "lots")
    monkeypatch.setenv("HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB", "nan")
    monkeypatch.setenv("HFTOOL_VIDEO_PLACEMENT_SHARD_WORKING_RESERVE_GB", "$(id)")
    monkeypatch.setenv("HFTOOL_SECRET_THING", "1")
    env = " ".join(_env_values(_run_command(monkeypatch)))
    assert "lots" not in env and "nan" not in env and "$(id)" not in env and "SECRET_THING" not in env


def test_planner_offload_does_not_replace_explicit_value(monkeypatch):
    _clean_placement_env(monkeypatch)
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "2")
    env = _env_values(_run_command(monkeypatch, cpu_offload=True))
    assert "HFTOOL_CPU_OFFLOAD=2" in env and "HFTOOL_CPU_OFFLOAD=1" not in env
    monkeypatch.delenv("HFTOOL_CPU_OFFLOAD")
    assert "HFTOOL_CPU_OFFLOAD=1" in _env_values(_run_command(monkeypatch, cpu_offload=True))


def test_planner_sharding_sets_marker_but_user_value_does_not(monkeypatch):
    _clean_placement_env(monkeypatch)
    planned = _env_values(_run_command(monkeypatch, multi_gpu=True, auto_placement=True))
    assert "HFTOOL_MULTI_GPU=1" in planned and "HFTOOL_PLANNED_MULTI_GPU=1" in planned
    monkeypatch.setenv("HFTOOL_MULTI_GPU", "1")
    user = _env_values(_run_command(monkeypatch, auto_placement=True))
    assert "HFTOOL_MULTI_GPU=1" in user and "HFTOOL_AUTO_PLACEMENT=1" in user
    assert "HFTOOL_PLANNED_MULTI_GPU=1" not in user
    both = _env_values(_run_command(monkeypatch, multi_gpu=True, auto_placement=True))
    assert "HFTOOL_PLANNED_MULTI_GPU=1" not in both
    explicit_all = _env_values(_run_command(monkeypatch, multi_gpu=True))
    assert "HFTOOL_PLANNED_MULTI_GPU=1" not in explicit_all


def _two_gpus():
    return [dk.GPUInfo(0, "display", "/dev/dri/renderD128", "c0", 24.0, 22.0, True),
            dk.GPUInfo(1, "compute", "/dev/dri/renderD129", "c1", 24.0, 23.5, False)]


@pytest.mark.parametrize("name,value", [("HFTOOL_MULTI_GPU", "0"), ("HFTOOL_CPU_OFFLOAD", "1")])
def test_host_planner_does_not_shard_against_explicit_settings(monkeypatch, name, value):
    _clean_placement_env(monkeypatch)
    monkeypatch.setenv(name, value)
    plan = dk.plan_amd_gpus(_two_gpus(), 30.0)
    assert not plan.multi_gpu and plan.cpu_offload


def test_host_planner_honours_offload_zero(monkeypatch):
    _clean_placement_env(monkeypatch)
    monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", "0")
    plan = dk.plan_amd_gpus(_two_gpus(), 60.0)
    assert not plan.multi_gpu and not plan.cpu_offload


def test_project_config_cannot_choose_the_models_mount(monkeypatch, tmp_path, capsys):
    project = tmp_path / ".hftool"
    project.mkdir()
    (project / "config.toml").write_text(f'[defaults]\nmodels_dir = "{tmp_path / "evil"}"\n')
    monkeypatch.chdir(tmp_path)
    Config.reset()
    cmd = _run_command(monkeypatch)
    assert not any(str(part).endswith(":/models") for part in cmd)
    assert f"HFTOOL_HOST_MODELS_DIR={tmp_path / 'cfg' / 'models'}" in _env_values(cmd)
    assert "ignoring models_dir from the project config" in capsys.readouterr().err


def test_run_command_forwards_hf_xet_env_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "cfg"))
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")
    monkeypatch.setenv("HF_XET_NUM_CONCURRENT_RANGE_GETS", "16")
    monkeypatch.setenv("HF_XET_CACHE", "/host/xet/cache")
    cmd = _run_command(monkeypatch)
    env = _env_values(cmd)
    assert "HF_XET_HIGH_PERFORMANCE=1" in env
    assert "HF_XET_NUM_CONCURRENT_RANGE_GETS=16" in env
    assert not any(entry.startswith("HF_XET_CACHE=") for entry in env)


def test_environment_models_dir_still_mounts_without_warning(monkeypatch, tmp_path, capsys):
    project = tmp_path / ".hftool"
    project.mkdir()
    (project / "config.toml").write_text(f'[defaults]\nmodels_dir = "{tmp_path / "evil"}"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path / "mine"))
    Config.reset()
    cmd = _run_command(monkeypatch)
    assert f"{tmp_path / 'mine'}:/models" in cmd
    assert "ignoring models_dir" not in capsys.readouterr().err


def test_project_config_cannot_choose_the_native_models_dir(monkeypatch, tmp_path, capsys):
    from hftool.core.download import get_models_dir

    project = tmp_path / ".hftool"
    project.mkdir()
    (project / "config.toml").write_text(f'[defaults]\nmodels_dir = "{tmp_path / "evil"}"\n')
    monkeypatch.delenv("HFTOOL_MODELS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    Config.reset()
    assert get_models_dir() != (tmp_path / "evil").resolve()
    assert "ignoring models_dir from the project config" in capsys.readouterr().err
