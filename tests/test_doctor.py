"""Tests for the Docker-aware doctor checks."""

import json
import sys
from dataclasses import replace

import pytest
from click.testing import CliRunner

from hftool.core import doctor
from hftool.core.config import Config
from hftool.core.doctor import CheckResult, CheckStatus
from hftool.utils import docker as docker_utils
from hftool.utils import docker_launch
from hftool.utils.docker import GPUPlatform, HardwareInfo, ImageChoice

IMAGE = "example/hftool:rocm"


def _forbidden(*args, **kwargs):
    raise AssertionError("doctor must not pull, build or start anything")


def make_hardware(**overrides) -> HardwareInfo:
    base = HardwareInfo(
        platform=GPUPlatform.ROCM,
        gpu_name="Example GPU",
        gpu_available=True,
        docker_available=True,
        docker_compose_available=True,
        image_available=True,
        recommended_image=IMAGE,
    )
    return replace(base, **overrides)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("HFTOOL_IN_DOCKER", raising=False)
    monkeypatch.delenv("HFTOOL_MODELS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Config.reset()
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in ("pull_image", "build_image", "update_image", "run_in_docker", "_ensure_image"):
        monkeypatch.setattr(docker_utils, name, _forbidden, raising=False)
    monkeypatch.setattr(docker_utils, "resolve_image", lambda platform: ImageChoice(IMAGE, "registry"))
    monkeypatch.setattr(docker_utils, "get_image_version_label", lambda name: "1.2.3")
    monkeypatch.setattr(docker_launch, "list_launcher_containers", lambda: [])
    yield
    Config.reset()


@pytest.fixture
def setup_docker(monkeypatch):
    def apply(preference=None, **hardware):
        info = make_hardware(**hardware)
        monkeypatch.setattr(docker_utils, "detect_hardware", lambda: info)
        monkeypatch.setattr(docker_utils, "get_docker_preference", lambda: preference)
        return info

    return apply


def test_image_present_without_mode_is_in_use(setup_docker):
    setup_docker()
    status = doctor.get_docker_status()
    assert status.in_use is True
    result = doctor.check_pytorch(docker_in_use=status.in_use)
    assert result.status == CheckStatus.INFO
    assert result.suggestions == []
    assert "optional" in result.message


def test_image_absent_without_mode_is_not_in_use(setup_docker):
    setup_docker(image_available=False)
    assert doctor.get_docker_status().in_use is False
    result = doctor.check_pytorch()
    assert result.status == CheckStatus.ERROR
    assert "Run: hftool setup" in result.suggestions


def test_native_mode_is_not_in_use(setup_docker):
    setup_docker(preference="native")
    assert doctor.get_docker_status().in_use is False


def test_docker_mode_with_missing_image_warns(setup_docker):
    setup_docker(preference="docker", image_available=False)
    status = doctor.get_docker_status()
    assert status.in_use is True
    result = doctor.check_docker_setup(status)
    assert result.status == CheckStatus.WARNING
    assert "Run: hftool docker pull" in result.suggestions


def test_local_image_suggests_build(setup_docker, monkeypatch):
    setup_docker(preference="docker", image_available=False)
    monkeypatch.setattr(docker_utils, "resolve_image", lambda platform: ImageChoice("hftool:rocm", "local"))
    result = doctor.check_docker_setup(doctor.get_docker_status())
    assert "Run: hftool docker build" in result.suggestions


def test_docker_mode_without_docker_warns(setup_docker):
    setup_docker(preference="docker", docker_available=False, image_available=False)
    status = doctor.get_docker_status()
    assert status.in_use is False
    assert doctor.check_docker_setup(status).status == CheckStatus.WARNING


def test_inside_container_skips_detection(monkeypatch):
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")

    def fail():
        raise AssertionError("detect_hardware must not run in the container")

    monkeypatch.setattr(docker_utils, "detect_hardware", fail)
    status = doctor.get_docker_status()
    assert status.in_container is True
    assert status.in_use is False
    result = doctor.check_docker_setup(status)
    assert result.status == CheckStatus.INFO
    assert "inside" in result.message
    assert doctor.check_pytorch(docker_in_use=status.in_use).status == CheckStatus.ERROR


def test_present_image_details(setup_docker, monkeypatch):
    setup_docker()
    result = doctor.check_docker_setup(doctor.get_docker_status())
    assert result.status == CheckStatus.OK
    text = "\n".join(result.details)
    for expected in (IMAGE, "registry", "1.2.3", "Containers: none running"):
        assert expected in text

    monkeypatch.setattr(
        docker_launch, "list_launcher_containers", lambda: [("hftool-1", IMAGE, "Up 2 minutes")]
    )
    result = doctor.check_docker_setup(doctor.get_docker_status())
    assert "hftool-1" in "\n".join(result.details)


def _broken_daemon(monkeypatch):
    def broken():
        raise RuntimeError("Cannot connect to the Docker daemon")

    monkeypatch.setattr(docker_launch, "list_launcher_containers", broken)


def test_unreachable_daemon_is_reported_without_pull_hint(setup_docker, monkeypatch):
    setup_docker(image_available=False)
    _broken_daemon(monkeypatch)
    result = doctor.check_docker_setup(doctor.get_docker_status())
    assert result.status == CheckStatus.WARNING
    assert "daemon cannot be reached" in result.message
    assert "Cannot connect to the Docker daemon" in "\n".join(result.details)
    text = "\n".join(result.details + result.suggestions)
    assert "docker pull" not in text
    assert "docker build" not in text


def test_unreachable_daemon_keeps_docker_user_in_docker_mode(setup_docker, monkeypatch):
    setup_docker(preference="docker", image_available=False)
    _broken_daemon(monkeypatch)
    status = doctor.get_docker_status()
    assert status.in_use is True
    assert doctor.check_pytorch(docker_in_use=status.in_use).status == CheckStatus.INFO
    assert doctor.check_docker_setup(status).status == CheckStatus.WARNING


def test_detection_failure_warns_with_error_text(monkeypatch):
    def broken():
        raise KeyError("plat")

    monkeypatch.setattr(docker_utils, "detect_hardware", broken)
    monkeypatch.setattr(docker_utils, "get_docker_preference", lambda: None)
    status = doctor.get_docker_status()
    assert status.in_use is False
    result = doctor.check_docker_setup(status)
    assert result.status == CheckStatus.WARNING
    assert "KeyError" in "\n".join(result.details)
    assert "plat" in "\n".join(result.details)


def test_image_version_label_only_for_registry_images(setup_docker, monkeypatch):
    setup_docker()
    monkeypatch.setattr(docker_utils, "resolve_image", lambda platform: ImageChoice("hftool:rocm", "local"))
    result = doctor.check_docker_setup(doctor.get_docker_status())
    assert result.status == CheckStatus.OK
    assert "Image version" not in "\n".join(result.details)


def test_apple_silicon_is_info(setup_docker):
    setup_docker(platform=GPUPlatform.MPS)
    assert doctor.check_docker_setup(doctor.get_docker_status()).status == CheckStatus.INFO


def test_gpu_check_through_docker(setup_docker):
    setup_docker()
    status = doctor.get_docker_status()
    result = doctor.check_gpu_availability(status)
    assert result.status == CheckStatus.OK
    assert "Example GPU" in result.message
    assert doctor.check_gpu_availability().status == CheckStatus.INFO


def test_gpu_check_through_docker_when_host_torch_has_no_gpu(setup_docker, monkeypatch):
    import types

    setup_docker()
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    result = doctor.check_gpu_availability(doctor.get_docker_status())
    assert result.status == CheckStatus.OK
    assert "used through Docker" in result.message
    assert doctor.check_gpu_availability().status == CheckStatus.WARNING


def test_configuration_honours_hftool_config(tmp_path):
    result = doctor.check_configuration()
    assert str(tmp_path / "config.toml") in "\n".join(result.details)


def test_doctor_cli_json(setup_docker, monkeypatch):
    from hftool.cli.commands.tools import doctor_command

    setup_docker()
    ok = CheckResult(name="stub", status=CheckStatus.OK, message="ok")
    monkeypatch.setattr(doctor, "check_network", lambda: ok)
    monkeypatch.setattr(doctor, "check_ffmpeg", lambda: ok)
    result = CliRunner().invoke(doctor_command, ["--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    checks = {check["name"]: check for check in data["checks"]}
    assert checks["Docker"]["status"] == "ok"
    assert checks["PyTorch"]["status"] == "info"
    assert data["summary"]["errors"] == 0


def test_report_prints_bracketed_text_literally(capsys):
    """Rich must not swallow "[all]" in "hftool[all]" as a markup tag."""
    report = doctor.DoctorReport()
    report.add_check(CheckResult(
        name="Optional Features",
        message="extras [with_t2i]",
        status=CheckStatus.INFO,
        details=["section [docker]"],
        suggestions=["pip install hftool[all]"],
    ))

    doctor.format_doctor_report(report, use_color=True)

    output = capsys.readouterr().out
    assert "hftool[all]" in output
    assert "extras [with_t2i]" in output
    assert "section [docker]" in output
