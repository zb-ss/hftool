"""Verify TUI routing without starting Docker or a native application."""

from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from hftool.cli.commands import tui as tui_cmd
from hftool.cli.main import main
from hftool.utils import docker


@pytest.fixture
def routing(monkeypatch):
    monkeypatch.delenv("HFTOOL_IN_DOCKER", raising=False)
    monkeypatch.delenv("HFTOOL_GPU", raising=False)
    check = Mock(return_value=(False, False))
    launcher = Mock()
    container = Mock()
    monkeypatch.setattr(docker, "check_docker", check)
    monkeypatch.setattr(docker, "detect_rocm_gpu", lambda: (False, None))
    monkeypatch.setattr(docker, "detect_nvidia_gpu", lambda: (False, None))
    monkeypatch.setattr(docker, "check_image_available", lambda _image: False)
    monkeypatch.setattr(tui_cmd, "_run_native_tui", launcher)
    monkeypatch.setattr(tui_cmd, "_docker_tui_loop", container)
    return check, launcher, container


@pytest.mark.parametrize("docker_available", [False, True])
def test_apple_silicon_uses_native_tui(monkeypatch, routing, docker_available):
    check, launcher, container = routing
    check.return_value = (docker_available, docker_available)
    monkeypatch.setattr(docker, "detect_apple_silicon", lambda: (True, "Apple M2"))

    result = CliRunner().invoke(main, ["tui"])

    assert result.exit_code == 0, result.output
    assert "Launching TUI natively" in result.stderr
    launcher.assert_called_once_with()
    container.assert_not_called()


@pytest.mark.parametrize("docker_available", [False, True])
def test_non_mps_keeps_docker_default(monkeypatch, routing, docker_available):
    check, launcher, container = routing
    check.return_value = (docker_available, docker_available)
    monkeypatch.setattr(docker, "detect_apple_silicon", lambda: (False, None))

    result = CliRunner().invoke(main, ["tui"])

    launcher.assert_not_called()
    if docker_available:
        assert result.exit_code == 0, result.output
        assert container.call_args.args[0].platform is docker.GPUPlatform.CPU
    else:
        assert result.exit_code == 1, result.output
        assert "Docker is not installed or not running" in result.stderr
        container.assert_not_called()


@pytest.mark.parametrize("already_in_docker", [False, True])
def test_explicit_native_and_existing_container_skip_detection(monkeypatch, routing, already_in_docker):
    check, launcher, container = routing
    if already_in_docker:
        monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")

    result = CliRunner().invoke(main, ["tui"] if already_in_docker else ["tui", "--native"])

    assert result.exit_code == 0, result.output
    check.assert_not_called()
    launcher.assert_called_once_with()
    container.assert_not_called()
