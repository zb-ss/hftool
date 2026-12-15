"""The Docker branch of `hftool docker setup` must not claim that plain commands run in Docker."""

import pytest
from click.testing import CliRunner

from hftool.cli.commands.docker import docker_command
from hftool.core.config import Config
from hftool.utils import docker as dk
from hftool.utils.docker import GPUPlatform, HardwareInfo, ImageChoice


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "cfg"))
    Config.reset()
    yield
    Config.reset()


def _fail(*args, **kwargs):
    raise AssertionError("must not be called")


def test_setup_docker_message_points_to_docker_run(monkeypatch):
    hardware = HardwareInfo(
        platform=GPUPlatform.ROCM,
        gpu_name="Example GPU",
        gpu_available=True,
        docker_available=True,
        docker_compose_available=True,
        image_available=True,
        recommended_image="example/hftool:rocm",
    )
    saved = []
    monkeypatch.setattr(dk, "detect_hardware", lambda *a, **k: hardware)
    monkeypatch.setattr(dk, "set_docker_preference", lambda mode: saved.append(mode))
    monkeypatch.setattr(dk, "resolve_image", lambda *a, **k: ImageChoice("example/hftool:rocm", "registry"))
    monkeypatch.setattr(dk, "pull_image", _fail)
    monkeypatch.setattr(dk, "build_image", _fail)

    result = CliRunner().invoke(docker_command, ["setup"], input="1\n")

    assert result.exit_code == 0, result.output
    assert saved == ["docker"]
    assert "hftool docker run -- <hftool arguments>" in result.output
    assert "hftool tui" in result.output
    assert "hftool docker run -- -t t2i" in result.output
    assert "execute in Docker automatically" not in result.output
    assert "Run hftool commands normally" not in result.output
