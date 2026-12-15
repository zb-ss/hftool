"""Tests for `hftool --version` and Docker image version label lookup."""

from types import SimpleNamespace
from unittest.mock import patch

from click.testing import CliRunner

from hftool import __version__
from hftool.cli.main import main
from hftool.utils.docker import get_image_version_label


def test_version_flag_outputs_package_version(monkeypatch):
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"hftool, version {__version__}"


def test_version_flag_includes_docker_image_label(monkeypatch):
    monkeypatch.delenv("HFTOOL_IN_DOCKER", raising=False)
    hw = SimpleNamespace(image_available=True, recommended_image="ghcr.io/zb-ss/hftool:cpu-0.10.5")

    with (
        patch("shutil.which", return_value="/usr/bin/docker"),
        patch("hftool.utils.docker.detect_hardware", return_value=hw),
        patch("hftool.utils.docker.get_image_version_label", return_value="0.10.5"),
    ):
        result = CliRunner().invoke(main, ["--version"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"hftool, version {__version__} (docker image 0.10.5)"


def test_get_image_version_label_parses_inspect_output():
    ok = SimpleNamespace(returncode=0, stdout="0.10.5\n")
    missing = SimpleNamespace(returncode=0, stdout="<no value>\n")
    failed = SimpleNamespace(returncode=1, stdout="")

    with patch("subprocess.run", return_value=ok):
        assert get_image_version_label("hftool:cpu") == "0.10.5"

    with patch("subprocess.run", return_value=missing):
        assert get_image_version_label("hftool:cpu") is None

    with patch("subprocess.run", return_value=failed):
        assert get_image_version_label("hftool:cpu") is None
