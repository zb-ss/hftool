"""Tests for updating the Docker image from the TUI."""

from unittest.mock import MagicMock, patch

import pytest
from textual.app import App

from hftool.cli.commands import tui as tui_cmd
from hftool.core.config import Config
from hftool.tui.screens.settings import SettingsScreen
from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.utils.docker import GPUPlatform, IMAGE_UPDATE_EXIT_CODE


class SettingsApp(App):
    def on_mount(self) -> None:
        self.push_screen(SettingsScreen())


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    for name in ("HFTOOL_DEVICE", "HFTOOL_DTYPE", "HFTOOL_AUTO_DOWNLOAD", "HFTOOL_MODELS_DIR",
                 "HFTOOL_IN_DOCKER", "HFTOOL_HOST_MODELS_DIR", "HFTOOL_LAUNCHER_FEATURES",
                 "HFTOOL_DOCKER_IMAGE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    Config.reset()
    yield
    Config.reset()


def test_launcher_updates_image_and_relaunches():
    hw = MagicMock(docker_available=True, platform=GPUPlatform.ROCM)
    with patch("hftool.utils.docker.detect_hardware", return_value=hw), \
         patch("hftool.utils.docker.run_in_docker", side_effect=[(IMAGE_UPDATE_EXIT_CODE, None), (0, None)]) as run, \
         patch("hftool.utils.docker.update_image", return_value=True) as update:
        with pytest.raises(SystemExit) as exc:
            tui_cmd._run_docker_tui(None)

    assert exc.value.code == 0
    assert update.call_count == 1
    assert run.call_count == 2
    for call in run.call_args_list:
        assert call.kwargs["extra_env"] == {"HFTOOL_LAUNCHER_FEATURES": "image-update"}


@pytest.mark.asyncio
async def test_button_confirm_exits_with_update_code(monkeypatch):
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
    monkeypatch.setenv("HFTOOL_LAUNCHER_FEATURES", "image-update")
    app = SettingsApp()
    async with app.run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        app.screen.query_one("#update-image").press()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        await pilot.pause()
    assert app.return_code == IMAGE_UPDATE_EXIT_CODE


@pytest.mark.asyncio
async def test_without_feature_flag_no_confirm(monkeypatch):
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
    app = SettingsApp()
    async with app.run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        app.screen.query_one("#update-image").press()
        await pilot.pause()
        assert isinstance(app.screen, SettingsScreen)
        assert app.return_code is None


@pytest.mark.asyncio
async def test_section_absent_natively():
    app = SettingsApp()
    async with app.run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        assert not app.screen.query("#image-section")
        assert not app.screen.query("#update-image")
