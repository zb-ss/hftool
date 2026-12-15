"""Pilot tests for the persisting SettingsScreen."""

import pytest

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

from textual.app import App
from textual.widgets import Input, Select

from hftool.core.config import Config
from hftool.tui.screens.settings import SettingsScreen


class SettingsApp(App):
    def on_mount(self) -> None:
        self.push_screen(SettingsScreen())


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    for name in ("HFTOOL_DEVICE", "HFTOOL_DTYPE", "HFTOOL_AUTO_DOWNLOAD", "HFTOOL_MODELS_DIR", "HFTOOL_IN_DOCKER",
                 "HFTOOL_HOST_MODELS_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    Config.reset()
    yield
    Config.reset()


@pytest.mark.asyncio
async def test_app_blocks_console_download_prompts_while_running(monkeypatch):
    """Worker threads must not open click prompts the user cannot see while the TUI owns the terminal."""
    from hftool.core import download
    from hftool.tui.app import HFToolApp

    class _Tty:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", _Tty())
    monkeypatch.setattr(HFToolApp, "push_screen", lambda self, *a, **kw: None)
    assert download._can_prompt() is True
    app = HFToolApp()
    async with app.run_test(size=(120, 40)):
        assert download._can_prompt() is False
    assert download._can_prompt() is True


def _read(tmp_path):
    with open(tmp_path / "config.toml", "rb") as f:
        return tomllib.load(f)


@pytest.mark.asyncio
async def test_save_and_reload(tmp_path):
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.screen.query_one("#device-select", Select).value = "cpu"
        app.screen.query_one("#dtype-select", Select).value = "float16"
        await pilot.press("ctrl+s")
        await pilot.pause()

    defaults = _read(tmp_path)["defaults"]
    assert defaults["device"] == "cpu"
    assert defaults["dtype"] == "float16"

    second = SettingsApp()
    async with second.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert second.screen.query_one("#device-select", Select).value == "cpu"
        assert second.screen.query_one("#dtype-select", Select).value == "float16"


@pytest.mark.asyncio
async def test_save_button_writes_file(tmp_path):
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.screen.query_one("#auto-download-select", Select).value = "yes"
        await pilot.click("#save-settings")
        await pilot.pause()

    assert _read(tmp_path)["defaults"]["auto_download"] is True


@pytest.mark.asyncio
async def test_env_override_is_disabled_and_not_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_DEVICE", "cpu")
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        select = app.screen.query_one("#device-select", Select)
        assert select.value == "cpu"
        assert select.disabled
        app.screen.query_one("#dtype-select", Select).value = "float32"
        await pilot.press("ctrl+s")
        await pilot.pause()

    defaults = _read(tmp_path)["defaults"]
    assert "device" not in defaults
    assert defaults["dtype"] == "float32"


@pytest.mark.asyncio
async def test_auto_download_is_editable_in_docker_when_env_is_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        select = app.screen.query_one("#auto-download-select", Select)
        assert not select.disabled
        assert select.value == "ask"
        select.value = "yes"
        await pilot.press("ctrl+s")
        await pilot.pause()

    assert _read(tmp_path)["defaults"]["auto_download"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("raw, shown", [("1", "yes"), ("0", "no")])
async def test_auto_download_env_disables_field_and_is_not_saved(tmp_path, monkeypatch, raw, shown):
    monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", raw)
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        select = app.screen.query_one("#auto-download-select", Select)
        assert select.value == shown
        assert select.disabled
        app.screen.query_one("#device-select", Select).value = "cpu"
        await pilot.press("ctrl+s")
        await pilot.pause()

    defaults = _read(tmp_path)["defaults"]
    assert "auto_download" not in defaults
    assert defaults["device"] == "cpu"


@pytest.mark.asyncio
async def test_relative_models_dir_is_rejected(tmp_path):
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.screen.query_one("#models-dir", Input).value = "relative/models"
        await pilot.press("ctrl+s")
        await pilot.pause()

    assert not (tmp_path / "config.toml").exists()


@pytest.mark.asyncio
async def test_docker_shows_host_models_dir(monkeypatch):
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
    monkeypatch.setenv("HFTOOL_HOST_MODELS_DIR", "/somewhere/models")
    monkeypatch.setenv("HFTOOL_MODELS_DIR", "/data/models")
    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        field = app.screen.query_one("#models-dir", Input)
        assert field.value == "/somewhere/models"
        assert not field.disabled


@pytest.mark.asyncio
async def test_project_auto_download_is_not_loaded_or_persisted(tmp_path, monkeypatch):
    user_dir = tmp_path / "user"
    project_dir = tmp_path / "project"
    (project_dir / ".hftool").mkdir(parents=True)
    (project_dir / ".hftool" / "config.toml").write_text("[defaults]\nauto_download = true\n")
    monkeypatch.setenv("HFTOOL_CONFIG", str(user_dir))
    monkeypatch.chdir(project_dir)
    Config.reset()

    app = SettingsApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.screen.query_one("#auto-download-select", Select).value == "ask"
        app.screen.query_one("#device-select", Select).value = "cpu"
        await pilot.press("ctrl+s")
        await pilot.pause()

    defaults = _read(user_dir)["defaults"]
    assert defaults["device"] == "cpu"
    assert "auto_download" not in defaults
