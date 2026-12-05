"""Pilot tests for ModelBrowserScreen delete confirmation and download progress."""

import json

import pytest
from textual.app import App
from textual.widgets import DataTable

from hftool.core.models import get_model_info
from hftool.tui.screens.models import ModelBrowserScreen
from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.tui.widgets.download_progress import DownloadProgress


class BrowserApp(App):
    def on_mount(self) -> None:
        self.push_screen(ModelBrowserScreen())


@pytest.fixture
def selected(monkeypatch):
    monkeypatch.setattr(
        ModelBrowserScreen, "_get_selected_model", lambda self: ("text-to-image", "z-image-turbo")
    )
    monkeypatch.setattr("hftool.core.download.get_model_download_status", lambda info: "downloaded")


@pytest.mark.asyncio
async def test_delete_opens_confirm_and_escape_cancels(monkeypatch, selected):
    calls = []
    monkeypatch.setattr("hftool.core.download.delete_model", lambda repo_id: calls.append(repo_id) or True)
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        await pilot.press("x")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert isinstance(app.screen, ModelBrowserScreen)
    assert calls == []


@pytest.mark.asyncio
async def test_delete_confirmed_calls_delete_model(monkeypatch, selected):
    calls = []
    monkeypatch.setattr("hftool.core.download.delete_model", lambda repo_id: calls.append(repo_id) or True)
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        await pilot.press("x")
        await pilot.pause()
        await pilot.press("y")
        await app.workers.wait_for_complete()
        await pilot.pause()
    assert calls == [get_model_info("text-to-image", "z-image-turbo").repo_id]


@pytest.mark.asyncio
async def test_delete_not_on_disk_does_not_confirm(monkeypatch, selected):
    monkeypatch.setattr("hftool.core.download.get_model_download_status", lambda info: "not downloaded")
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        await pilot.press("x")
        await pilot.pause()
        assert isinstance(app.screen, ModelBrowserScreen)


@pytest.mark.asyncio
async def test_download_reports_progress_and_hides_widget(monkeypatch, selected):
    advanced = []
    original = DownloadProgress.advance_to

    def spy(self, done, total):
        advanced.append((done, total))
        original(self, done, total)

    monkeypatch.setattr(DownloadProgress, "advance_to", spy)

    def fake_download(**kwargs):
        kwargs["progress_callback"](50, 100)

    monkeypatch.setattr("hftool.core.download.download_model_with_progress", fake_download)
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        await pilot.press("d")
        await app.workers.wait_for_complete()
        await pilot.pause()
        widget = app.screen.query_one("#models-download-progress", DownloadProgress)
        assert advanced == [(50, 100)]
        assert widget.display is False
        assert widget.active is False


@pytest.mark.asyncio
async def test_custom_model_vram_cell_is_rounded(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    repo = "example-org/tiny-diffuser"
    document = {"version": 1, "models": {repo: {"task": "text-to-image", "min_vram_gb": 0.00529073}}}
    (tmp_path / "custom-models.json").write_text(json.dumps(document))
    monkeypatch.setattr("hftool.core.download.get_model_download_status", lambda info: "not_downloaded")
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        table = app.screen.query_one("#all-models-table", DataTable)
        cells = table.get_row(f"text-to-image/{repo}")
        assert "0.1+ GB" in cells
