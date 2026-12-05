"""Pilot tests for the update check and apply flow in ModelBrowserScreen."""

from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widgets import DataTable

from hftool.core.updates import ModelUpdateStatus
from hftool.tui.screens.models import ModelBrowserScreen
from hftool.tui.widgets.confirm import ConfirmScreen

TASK = "text-to-image"
KEY = "z-image-turbo"


class BrowserApp(App):
    def on_mount(self) -> None:
        self.push_screen(ModelBrowserScreen())


def make_status(key, state, pinned=False):
    return ModelUpdateStatus(TASK, key, "org/repo", "aaaaaaaa1111", "bbbbbbbb2222", "bbbbbbbb2222", state, pinned)


def update_cell(table: DataTable, row_key: str) -> str:
    return str(table.get_cell(row_key, table.ordered_columns[-1].key))


@pytest.fixture
def select(monkeypatch):
    def _select(task, key):
        monkeypatch.setattr(ModelBrowserScreen, "_get_selected_model", lambda self: (task, key))

    return _select


@pytest.mark.asyncio
async def test_check_fills_update_column(monkeypatch, select):
    select(TASK, KEY)
    monkeypatch.setattr(
        "hftool.core.updates.check_model_updates",
        lambda: [make_status(KEY, "update_available"), make_status("other", "current", pinned=True)],
    )
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        table = app.screen.query_one("#all-models-table", DataTable)
        assert update_cell(table, f"{TASK}/{KEY}") == ""
        await pilot.press("u")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "update" in update_cell(table, f"{TASK}/{KEY}")
        assert app.screen.query_one("#models-loading").display is False


@pytest.mark.asyncio
async def test_all_checks_failed_is_not_reported_up_to_date(monkeypatch, select):
    select(TASK, KEY)
    monkeypatch.setattr(
        "hftool.core.updates.check_model_updates",
        lambda: [make_status(KEY, "error"), make_status("other", "error")],
    )
    app = BrowserApp()
    notes = []
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        original = app.screen.notify
        monkeypatch.setattr(
            app.screen, "notify",
            lambda message, **kw: (notes.append((message, kw.get("severity"))), original(message, **kw))[1],
        )
        await pilot.press("u")
        await app.workers.wait_for_complete()
        await pilot.pause()
    assert notes
    message, severity = notes[-1]
    assert "All models are up to date" not in message
    assert "failed for all 2 models" in message
    assert severity == "error"


@pytest.mark.asyncio
async def test_apply_update_confirmed(monkeypatch, select):
    select(TASK, KEY)
    status = make_status(KEY, "update_available")
    calls = []
    monkeypatch.setattr("hftool.core.updates.check_model_updates", lambda: [status])
    monkeypatch.setattr(
        "hftool.core.updates.apply_model_update", lambda st, progress_callback=None: calls.append(st)
    )
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        await pilot.press("u")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        await app.workers.wait_for_complete()
        await pilot.pause()
    assert calls == [status]


@pytest.mark.asyncio
async def test_apply_update_on_current_row_only_warns(monkeypatch, select):
    select(TASK, KEY)
    monkeypatch.setattr("hftool.core.updates.check_model_updates", lambda: [make_status(KEY, "current")])
    calls = []
    monkeypatch.setattr(
        "hftool.core.updates.apply_model_update", lambda st, progress_callback=None: calls.append(st)
    )
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        await pilot.press("u")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert isinstance(app.screen, ModelBrowserScreen)
    assert calls == []


@pytest.mark.asyncio
async def test_custom_model_listed_and_removed_on_delete(monkeypatch, tmp_path, select):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    from hftool.core.custom_models import add_custom_model, is_custom_model

    hub = SimpleNamespace(
        repo_id="some-org/custom-sdxl", sha="c" * 40, size_gb=2.0, estimated_vram_gb=4.0,
        license="mit", gated=False, pipeline_tag="text-to-image", library="diffusers",
    )
    add_custom_model(hub, TASK)
    select(TASK, "some-org/custom-sdxl")
    deleted = []
    monkeypatch.setattr("hftool.core.download.get_model_download_status", lambda info: "downloaded")
    monkeypatch.setattr("hftool.core.download.delete_model", lambda repo_id: deleted.append(repo_id) or True)
    app = BrowserApp()
    async with app.run_test(size=(150, 35)) as pilot:
        await pilot.pause()
        table = app.screen.query_one("#all-models-table", DataTable)
        assert f"{TASK}/some-org/custom-sdxl" in [str(k.value) for k in table.rows]
        await pilot.press("x")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        await app.workers.wait_for_complete()
        await pilot.pause()
    assert deleted == ["some-org/custom-sdxl"]
    assert not is_custom_model("some-org/custom-sdxl")
