"""Pilot tests for the Hub search / install screens (everything external is faked)."""

import asyncio

import pytest

pytest.importorskip("textual")

from textual.widgets import Button, DataTable, Input, Select, Static, Switch

from hftool.core import custom_models, download, hub
from hftool.core.hub import HubModel
from hftool.tui.app import HFToolApp
from hftool.tui.screens.find import HubSearchScreen, InstallModelScreen
from hftool.utils.errors import HFToolError


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _model(repo_id, task="text-to-image", fit="single_gpu", size=6.0, vram=7.5, sha="abc123"):
    return HubModel(
        repo_id=repo_id, pipeline_tag=task, task=task, license="apache-2.0",
        size_gb=size, estimated_vram_gb=vram, fit=fit, downloads=1234, likes=5,
        gated=False, library="diffusers", sha=sha,
    )


async def _open_find(app, pilot):
    await pilot.press("f")
    await pilot.pause()
    assert isinstance(app.screen, HubSearchScreen)


async def _settle(pilot, cycles=6):
    for _ in range(cycles):
        await pilot.pause(0.05)


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    monkeypatch.setattr(download, "get_download_status", lambda *a, **k: "not downloaded")


def test_f_opens_find_screen():
    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_find(app, pilot)

    _run(_t())


def test_search_fills_rows_and_passes_filters(monkeypatch):
    calls = []

    def fake_search(**kwargs):
        calls.append(kwargs)
        return [
            _model("org/one"),
            _model("org/two", fit="cpu_offload", size=None, vram=None),
        ]

    monkeypatch.setattr(hub, "search_hub", fake_search)

    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(180, 40)) as pilot:
            await _open_find(app, pilot)
            screen = app.screen
            screen.query_one("#find-query", Input).value = "cat"
            screen.query_one("#find-task", Select).value = "text-to-image"
            screen.query_one("#find-license", Select).value = "apache-2.0"
            screen.query_one("#find-max-size", Input).value = "12"
            screen.query_one("#find-fits", Switch).value = True
            screen.query_one("#find-search", Button).press()
            await _settle(pilot)

            table = screen.query_one("#find-results", DataTable)
            assert table.row_count == 2
            first = [str(c) for c in table.get_row("org/one")]
            assert first[0] == "org/one"
            assert first[2] == "~6.0 GB"
            assert first[3] == "~7.5 GB"
            assert first[4] == "one GPU"
            assert first[5] == "apache-2.0"
            second = [str(c) for c in table.get_row("org/two")]
            assert second[2] == "?"
            assert second[4] == "needs CPU offload"
            assert "2 models" in str(screen.query_one("#find-status", Static).render())

    _run(_t())
    assert calls == [{
        "query": "cat", "task": "text-to-image", "license": "apache-2.0",
        "max_size_gb": 12.0, "fits_vram_only": True,
    }]


def test_search_error_is_shown(monkeypatch):
    def fake_search(**kwargs):
        raise HFToolError("Could not reach the Hugging Face Hub")

    monkeypatch.setattr(hub, "search_hub", fake_search)

    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_find(app, pilot)
            app.screen.query_one("#find-search", Button).press()
            await _settle(pilot)
            text = str(app.screen.query_one("#find-status", Static).render())
            assert "Could not reach the Hugging Face Hub" in text

    _run(_t())


def test_invalid_max_size_does_not_search(monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "search_hub", lambda **kw: calls.append(kw) or [])

    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_find(app, pilot)
            app.screen.query_one("#find-max-size", Input).value = "lots"
            app.screen.query_one("#find-search", Button).press()
            await _settle(pilot)

    _run(_t())
    assert calls == []


def _install_flow(monkeypatch, download_fn):
    events = {"added": [], "removed": [], "downloads": []}
    hub_model = _model("org/one")

    monkeypatch.setattr(hub, "search_hub", lambda **kw: [hub_model])
    monkeypatch.setattr(hub, "get_hub_model", lambda repo_id, **kw: hub_model)
    monkeypatch.setattr(custom_models, "add_custom_model", lambda m, t: events["added"].append((m.repo_id, t)))
    monkeypatch.setattr(custom_models, "remove_custom_model", lambda r: events["removed"].append(r))

    def fake_download(**kwargs):
        events["downloads"].append(kwargs)
        kwargs["progress_callback"](10, 100)
        return download_fn()

    monkeypatch.setattr(download, "download_model_with_progress", fake_download)

    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(180, 45)) as pilot:
            await _open_find(app, pilot)
            app.screen.query_one("#find-search", Button).press()
            await _settle(pilot)
            app.screen.query_one("#find-results", DataTable).focus()
            await pilot.press("i")
            await _settle(pilot)
            assert isinstance(app.screen, InstallModelScreen)
            assert app.screen.query_one("#install-task", Select).value == "text-to-image"
            app.screen.query_one("#install-confirm", Button).press()
            await _settle(pilot, 10)
            assert isinstance(app.screen, HubSearchScreen)
            assert not app.screen._installing

    _run(_t())
    return events


def test_install_registers_and_downloads_with_revision(monkeypatch):
    events = _install_flow(monkeypatch, lambda: None)
    assert events["added"] == [("org/one", "text-to-image")]
    assert len(events["downloads"]) == 1
    assert events["downloads"][0]["revision"] == "abc123"
    assert events["downloads"][0]["repo_id"] == "org/one"
    assert events["removed"] == []


def test_failed_download_removes_custom_model(monkeypatch):
    def boom():
        raise RuntimeError("disk full")

    events = _install_flow(monkeypatch, boom)
    assert events["added"] == [("org/one", "text-to-image")]
    assert events["removed"] == ["org/one"]


def test_install_disabled_until_task_chosen():
    unknown = _model("org/none", task=None)

    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(140, 40)) as pilot:
            results = []
            app.push_screen(InstallModelScreen(unknown), results.append)
            await pilot.pause()
            assert app.screen.query_one("#install-confirm", Button).disabled is True
            app.screen.query_one("#install-task", Select).value = "text-to-image"
            await pilot.pause()
            assert app.screen.query_one("#install-confirm", Button).disabled is False
            await pilot.press("escape")
            await pilot.pause()
            assert results == [None]

    _run(_t())
