"""Pilot tests for ConfirmScreen and DownloadProgress."""

import asyncio

import pytest

pytest.importorskip("textual")

from textual.app import App, ComposeResult
from textual.widgets import Label

from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.tui.widgets.download_progress import DownloadProgress


class _ConfirmHost(App):
    def __init__(self) -> None:
        super().__init__()
        self.results: list = []

    def open(self, **kwargs) -> None:
        self.push_screen(ConfirmScreen("Delete", "Really?", **kwargs), self.results.append)


class _ProgressHost(App):
    def compose(self) -> ComposeResult:
        yield DownloadProgress(id="dp")


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _confirm_result(action) -> list:
    async def _t():
        app = _ConfirmHost()
        async with app.run_test(size=(100, 30)) as pilot:
            app.open(destructive=True)
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            await action(app, pilot)
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmScreen)
        return app.results

    return _run(_t())


class TestConfirmScreen:
    def test_y_confirms(self):
        async def act(app, pilot):
            await pilot.press("y")

        assert _confirm_result(act) == [True]

    def test_escape_cancels(self):
        async def act(app, pilot):
            await pilot.press("escape")

        assert _confirm_result(act) == [False]

    def test_n_cancels(self):
        async def act(app, pilot):
            await pilot.press("n")

        assert _confirm_result(act) == [False]

    def test_click_confirm_button(self):
        async def act(app, pilot):
            await pilot.click("#confirm-yes")

        assert _confirm_result(act) == [True]

    def test_click_cancel_button(self):
        async def act(app, pilot):
            await pilot.click("#confirm-no")

        assert _confirm_result(act) == [False]

    def test_cancel_focused_and_variants(self):
        async def _t():
            app = _ConfirmHost()
            async with app.run_test(size=(100, 30)) as pilot:
                app.open(confirm_label="Remove", destructive=True)
                await pilot.pause()
                assert app.focused.id == "confirm-no"
                yes = app.screen.query_one("#confirm-yes")
                assert str(yes.label) == "Remove"
                assert yes.variant == "error"
                assert app.screen.query_one("#confirm-dialog").border_title == "Delete"

        _run(_t())


class TestDownloadProgress:
    def test_lifecycle(self):
        async def _t():
            app = _ProgressHost()
            async with app.run_test(size=(100, 30)) as pilot:
                dp = app.query_one(DownloadProgress)
                assert dp.display is False
                assert dp.active is False

                dp.start("model-x", total_bytes=4 * 1024 ** 3)
                dp.advance_to(2 * 1024 ** 3, 4 * 1024 ** 3)
                await pilot.pause()
                assert dp.display is True
                assert dp.active is True
                label = str(dp.query_one("#dl-label", Label).render())
                assert "model-x - 2.00 GB / 4.00 GB" in label

                dp.advance_to(512 * 1024 ** 2, 600 * 1024 ** 2)
                await pilot.pause()
                label = str(dp.query_one("#dl-label", Label).render())
                assert "512.0 MB / 600.0 MB" in label

                dp.finish()
                await pilot.pause()
                assert dp.display is False
                assert dp.active is False

        _run(_t())

    def test_indeterminate_start(self):
        async def _t():
            app = _ProgressHost()
            async with app.run_test(size=(100, 30)) as pilot:
                dp = app.query_one(DownloadProgress)
                dp.start("unknown size")
                await pilot.pause()
                assert dp.display is True
                assert dp.query_one("#dl-bar").total is None

        _run(_t())
