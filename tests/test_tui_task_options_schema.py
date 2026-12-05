"""Catalog option schema: parsing and TaskScreen validation / Select rendering."""

import pytest
from textual.app import App
from textual.screen import Screen
from textual.widgets import Select, TextArea

from hftool.core.config import Config
from hftool.core.models import CatalogError, OptionSpec, _parse_option_schema
from hftool.tui.screens.task import TaskScreen
from hftool.tui.widgets.model_table import ModelTable

STARTED = []


class DummyGeneration(Screen):
    def __init__(self, request):
        super().__init__()
        STARTED.append(request)


class TaskApp(App):
    def on_mount(self) -> None:
        self.push_screen(TaskScreen("text-to-image"))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", "1")
    monkeypatch.chdir(tmp_path)
    Config.reset()
    STARTED.clear()
    monkeypatch.setattr("hftool.tui.screens.generation.GenerationScreen", DummyGeneration)
    yield
    Config.reset()


def test_parse_schema():
    schema = _parse_option_schema(
        {"steps": {"min": 1, "max": 9, "label": "Steps"}, "mode": {"choices": ["a", "b"]}},
        {"steps": 4, "mode": "a"},
        "loc",
    )
    assert schema["steps"] == OptionSpec(label="Steps", min=1, max=9)
    assert schema["mode"].choices == ("a", "b")


@pytest.mark.parametrize(
    "raw",
    [{"missing": {"min": 1}}, {"steps": {"min": 5, "max": 1}}, {"steps": {"min": "x"}}],
)
def test_parse_schema_rejects_bad_entries(raw):
    with pytest.raises(CatalogError):
        _parse_option_schema(raw, {"steps": 4}, "loc")


def test_validate():
    spec = OptionSpec(min=1, max=10, choices=())
    assert spec.validate("n", 5) is None
    assert "at least" in spec.validate("n", 0)
    assert "at most" in spec.validate("n", 11)
    assert "one of" in OptionSpec(choices=("a",)).validate("m", "b")


def test_catalog_declares_schema():
    from hftool.core.models import get_models_for_task

    assert get_models_for_task("text-to-image")["z-image-turbo"].option_schema["num_inference_steps"].max == 50


@pytest.mark.asyncio
async def test_out_of_range_option_starts_nothing():
    app = TaskApp()
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen._option_schema = {"num_inference_steps": OptionSpec(min=1, max=10)}
        screen.query_one("#prompt-input", TextArea).text = "a cat"
        for widget in screen.query("Input.model-option"):
            if widget.name == "num_inference_steps":
                widget.value = "99"
        screen._launch_generation()
        await pilot.pause()
    assert STARTED == []


@pytest.mark.asyncio
async def test_choices_render_select(monkeypatch):
    app = TaskApp()
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        info = screen.query_one("#model-table", ModelTable).get_selected_info()
        monkeypatch.setattr(
            info, "option_schema", {"num_inference_steps": OptionSpec(choices=(4, 8, 16))}
        )
        screen._options_model = None
        screen._rebuild_model_options("x", info)
        await pilot.pause()
        selects = list(screen.query(Select))
        assert [s.name for s in selects] == ["num_inference_steps"]
        selects[0].value = 16
        screen.query_one("#prompt-input", TextArea).text = "a cat"
        screen._launch_generation()
        await pilot.pause()
    assert STARTED and STARTED[0].extra_kwargs["num_inference_steps"] == 16
