"""Pilot tests for TaskScreen: input picker, per-model options, download gating."""

import json
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.screen import Screen
from textual.widgets import Button, Input, TextArea

from hftool.core import executor as _executor
from hftool.core.config import Config
from hftool.tui.screens.task import TaskScreen
from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.tui.widgets.file_browser import FilePickerScreen
from hftool.tui.widgets.model_table import ModelTable

STARTED = []
REAL_PREVIEW_TASK = _executor.preview_task


class DummyGeneration(Screen):
    def __init__(self, request):
        super().__init__()
        STARTED.append(request)


def _preview(status="downloaded"):
    return SimpleNamespace(
        gpu_adequate=True,
        gpu_message="ok",
        download_status=status,
        model_name="Test model",
        total_download_gb=2.0,
    )


class TaskApp(App):
    def __init__(self, task_name):
        super().__init__()
        self._task_under_test = task_name

    def on_mount(self) -> None:
        self.push_screen(TaskScreen(self._task_under_test))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    monkeypatch.delenv("HFTOOL_AUTO_DOWNLOAD", raising=False)
    monkeypatch.chdir(tmp_path)
    Config.reset()
    STARTED.clear()
    monkeypatch.setattr("hftool.core.executor.preview_task", lambda request: _preview())
    monkeypatch.setattr("hftool.tui.screens.generation.GenerationScreen", DummyGeneration)
    yield
    Config.reset()


def _options(screen):
    return {w.name: w.value for w in screen.query("Input.model-option")}


@pytest.mark.asyncio
async def test_options_follow_highlighted_model():
    app = TaskApp("text-to-image")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        table = screen.query_one("#model-table", ModelTable)
        first = table.get_selected_info().inference_defaults
        opts = _options(screen)
        assert opts["num_inference_steps"] == str(first["num_inference_steps"])
        assert "height" in opts
        assert table.row_count > 1
        table.move_cursor(row=1)
        await pilot.pause()
        second = table.get_selected_info().inference_defaults
        opts = _options(screen)
        assert opts["num_inference_steps"] == str(second["num_inference_steps"])
        assert second != first


@pytest.mark.asyncio
async def test_changed_option_reaches_extra_kwargs():
    app = TaskApp("text-to-image")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        default = screen.query_one("#model-table", ModelTable).get_selected_info().inference_defaults
        assert default["num_inference_steps"] != 4
        screen.query_one("#prompt-input", TextArea).text = "a cat"
        for widget in screen.query("Input.model-option"):
            if widget.name == "num_inference_steps":
                widget.value = "4"
        screen._launch_generation()
        await pilot.pause()
    assert len(STARTED) == 1
    assert STARTED[0].extra_kwargs == {"num_inference_steps": 4}
    assert STARTED[0].input_data == "a cat"


@pytest.mark.asyncio
async def test_unparsable_option_starts_nothing():
    app = TaskApp("text-to-image")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#prompt-input", TextArea).text = "a cat"
        for widget in screen.query("Input.model-option"):
            if widget.name == "num_inference_steps":
                widget.value = "abc"
        screen._launch_generation()
        await pilot.pause()
    assert STARTED == []


@pytest.mark.asyncio
async def test_image_task_browse_and_json_input(tmp_path):
    image = tmp_path / "in.png"
    image.write_bytes(b"x")
    app = TaskApp("image-to-image")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#browse-input", Button).press()
        await pilot.pause()
        assert isinstance(app.screen, FilePickerScreen)
        app.screen.dismiss("")
        await pilot.pause()
        assert isinstance(app.screen, TaskScreen)
        screen.query_one("#input-file", Input).value = str(image)
        screen.query_one("#prompt-input", TextArea).text = "make it blue"
        screen._launch_generation()
        await pilot.pause()
    assert len(STARTED) == 1
    assert json.loads(STARTED[0].input_data) == {"image": str(image), "prompt": "make it blue"}


@pytest.mark.asyncio
async def test_missing_input_file_starts_nothing(tmp_path):
    app = TaskApp("image-to-image")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#input-file", Input).value = str(tmp_path / "missing.png")
        screen._launch_generation()
        await pilot.pause()
    assert STARTED == []


@pytest.mark.asyncio
async def test_audio_task_sends_bare_path(tmp_path):
    audio = tmp_path / "in.wav"
    audio.write_bytes(b"x")
    app = TaskApp("automatic-speech-recognition")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        assert not screen.query("#prompt-input")
        screen.query_one("#input-file", Input).value = str(audio)
        screen._launch_generation()
        await pilot.pause()
    assert STARTED[0].input_data == str(audio)


@pytest.mark.asyncio
async def test_not_downloaded_asks_and_cancel_starts_nothing(monkeypatch):
    monkeypatch.setattr("hftool.core.executor.preview_task", lambda request: _preview("not downloaded"))
    app = TaskApp("text-to-image")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#prompt-input", TextArea).text = "a cat"
        screen._launch_generation()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        app.screen.dismiss(False)
        await pilot.pause()
    assert STARTED == []


@pytest.mark.asyncio
@pytest.mark.parametrize("offload", [None, "1"])
async def test_pinned_too_large_video_model_passes_the_gate(monkeypatch, offload):
    """The gate uses the real preview: a pinned too-large video model starts, offloaded on its GPU."""
    from hftool.core import executor

    monkeypatch.setattr(executor, "preview_task", REAL_PREVIEW_TASK)  # drop the autouse stub
    if offload:
        monkeypatch.setenv("HFTOOL_CPU_OFFLOAD", offload)
    else:
        monkeypatch.delenv("HFTOOL_CPU_OFFLOAD", raising=False)
    selection = SimpleNamespace(gpu=SimpleNamespace(index=1), adequate=False, format_message=lambda: "too small")
    monkeypatch.setattr(executor, "select_gpu_for_model", lambda *a, **k: selection)
    monkeypatch.setattr("hftool.core.download.get_model_download_status", lambda info: "downloaded")
    app = TaskApp("text-to-video")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#prompt-input", TextArea).text = "a cat"
        screen.query_one("#param-gpu", Input).value = "1"
        screen._launch_generation()
        await pilot.pause()
    assert len(STARTED) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,expected_starts", [("", 0), ("slow pan", 1)])
async def test_image_to_video_requires_prompt_before_download(tmp_path, monkeypatch, prompt, expected_starts):
    image = tmp_path / "in.png"
    image.write_bytes(b"x")
    previews = []
    monkeypatch.setattr(
        "hftool.core.executor.preview_task", lambda request: previews.append(request) or _preview("missing")
    )
    app = TaskApp("image-to-video")
    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#input-file", Input).value = str(image)
        screen.query_one("#prompt-input", TextArea).text = prompt
        screen._launch_generation()
        await pilot.pause()
        if expected_starts == 0:
            assert previews == []
            assert not isinstance(app.screen, ConfirmScreen)
        else:
            assert json.loads(previews[0].input_data) == {"image": str(image), "prompt": prompt}


@pytest.mark.asyncio
async def test_project_auto_download_still_prompts_in_task_screen(tmp_path, monkeypatch):
    from hftool.core.config import Config

    project = tmp_path / "project"
    (project / ".hftool").mkdir(parents=True)
    (project / ".hftool" / "config.toml").write_text("[defaults]\nauto_download = true\n")
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "user"))
    monkeypatch.delenv("HFTOOL_AUTO_DOWNLOAD", raising=False)
    monkeypatch.chdir(project)
    Config.reset()
    try:
        monkeypatch.setattr("hftool.core.executor.preview_task", lambda request: _preview("missing"))
        app = TaskApp("text-to-image")
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            app.screen.query_one("#prompt-input", TextArea).text = "a cat"
            app.screen._launch_generation()
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            app.screen.dismiss(False)
            await pilot.pause()
        assert STARTED == []
    finally:
        Config.reset()
