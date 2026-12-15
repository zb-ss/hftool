"""TUI voiceover: segment audio is kept between runs and the reuse option reaches the task."""

from __future__ import annotations

import asyncio
import os
import types
from unittest import mock

import pytest

from hftool.tui.screens.voiceover import VoiceoverScreen
from hftool.tui.screens.voiceover.pipeline import VoiceoverPipeline


def test_cleanup_keeps_segments_and_removes_keyframes(tmp_path):
    seg = tmp_path / "voiceover_segments" / "seg_001.wav"
    seg.parent.mkdir()
    seg.write_bytes(b"audio")
    frame = tmp_path / "voiceover_keyframes" / "frame.jpg"
    frame.parent.mkdir()
    frame.write_bytes(b"img")
    stub = types.SimpleNamespace(_keyframe_dir="x")

    VoiceoverScreen._cleanup_work_dirs(stub, str(tmp_path / "out.mp4"))

    assert seg.exists()
    assert not (tmp_path / "voiceover_keyframes").exists()
    assert stub._keyframe_dir is None


def test_finalize_and_merge_keeps_segments(tmp_path):
    seg = tmp_path / "voiceover_segments" / "seg_001.wav"
    seg.parent.mkdir()
    seg.write_bytes(b"audio")

    screen = types.SimpleNamespace(
        app=types.SimpleNamespace(call_from_thread=lambda fn, *a: fn(*a)),
        _log=lambda *a, **k: None,
        _update_stage=lambda *a, **k: None,
        _hide_editor=lambda *a, **k: None,
        _set_progress_indeterminate=lambda *a, **k: None,
    )
    calls = []
    task = types.SimpleNamespace(
        voice="voice-a",
        tts_model="tts-a",
        _generate_and_merge=lambda *a, **k: calls.append((a, k)),
    )
    script = types.SimpleNamespace(segments=[object()])

    VoiceoverPipeline(screen)._finalize_and_merge(task, script, str(tmp_path / "out.mp4"), "in.mp4", "label")

    assert seg.exists()
    assert len(calls) == 1
    assert calls[0][1]["keep_audio"] is False


@pytest.mark.parametrize("choice, expected", [("regenerate", True), (None, False)])
def test_reuse_option_reaches_task(monkeypatch, tmp_path, choice, expected):
    from textual.app import App
    from textual.widgets import Input, RadioButton, Select

    monkeypatch.setattr("hftool.io.vlm_providers.list_cloud_vlm_models", lambda provider: ["demo-1"])
    seen = []

    def fake_run(self, *args, **kwargs):
        seen.append(self.regenerate)
        return str(tmp_path / "out.wav")

    monkeypatch.setattr("hftool.tasks.voiceover.VoiceoverTask.run", fake_run)

    seg = tmp_path / "voiceover_segments" / "seg_001.wav"
    seg.parent.mkdir()
    seg.write_bytes(b"audio")

    class DemoApp(App):
        def on_mount(self) -> None:
            self.push_screen(VoiceoverScreen())

    async def _run() -> None:
        app = DemoApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            screen.query_one("#mode-script", RadioButton).value = True
            await pilot.pause()
            screen.query_one("#script-input", Input).value = str(tmp_path / "script.srt")
            screen.query_one("#output-input", Input).value = str(tmp_path / "out.wav")
            if choice:
                screen.query_one("#segment-reuse-select", Select).value = choice
            await pilot.pause()
            screen._start_voiceover()
            await app.workers.wait_for_complete()
            await pilot.pause()

    with mock.patch.dict(os.environ):
        asyncio.run(_run())

    assert seen == [expected]
    assert seg.exists()
