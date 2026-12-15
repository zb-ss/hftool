"""Speech-to-text output formats (text, json, srt) through the task and both entry points."""

import json

import pytest

from hftool.core.executor import TaskRequest, execute_task
from hftool.core.registry import get_task_config
from hftool.tasks.speech_to_text import SpeechToTextTask
from hftool.utils.errors import HFToolError

RESULT_TEXT = " Hello world. Second line."
CHUNKS = [
    {"text": " Hello world.", "timestamp": (0.0, 1.5)},
    {"text": " Second line.", "timestamp": (1.5, 3.25)},
]
EXPECTED_SRT = (
    "1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n"
    "2\n00:00:01,500 --> 00:00:03,250\nSecond line.\n"
)


def make_pipeline(seen):
    def pipeline(audio, **kwargs):
        seen.append(kwargs)
        result = {"text": RESULT_TEXT}
        if kwargs.get("return_timestamps"):
            result["chunks"] = [dict(chunk) for chunk in CHUNKS]
        return result

    return pipeline


@pytest.fixture
def audio_file(tmp_path):
    path = tmp_path / "speech.wav"
    path.write_bytes(b"RIFF")
    return str(path)


@pytest.fixture
def seen():
    return []


@pytest.fixture
def task(seen):
    handler = SpeechToTextTask(device="cpu")
    handler._pipeline = make_pipeline(seen)
    return handler


class TestExecuteFormats:
    def test_explicit_srt(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "speech.srt"
        task.execute("dummy-model", audio_file, str(out), format="srt")
        assert out.read_text(encoding="utf-8") == EXPECTED_SRT
        assert "format" not in seen[0]
        assert seen[0]["return_timestamps"] is True

    def test_srt_from_extension(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "speech.srt"
        task.execute("dummy-model", audio_file, str(out))
        assert out.read_text(encoding="utf-8") == EXPECTED_SRT
        assert seen[0]["return_timestamps"] is True

    def test_json_from_extension(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "speech.json"
        task.execute("dummy-model", audio_file, str(out))
        assert json.loads(out.read_text(encoding="utf-8")) == {"text": RESULT_TEXT}
        assert "return_timestamps" not in seen[0]
        assert "format" not in seen[0]

    def test_explicit_json_with_other_extension(self, task, audio_file, tmp_path):
        out = tmp_path / "out.txt"
        task.execute("dummy-model", audio_file, str(out), format="json")
        assert json.loads(out.read_text(encoding="utf-8"))["text"] == RESULT_TEXT

    def test_json_keeps_user_timestamps(self, task, audio_file, tmp_path):
        out = tmp_path / "out.json"
        task.execute("dummy-model", audio_file, str(out), format="json", return_timestamps=True)
        assert len(json.loads(out.read_text(encoding="utf-8"))["chunks"]) == 2

    def test_explicit_text_beats_srt_extension(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "speech.srt"
        task.execute("dummy-model", audio_file, str(out), format="text")
        assert out.read_text(encoding="utf-8") == RESULT_TEXT
        assert "return_timestamps" not in seen[0]

    def test_explicit_srt_beats_txt_extension(self, task, audio_file, tmp_path):
        out = tmp_path / "out.txt"
        task.execute("dummy-model", audio_file, str(out), format="srt")
        assert out.read_text(encoding="utf-8") == EXPECTED_SRT
        assert out.name == "out.txt"
        assert [p.name for p in tmp_path.glob("out*")] == ["out.txt"]

    def test_default_is_plain_text(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "out.txt"
        task.execute("dummy-model", audio_file, str(out))
        assert out.read_text(encoding="utf-8") == RESULT_TEXT
        assert "format" not in seen[0]
        assert "return_timestamps" not in seen[0]

    def test_explicit_return_timestamps_kept(self, task, seen, audio_file, tmp_path):
        task.execute("dummy-model", audio_file, str(tmp_path / "o.srt"), format="srt", return_timestamps="word")
        assert seen[0]["return_timestamps"] == "word"

    def test_format_is_case_insensitive(self, task, audio_file, tmp_path):
        out = tmp_path / "out.txt"
        task.execute("dummy-model", audio_file, str(out), format="SRT")
        assert out.read_text(encoding="utf-8") == EXPECTED_SRT

    def test_other_kwargs_reach_pipeline(self, task, seen, audio_file, tmp_path):
        task.execute("dummy-model", audio_file, str(tmp_path / "o.srt"), chunk_length_s=15, format="srt")
        assert seen[0]["chunk_length_s"] == 15


class TestUnknownFormat:
    @pytest.mark.parametrize("value", ["vtt", True])
    def test_rejected_before_inference(self, task, seen, audio_file, tmp_path, value):
        out = tmp_path / "out.txt"
        with pytest.raises(HFToolError) as excinfo:
            task.execute("dummy-model", audio_file, str(out), format=value)
        assert str(value) in str(excinfo.value)
        for name in ("text", "json", "srt"):
            assert name in excinfo.value.suggestion
        assert seen == []
        assert not out.exists()


class TestSrtHardening:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(2.32, "00:00:02,320"), (3599.9996, "01:00:00,000"), (3661.5, "01:01:01,500")],
    )
    def test_format_srt_time_rounds_milliseconds(self, task, seconds, expected):
        assert task._format_srt_time(seconds) == expected

    def test_srt_with_timestamps_disabled_fails_early(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "out.srt"
        with pytest.raises(HFToolError) as excinfo:
            task.execute("dummy-model", audio_file, str(out), format="srt", return_timestamps=False)
        assert "return_timestamps" in str(excinfo.value)
        assert seen == []
        assert not out.exists()

    def test_command_line_timestamps_win_over_disabled_default(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "out.srt"
        task.execute(
            "dummy-model", audio_file, str(out), format="srt",
            infer_kwargs={"return_timestamps": False}, return_timestamps="word",
        )
        assert seen[0]["return_timestamps"] == "word"
        assert out.read_text(encoding="utf-8").startswith("1\n")

    def test_disabled_default_without_override_fails_early(self, task, seen, audio_file, tmp_path):
        out = tmp_path / "out.srt"
        with pytest.raises(HFToolError):
            task.execute("dummy-model", audio_file, str(out), format="srt", infer_kwargs={"return_timestamps": False})
        assert seen == []


class TestSaveOutput:
    def test_srt_without_chunks_raises(self, task, tmp_path):
        path = tmp_path / "a.srt"
        with pytest.raises(HFToolError):
            task.save_output({"text": "x"}, str(path))
        assert not path.exists()

    def test_srt_with_empty_chunks_writes_empty_file(self, task, tmp_path):
        path = tmp_path / "a.srt"
        task.save_output({"text": "x", "chunks": []}, str(path))
        assert path.read_text(encoding="utf-8") == ""


class TestGenerateSrt:
    def test_missing_end_uses_fallback(self, task):
        srt = task._generate_srt([{"text": "Tail", "timestamp": (1.0, None)}])
        end = 1.0 + SpeechToTextTask.SRT_MISSING_END_SECONDS
        assert f"00:00:01,000 --> {task._format_srt_time(end)}" in srt
        assert "00:00:01,000 --> 00:00:06,000" in srt

    def test_skipped_chunk_keeps_numbering_gapless(self, task):
        srt = task._generate_srt(
            [
                {"text": "a", "timestamp": (0.0, 1.0)},
                {"text": "skipped"},
                {"text": "b", "timestamp": (1.0, 2.0)},
            ]
        )
        numbers = [line for line in srt.splitlines() if line.isdigit()]
        assert numbers == ["1", "2"]


class TestEntryPoints:
    @pytest.fixture
    def patched(self, monkeypatch, seen):
        import hftool.core.download as download

        monkeypatch.setattr(download, "ensure_model_available", lambda *a, **k: "dummy-model-path")
        monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
        monkeypatch.setattr(SpeechToTextTask, "load_pipeline", lambda self, model, **kw: make_pipeline(seen))

    def test_executor_srt(self, patched, seen, audio_file, tmp_path):
        out = tmp_path / "speech.srt"
        result = execute_task(
            TaskRequest(
                task_name="asr",
                input_data=audio_file,
                output_path=str(out),
                device="cpu",
                embed_metadata=False,
                extra_kwargs={"format": "srt"},
            )
        )
        assert result.success, result.error
        assert out.read_text(encoding="utf-8") == EXPECTED_SRT
        assert "format" not in seen[0]

    def test_executor_unknown_format(self, patched, audio_file, tmp_path):
        result = execute_task(
            TaskRequest(
                task_name="asr",
                input_data=audio_file,
                output_path=str(tmp_path / "speech.txt"),
                device="cpu",
                embed_metadata=False,
                extra_kwargs={"format": "vtt"},
            )
        )
        assert result.success is False
        assert "vtt" in result.error

    def test_cli_srt(self, patched, audio_file, tmp_path):
        from hftool.cli.commands.task import _run_task
        from hftool.cli.helpers import parse_extra_args

        assert parse_extra_args(["--format", "srt"]) == {"format": "srt"}
        out = tmp_path / "speech.srt"
        _run_task(
            "automatic-speech-recognition",
            get_task_config("asr"),
            "dummy-model",
            audio_file,
            str(out),
            "cpu",
            None,
            False,
            **parse_extra_args(["--format", "srt"]),
        )
        assert out.read_text(encoding="utf-8") == EXPECTED_SRT
