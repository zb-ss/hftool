"""Tests for the script parser module."""

import importlib.util
import json
import os
import tempfile

import pytest

_PYSRT_AVAILABLE = importlib.util.find_spec("pysrt") is not None

_requires_pysrt = pytest.mark.skipif(not _PYSRT_AVAILABLE, reason="pysrt not installed")


class TestScriptSegment:
    """Tests for the ScriptSegment dataclass."""

    def test_duration_ms(self):
        from hftool.io.script_parser import ScriptSegment
        seg = ScriptSegment(id=1, start_ms=1000, end_ms=5000, text="Hello")
        assert seg.duration_ms == 4000

    def test_duration_s(self):
        from hftool.io.script_parser import ScriptSegment
        seg = ScriptSegment(id=1, start_ms=0, end_ms=2500, text="Hello")
        assert seg.duration_s == 2.5

    def test_optional_fields(self):
        from hftool.io.script_parser import ScriptSegment
        seg = ScriptSegment(id=1, start_ms=0, end_ms=1000, text="Hello", voice="narrator", emotion="happy")
        assert seg.voice == "narrator"
        assert seg.emotion == "happy"


class TestScriptData:
    """Tests for the ScriptData dataclass."""

    def test_total_duration(self):
        from hftool.io.script_parser import ScriptData, ScriptSegment
        segments = [
            ScriptSegment(id=1, start_ms=0, end_ms=5000, text="First"),
            ScriptSegment(id=2, start_ms=5000, end_ms=10000, text="Second"),
        ]
        data = ScriptData(segments=segments)
        assert data.total_duration_ms == 10000
        assert data.total_duration_s == 10.0

    def test_empty_segments(self):
        from hftool.io.script_parser import ScriptData
        data = ScriptData(segments=[])
        assert data.total_duration_ms == 0

    def test_to_srt(self):
        from hftool.io.script_parser import ScriptData, ScriptSegment
        segments = [
            ScriptSegment(id=1, start_ms=1000, end_ms=5000, text="Hello world"),
        ]
        data = ScriptData(segments=segments)
        srt = data.to_srt()
        assert "1" in srt
        assert "00:00:01,000 --> 00:00:05,000" in srt
        assert "Hello world" in srt

    def test_to_json(self):
        from hftool.io.script_parser import ScriptData, ScriptSegment
        segments = [
            ScriptSegment(id=1, start_ms=1000, end_ms=5000, text="Hello world"),
        ]
        data = ScriptData(segments=segments, metadata={"title": "test"})
        result = json.loads(data.to_json())
        assert result["metadata"]["title"] == "test"
        assert len(result["segments"]) == 1
        assert result["segments"][0]["text"] == "Hello world"


@_requires_pysrt
class TestParseSRT:
    """Tests for SRT parsing."""

    def _write_srt(self, content):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False)
        f.write(content)
        f.close()
        return f.name

    def test_parse_simple_srt(self):
        from hftool.io.script_parser import parse_srt

        path = self._write_srt(
            "1\n00:00:01,000 --> 00:00:05,000\nHello world\n\n"
            "2\n00:00:06,000 --> 00:00:10,000\nGoodbye world\n\n"
        )
        try:
            result = parse_srt(path)
            assert len(result.segments) == 2
            assert result.segments[0].text == "Hello world"
            assert result.segments[0].start_ms == 1000
            assert result.segments[0].end_ms == 5000
            assert result.segments[1].text == "Goodbye world"
        finally:
            os.unlink(path)

    def test_parse_srt_skips_empty_text(self):
        from hftool.io.script_parser import parse_srt

        path = self._write_srt(
            "1\n00:00:01,000 --> 00:00:05,000\nHello\n\n"
            "2\n00:00:06,000 --> 00:00:10,000\n  \n\n"
            "3\n00:00:11,000 --> 00:00:15,000\nWorld\n\n"
        )
        try:
            result = parse_srt(path)
            assert len(result.segments) == 2
        finally:
            os.unlink(path)

    def test_parse_srt_metadata(self):
        from hftool.io.script_parser import parse_srt

        path = self._write_srt("1\n00:00:01,000 --> 00:00:05,000\nHello\n\n")
        try:
            result = parse_srt(path)
            assert result.metadata["source_format"] == "srt"
        finally:
            os.unlink(path)

    def test_parse_srt_file_not_found(self):
        from hftool.io.script_parser import parse_srt
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError):
            parse_srt("/nonexistent/file.srt")

    def test_parse_srt_empty_file_raises(self):
        from hftool.io.script_parser import parse_srt
        from hftool.utils.errors import HFToolError

        path = self._write_srt("")
        try:
            with pytest.raises(HFToolError, match="no valid segments"):
                parse_srt(path)
        finally:
            os.unlink(path)


class TestParseJSON:
    """Tests for JSON parsing."""

    def _write_json(self, data):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, f)
        f.close()
        return f.name

    def test_parse_simple_json(self):
        from hftool.io.script_parser import parse_json

        data = {
            "metadata": {"title": "Test"},
            "segments": [
                {"id": 1, "start": "00:00:01.000", "end": "00:00:05.000", "text": "Hello world"},
                {"id": 2, "start": "00:00:06.000", "end": "00:00:10.000", "text": "Goodbye"},
            ],
        }
        path = self._write_json(data)
        try:
            result = parse_json(path)
            assert len(result.segments) == 2
            assert result.segments[0].text == "Hello world"
            assert result.segments[0].start_ms == 1000
            assert result.segments[0].end_ms == 5000
            assert result.metadata["title"] == "Test"
        finally:
            os.unlink(path)

    def test_parse_json_with_emotion(self):
        from hftool.io.script_parser import parse_json

        data = {
            "segments": [
                {"id": 1, "start": "00:00:01.000", "end": "00:00:05.000", "text": "Hello", "emotion": "happy"},
            ],
        }
        path = self._write_json(data)
        try:
            result = parse_json(path)
            assert result.segments[0].emotion == "happy"
        finally:
            os.unlink(path)

    def test_parse_json_missing_segments_key(self):
        from hftool.io.script_parser import parse_json
        from hftool.utils.errors import HFToolError

        path = self._write_json({"data": []})
        try:
            with pytest.raises(HFToolError, match="missing 'segments'"):
                parse_json(path)
        finally:
            os.unlink(path)

    def test_parse_json_empty_segments(self):
        from hftool.io.script_parser import parse_json
        from hftool.utils.errors import HFToolError

        path = self._write_json({"segments": []})
        try:
            with pytest.raises(HFToolError, match="no valid segments"):
                parse_json(path)
        finally:
            os.unlink(path)


class TestParseScript:
    """Tests for auto-detection parse_script."""

    @_requires_pysrt
    def test_detect_srt(self):
        from hftool.io.script_parser import parse_script

        f = tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False)
        f.write("1\n00:00:01,000 --> 00:00:05,000\nHello\n\n")
        f.close()
        try:
            result = parse_script(f.name)
            assert len(result.segments) == 1
        finally:
            os.unlink(f.name)

    def test_detect_json(self):
        from hftool.io.script_parser import parse_script

        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump({
            "segments": [
                {"id": 1, "start": "00:00:01.000", "end": "00:00:05.000", "text": "Hello"},
            ]
        }, f)
        f.close()
        try:
            result = parse_script(f.name)
            assert len(result.segments) == 1
        finally:
            os.unlink(f.name)

    def test_unsupported_format(self):
        from hftool.io.script_parser import parse_script
        from hftool.utils.errors import HFToolError

        f = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
        f.write("hello")
        f.close()
        try:
            with pytest.raises(HFToolError, match="Unsupported script format"):
                parse_script(f.name)
        finally:
            os.unlink(f.name)

    def test_file_not_found(self):
        from hftool.io.script_parser import parse_script
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError, match="not found"):
            parse_script("/nonexistent/script.srt")


class TestTimestampConversions:
    """Tests for timestamp conversion helpers."""

    def test_ms_to_srt_time(self):
        from hftool.io.script_parser import _ms_to_srt_time
        assert _ms_to_srt_time(0) == "00:00:00,000"
        assert _ms_to_srt_time(1500) == "00:00:01,500"
        assert _ms_to_srt_time(3661500) == "01:01:01,500"

    def test_ms_to_timestamp(self):
        from hftool.io.script_parser import _ms_to_timestamp
        assert _ms_to_timestamp(0) == "00:00:00.000"
        assert _ms_to_timestamp(1500) == "00:00:01.500"

    def test_timestamp_to_ms(self):
        from hftool.io.script_parser import _timestamp_to_ms
        assert _timestamp_to_ms("00:00:01.000") == 1000
        assert _timestamp_to_ms("01:30:00.000") == 5400000
        assert _timestamp_to_ms("00:00:01.500") == 1500

    def test_timestamp_roundtrip(self):
        from hftool.io.script_parser import _ms_to_timestamp, _timestamp_to_ms
        for ms in [0, 500, 1000, 61000, 3661500]:
            assert _timestamp_to_ms(_ms_to_timestamp(ms)) == ms


class TestValidation:
    """Tests for segment validation."""

    def test_negative_timestamp_raises(self):
        from hftool.io.script_parser import _validate_segments, ScriptSegment
        from hftool.utils.errors import HFToolError

        segments = [ScriptSegment(id=1, start_ms=-100, end_ms=1000, text="Bad")]
        with pytest.raises(HFToolError, match="negative"):
            _validate_segments(segments)

    def test_end_before_start_raises(self):
        from hftool.io.script_parser import _validate_segments, ScriptSegment
        from hftool.utils.errors import HFToolError

        segments = [ScriptSegment(id=1, start_ms=5000, end_ms=1000, text="Bad")]
        with pytest.raises(HFToolError, match="end time <= start time"):
            _validate_segments(segments)

    def test_out_of_order_raises(self):
        from hftool.io.script_parser import _validate_segments, ScriptSegment
        from hftool.utils.errors import HFToolError

        segments = [
            ScriptSegment(id=1, start_ms=5000, end_ms=8000, text="Second"),
            ScriptSegment(id=2, start_ms=1000, end_ms=4000, text="First"),
        ]
        with pytest.raises(HFToolError, match="not in chronological order"):
            _validate_segments(segments)

    def test_valid_segments_pass(self):
        from hftool.io.script_parser import _validate_segments, ScriptSegment

        segments = [
            ScriptSegment(id=1, start_ms=0, end_ms=5000, text="First"),
            ScriptSegment(id=2, start_ms=5000, end_ms=10000, text="Second"),
        ]
        _validate_segments(segments)  # Should not raise


class TestNormalizeCaptionText:
    """Tests for caption-markup normalization (--normalize-script)."""

    def test_strips_leading_enumeration(self):
        from hftool.io.script_parser import normalize_caption_text
        assert normalize_caption_text("1. Welcome") == "Welcome"
        assert normalize_caption_text("2) Click here") == "Click here"

    def test_spaced_dash_becomes_comma(self):
        from hftool.io.script_parser import normalize_caption_text
        assert normalize_caption_text("the page — connects") == "the page, connects"
        assert normalize_caption_text("open – then close") == "open, then close"

    def test_strips_markdown_emphasis(self):
        from hftool.io.script_parser import normalize_caption_text
        assert normalize_caption_text("Click the **Login** button") == "Click the Login button"

    def test_preserves_hyphenated_words(self):
        from hftool.io.script_parser import normalize_caption_text
        assert normalize_caption_text("a well-known issue") == "a well-known issue"

    def test_empty_after_normalization_falls_back(self):
        from hftool.io.script_parser import normalize_caption_text
        # A bare list marker should not collapse to an empty string.
        assert normalize_caption_text("3.") == "3."

    @_requires_pysrt
    def test_parse_script_normalize_applies_to_segments(self):
        from hftool.io.script_parser import parse_script

        srt = (
            "1\n00:00:00,000 --> 00:00:02,000\n1. Welcome — to the demo\n\n"
            "2\n00:00:02,000 --> 00:00:04,000\nClick the **Start** button\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".srt", delete=False, encoding="utf-8") as f:
            f.write(srt)
            path = f.name
        try:
            data = parse_script(path, normalize=True)
            assert data.segments[0].text == "Welcome, to the demo"
            assert data.segments[1].text == "Click the Start button"
        finally:
            os.unlink(path)


class TestEditorVoiceEmotion:
    def test_round_trip_keeps_voice_and_emotion(self):
        from hftool.io.script_parser import ScriptData, ScriptSegment, parse_editor_segments

        data = ScriptData(segments=[
            ScriptSegment(id=1, start_ms=0, end_ms=2000, text="Hi", voice="af_heart", emotion="calm"),
        ])
        parsed = parse_editor_segments(json.loads(data.to_editor_json()))
        assert parsed[0].voice == "af_heart"
        assert parsed[0].emotion == "calm"

    def test_entries_without_fields_parse_as_none(self):
        from hftool.io.script_parser import parse_editor_segments

        parsed = parse_editor_segments([{"start": "0:00", "end": "0:02", "text": "Hi"}])
        assert parsed[0].voice is None
        assert parsed[0].emotion is None

    def test_editor_json_omits_unset_fields(self):
        from hftool.io.script_parser import ScriptData, ScriptSegment

        data = ScriptData(segments=[ScriptSegment(id=1, start_ms=0, end_ms=2000, text="Hi")])
        entry = json.loads(data.to_editor_json())[0]
        assert "voice" not in entry
        assert "emotion" not in entry


class TestJsonSegmentIds:
    """Segment audio files are named by id, so ids must be whole numbers."""

    def _parse(self, tmp_path, segments):
        from hftool.io.script_parser import parse_json

        path = tmp_path / "script.json"
        path.write_text(json.dumps({"segments": segments}), encoding="utf-8")
        return parse_json(str(path))

    def test_numeric_string_id_becomes_int(self, tmp_path):
        result = self._parse(tmp_path, [{"id": "7", "start": "0:01", "end": "0:02", "text": "Hi"}])
        assert result.segments[0].id == 7

    def test_missing_or_null_id_uses_position(self, tmp_path):
        result = self._parse(
            tmp_path,
            [{"start": "0:01", "end": "0:02", "text": "Hi"}, {"id": None, "start": "0:03", "end": "0:04", "text": "Yo"}],
        )
        assert [segment.id for segment in result.segments] == [1, 2]

    @pytest.mark.parametrize("bad_id", ["intro", 1.5, True, -1, [1]])
    def test_non_numeric_id_is_rejected(self, tmp_path, bad_id):
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError, match="Segment 1: 'id' must be a whole number"):
            self._parse(tmp_path, [{"id": bad_id, "start": "0:01", "end": "0:02", "text": "Hi"}])
