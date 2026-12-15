"""Tests for the voiceover pipeline task."""



class TestVoiceoverTaskRegistry:
    """Tests for voiceover task registration."""

    def test_voiceover_task_registered(self):
        from hftool.core.registry import TASK_REGISTRY
        assert "voiceover" in TASK_REGISTRY

    def test_voiceover_alias_vo(self):
        from hftool.core.registry import TASK_ALIASES
        assert "vo" in TASK_ALIASES
        assert TASK_ALIASES["vo"] == "voiceover"

    def test_voiceover_requires_ffmpeg(self):
        from hftool.core.registry import TASK_REGISTRY
        config = TASK_REGISTRY["voiceover"]
        assert config.requires_ffmpeg is True

    def test_voiceover_default_models(self):
        from hftool.core.registry import TASK_REGISTRY
        config = TASK_REGISTRY["voiceover"]
        assert "hexgrad/Kokoro-82M" in config.default_models
        assert "ResembleAI/chatterbox" in config.default_models

    def test_voiceover_handler_path(self):
        from hftool.core.registry import TASK_REGISTRY
        config = TASK_REGISTRY["voiceover"]
        assert config.handler == "hftool.tasks.voiceover"


class TestVoiceoverTaskFactory:
    """Tests for VoiceoverTask creation."""

    def test_create_task(self):
        from hftool.tasks.voiceover import create_task
        task = create_task()
        assert task is not None

    def test_create_task_with_options(self):
        from hftool.tasks.voiceover import VoiceoverTask
        task = VoiceoverTask(
            device="cpu",
            tts_model="chatterbox",
            voice_ref="/tmp/ref.wav",
            exaggeration=0.6,
            segments_dir="/tmp/segs",
        )
        assert task.device == "cpu"
        assert task.tts_model == "chatterbox"
        assert task.voice_ref == "/tmp/ref.wav"
        assert task.exaggeration == 0.6
        assert task.segments_dir == "/tmp/segs"


class TestVoiceoverModelResolution:
    """Tests for TTS model resolution in VoiceoverTask."""

    def test_resolve_kokoro(self):
        from hftool.tasks.voiceover import VoiceoverTask
        task = VoiceoverTask()
        resolved = task._resolve_tts_model("kokoro")
        assert resolved == "hexgrad/Kokoro-82M"

    def test_resolve_chatterbox(self):
        from hftool.tasks.voiceover import VoiceoverTask
        task = VoiceoverTask()
        resolved = task._resolve_tts_model("chatterbox")
        assert resolved == "ResembleAI/chatterbox"

    def test_resolve_full_repo_id(self):
        from hftool.tasks.voiceover import VoiceoverTask
        task = VoiceoverTask()
        resolved = task._resolve_tts_model("hexgrad/Kokoro-82M")
        assert resolved == "hexgrad/Kokoro-82M"

    def test_resolve_unknown_passes_through(self):
        from hftool.tasks.voiceover import VoiceoverTask
        task = VoiceoverTask()
        resolved = task._resolve_tts_model("some-custom/model")
        assert resolved == "some-custom/model"


class TestFitSegmentPlacement:
    """Tests for fit-mode segment placement (--fit-narration)."""

    def test_no_overlap_keeps_starts(self):
        from hftool.io.audio_mixer import fit_segment_placement
        # Each clip fits comfortably inside its window: starts unchanged.
        out = fit_segment_placement([0, 4000, 8000], [2000, 2000, 2000], gap_ms=150)
        assert out == [0, 4000, 8000]

    def test_overlong_clip_pushes_next(self):
        from hftool.io.audio_mixer import fit_segment_placement
        # Seg 0 is 4600ms in a 4000ms window -> seg 1 pushed to 4600+150.
        out = fit_segment_placement([0, 4000, 8000], [4600, 1000, 1000], gap_ms=150)
        assert out[0] == 0
        assert out[1] == 4750            # max(4000, 4600+150)
        assert out[2] == 8000            # 5750 end + gap < 8000, original kept

    def test_cascading_pushes(self):
        from hftool.io.audio_mixer import fit_segment_placement
        # Long clips cascade: every segment shoved later than its request.
        out = fit_segment_placement([0, 1000, 2000], [3000, 3000, 3000], gap_ms=100)
        assert out == [0, 3100, 6200]
        # Verify strictly non-overlapping with the gap honoured.
        ends = [s + 3000 for s in out]
        assert out[1] >= ends[0] + 100
        assert out[2] >= ends[1] + 100

    def test_first_segment_start_respected(self):
        from hftool.io.audio_mixer import fit_segment_placement
        out = fit_segment_placement([500, 1000], [200, 200], gap_ms=150)
        assert out[0] == 500

    def test_empty(self):
        from hftool.io.audio_mixer import fit_segment_placement
        assert fit_segment_placement([], []) == []


class TestVoiceoverTTSLoading:
    """The voiceover pipeline loads the pinned TTS snapshot with a matching voice."""

    def _load(self, monkeypatch, tmp_path, **task_kwargs):
        from hftool.tasks.voiceover import VoiceoverTask

        seen = {}

        def _fake_ensure(**kwargs):
            seen["ensure"] = kwargs
            return tmp_path / kwargs["repo_id"].replace("/", "--")

        def _fake_load(self_task, model, **kwargs):
            seen["model"] = model
            return {"type": "fake"}

        monkeypatch.setattr("hftool.core.download.ensure_model_available", _fake_ensure)
        monkeypatch.setattr(
            "hftool.tasks.text_to_speech.TextToSpeechTask.load_pipeline", _fake_load
        )
        task = VoiceoverTask(device="cpu", **task_kwargs)
        task._load_tts()
        return task, seen

    def test_tts_download_asks_by_default(self, monkeypatch, tmp_path):
        task, seen = self._load(monkeypatch, tmp_path, tts_model="phonon")
        # False means "ask unless HFTOOL_AUTO_DOWNLOAD or the user config opts in".
        assert seen["ensure"]["auto_download"] is False

    def test_catalog_voice_used_when_none_given(self, monkeypatch, tmp_path):
        task, seen = self._load(monkeypatch, tmp_path, tts_model="phonon")
        assert task.voice == "Hadley"
        assert seen["ensure"]["revision"]  # catalog pin is honoured
        assert seen["model"].endswith("gradium--phonon-31m-en")

    def test_explicit_voice_kept(self, monkeypatch, tmp_path):
        task, _ = self._load(monkeypatch, tmp_path, tts_model="phonon", voice="Preston")
        assert task.voice == "Preston"

    def test_kokoro_default_voice_unchanged(self, monkeypatch, tmp_path):
        task, _ = self._load(monkeypatch, tmp_path, tts_model="kokoro")
        assert task.voice == "af_heart"
