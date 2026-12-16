"""CLI smoke tests for the voiceover command."""

import subprocess
import sys

from click.testing import CliRunner

from hftool.cli.commands.voiceover import voiceover_command



class TestVoiceoverCLI:
    """Tests for the voiceover CLI subcommand."""

    def test_voiceover_help(self):
        """hftool voiceover --help should work and show all options."""
        result = subprocess.run(
            [sys.executable, "-m", "hftool", "voiceover", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        assert "voiceover" in result.stdout.lower()
        assert "--regenerate" in result.stdout
        # Original options
        assert "--script" in result.stdout
        assert "--video" in result.stdout
        assert "--output" in result.stdout
        assert "--tts-model" in result.stdout
        assert "--keep-audio" in result.stdout
        assert "--segments-dir" in result.stdout
        assert "--voice-ref" in result.stdout
        assert "--exaggeration" in result.stdout
        # New auto-voiceover options
        assert "--auto" in result.stdout
        assert "--revoice" in result.stdout
        assert "--vlm-model" in result.stdout
        assert "--style" in result.stdout
        assert "--scene-threshold" in result.stdout
        assert "--no-edit" in result.stdout
        assert "--save-script" in result.stdout

    def test_voiceover_missing_script_option(self):
        """hftool voiceover without --script should fail."""
        result = subprocess.run(
            [sys.executable, "-m", "hftool", "voiceover", "--output", "out.wav"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode != 0

    def test_voiceover_missing_output_option(self):
        """hftool voiceover without --output should fail."""
        result = subprocess.run(
            [sys.executable, "-m", "hftool", "voiceover", "--script", "test.srt"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode != 0

    def test_list_tasks_includes_voiceover(self):
        """hftool --list-tasks should include voiceover."""
        result = subprocess.run(
            [sys.executable, "-m", "hftool", "--list-tasks"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        assert "voiceover" in result.stdout.lower()

    def test_version_is_wellformed(self):
        """Version should be a well-formed X.Y.Z string (not pinned to a literal)."""
        import re
        from hftool import __version__
        assert re.match(r"^\d+\.\d+\.\d+", __version__), __version__


class TestVoiceoverTTSModelValidation:
    """--tts-model is validated before any pipeline step starts."""

    def _invoke(self, monkeypatch, args):
        from hftool.tasks.voiceover import VoiceoverTask

        calls = []
        monkeypatch.setattr("hftool.cli.commands.setup.ensure_pytorch_ready", lambda: True)
        monkeypatch.setattr(VoiceoverTask, "_load_vlm", lambda self: calls.append("vlm"))
        monkeypatch.setattr(VoiceoverTask, "_extract_audio", lambda self, *a: calls.append("audio"))
        result = CliRunner().invoke(voiceover_command, args)
        return result, calls

    def test_auto_rejects_isolated_model(self, monkeypatch):
        result, calls = self._invoke(
            monkeypatch,
            ["--auto", "--video", "demo.mp4", "--output", "out.mp4", "--tts-model", "ming-tts-0.5b"],
        )
        assert result.exit_code == 1
        assert "ming-tts-0.5b" in result.output
        assert "isolated environment" in result.output
        assert "kokoro" in result.output
        assert calls == []

    def test_script_rejects_unknown_model(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
        result, calls = self._invoke(
            monkeypatch,
            ["--script", "s.srt", "--output", "out.wav", "--tts-model", "some-org/some-tts"],
        )
        assert result.exit_code == 1
        assert "Unknown TTS model 'some-org/some-tts'" in result.output
        assert "kokoro" in result.output
        assert "Suggestion:" in result.output and "register" in result.output
        assert calls == []

    def test_revoice_rejects_isolated_model(self, monkeypatch):
        result, calls = self._invoke(
            monkeypatch,
            ["--revoice", "--video", "demo.mp4", "--output", "out.mp4", "--tts-model", "ming-tts-0.5b"],
        )
        assert result.exit_code == 1
        assert "isolated environment" in result.output
        assert calls == []


class TestVoiceoverRegenerateFlag:
    """--regenerate is passed through to VoiceoverTask."""

    def _invoke(self, monkeypatch, extra_args):
        from hftool.tasks.voiceover import VoiceoverTask

        seen = []

        def fake_run(self, script_path, output_path, **kwargs):
            seen.append(self.regenerate)
            return output_path

        monkeypatch.setattr("hftool.cli.commands.setup.ensure_pytorch_ready", lambda: True)
        monkeypatch.setattr(VoiceoverTask, "run", fake_run)
        result = CliRunner().invoke(
            voiceover_command, ["--script", "s.srt", "--output", "out.wav"] + extra_args
        )
        return result, seen

    def test_flag_sets_regenerate(self, monkeypatch):
        result, seen = self._invoke(monkeypatch, ["--regenerate"])
        assert result.exit_code == 0, result.output
        assert seen == [True]

    def test_default_reuses_segments(self, monkeypatch):
        result, seen = self._invoke(monkeypatch, [])
        assert result.exit_code == 0, result.output
        assert seen == [False]
