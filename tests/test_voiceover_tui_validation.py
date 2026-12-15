"""TTS model validation in the TUI voiceover screen (no app needed)."""

from hftool.tui.screens.voiceover import VoiceoverScreen


def test_supported_models_are_accepted():
    assert VoiceoverScreen._tts_model_error("kokoro") is None
    assert VoiceoverScreen._tts_model_error("chatterbox") is None


def test_isolated_environment_model_is_rejected():
    error = VoiceoverScreen._tts_model_error("ming-tts-0.5b")
    assert error is not None
    assert "isolated environment" in error


def test_unknown_model_is_rejected():
    error = VoiceoverScreen._tts_model_error("no-such-tts")
    assert error is not None
    assert "Unknown TTS model" in error
