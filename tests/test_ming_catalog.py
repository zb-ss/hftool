"""Offline tests for the Ming TTS catalog entry and its isolated-environment wiring."""

import subprocess
import sys

import pytest

from hftool.core.models import get_environment_spec, get_models_for_task
from hftool.tasks.text_to_speech import TextToSpeechTask


def _ming_info():
    return get_models_for_task("text-to-speech")["ming-tts-0.5b"]


def test_catalog_entry_uses_isolated_environment():
    info = _ming_info()
    assert info.environment == "ming-tts"
    assert not info.pip_dependencies
    assert info.model_type.value == "custom"
    assert info.revision and len(info.revision) == 40
    assert info.min_vram_gb is not None


def test_environment_spec_pins_conflicting_stack():
    spec = get_environment_spec("ming-tts")
    assert any(r.startswith("transformers==4.46") for r in spec.requirements)
    assert any(r.startswith("diffusers==0.33") for r in spec.requirements)
    assert not any(r.split("=")[0] in ("torch", "torchvision", "torchaudio") for r in spec.requirements)
    assert spec.source_url.startswith("https://")
    assert spec.source_url.endswith(".tar.gz")


def test_model_type_detection():
    task = TextToSpeechTask()
    assert task._detect_model_type("inclusionAI/Ming-3.0-tts-0.5B") == "ming"
    assert task._detect_model_type("/data/models/models--inclusionAI--Ming-3.0-tts-0.5B/snapshots/abc") == "ming"
    assert task._detect_model_type("hexgrad/Kokoro-82M") == "kokoro"


def test_importing_task_module_does_not_import_ming_code():
    code = (
        "import sys, hftool.tasks.text_to_speech;"
        "bad=[m for m in sys.modules if m in ('ming_tts','modeling_bailingmm','tts_tasks')];"
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.parametrize("model", [
    "inclusionAI/Ming-3.0-tts-0.5B",
    "ming-tts-0.5b",
    "/data/models/inclusionAI--Ming-3.0-tts-0.5B",
    "/data/models/models--inclusionAI--Ming-3.0-tts-0.5B/snapshots/abc",
])
def test_ming_matched_by_repo_key_or_path(model):
    task = TextToSpeechTask()
    assert task._detect_model_type(model) == "ming"
    assert task._get_model_config(model)["sample_rate"] == 44100


@pytest.mark.parametrize("model,rate", [
    ("example/mms-tts-streaming", 16000),
    ("example/bark-streaming", 24000),
    ("example/charming-tts", 24000),
])
def test_names_containing_ming_are_unaffected(model, rate):
    task = TextToSpeechTask()
    assert task._detect_model_type(model) != "ming"
    assert task._get_model_config(model)["sample_rate"] == rate


def test_chatterbox_streaming_keeps_chatterbox_config():
    config = TextToSpeechTask()._get_model_config("example/chatterbox-streaming")
    assert config["sample_rate"] == 24000
    assert "exaggeration" in config
