"""Download status for catalog folders: old full folders stay downloaded, config-less repositories work."""

import pytest

from hftool.core import download
from hftool.core.download import ensure_model_available, get_download_status, get_model_path, is_model_downloaded
from hftool.core.models import MODEL_REGISTRY

FINISHED_REVISION = "0123456789abcdef0123456789abcdef01234567"

OLD_FULL_FOLDERS = [
    ("text-to-image", "sdxl", "model_index.json"),
    ("image-to-image", "sdxl-refiner", "model_index.json"),
    ("text-to-image", "flux-schnell", "model_index.json"),
    ("text-to-image", "flux-dev", "model_index.json"),
    ("image-to-image", "flux2-klein-9b", "model_index.json"),
    ("text-to-speech", "bark", "config.json"),
    ("text-to-speech", "mms-tts-eng", "config.json"),
    ("text-generation", "mistral-7b", "config.json"),
    ("text-generation", "llama-3.2-1b", "config.json"),
    ("text-generation", "llama-3.2-3b", "config.json"),
    ("text-classification", "distilbert-sst2", "config.json"),
    ("image-classification", "vit-base", "config.json"),
    ("object-detection", "detr-resnet-50", "config.json"),
]


@pytest.mark.parametrize("task,key,marker_file", OLD_FULL_FOLDERS)
def test_full_folders_from_before_the_patterns_still_read_downloaded(tmp_path, monkeypatch, task, key, marker_file):
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path))
    info = MODEL_REGISTRY[task][key]
    model_path = get_model_path(info.repo_id)
    model_path.mkdir(parents=True)
    (model_path / marker_file).write_text("{}", encoding="utf-8")
    for extra in ("pytorch_model.bin", "sd_xl_base_1.0.safetensors", "model.onnx"):
        (model_path / extra).write_bytes(b"x")
    if key != "flux2-klein-9b":
        assert info.revision is None, f"{task}/{key} must stay unpinned"
    if info.revision is not None:
        (model_path / ".hftool-revision").write_text(f"{info.revision}\n", encoding="utf-8")

    assert download.get_model_download_status(info) == "downloaded"
    assert is_model_downloaded(info.repo_id, info.revision) is True


def _chatterbox_folder(with_marker):
    model_path = get_model_path("ResembleAI/chatterbox")
    model_path.mkdir(parents=True)
    for name in ("ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"):
        (model_path / name).write_bytes(b"x")
    if with_marker:
        (model_path / ".hftool-revision").write_text(f"{FINISHED_REVISION}\n", encoding="utf-8")
    return model_path


def test_finished_download_without_config_files_reads_downloaded(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path))
    model_path = _chatterbox_folder(with_marker=True)

    def fail(*args, **kwargs):
        raise AssertionError("must not prompt or download")

    monkeypatch.setattr(download, "prompt_download", fail)
    monkeypatch.setattr(download, "download_model_with_progress", fail)

    assert get_download_status("ResembleAI/chatterbox") == "downloaded"
    assert is_model_downloaded("ResembleAI/chatterbox") is True
    result = ensure_model_available(
        repo_id="ResembleAI/chatterbox",
        size_gb=3.0,
        task_name="text-to-speech",
        model_name="Chatterbox TTS",
        auto_download=False,
    )
    assert result == model_path


def test_unfinished_download_without_config_files_reads_partial(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path))
    _chatterbox_folder(with_marker=False)

    assert get_download_status("ResembleAI/chatterbox") == "partial"
    assert is_model_downloaded("ResembleAI/chatterbox") is False


def _fake_snapshot(files):
    def snapshot_download(repo_id, local_dir, **kwargs):
        for name in files:
            (get_model_path(repo_id) / name).parent.mkdir(parents=True, exist_ok=True)
            (get_model_path(repo_id) / name).write_bytes(b"x")
        return local_dir

    return snapshot_download


def test_download_without_hub_lookup_still_leaves_a_completion_marker(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(download, "_resolve_head_revision", lambda repo_id, token: None)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download",
        _fake_snapshot(["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "conds.pt"]),
    )

    path = download.download_model("ResembleAI/chatterbox")

    assert get_download_status("ResembleAI/chatterbox") == "downloaded"
    assert is_model_downloaded("ResembleAI/chatterbox") is True
    # The unknown marker never satisfies a pinned revision and reads as "unknown" to the update check.
    assert download.get_installed_revision("ResembleAI/chatterbox") is None
    assert download._revision_matches(path, FINISHED_REVISION) is False


def test_chatterbox_dependency_specifier_upgrades_old_installs(monkeypatch):
    import importlib.metadata

    spec = MODEL_REGISTRY["text-to-speech"]["chatterbox"].pip_dependencies[0]
    assert spec == "chatterbox-tts>=0.1.2"
    for installed, expected in (("0.1.1", False), ("0.1.2", True), ("0.2.0", True)):
        monkeypatch.setattr(importlib.metadata, "version", lambda name, v=installed: v)
        assert download.check_dependency_satisfied(spec) is expected
