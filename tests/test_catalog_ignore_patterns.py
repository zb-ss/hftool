"""Catalog ignore_patterns keep every file the loader reads and skip the unused weights."""

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "catalog_file_lists.json"

SDXL_BASE_SKIP = [
    "sd_xl_base_1.0.safetensors",
    "sd_xl_base_1.0_0.9vae.safetensors",
    "unet/diffusion_pytorch_model.safetensors",
    "unet/diffusion_flax_model.msgpack",
    "unet/openvino_model.bin",
    "unet/model.onnx_data",
    "text_encoder/model.safetensors",
    "text_encoder/model.onnx",
    "text_encoder_2/model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "vae_1_0/diffusion_pytorch_model.fp16.safetensors",
    "vae_decoder/model.onnx",
]
SDXL_BASE_KEEP = [
    "model_index.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "scheduler/scheduler_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer_2/vocab.json",
    "tokenizer_2/merges.txt",
]
SDXL_REFINER_SKIP = [
    "sd_xl_refiner_1.0.safetensors",
    "sd_xl_refiner_1.0_0.9vae.safetensors",
    "unet/diffusion_pytorch_model.safetensors",
    "text_encoder_2/model.safetensors",
    "vae_1_0/diffusion_pytorch_model.safetensors",
]
SDXL_REFINER_KEEP = [
    "model_index.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder_2/model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]

FLUX1_KEEP = [
    "model_index.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "text_encoder/model.safetensors",
    "text_encoder_2/model-00001-of-00002.safetensors",
    "text_encoder_2/model.safetensors.index.json",
    "vae/diffusion_pytorch_model.safetensors",
    "tokenizer_2/tokenizer.json",
]
KLEIN_KEEP = [
    "model_index.json",
    "transformer/config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/model-00001-of-0000{n}.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "tokenizer/tokenizer.json",
]
KLEIN_4B_KEEP = KLEIN_KEEP[:3] + ["text_encoder/model-00001-of-00002.safetensors",
                                  "transformer/diffusion_pytorch_model.safetensors"] + KLEIN_KEEP[4:]
KLEIN_9B_KEEP = [p.format(n=4) for p in KLEIN_KEEP] + ["transformer/diffusion_pytorch_model-00001-of-00002.safetensors"]
BARK_KEEP = ["pytorch_model.bin", "config.json", "generation_config.json",
             "speaker_embeddings/en_speaker_0_semantic_prompt.npy"]
LLAMA_KEEP = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
SMALL_KEEP = ["model.safetensors", "config.json"]
KOKORO_KEEP = ["config.json", "kokoro-v1_0.pth", "voices/af_heart.pt", "voices/am_michael.pt"]
KOKORO_SKIP = ["samples/HEARME.wav", "eval/TTS_Arena-2025-02-26.jpeg", "VOICES.md"]
CHATTERBOX_WEIGHTS = {"ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "conds.pt"}
CHATTERBOX_SKIP = [
    "t3_mtl23ls_v3.safetensors", "t3_mtl23ls_v2.safetensors", "t3_23lang.safetensors",
    "t3_cfg.pt", "s3gen.pt", "s3gen_v3.pt", "s3gen_v3.safetensors",
]
DISTILBERT_SKIP = ["onnx/model.onnx", "pytorch_model.bin", "tf_model.h5", "rust_model.ot"]
VIT_SKIP = ["pytorch_model.bin", "tf_model.h5", "flax_model.msgpack"]

# (task, catalog key, files that must be skipped, files that must be kept)
CASES = [
    ("text-to-image", "sdxl", SDXL_BASE_SKIP, SDXL_BASE_KEEP),
    ("image-to-image", "sdxl", SDXL_BASE_SKIP, SDXL_BASE_KEEP),
    ("image-to-image", "sdxl-refiner", SDXL_REFINER_SKIP, SDXL_REFINER_KEEP),
    ("text-to-image", "flux-schnell", ["flux1-schnell.safetensors", "ae.safetensors"], FLUX1_KEEP),
    ("text-to-image", "flux-dev", ["flux1-dev.safetensors", "ae.safetensors"], FLUX1_KEEP),
    ("text-to-image", "flux2-klein-4b", ["flux-2-klein-4b.safetensors"], KLEIN_4B_KEEP),
    ("image-to-image", "flux2-klein-4b", ["flux-2-klein-4b.safetensors"], KLEIN_4B_KEEP),
    ("image-to-image", "flux2-klein-9b", ["flux-2-klein-9b.safetensors"], KLEIN_9B_KEEP),
    ("text-to-speech", "bark", ["text_2.pt", "coarse_2.pt", "fine_2.pt"], BARK_KEEP),
    ("text-to-speech", "chatterbox", CHATTERBOX_SKIP, [*CHATTERBOX_WEIGHTS, "tokenizer.json"]),
    ("text-to-speech", "kokoro", KOKORO_SKIP, KOKORO_KEEP),
    ("text-to-speech", "mms-tts-eng", ["pytorch_model.bin"], ["model.safetensors", "config.json", "vocab.json"]),
    (
        "text-generation", "mistral-7b", ["consolidated.safetensors"],
        ["model-00001-of-00003.safetensors", "model.safetensors.index.json", "config.json", "tokenizer.json"],
    ),
    ("text-generation", "llama-3.2-1b", ["original/consolidated.00.pth"], LLAMA_KEEP),
    (
        "text-generation", "llama-3.2-3b", ["original/consolidated.00.pth"],
        ["model-00001-of-00002.safetensors", "model.safetensors.index.json", "config.json", "tokenizer.json"],
    ),
    ("text-classification", "distilbert-sst2", DISTILBERT_SKIP,
     [*SMALL_KEEP, "vocab.txt", "tokenizer_config.json"]),
    ("image-classification", "vit-base", VIT_SKIP, [*SMALL_KEEP, "preprocessor_config.json"]),
    ("object-detection", "detr-resnet-50", ["pytorch_model.bin"], [*SMALL_KEEP, "preprocessor_config.json"]),
]


def _load_file_lists():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("task, key, must_skip, must_keep", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_ignore_patterns_keep_what_the_loader_reads(catalog_download_check, task, key, must_skip, must_keep):
    from hftool.core.download import DEFAULT_IGNORE_PATTERNS
    from hftool.core.models import MODEL_REGISTRY

    check = catalog_download_check
    info = MODEL_REGISTRY[task][key]
    listing = _load_file_lists()[info.repo_id]
    all_files = [(path, size) for path, size in listing["files"]]
    all_paths = {path for path, _ in all_files}
    kept = check.filter_files(all_files, [*info.ignore_patterns, *DEFAULT_IGNORE_PATTERNS])
    kept_paths = {path for path, _ in kept}

    for path in must_skip:
        assert path in all_paths, f"fixture lacks {path}"
        assert path not in kept_paths, f"{path} should be skipped"
    for path in must_keep:
        assert path in kept_paths, f"{path} should be kept"

    if info.model_type.value == "diffusers":
        problems = check.diffusers_component_problems(
            listing["model_index"], all_files, kept, info.load_defaults.get("variant"))
    elif info.model_type.value == "transformers":
        problems = check.transformers_weight_problems(all_files, kept)
    else:
        problems = []  # custom loaders read their own file set, asserted per entry
    assert problems == []
    assert not check.is_size_off(check.download_size_gb(kept), info.size_gb, check.DEFAULT_TOLERANCE)


def test_pickle_only_repositories_keep_their_weights():
    """kokoro and bark-small ship no safetensors, so no pattern may skip their only weight file."""
    from fnmatch import fnmatch

    from hftool.core.models import MODEL_REGISTRY

    only_weights = {
        ("text-to-speech", "kokoro"): "kokoro-v1_0.pth",
        ("text-to-speech", "bark-small"): "pytorch_model.bin",
    }
    for (task, key), weight_file in only_weights.items():
        info = MODEL_REGISTRY[task][key]
        assert not any(fnmatch(weight_file, pattern) for pattern in info.ignore_patterns), key


def test_chatterbox_keeps_only_the_files_from_local_reads(catalog_download_check):
    from hftool.core.download import DEFAULT_IGNORE_PATTERNS
    from hftool.core.models import MODEL_REGISTRY

    info = MODEL_REGISTRY["text-to-speech"]["chatterbox"]
    files = [(path, size) for path, size in _load_file_lists()[info.repo_id]["files"]]
    kept = catalog_download_check.filter_files(files, [*info.ignore_patterns, *DEFAULT_IGNORE_PATTERNS])
    kept_weights = {path for path, _ in kept if path.endswith((".safetensors", ".pt", ".pth", ".bin"))}
    assert kept_weights == CHATTERBOX_WEIGHTS
    assert info.revision is None


def test_kokoro_keeps_only_the_files_the_loader_reads(catalog_download_check):
    from hftool.core.download import DEFAULT_IGNORE_PATTERNS
    from hftool.core.models import MODEL_REGISTRY

    info = MODEL_REGISTRY["text-to-speech"]["kokoro"]
    files = [(path, size) for path, size in _load_file_lists()[info.repo_id]["files"]]
    kept = catalog_download_check.filter_files(files, [*info.ignore_patterns, *DEFAULT_IGNORE_PATTERNS])
    voices = {path for path, _ in files if path.startswith("voices/") and path.endswith(".pt")}
    assert "voices/af_heart.pt" in voices
    assert {path for path, _ in kept} == {"config.json", "kokoro-v1_0.pth", *voices}
