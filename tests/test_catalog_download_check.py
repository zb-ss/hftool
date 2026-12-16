"""Pure logic of the maintainer script scripts/check_catalog_downloads.py (no network)."""

import pytest

SIZE = 1024**3


def _files(*paths):
    return [(p, SIZE) for p in paths]


def _kept(check, files, patterns):
    return check.filter_files(files, patterns)


def test_filter_matches_full_paths(catalog_download_check):
    check = catalog_download_check
    files = _files("unet/openvino_model.bin", "model.safetensors", "original/consolidated.00.pth",
                   "text_encoder/model.safetensors", "text_encoder/model.fp16.safetensors")
    assert [p for p, _ in check.filter_files(files, ["*.bin"])] == [
        "model.safetensors", "original/consolidated.00.pth", "text_encoder/model.safetensors",
        "text_encoder/model.fp16.safetensors"]
    kept = [p for p, _ in check.filter_files(files, ["original/*"])]
    assert "original/consolidated.00.pth" not in kept and "model.safetensors" in kept
    kept = [p for p, _ in check.filter_files(files, ["*/model.safetensors"])]
    assert "text_encoder/model.safetensors" not in kept and "text_encoder/model.fp16.safetensors" in kept


def test_filter_matches_huggingface_hub(catalog_download_check):
    utils = pytest.importorskip("huggingface_hub.utils")
    files = _files("a.bin", "unet/x.onnx", "original/a.pth", "dir/b.safetensors", "model.safetensors", "README.md")
    patterns = ["*.bin", "original/", "*/x.onnx", "README.md"]
    expected = list(utils.filter_repo_objects([p for p, _ in files], ignore_patterns=patterns))
    assert [p for p, _ in catalog_download_check.filter_files(files, patterns)] == expected


def test_size_deviation(catalog_download_check):
    check = catalog_download_check
    assert check.is_size_off(23.0, 31.4, check.DEFAULT_TOLERANCE)
    assert not check.is_size_off(6.5, 6.46, check.DEFAULT_TOLERANCE)
    assert check.download_size_gb([("a", 3 * SIZE)]) == 3.0


def test_suggested_size_rounding(catalog_download_check):
    assert catalog_download_check.suggested_size_gb(6.4567) == 6.5
    assert catalog_download_check.suggested_size_gb(0.4567) == 0.46
    assert catalog_download_check.suggested_size_gb(1.0) == 1.0


MODEL_INDEX = {
    "_class_name": "Pipeline",
    "scheduler": ["diffusers", "Scheduler"],
    "unet": ["diffusers", "UNet"],
    "vae": ["diffusers", "VAE"],
    "safety_checker": [None, None],
}
SDXL_FILES = _files(
    "model_index.json", "scheduler/scheduler_config.json", "unet/config.json", "vae/config.json",
    "unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.fp16.safetensors",
)
FP32_IGNORES = ["*/diffusion_pytorch_model.safetensors"]


def test_diffusers_fp16_group_kept(catalog_download_check):
    check = catalog_download_check
    kept = _kept(check, SDXL_FILES, FP32_IGNORES)
    assert check.diffusers_component_problems(MODEL_INDEX, SDXL_FILES, kept, "fp16") == []


def test_diffusers_fp16_file_skipped_names_component(catalog_download_check):
    check = catalog_download_check
    kept = _kept(check, SDXL_FILES, ["unet/*.fp16.safetensors"])
    problems = check.diffusers_component_problems(MODEL_INDEX, SDXL_FILES, kept, "fp16")
    assert len(problems) == 1 and problems[0].startswith("unet")


def test_diffusers_variant_missing_in_repository(catalog_download_check):
    check = catalog_download_check
    files = _files("model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors")
    problems = check.diffusers_component_problems(MODEL_INDEX, files, files, "fp16")
    assert len(problems) == 1 and "unet" in problems[0] and "fp16" in problems[0]


def test_diffusers_one_complete_shard_set_is_enough(catalog_download_check):
    check = catalog_download_check
    files = _files(
        "model_index.json", "transformer/config.json",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00002.bin",
        "transformer/diffusion_pytorch_model-00002-of-00002.bin",
    )
    index = {"transformer": ["diffusers", "Transformer"]}
    kept = _kept(check, files, ["*.bin"])
    assert check.diffusers_component_problems(index, files, kept, None) == []
    kept = _kept(check, files, ["*-00002-of-00002.*"])
    assert check.diffusers_component_problems(index, files, kept, None)


def test_diffusers_missing_model_index(catalog_download_check):
    check = catalog_download_check
    kept = _kept(check, SDXL_FILES, ["model_index.json"])
    assert check.diffusers_component_problems(MODEL_INDEX, SDXL_FILES, kept, None) == ["model_index.json is not kept"]


def test_transformers_safetensors_kept(catalog_download_check):
    check = catalog_download_check
    files = _files("config.json", "model.safetensors", "pytorch_model.bin", "tf_model.h5")
    assert check.transformers_weight_problems(files, _kept(check, files, ["*.bin", "*.h5"])) == []


def test_transformers_safetensors_skipped(catalog_download_check):
    check = catalog_download_check
    files = _files("config.json", "model.safetensors", "pytorch_model.bin")
    assert check.transformers_weight_problems(files, _kept(check, files, ["model.safetensors"]))


def test_transformers_index_and_shards(catalog_download_check):
    check = catalog_download_check
    files = _files("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
                   "model-00002-of-00002.safetensors")
    assert check.transformers_weight_problems(files, files) == []
    kept = _kept(check, files, ["model-00002-of-00002.safetensors"])
    assert check.transformers_weight_problems(files, kept)
    kept = _kept(check, files, ["*.index.json"])
    assert check.transformers_weight_problems(files, kept)


def test_transformers_bin_only_repository(catalog_download_check):
    check = catalog_download_check
    files = _files("config.json", "pytorch_model.bin")
    assert check.transformers_weight_problems(files, files) == []
    assert check.transformers_weight_problems(files, _kept(check, files, ["*.bin"]))


def test_diffusers_sharded_component_needs_its_index(catalog_download_check):
    check = catalog_download_check
    files = _files(
        "model_index.json", "transformer/config.json",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    )
    index = {"transformer": ["diffusers", "Transformer"]}
    assert check.diffusers_component_problems(index, files, files, None) == []
    kept = _kept(check, files, ["*.index.json"])
    problems = check.diffusers_component_problems(index, files, kept, None)
    assert len(problems) == 1 and problems[0].startswith("transformer")


def test_diffusers_sharded_variant_index_names(catalog_download_check):
    check = catalog_download_check
    files = _files(
        "model_index.json", "unet/config.json",
        "unet/diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
        "unet/diffusion_pytorch_model.fp16-00002-of-00002.safetensors",
        "unet/diffusion_pytorch_model.safetensors.index.fp16.json",
    )
    index = {"unet": ["diffusers", "UNet"]}
    assert check.diffusers_component_problems(index, files, files, "fp16") == []
    kept = _kept(check, files, ["*.index.fp16.json"])
    assert check.diffusers_component_problems(index, files, kept, "fp16")


def test_skipped_component_check_is_flagged(catalog_download_check):
    from types import SimpleNamespace

    from hftool.core.models import ModelType

    check = catalog_download_check
    info = SimpleNamespace(
        repo_id="org/model", size_gb=1.0, ignore_patterns=[], model_type=ModelType.DIFFUSERS, load_defaults={})
    report = check.check_entry(info, _files("model_index.json"), None, 0.25, [], "text-to-image", "x")
    assert check.SKIPPED_COMPONENT_CHECK in report.problems
    assert "FLAG" in check._format_report(report)


def test_unknown_model_names_are_reported(catalog_download_check):
    check = catalog_download_check
    assert check.unknown_models(["sdxl", "nope"], {"sdxl"}) == ["nope"]
    assert check.unknown_models([], set()) == []
