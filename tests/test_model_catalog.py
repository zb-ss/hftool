"""Regression coverage for the packaged, versioned model catalog."""

from importlib import resources

import pytest

# A missing class makes the loader fall back to the repository's default pipeline, which may be
# text-to-image and silently ignore the input image.
IMAGE_CONDITIONED_PIPELINES = frozenset(
    {"StableDiffusionXLImg2ImgPipeline", "QwenImageEditPlusPipeline", "Flux2KleinPipeline"}
)


def test_packaged_catalog_contains_verified_image_profiles():
    from hftool.core.models import get_model_info

    flux = get_model_info("text-to-image", "flux2-klein-4b")
    sana = get_model_info("text-to-image", "sana-sprint-1.6b")
    lightning = get_model_info("text-to-image", "qwen-image-2512-lightning")

    assert flux.pipeline_class == "Flux2KleinPipeline"
    assert flux.license == "Apache-2.0"
    assert sana.pipeline_class == "SanaSprintPipeline"
    assert sana.inference_defaults["num_inference_steps"] == 2
    assert lightning.adapter is not None
    assert lightning.adapter.repo_id == "lightx2v/Qwen-Image-2512-Lightning"
    assert lightning.adapter.weight_name == (
        "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"
    )


def test_packaged_catalog_is_an_installable_resource():
    catalog = resources.files("hftool.catalog").joinpath("models-v1.toml")
    assert catalog.is_file()
    assert "version = 1" in catalog.read_text(encoding="utf-8")


def test_historical_flux2_alias_keeps_9b_semantics():
    from hftool.core.models import get_model_info, get_model_key

    assert get_model_key("image-to-image", "flux2-klein") == "flux2-klein-9b"
    assert get_model_info("image-to-image", "flux2-klein").repo_id.endswith(
        "FLUX.2-klein-9B"
    )
    assert get_model_info("image-to-image", "flux2-klein").gated is True
    assert get_model_info("image-to-image", "flux2-klein").commercial_use is False


@pytest.mark.parametrize(
    "body, error_match",
    [
        ("[tasks.x.models.y]\nrepo_id='a/b'\n", "missing.*catalog"),
        (
            """
[catalog]
version = 1
[tasks.x.models.y]
repo_id = "a/b"
name = "Y"
model_type = "diffusers"
size_gb = 1
description = ""
status = "retired"
""",
            "unknown status",
        ),
        (
            """
[catalog]
version = 1
[tasks.x.models.one]
repo_id = "a/one"
name = "One"
model_type = "diffusers"
size_gb = 1
description = ""
aliases = ["same"]
[tasks.x.models.two]
repo_id = "a/two"
name = "Two"
model_type = "diffusers"
size_gb = 1
description = ""
aliases = ["same"]
""",
            "alias.*conflicts",
        ),
    ],
)
def test_malformed_catalogs_fail_with_actionable_errors(tmp_path, body, error_match):
    from hftool.core.models import CatalogError, read_model_catalog

    path = tmp_path / "models.toml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(CatalogError, match=error_match):
        read_model_catalog(path)


def test_runtime_gpu_policy_is_catalog_driven():
    from hftool.core.models import get_catalog_runtime_config

    policy = get_catalog_runtime_config("gpu_selection")
    assert policy == {
        "safety_reserve_gb": 2.0,
        "display_penalty_gb": 4.0,
        "integrated_max_vram_gb": 2.0,
    }


def test_curated_profiles_pin_base_and_adapter_revisions():
    from hftool.core.models import get_model_info

    profile = get_model_info("text-to-image", "qwen-image-2512-lightning")
    assert len(profile.revision or "") == 40
    assert profile.adapter is not None
    assert len(profile.adapter.revision or "") == 40


def test_download_status_rejects_a_stale_pinned_revision(tmp_path, monkeypatch):
    from hftool.core.download import get_download_status, get_model_path

    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path))
    model_path = get_model_path("example/model")
    model_path.mkdir(parents=True)
    (model_path / "model_index.json").write_text("{}", encoding="utf-8")
    (model_path / ".hftool-revision").write_text("old\n", encoding="utf-8")

    assert get_download_status("example/model", "new") == "partial"
    assert get_download_status("example/model", "old") == "downloaded"


def test_every_image_to_image_entry_declares_an_image_conditioned_pipeline():
    """Every image-to-image entry must name a pipeline that consumes the input image."""
    from hftool.core.models import MODEL_REGISTRY

    entries = MODEL_REGISTRY["image-to-image"]
    assert entries
    for name, info in entries.items():
        assert info.pipeline_class is not None and info.pipeline_class in IMAGE_CONDITIONED_PIPELINES, (
            f"image-to-image model {name!r} must set an image-conditioned pipeline_class, "
            f"got {info.pipeline_class!r}. A new class whose call accepts `image` must also be added to "
            "IMAGE_CONDITIONED_PIPELINES in this file."
        )


def test_sdxl_image_to_image_entries_use_the_img2img_pipeline():
    from hftool.core.models import get_model_info

    assert get_model_info("image-to-image", "sdxl").pipeline_class == "StableDiffusionXLImg2ImgPipeline"
    assert get_model_info("image-to-image", "sdxl-refiner").pipeline_class == "StableDiffusionXLImg2ImgPipeline"
    assert get_model_info("image-to-image", "sdxl").inference_defaults["strength"] == 0.7
    assert get_model_info("text-to-image", "sdxl").pipeline_class == "StableDiffusionXLPipeline"


def test_image_to_image_pipeline_classes_accept_an_image():
    """With diffusers installed, each declared class must take `image` (and `strength` when defaulted).

    CI installs no diffusers, so this runs only where diffusers and its pipelines import.
    """
    diffusers = pytest.importorskip("diffusers")
    import inspect

    from hftool.core.models import MODEL_REGISTRY

    checked = 0
    for name, info in MODEL_REGISTRY["image-to-image"].items():
        try:
            pipeline_cls = getattr(diffusers, info.pipeline_class, None)
        except (ImportError, RuntimeError):  # optional backend missing or incompatible
            pipeline_cls = None
        # diffusers exports placeholder classes (with `_backends`) when torch or transformers is unavailable.
        if pipeline_cls is None or hasattr(pipeline_cls, "_backends"):
            continue
        parameters = inspect.signature(pipeline_cls.__call__).parameters
        assert "image" in parameters, (
            f"image-to-image model {name!r}: {info.pipeline_class} does not accept an `image` argument"
        )
        if "strength" in info.inference_defaults:
            assert "strength" in parameters, (
                f"image-to-image model {name!r}: {info.pipeline_class} does not accept `strength`"
            )
        checked += 1
    if not checked:
        pytest.skip("no image-to-image pipeline class available in the installed diffusers")


def test_entries_sharing_a_repository_agree_on_what_is_downloaded():
    """Entries with one repo_id download into one folder, so they must describe the same download."""
    from hftool.core.models import MODEL_REGISTRY

    groups = {}
    for task, models in MODEL_REGISTRY.items():
        for key, info in models.items():
            groups.setdefault(info.repo_id, []).append((task, key, info))

    for repo_id, entries in groups.items():
        described = {
            (tuple(sorted(info.ignore_patterns)), info.revision, info.load_defaults.get("variant"), info.size_gb)
            for _, _, info in entries
        }
        names = [f"{task}/{key}" for task, key, _ in entries]
        assert len(described) == 1, f"{repo_id} entries disagree: {names}"
