"""Tests for the user-local custom model registry."""

import json

import pytest

from hftool.core import custom_models
from hftool.core.device import GPUInfo, GPUPlacement, GPUSelection
from hftool.core.executor import TaskRequest, preview_task
from hftool.core.hub import HubModel
from hftool.core.models import (
    MODEL_REGISTRY,
    find_model_by_repo_id,
    get_all_models,
    get_default_model_info,
    get_model_info,
    get_model_key,
    get_models_for_task,
)

REPO = "example-org/tiny-diffuser"


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    return tmp_path


def hub_model(repo_id=REPO, sha="abc123", vram=7.5, library="diffusers"):
    return HubModel(
        repo_id=repo_id, pipeline_tag="text-to-image", task="text-to-image", license="mit",
        size_gb=5.0, estimated_vram_gb=vram, fit="single_gpu", downloads=1, likes=1,
        gated=False, library=library, sha=sha,
    )


def test_add_then_lookup():
    info = custom_models.add_custom_model(hub_model(), "text-to-image")
    assert info.revision == "abc123"
    assert info.min_vram_gb == 7.5
    assert info.name == "tiny-diffuser"
    assert info.status == "experimental"
    assert REPO in get_models_for_task("text-to-image")
    assert get_model_info("text-to-image", REPO) is info
    assert get_model_key("text-to-image", REPO) == REPO
    assert find_model_by_repo_id(REPO)[0] == "text-to-image"
    assert REPO in get_all_models()["text-to-image"]
    assert REPO not in MODEL_REGISTRY["text-to-image"]
    assert custom_models.is_custom_model(REPO)


def test_objects_are_cached_until_file_changes():
    custom_models.add_custom_model(hub_model(), "text-to-image")
    assert custom_models.load_custom_models() is custom_models.load_custom_models()
    first = get_model_info("text-to-image", REPO)
    assert get_model_info("text-to-image", REPO) is first


def test_catalog_default_still_wins():
    custom_models.add_custom_model(hub_model(), "text-to-image")
    assert not get_default_model_info("text-to-image").repo_id == REPO


def test_catalog_collision_refused():
    catalog_repo = next(iter(MODEL_REGISTRY["text-to-image"].values())).repo_id
    with pytest.raises(ValueError, match="catalog"):
        custom_models.add_custom_model(hub_model(repo_id=catalog_repo), "text-to-image")


def test_unknown_task_and_missing_sha_refused():
    with pytest.raises(ValueError):
        custom_models.add_custom_model(hub_model(), "no-such-task")
    with pytest.raises(ValueError, match="sha"):
        custom_models.add_custom_model(hub_model(sha=None), "text-to-image")


def test_malformed_json_tolerated(config_dir, capsys):
    (config_dir / "custom-models.json").write_text("{not json")
    assert custom_models.load_custom_models() == {}
    assert "malformed" in capsys.readouterr().err
    assert REPO not in get_models_for_task("text-to-image")


def test_remove_and_set_revision():
    custom_models.add_custom_model(hub_model(), "text-to-image")
    custom_models.set_custom_model_revision(REPO, "def456")
    assert get_model_info("text-to-image", REPO).revision == "def456"
    assert custom_models.remove_custom_model(REPO) is True
    assert custom_models.remove_custom_model(REPO) is False
    assert not custom_models.is_custom_model(REPO)
    with pytest.raises(ValueError):
        get_model_info("text-to-image", REPO)


def test_preview_uses_stored_vram_for_placement(monkeypatch):
    custom_models.add_custom_model(hub_model(vram=11.0), "text-to-image")
    gpu = GPUInfo(index=0, name="Fake GPU", vram_gb=24.0, pci_bus=None, has_display=False,
                  render_device=None, is_rocm=True, free_vram_gb=24.0)
    seen = []

    def fake_plan(required_vram_gb=None, **kwargs):
        seen.append(required_vram_gb)
        selection = GPUSelection(gpu=gpu, adequate=True, required_vram_gb=required_vram_gb,
                                 safety_reserve_gb=1.0, reason="test")
        return GPUPlacement(mode="single", selection=selection)

    monkeypatch.setattr("hftool.core.device.plan_gpu_placement", fake_plan)
    preview = preview_task(TaskRequest(task_name="text-to-image", model=REPO))
    assert preview.min_vram_gb == 11.0
    assert seen == [11.0]


def test_min_size_floor_comes_from_runtime_setting(monkeypatch):
    monkeypatch.setenv("HFTOOL_CUSTOM_MODELS_MIN_SIZE_GB", "0.5")
    info = custom_models._to_model_info(REPO, {"size_gb": 0.01, "library": "diffusers"})
    assert info.size_gb == 0.5
    monkeypatch.delenv("HFTOOL_CUSTOM_MODELS_MIN_SIZE_GB")
    assert custom_models._to_model_info(REPO, {"size_gb": 0.01}).size_gb == 0.1


def test_tiny_vram_estimate_is_rounded_with_floor(config_dir):
    info = custom_models.add_custom_model(hub_model(vram=0.00529073), "text-to-image")
    stored = json.loads(custom_models.get_custom_models_path().read_text())
    assert stored["models"][REPO]["min_vram_gb"] == 0.1
    assert info.min_vram_gb == 0.1
    assert f"{info.min_vram_gb:g}+ GB" == "0.1+ GB"


def test_vram_estimate_rounds_to_one_decimal_and_none_stays_none():
    assert custom_models.add_custom_model(hub_model(vram=5.26), "text-to-image").min_vram_gb == 5.3
    other = hub_model(repo_id="example-org/other", vram=None)
    assert custom_models.add_custom_model(other, "text-to-image").min_vram_gb is None


def test_hand_written_unrounded_vram_loads_rounded(config_dir):
    document = {"version": 1, "models": {REPO: {"task": "text-to-image", "min_vram_gb": 0.00529073}}}
    (config_dir / "custom-models.json").write_text(json.dumps(document))
    assert get_model_info("text-to-image", REPO).min_vram_gb == 0.1
