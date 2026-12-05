"""Hub search tests with a fake API and injected GPU lists (no network)."""

from types import SimpleNamespace

import pytest

from hftool.core.device import GPUInfo
from hftool.core.hub import (
    classify_fit,
    estimate_vram_gb,
    get_hub_model,
    hub_tags_for_task,
    infer_task,
    search_hub,
)
from hftool.utils.errors import HFToolError

GIB = 1024 ** 3


def _gpu(index, vram=24.0, display=False):
    return GPUInfo(
        index=index, name=f"GPU {index}", vram_gb=vram, pci_bus=f"0000:0{index}:00.0",
        has_display=display, render_device=f"/dev/dri/renderD{128 + index}",
        is_rocm=True, free_vram_gb=vram,
    )


GPUS = [_gpu(0, display=True), _gpu(1)]


def _item(repo, tag="text-to-image", downloads=1, used_gib=None, params=None, lic="mit"):
    safetensors = SimpleNamespace(parameters=params, total=sum(params.values())) if params else None
    return SimpleNamespace(
        id=repo, pipeline_tag=tag, tags=[f"license:{lic}", "x"] if lic else ["x"],
        downloads=downloads, likes=2, gated=False, library_name="diffusers", sha="abc",
        used_storage=None if used_gib is None else int(used_gib * GIB), safetensors=safetensors,
    )


class FakeApi:
    def __init__(self, by_tag=None, error=None, info=None):
        self.by_tag = by_tag or {}
        self.error = error
        self.info = info
        self.calls = []

    def list_models(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return iter(self.by_tag.get(kwargs.get("pipeline_tag"), []))

    def model_info(self, repo_id, **kwargs):
        if self.error:
            raise self.error
        return self.info


def test_infer_task_and_aliases():
    assert infer_task("image-text-to-text") == "vision-language"
    assert infer_task("text-to-audio") == "text-to-speech"
    assert infer_task("text-to-image") == "text-to-image"
    assert infer_task("unknown-tag") is None
    assert infer_task(None) is None


def test_hub_tags_for_task():
    assert hub_tags_for_task("vision-language") == ["image-text-to-text"]
    assert set(hub_tags_for_task("text-to-speech")) == {"text-to-audio", "text-to-speech"}
    assert hub_tags_for_task("text-to-image") == ["text-to-image"]


def test_classify_fit_follows_placement_policy():
    assert classify_fit(None, GPUS) == "unknown"
    assert classify_fit(10.0, GPUS) == "single_gpu"
    assert classify_fit(40.0, GPUS) == "multi_gpu"
    assert classify_fit(500.0, GPUS) == "cpu_offload"
    assert classify_fit(1.0, []) == "no_gpu"


def test_search_passes_filters_and_computes_fields():
    api = FakeApi({
        "text-to-image": [_item("a/small", downloads=5, used_gib=5), _item("b/big", downloads=9, used_gib=100)]
    })
    results = search_hub("cat", task="text-to-image", license="mit", limit=10, api=api, gpus=GPUS)
    call = api.calls[0]
    assert call["filter"] == "license:mit"
    assert call["pipeline_tag"] == "text-to-image"
    assert call["search"] == "cat"
    assert call["sort"] == "downloads"
    assert "usedStorage" in call["expand"]
    assert [m.repo_id for m in results] == ["b/big", "a/small"]
    small = results[1]
    assert small.size_gb == pytest.approx(5.0)
    assert small.estimated_vram_gb == pytest.approx(estimate_vram_gb(5.0))
    assert small.fit == "single_gpu"
    assert small.license == "mit" and small.sha == "abc" and small.task == "text-to-image"
    assert results[0].fit == "cpu_offload"


def test_search_merges_tags_and_dedupes():
    shared = _item("a/tts", tag="text-to-speech", downloads=3, used_gib=1)
    api = FakeApi({"text-to-audio": [_item("a/tts", tag="text-to-audio", downloads=3, used_gib=1)],
                   "text-to-speech": [shared, _item("b/tts", tag="text-to-speech", downloads=7, used_gib=1)]})
    results = search_hub(task="text-to-speech", api=api, gpus=GPUS)
    assert len(api.calls) == 2
    assert [m.repo_id for m in results] == ["b/tts", "a/tts"]
    assert "filter" not in api.calls[0] and api.calls[0]["search"] is None


def test_size_from_safetensors_when_no_used_storage():
    api = FakeApi({None: [_item("a/m", params={"BF16": GIB // 2})]})
    (model,) = search_hub(api=api, gpus=GPUS)
    assert model.size_gb == pytest.approx(1.0)
    assert "pipeline_tag" not in api.calls[0]


def test_max_size_and_fits_filters():
    api = FakeApi({None: [
        _item("a/small", downloads=4, used_gib=5),
        _item("a/huge", downloads=3, used_gib=500),
        _item("a/unknown", downloads=2),
    ]})
    assert [m.repo_id for m in search_hub(api=api, gpus=GPUS, max_size_gb=10)] == ["a/small"]
    assert [m.repo_id for m in search_hub(api=api, gpus=GPUS, fits_vram_only=True)] == ["a/small"]
    unfiltered = search_hub(api=api, gpus=GPUS)
    assert {m.repo_id: m.fit for m in unfiltered}["a/unknown"] == "unknown"


def test_hub_errors_become_hftool_error():
    with pytest.raises(HFToolError) as exc:
        search_hub(api=FakeApi(error=ConnectionError("down")), gpus=GPUS)
    assert "Could not reach the Hugging Face Hub" in str(exc.value)
    with pytest.raises(HFToolError):
        get_hub_model("a/b", api=FakeApi(error=ConnectionError("down")), gpus=GPUS)


def test_get_hub_model_sums_files():
    info = _item("a/model", used_gib=None)
    info.siblings = [SimpleNamespace(rfilename="x", size=2 * GIB), SimpleNamespace(rfilename="y", size=None),
                     SimpleNamespace(rfilename="z", size=3 * GIB)]
    model = get_hub_model("a/model", api=FakeApi(info=info), gpus=GPUS)
    assert model.size_gb == pytest.approx(5.0)
    assert model.sha == "abc"
    assert model.repo_id == "a/model"


@pytest.mark.parametrize("repo", ["nope", "../x/y", "a/../b", "-a/b", "a/b/c", ""])
def test_get_hub_model_rejects_invalid_repo(repo):
    with pytest.raises(ValueError):
        get_hub_model(repo, api=FakeApi(), gpus=GPUS)
