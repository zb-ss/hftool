"""Safer Hub installs: ignore patterns and the no-safetensors refusal (no network)."""

import asyncio
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Select, Switch

from hftool.core import custom_models
from hftool.core.hub import HubModel, get_hub_model, has_safetensors_weights, hub_ignore_patterns
from hftool.tui.app import HFToolApp
from hftool.tui.screens.find import InstallModelScreen

REPO = "example-org/pickle-only"


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    return tmp_path


def _model(has_safetensors, repo_id=REPO):
    return HubModel(
        repo_id=repo_id, pipeline_tag="text-to-image", task="text-to-image", license="mit",
        size_gb=2.0, estimated_vram_gb=3.0, fit="single_gpu", downloads=1, likes=1,
        gated=False, library="diffusers", sha="abc123", has_safetensors=has_safetensors,
    )


def test_has_safetensors_weights():
    assert has_safetensors_weights(["config.json", "unet/model.SAFETENSORS"])
    assert not has_safetensors_weights(["pytorch_model.bin", "config.json"])


def test_ignore_patterns_skip_alternative_formats_and_pickle_when_safetensors_exist():
    patterns = hub_ignore_patterns(True)
    assert "*.onnx" in patterns and "*.msgpack" in patterns
    assert "*.bin" in patterns and "*.ckpt" in patterns


def test_pickle_kept_only_with_explicit_override_and_no_safetensors():
    assert "*.bin" not in hub_ignore_patterns(False, allow_pickle=True)
    assert "*.bin" in hub_ignore_patterns(False, allow_pickle=False)
    assert "*.onnx" in hub_ignore_patterns(False, allow_pickle=True)


def test_get_hub_model_detects_safetensors():
    def info(names):
        return SimpleNamespace(
            id=REPO, pipeline_tag="text-to-image", tags=[], downloads=0, likes=0, gated=False,
            library_name=None, sha="abc", safetensors=None,
            siblings=[SimpleNamespace(rfilename=n, size=10) for n in names],
        )

    class Api:
        def __init__(self, names):
            self.names = names

        def model_info(self, repo_id, files_metadata=True):
            return info(self.names)

    assert get_hub_model(REPO, api=Api(["a.safetensors"]), gpus=[]).has_safetensors is True
    assert get_hub_model(REPO, api=Api(["a.bin"]), gpus=[]).has_safetensors is False


def test_add_refuses_repo_without_safetensors_by_default():
    with pytest.raises(ValueError, match="safetensors"):
        custom_models.add_custom_model(_model(False), "text-to-image")
    assert not custom_models.is_custom_model(REPO)


def test_add_allows_unknown_or_safetensors_repos():
    assert custom_models.add_custom_model(_model(True), "text-to-image").ignore_patterns
    custom_models.add_custom_model(_model(None, "example-org/unknown"), "text-to-image")


def test_override_keeps_pickle_weights_downloadable():
    info = custom_models.add_custom_model(_model(False), "text-to-image", allow_pickle=True)
    assert "*.bin" not in info.ignore_patterns
    assert "*.onnx" in info.ignore_patterns


def test_install_dialog_blocks_until_override():
    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(140, 45)) as pilot:
            results = []
            app.push_screen(InstallModelScreen(_model(False)), results.append)
            await pilot.pause()
            screen = app.screen
            assert screen.query_one("#install-task", Select).value == "text-to-image"
            confirm = screen.query_one("#install-confirm", Button)
            assert confirm.disabled
            screen.query_one("#install-allow-pickle", Switch).value = True
            await pilot.pause()
            assert not confirm.disabled
            confirm.press()
            await pilot.pause()
            assert results == [("text-to-image", True)]

    asyncio.run(_t())


def test_install_dialog_has_no_override_for_safetensors_repo():
    async def _t():
        app = HFToolApp()
        async with app.run_test(size=(140, 45)) as pilot:
            app.push_screen(InstallModelScreen(_model(True)), lambda r: None)
            await pilot.pause()
            assert not app.screen.query("#install-allow-pickle")
            assert not app.screen.query_one("#install-confirm", Button).disabled

    asyncio.run(_t())
