"""Tests for installed-model revision tracking and update checks."""

import sys
import types
from types import SimpleNamespace

import pytest

from hftool.core import download, updates
from hftool.core.custom_models import add_custom_model, get_custom_models_path, load_custom_models
from hftool.core.hub import HubModel
from hftool.core.models import ModelInfo, ModelType

TASK = "text-to-image"
OLD, NEW = "a" * 40, "b" * 40


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "cfg"))
    return tmp_path


class FakeApi:
    def __init__(self, shas=None, fail=()):
        self.shas = shas or {}
        self.fail = set(fail)

    def model_info(self, repo_id):
        if repo_id in self.fail:
            raise RuntimeError("hub unreachable")
        return SimpleNamespace(sha=self.shas[repo_id])


def install(repo_id, revision=None):
    path = download.get_model_path(repo_id)
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    if revision:
        (path / download._REVISION_MARKER).write_text(f"{revision}\n")


def catalog(monkeypatch, revision):
    info = ModelInfo(repo_id="org/pinned", name="Pinned", model_type=ModelType.DIFFUSERS,
                     size_gb=1.0, revision=revision, ignore_patterns=["*.bin"])
    monkeypatch.setattr(updates, "get_all_models", lambda: {TASK: {"pinned": info}})
    return info


def only(statuses):
    assert len(statuses) == 1
    return statuses[0]


def test_pinned_current(monkeypatch):
    catalog(monkeypatch, OLD)
    install("org/pinned", OLD)
    s = only(updates.check_model_updates(FakeApi({"org/pinned": NEW})))
    assert (s.state, s.pinned, s.target_revision, s.upstream_revision) == ("current", True, OLD, NEW)


def test_pinned_behind(monkeypatch):
    catalog(monkeypatch, NEW)
    install("org/pinned", OLD)
    s = only(updates.check_model_updates(FakeApi({"org/pinned": NEW})))
    assert (s.state, s.target_revision, s.installed_revision) == ("update_available", NEW, OLD)


def test_unpinned_current(monkeypatch):
    catalog(monkeypatch, None)
    install("org/pinned", NEW)
    s = only(updates.check_model_updates(FakeApi({"org/pinned": NEW})))
    assert (s.state, s.pinned, s.target_revision) == ("current", False, NEW)


def test_unpinned_behind(monkeypatch):
    catalog(monkeypatch, None)
    install("org/pinned", OLD)
    s = only(updates.check_model_updates(FakeApi({"org/pinned": NEW})))
    assert (s.state, s.target_revision) == ("update_available", NEW)


def test_unknown_without_marker(monkeypatch):
    catalog(monkeypatch, None)
    install("org/pinned")
    s = only(updates.check_model_updates(FakeApi({"org/pinned": NEW})))
    assert (s.state, s.installed_revision) == ("unknown", None)


def test_api_error_continues(monkeypatch):
    catalog(monkeypatch, None)
    install("org/pinned", OLD)
    s = only(updates.check_model_updates(FakeApi(fail={"org/pinned"})))
    assert s.state == "error"
    assert "unreachable" in s.message


def _st(state, message=""):
    return updates.ModelUpdateStatus(TASK, "k", "org/x", None, None, None, state, False, message)


def test_summary_all_checks_failed(monkeypatch):
    catalog(monkeypatch, None)
    install("org/pinned", OLD)
    summary = updates.summarize_update_check(
        updates.check_model_updates(FakeApi(fail={"org/pinned"}))
    )
    assert summary.total > 0
    assert summary.errors == summary.total
    assert summary.severity == "error"
    assert "up to date" not in summary.message
    assert "hub unreachable" in summary.message


def test_summary_mixed():
    s = updates.summarize_update_check([_st("update_available"), _st("error", "x"), _st("current")])
    assert (s.updates, s.errors, s.severity) == (1, 1, "warning")
    assert s.message == "1 updates available; 1 models could not be checked"


def test_summary_updates_only():
    s = updates.summarize_update_check([_st("update_available"), _st("current")])
    assert (s.message, s.severity) == ("1 updates available", "information")


def test_summary_errors_with_current():
    s = updates.summarize_update_check([_st("error", "x"), _st("current")])
    assert (s.severity, s.message) == (
        "warning", "1 models could not be checked; the others are up to date")


def test_summary_all_current():
    s = updates.summarize_update_check([_st("current"), _st("unknown")])
    assert (s.message, s.severity) == ("All models are up to date", "information")


def test_summary_empty():
    s = updates.summarize_update_check([])
    assert (s.total, s.message, s.severity) == (0, "No downloaded models to check", "information")


def test_not_installed_is_skipped(monkeypatch):
    catalog(monkeypatch, OLD)
    assert updates.check_model_updates(FakeApi()) == []


def test_apply_downloads_target_revision(monkeypatch):
    catalog(monkeypatch, NEW)
    install("org/pinned", OLD)
    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return download.get_model_path(kwargs["repo_id"])

    monkeypatch.setattr(updates, "download_model_with_progress", fake_download)
    status = only(updates.check_model_updates(FakeApi({"org/pinned": NEW})))
    updates.apply_model_update(status)
    assert calls["revision"] == NEW
    assert calls["force"] is True
    assert calls["ignore_patterns"] == ["*.bin"]
    assert calls["size_gb"] == 1.0


def test_apply_updates_custom_revision(monkeypatch):
    repo = "org/custom"
    hub = HubModel(repo_id=repo, pipeline_tag=TASK, task=TASK, license="mit", size_gb=2.0,
                   estimated_vram_gb=4.0, fit="single_gpu", downloads=1, likes=1,
                   gated=False, library="diffusers", sha=OLD)
    add_custom_model(hub, TASK)
    install(repo, OLD)
    monkeypatch.setattr(updates, "download_model_with_progress",
                        lambda **kw: download.get_model_path(kw["repo_id"]))
    status = only(updates.check_model_updates(FakeApi({repo: NEW})))
    assert (status.state, status.pinned, status.target_revision) == ("update_available", False, NEW)
    updates.apply_model_update(status)
    assert load_custom_models()[TASK][repo].revision == NEW
    assert get_custom_models_path().exists()


def test_apply_requires_target():
    status = updates.ModelUpdateStatus(TASK, "k", "org/x", None, None, None, "error", False, "")
    with pytest.raises(ValueError):
        updates.apply_model_update(status)


def fake_hub(monkeypatch, snapshot, api_cls):
    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot
    module.HfApi = api_cls
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


def test_installed_revision_reads_marker():
    assert download.get_installed_revision("org/none") is None
    install("org/m", OLD)
    assert download.get_installed_revision("org/m") == OLD


def test_download_records_resolved_head(monkeypatch):
    seen = {}

    def snapshot(**kwargs):
        seen.update(kwargs)
        path = download.get_model_path(kwargs["repo_id"])
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}")
        return str(path)

    class Api:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id):
            return SimpleNamespace(sha=NEW)

    fake_hub(monkeypatch, snapshot, Api)
    path = download.download_model("org/m")
    assert seen["revision"] == NEW
    assert download.get_installed_revision("org/m") == NEW
    assert path.exists()


def test_download_survives_lookup_failure(monkeypatch):
    seen = {}

    def snapshot(**kwargs):
        seen.update(kwargs)
        path = download.get_model_path(kwargs["repo_id"])
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}")
        return str(path)

    class Api:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id):
            raise OSError("offline")

    fake_hub(monkeypatch, snapshot, Api)
    download.download_model("org/m")
    assert seen["revision"] is None
    assert download.get_installed_revision("org/m") is None


def test_download_given_revision_unchanged(monkeypatch):
    seen = {}

    def snapshot(**kwargs):
        seen.update(kwargs)
        path = download.get_model_path(kwargs["repo_id"])
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}")
        return str(path)

    class Api:
        def __init__(self, token=None):
            raise AssertionError("must not look up head when revision is given")

    fake_hub(monkeypatch, snapshot, Api)
    download.download_model("org/m", revision=OLD)
    assert seen["revision"] == OLD
    assert download.get_installed_revision("org/m") == OLD
