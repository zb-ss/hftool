"""The CLI resolves -m to the catalog before a same-named local path, in the dry-run and the real run."""
from types import SimpleNamespace

from click.testing import CliRunner

from hftool.cli.commands import task as task_module
from hftool.core.models import get_model_info

NOTE = ("Note: 'chatterbox' is a catalog model, so the catalog entry is used. "
        "A local path with the same name exists; pass ./chatterbox to load it instead.")


def _invoke(tmp_path, model, *extra):
    args = ["-t", "text-to-speech", "-m", model, "-i", "hi", "-o", str(tmp_path / "out.wav"), *extra]
    return CliRunner().invoke(task_module.run_command, args, obj={})


def _dry_run(tmp_path, model):
    # A pinned device keeps the preview independent of the GPUs in the machine running the tests.
    return _invoke(tmp_path, model, "--dry-run", "-d", "cpu")


def test_catalog_key_in_empty_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = _dry_run(tmp_path, "chatterbox")
    assert result.exit_code == 0, result.output
    assert "Catalog Status: custom" not in result.output
    assert "Note:" not in result.output


def test_catalog_key_wins_over_same_named_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    empty = _dry_run(tmp_path, "chatterbox")
    (tmp_path / "chatterbox").mkdir()
    result = _dry_run(tmp_path, "chatterbox")
    assert result.exit_code == 0, result.output
    assert "Catalog Status: custom" not in result.output
    assert "Download Status: local" not in result.output
    assert NOTE in result.output
    assert result.output.replace(NOTE + "\n", "") == empty.output


def test_explicit_relative_path_is_local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "chatterbox").mkdir()
    result = _dry_run(tmp_path, "./chatterbox")
    assert result.exit_code == 0, result.output
    assert "Catalog Status: custom" in result.output
    assert "Download Status: local" in result.output
    assert "Note:" not in result.output


def test_unknown_name_is_a_hub_repo_id(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = _dry_run(tmp_path, "no-such-model-xyz")
    assert result.exit_code == 0, result.output
    assert "Catalog Status: custom" in result.output
    assert "Download Status: unknown" in result.output


def test_real_run_downloads_the_catalog_entry_despite_local_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "chatterbox").mkdir()
    monkeypatch.setattr("hftool.core.history.History.get", lambda: SimpleNamespace(add=lambda **kwargs: None))
    monkeypatch.setattr("hftool.cli.commands.setup.ensure_pytorch_ready", lambda: True)
    monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    calls = []

    def fake_ensure(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr("hftool.core.download.ensure_model_available", fake_ensure)
    _invoke(tmp_path, "chatterbox", "-d", "cpu")
    info = get_model_info("text-to-speech", "chatterbox")
    assert len(calls) == 1
    assert calls[0]["repo_id"] == info.repo_id
    assert calls[0]["revision"] == info.revision
    assert calls[0]["ignore_patterns"] == info.ignore_patterns
