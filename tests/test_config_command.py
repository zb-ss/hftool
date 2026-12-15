"""Tests for ``hftool config init|show|edit``."""

import os

import pytest
from click.testing import CliRunner

from hftool.cli.commands.config import config_command
from hftool.core.config import Config, tomllib
from hftool.core.config_tools import build_user_config_template


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("HFTOOL_") or name in ("VISUAL", "EDITOR"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "config"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    Config.reset()
    yield tmp_path / "config" / "config.toml"
    Config.reset()


@pytest.fixture
def config_path(isolated_env):
    return isolated_env


@pytest.fixture
def editor_calls(monkeypatch):
    calls = []

    def recorder(args, *a, **kw):
        calls.append(list(args))
        return 0

    monkeypatch.setattr("hftool.cli.commands.config.subprocess.call", recorder)
    return calls


def _run(*args):
    return CliRunner().invoke(config_command, list(args))


def test_init_writes_template(config_path):
    result = _run("init")
    assert result.exit_code == 0, result.output
    assert config_path.read_text() == build_user_config_template()


def test_init_refuses_existing(config_path):
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# marker\n")
    result = _run("init")
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert "--force" in result.output
    assert config_path.read_text() == "# marker\n"


def test_init_force_overwrites(config_path):
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# marker\n")
    result = _run("init", "--force")
    assert result.exit_code == 0, result.output
    assert config_path.read_text() == build_user_config_template()


def test_show_without_files(config_path):
    result = _run("show")
    assert result.exit_code == 0, result.output
    data = tomllib.loads(result.output)
    assert data["defaults"]["device"] == "auto"
    assert "not found" in result.output


def test_show_env_overrides_user_config(config_path, monkeypatch):
    config_path.parent.mkdir(parents=True)
    config_path.write_text('[defaults]\ndevice = "cpu"\n')
    monkeypatch.setenv("HFTOOL_DEVICE", "mps")
    result = _run("show")
    assert result.exit_code == 0, result.output
    assert tomllib.loads(result.output)["defaults"]["device"] == "mps"
    assert "env HFTOOL_DEVICE" in result.output


def test_edit_creates_file_and_runs_editor(config_path, monkeypatch, editor_calls):
    monkeypatch.setenv("EDITOR", "myeditor --wait")
    result = _run("edit")
    assert result.exit_code == 0, result.output
    assert config_path.exists()
    assert editor_calls == [["myeditor", "--wait", str(config_path)]]


def test_edit_prefers_visual(config_path, monkeypatch, editor_calls):
    monkeypatch.setenv("VISUAL", "first")
    monkeypatch.setenv("EDITOR", "second")
    result = _run("edit")
    assert result.exit_code == 0, result.output
    assert editor_calls == [["first", str(config_path)]]


def test_edit_without_editor(config_path, editor_calls):
    result = _run("edit")
    assert result.exit_code == 1
    assert "VISUAL" in result.output and "EDITOR" in result.output
    assert editor_calls == []


def test_edit_keeps_existing_file(config_path, monkeypatch, editor_calls):
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# marker\n")
    monkeypatch.setenv("EDITOR", "myeditor")
    result = _run("edit")
    assert result.exit_code == 0, result.output
    assert config_path.read_text() == "# marker\n"
    assert len(editor_calls) == 1


def test_edit_editor_failure(config_path, monkeypatch):
    monkeypatch.setenv("EDITOR", "myeditor")
    monkeypatch.setattr("hftool.cli.commands.config.subprocess.call", lambda *a, **kw: 3)
    result = _run("edit")
    assert result.exit_code == 1
    assert "status 3" in result.output


def _write_from_editor(monkeypatch, config_path, content):
    def fake_call(command, *args, **kwargs):
        config_path.write_text(content)
        return 0

    monkeypatch.setenv("EDITOR", "myeditor")
    monkeypatch.setattr("hftool.cli.commands.config.subprocess.call", fake_call)


@pytest.mark.skipif(tomllib is None, reason="no TOML parser available")
def test_edit_rejects_invalid_toml(config_path, monkeypatch):
    _write_from_editor(monkeypatch, config_path, "this is = = not toml")
    result = _run("edit")
    assert result.exit_code == 1
    assert "not valid TOML" in result.output


def test_edit_reports_file_that_is_not_utf8(config_path, monkeypatch):
    def fake_call(command, *args, **kwargs):
        config_path.write_bytes(b'a = "\xff"\n')
        return 0

    monkeypatch.setenv("EDITOR", "myeditor")
    monkeypatch.setattr("hftool.cli.commands.config.subprocess.call", fake_call)
    result = _run("edit")
    assert result.exit_code == 1
    assert "could not be read" in result.output
    assert "Traceback" not in result.output


def test_edit_reports_file_removed_by_editor(config_path, monkeypatch):
    def fake_call(command, *args, **kwargs):
        config_path.unlink()
        return 0

    monkeypatch.setenv("EDITOR", "myeditor")
    monkeypatch.setattr("hftool.cli.commands.config.subprocess.call", fake_call)
    result = _run("edit")
    assert result.exit_code == 1
    assert "could not be read" in result.output
    assert str(config_path) in result.output


def test_edit_accepts_valid_toml(config_path, monkeypatch):
    _write_from_editor(monkeypatch, config_path, 'models_dir = "/tmp/models"\n')
    result = _run("edit")
    assert result.exit_code == 0, result.output
    assert "Saved" in result.output


def test_group_is_registered():
    from hftool.cli.main import main

    result = CliRunner().invoke(main, ["config", "--help"])
    assert result.exit_code == 0, result.output
    for name in ("init", "show", "edit"):
        assert name in result.output
