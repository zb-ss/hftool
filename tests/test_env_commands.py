"""Tests for ``hftool env`` commands and the environment build lock."""

import json
import multiprocessing
import sys
import time

import pytest
from click.testing import CliRunner

from hftool.cli.commands.env import env_command
from hftool.core import environments as envs
from hftool.core.models import EnvironmentSpec


@pytest.fixture
def envs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "get_envs_dir", lambda: tmp_path / "envs")
    (tmp_path / "envs").mkdir()
    return tmp_path / "envs"


def _make(envs_dir, dirname, ready):
    path = envs_dir / dirname
    path.mkdir()
    (path / "data.bin").write_bytes(b"x" * 100)
    if ready:
        (path / envs.READY_MARKER).write_text(json.dumps({"spec_hash": ready if isinstance(ready, str) else "x"}))
    return path


def test_list_states(envs_dir, monkeypatch):
    monkeypatch.setattr(envs, "_current_spec_hash", lambda name: "good")
    _make(envs_dir, "demo-abcdef123456", "good")
    _make(envs_dir, "demo-000000000000", "old")
    _make(envs_dir, "demo-111111111111", False)
    states = {e["fingerprint"]: e["state"] for e in envs.list_environments()}
    assert states == {"abcdef123456": "ready", "000000000000": "stale", "111111111111": "incomplete"}


def test_unknown_catalog_name_is_stale(envs_dir, monkeypatch):
    monkeypatch.setattr(envs, "_current_spec_hash", lambda name: None)
    _make(envs_dir, "gone-abcdef123456", True)
    assert envs.list_environments()[0]["state"] == "stale"


def test_remove_only_stale_keeps_ready(envs_dir, monkeypatch):
    monkeypatch.setattr(envs, "_current_spec_hash", lambda name: "good")
    keep = _make(envs_dir, "demo-abcdef123456", "good")
    drop = _make(envs_dir, "demo-000000000000", "old")
    removed = envs.remove_environment("demo", only_stale=True)
    assert removed == [drop]
    assert keep.exists() and not drop.exists()


def test_cli_list_and_remove(envs_dir, monkeypatch):
    monkeypatch.setattr(envs, "_current_spec_hash", lambda name: None)
    path = _make(envs_dir, "demo-000000000000", True)
    runner = CliRunner()
    result = runner.invoke(env_command, ["list"])
    assert result.exit_code == 0 and "demo" in result.output and "stale" in result.output
    result = runner.invoke(env_command, ["remove", "demo"], input="n\n")
    assert "Cancelled" in result.output and path.exists()
    result = runner.invoke(env_command, ["remove", "demo", "-y"])
    assert result.exit_code == 0 and not path.exists()


def test_cli_remove_unknown(envs_dir):
    result = CliRunner().invoke(env_command, ["remove", "nothing", "-y"])
    assert "No matching environment" in result.output


def _spec(requirements=("pkg-a==1",)):
    return EnvironmentSpec(
        name="demo", description="test", requirements=list(requirements), torch_requirements=[],
        pip_index_url=None, source_url=None, source_subdir=None,
    )


def _as_interpreter(monkeypatch, executable, torch):
    monkeypatch.setattr(sys, "executable", executable)
    monkeypatch.setattr(envs, "_torch_version", lambda: torch)


@pytest.fixture
def built(envs_dir, monkeypatch):
    """A ready environment built by one interpreter, then listed by another."""
    holder = {"spec": _spec()}
    monkeypatch.setattr(envs, "get_environment_spec", lambda name: holder["spec"])
    _as_interpreter(monkeypatch, "/opt/builder/python", "2.9.1")
    path = envs.get_environment_path(holder["spec"])
    path.mkdir()
    envs._write_marker(path, holder["spec"], None)
    _as_interpreter(monkeypatch, "/usr/bin/lister-python", "2.4.0")
    return holder, path


def test_other_interpreter_lists_ready_and_keeps_it(built):
    holder, path = built
    assert envs.get_environment_path(holder["spec"]) != path
    assert [e["state"] for e in envs.list_environments()] == ["ready"]
    assert envs.remove_environment("demo", only_stale=True) == []
    assert path.exists()
    result = CliRunner().invoke(env_command, ["remove", "demo", "--stale", "-y"])
    assert "No matching environment" in result.output
    assert path.exists()


def test_spec_change_makes_environment_stale_and_removable(built):
    holder, path = built
    holder["spec"] = _spec(("pkg-a==2",))
    assert [e["state"] for e in envs.list_environments()] == ["stale"]
    result = CliRunner().invoke(env_command, ["remove", "demo", "--stale", "-y"])
    assert result.exit_code == 0 and not path.exists()


def test_marker_without_spec_hash_is_unknown_and_kept(built):
    holder, path = built
    (path / envs.READY_MARKER).write_text(json.dumps({"name": "demo", "src_path": None}))
    assert [e["state"] for e in envs.list_environments()] == ["unknown"]
    assert envs.remove_environment("demo", only_stale=True) == []
    assert path.exists()


def test_ensure_environment_upgrades_old_marker(envs_dir, monkeypatch):
    spec = _spec()
    monkeypatch.setattr(envs, "get_environment_spec", lambda name: spec)
    path = envs.get_environment_path(spec)
    path.mkdir()
    (path / envs.READY_MARKER).write_text(json.dumps({"name": "demo", "src_path": "/some/src"}))

    def _no_build(*args, **kwargs):
        raise AssertionError("must not rebuild")

    monkeypatch.setattr(envs, "_build_environment", _no_build)
    envs.ensure_environment("demo")
    marker = json.loads((path / envs.READY_MARKER).read_text())
    assert marker["spec_hash"] == envs.environment_spec_hash(spec)
    assert marker["src_path"] == "/some/src"
    assert [e["state"] for e in envs.list_environments()] == ["ready"]


def test_unreadable_marker_is_not_rewritten(envs_dir, monkeypatch):
    spec = _spec()
    monkeypatch.setattr(envs, "get_environment_spec", lambda name: spec)
    path = envs.get_environment_path(spec)
    path.mkdir()
    (path / envs.READY_MARKER).write_text("not json")
    envs.ensure_environment("demo")
    assert (path / envs.READY_MARKER).read_text() == "not json"


def test_fingerprint_is_interpreter_bound_but_spec_hash_is_not(monkeypatch):
    spec = _spec()
    _as_interpreter(monkeypatch, "/opt/builder/python", "2.9.1")
    first = (envs.environment_fingerprint(spec), envs.environment_spec_hash(spec))
    _as_interpreter(monkeypatch, "/usr/bin/lister-python", "2.4.0")
    second = (envs.environment_fingerprint(spec), envs.environment_spec_hash(spec))
    assert first[0] != second[0]
    assert first[1] == second[1]


def _hold_lock(directory, ready_event, release_after):
    envs.get_envs_dir = lambda: directory  # type: ignore[assignment]
    with envs.environment_lock("demo"):
        ready_event.set()
        time.sleep(release_after)


def test_lock_serialises_processes(envs_dir):
    if envs.fcntl is None:
        pytest.skip("advisory locking unavailable")
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Event()
    proc = ctx.Process(target=_hold_lock, args=(envs_dir, ready, 0.6))
    proc.start()
    assert ready.wait(5)
    start = time.monotonic()
    with envs.environment_lock("demo"):
        waited = time.monotonic() - start
    proc.join()
    assert waited >= 0.3
