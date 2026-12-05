"""The ignored-dotenv warning: where it looks, and when it stays quiet."""

import importlib
import os

import pytest

DOTENV = "." + "env"
PLANTED_VAR = "HFTOOL_PLANTED_DOTENV_VAR"


@pytest.fixture
def cli_main():
    return importlib.import_module("hftool.cli.main")


@pytest.fixture
def sandbox(tmp_path, monkeypatch, cli_main):
    """A temporary HOME, an empty working directory and a fake checkout whose hftool/cli/main.py is the 'package'."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    checkout = tmp_path / "checkout"
    for folder in (home / ".hftool", work, checkout / "hftool" / "cli"):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)
    monkeypatch.setattr(cli_main, "__file__", str(checkout / "hftool" / "cli" / "main.py"))
    for name in ("HFTOOL_IN_DOCKER", "_HFTOOL_GPU_REEXEC", "_HFTOOL_COMPLETE", PLANTED_VAR):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["hftool"])
    return {"home": home, "work": work, "checkout": checkout}


def _plant(folder):
    path = folder / DOTENV
    path.write_text(f"{PLANTED_VAR}=loaded\n")
    return path


def test_checkout_root_file_is_reported_from_another_working_directory(sandbox, cli_main, capsys):
    root_file = _plant(sandbox["checkout"])
    cli_main._warn_ignored_project_env()
    err = capsys.readouterr().err
    assert err.count("ignoring") == 1
    assert str(root_file) in err
    assert "current directory" not in err


def test_same_file_as_cwd_and_checkout_root_is_listed_once(sandbox, cli_main, capsys, monkeypatch):
    shared = _plant(sandbox["checkout"])
    monkeypatch.chdir(sandbox["checkout"])
    cli_main._warn_ignored_project_env()
    err = capsys.readouterr().err
    assert err.count("ignoring") == 1
    assert err.count("current directory") == 1
    assert str(shared) not in err


def test_cwd_and_checkout_root_files_are_both_listed(sandbox, cli_main, capsys):
    root_file = _plant(sandbox["checkout"])
    _plant(sandbox["work"])
    cli_main._warn_ignored_project_env()
    err = capsys.readouterr().err
    assert err.count("ignoring") == 1
    assert "current directory" in err and str(root_file) in err


def test_no_warning_in_the_gpu_reexec_child(sandbox, cli_main, capsys, monkeypatch):
    _plant(sandbox["work"])
    monkeypatch.setenv("_HFTOOL_GPU_REEXEC", "1")
    cli_main._warn_ignored_project_env()
    assert capsys.readouterr().err == ""


def test_no_warning_during_shell_completion(sandbox, cli_main, capsys, monkeypatch):
    _plant(sandbox["work"])
    _plant(sandbox["checkout"])
    monkeypatch.setenv("_HFTOOL_COMPLETE", "bash_complete")
    cli_main._warn_ignored_project_env()
    assert capsys.readouterr().err == ""


def test_the_home_hftool_file_is_never_reported(sandbox, cli_main, capsys, monkeypatch):
    _plant(sandbox["home"] / ".hftool")
    monkeypatch.chdir(sandbox["home"] / ".hftool")
    cli_main._warn_ignored_project_env()
    assert capsys.readouterr().err == ""


def test_warning_never_reads_the_file_into_the_environment(sandbox, cli_main, capsys):
    _plant(sandbox["work"])
    _plant(sandbox["checkout"])
    cli_main._warn_ignored_project_env()
    assert "ignoring" in capsys.readouterr().err
    assert PLANTED_VAR not in os.environ
