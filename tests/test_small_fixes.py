"""Re-exec bootstrap safe-path, planner marker forwarding, warn-once and user-only auto_download."""

import importlib
import subprocess
import sys

from hftool.core import download
from hftool.utils.docker import collect_explicit_placement_env

cli_main = importlib.import_module("hftool.cli.main")


def _run_bootstrap_prefix(tmp_path, path_zero: str, extra_env=None, marker=None):
    code = cli_main._REEXEC_BOOTSTRAP.split("sys.argv[0]")[0] + "print(sys.path[0])"
    env = {"PATH": "", **(extra_env or {})}
    return subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path[:0] = [{path_zero!r}, {marker or 'x'!r}]; {code}"],
        env=env, capture_output=True, text=True, cwd=tmp_path,
    )


def test_bootstrap_drops_an_empty_first_entry(tmp_path):
    result = _run_bootstrap_prefix(tmp_path, "", marker="marker")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "marker"


def test_bootstrap_drops_the_working_directory_entry(tmp_path):
    result = _run_bootstrap_prefix(tmp_path, str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() != str(tmp_path)


def test_bootstrap_keeps_a_real_first_entry(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    result = _run_bootstrap_prefix(tmp_path, str(real))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(real)


def test_planner_marked_multi_gpu_is_not_forwarded_as_the_users():
    forwarded = collect_explicit_placement_env({"HFTOOL_MULTI_GPU": "1", "HFTOOL_PLANNED_MULTI_GPU": "1"})
    assert "HFTOOL_MULTI_GPU" not in forwarded


def test_user_multi_gpu_without_marker_is_forwarded():
    assert collect_explicit_placement_env({"HFTOOL_MULTI_GPU": "1"}) == {"HFTOOL_MULTI_GPU": "1"}


def test_project_models_dir_warning_prints_once(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    (project / ".hftool").mkdir(parents=True)
    (project / ".hftool" / "config.toml").write_text('[defaults]\nmodels_dir = "/somewhere/else"\n')
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HFTOOL_MODELS_DIR", raising=False)
    monkeypatch.setattr(download, "_warned_project_models_dir", False)
    from hftool.core.config import Config

    Config.reset()
    try:
        download.get_models_dir()
        download.get_models_dir()
        assert capsys.readouterr().err.count("ignoring models_dir") == 1
    finally:
        Config.reset()


def test_project_config_cannot_enable_auto_download(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".hftool").mkdir(parents=True)
    (project / ".hftool" / "config.toml").write_text("[defaults]\nauto_download = true\n")
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HFTOOL_AUTO_DOWNLOAD", raising=False)
    from hftool.core.config import Config

    Config.reset()
    try:
        assert download._configured_auto_download(False) is False
        monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", "1")
        assert download._configured_auto_download(False) is True
    finally:
        Config.reset()
