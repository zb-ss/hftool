"""Tests for user-config persistence (HFTOOL_CONFIG, writer, runtime settings)."""

import pytest

pytest.importorskip("tomlkit")

from hftool.core.config import (
    Config,
    get_config_dir,
    get_runtime_setting,
    get_user_config_path,
    save_user_config,
)
from hftool.core.download import get_models_dir


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    for var in ("HFTOOL_MODELS_DIR", "HFTOOL_GPU_SELECTION_SAFETY_RESERVE_GB"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Config.reset()
    yield tmp_path
    Config.reset()


def test_config_dir_honours_env(tmp_path):
    assert get_config_dir() == tmp_path
    assert get_user_config_path() == tmp_path / "config.toml"


def test_config_dir_default(monkeypatch):
    monkeypatch.setenv("HFTOOL_CONFIG", "")
    assert get_config_dir().name == ".hftool"


def test_save_then_reload(tmp_path):
    path = save_user_config("defaults", {"device": "cpu", "auto_download": True})
    assert path == tmp_path / "config.toml"
    assert Config.get().get_value("device", env_var="HFTOOL_TEST_UNSET") == "cpu"
    assert Config.get().get_value("auto_download", env_var="HFTOOL_TEST_UNSET") is True


def test_save_preserves_comments_and_sections(tmp_path):
    (tmp_path / "config.toml").write_text(
        '# my note\n[aliases]\nfoo = "bar/baz"  # keep\n\n[defaults]\ndtype = "float16"\n'
    )
    save_user_config("defaults", {"device": "cpu"})
    text = (tmp_path / "config.toml").read_text()
    assert "# my note" in text
    assert "# keep" in text
    assert 'foo = "bar/baz"' in text
    assert 'dtype = "float16"' in text
    assert 'device = "cpu"' in text


def test_none_removes_key(tmp_path):
    save_user_config("defaults", {"device": "cpu", "dtype": "float16"})
    save_user_config("defaults", {"device": None})
    text = (tmp_path / "config.toml").read_text()
    assert "device" not in text
    assert "dtype" in text


@pytest.mark.parametrize("section,key", [("bad name", "k"), ("", "k"), ("ok", "bad.key"), ("a]", "k")])
def test_invalid_names_raise(section, key):
    with pytest.raises(ValueError):
        save_user_config(section, {key: 1})


def test_unparsable_file_not_overwritten(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("this is = = not toml")
    with pytest.raises(Exception):
        save_user_config("defaults", {"device": "cpu"})
    assert cfg.read_text() == "this is = = not toml"


def test_models_dir_priority(tmp_path, monkeypatch):
    assert get_models_dir().name == "models"
    from_config = tmp_path / "cfg-models"
    save_user_config("defaults", {"models_dir": str(from_config)})
    assert get_models_dir() == from_config.resolve()
    from_env = tmp_path / "env-models"
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(from_env))
    assert get_models_dir() == from_env.resolve()


def test_runtime_setting_priority(monkeypatch):
    from hftool.core.models import get_catalog_runtime_config

    catalog_value = get_catalog_runtime_config("gpu_selection")["safety_reserve_gb"]
    assert get_runtime_setting("gpu_selection", "safety_reserve_gb") == catalog_value

    save_user_config("gpu_selection", {"safety_reserve_gb": 7.5})
    assert get_runtime_setting("gpu_selection", "safety_reserve_gb") == 7.5

    monkeypatch.setenv("HFTOOL_GPU_SELECTION_SAFETY_RESERVE_GB", "9")
    assert get_runtime_setting("gpu_selection", "safety_reserve_gb") == 9


def test_guard_thresholds_ignore_project_config(tmp_path, monkeypatch):
    from hftool.core.video_placement import offload_memory_policy, shard_working_reserve_gb

    project = tmp_path / "project"
    (project / ".hftool").mkdir(parents=True)
    (project / ".hftool" / "config.toml").write_text(
        "[offload_memory]\nmax_swap_spill_gb = 9999\nmin_available_after_load_gb = 0\n"
        "[video_placement]\nshard_working_reserve_gb = 0\n"
    )
    monkeypatch.chdir(project)
    Config.reset()
    assert offload_memory_policy().max_swap_spill_gb == pytest.approx(4.0)
    assert offload_memory_policy().min_available_after_load_gb == pytest.approx(8.0)
    assert shard_working_reserve_gb() == pytest.approx(4.0)
    save_user_config("offload_memory", {"max_swap_spill_gb": 2.0})
    assert offload_memory_policy().max_swap_spill_gb == pytest.approx(2.0)
