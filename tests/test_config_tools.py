"""Tests for the helpers behind ``hftool config`` (template, effective settings, file states)."""

import datetime
import os
import re

import pytest

from hftool.core.config import Config, get_user_config_path, tomllib
from hftool.core.config_tools import (
    SETTING_SPECS,
    format_toml_key,
    format_toml_value,
    build_user_config_template,
    format_effective_config,
    get_config_file_states,
    get_effective_settings,
    get_setting_default,
    write_user_config_template,
)
from hftool.core.models import get_catalog_runtime_config
from hftool.utils.errors import HFToolError


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("HFTOOL_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "config"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    Config.reset()
    yield tmp_path
    Config.reset()


def _write_user(text):
    path = get_user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    Config.reset()


def _write_project(tmp_path, text):
    path = tmp_path / "work" / ".hftool" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    Config.reset()


def _rows():
    return {(r.section, r.key): r for r in get_effective_settings()}


def _uncommented_template():
    lines = [re.sub(r"^# ([a-z0-9_-]+ = .*)$", r"\1", line) for line in build_user_config_template().splitlines()]
    return tomllib.loads("\n".join(lines))


def test_template_parses_with_no_key_set():
    parsed = tomllib.loads(build_user_config_template())
    assert parsed
    assert all(value == {} for value in parsed.values())


def test_uncommented_template_matches_specs():
    parsed = _uncommented_template()
    for section in {spec.section for spec in SETTING_SPECS}:
        specs = [s for s in SETTING_SPECS if s.section == section]
        assert set(parsed[section]) == {s.key for s in specs}
        for spec in specs:
            default = get_setting_default(spec)
            expected = default if default is not None else spec.example
            assert parsed[section][spec.key] == expected


@pytest.mark.parametrize(
    "section",
    ["docker", "hub", "offload_memory", "video_placement", "download", "environment_runner", "custom_models", "tui"],
)
def test_specs_match_catalog_keys(section):
    catalog_keys = set(get_catalog_runtime_config(section))
    if section == "docker":
        catalog_keys = (catalog_keys - {"published_platforms"}) | {"image"}
    assert {s.key for s in SETTING_SPECS if s.section == section} == catalog_keys


def test_write_template_and_refuse_overwrite(tmp_path):
    path = write_user_config_template()
    assert path == tmp_path / "config" / "config.toml"
    assert path.read_text(encoding="utf-8") == build_user_config_template()
    path.write_text("# mine\n", encoding="utf-8")
    with pytest.raises(HFToolError):
        write_user_config_template()
    assert path.read_text(encoding="utf-8") == "# mine\n"
    write_user_config_template(force=True)
    assert path.read_text(encoding="utf-8") == build_user_config_template()


def test_priority_chain(tmp_path, monkeypatch):
    row = _rows()[("defaults", "device")]
    assert (row.value, row.source) == ("auto", "default")

    _write_user('[defaults]\ndevice = "cpu"\n')
    row = _rows()[("defaults", "device")]
    assert (row.value, row.source) == ("cpu", "user config")

    _write_project(tmp_path, '[defaults]\ndevice = "cuda"\n')
    row = _rows()[("defaults", "device")]
    assert (row.value, row.source) == ("cuda", "project config")

    monkeypatch.setenv("HFTOOL_DEVICE", "mps")
    Config.reset()
    row = _rows()[("defaults", "device")]
    assert (row.value, row.source) == ("mps", "env HFTOOL_DEVICE")


def test_runtime_env_override(monkeypatch):
    monkeypatch.setenv("HFTOOL_HUB_SEARCH_LIMIT", "50")
    Config.reset()
    row = _rows()[("hub", "search_limit")]
    assert row.value == 50
    assert row.source == "env HFTOOL_HUB_SEARCH_LIMIT"


def test_user_only_settings_ignore_project_config(tmp_path):
    _write_project(tmp_path, '[docker]\nimage = "other:latest"\n[defaults]\nmodels_dir = "/elsewhere"\n')
    rows = _rows()
    assert ("docker", "image") not in rows
    assert ("defaults", "models_dir") not in rows

    _write_user('[docker]\nimage = "mine:1"\n')
    row = _rows()[("docker", "image")]
    assert (row.value, row.source) == ("mine:1", "user config")


def test_task_and_alias_sections_are_listed():
    _write_user('[text-to-image]\nmodel = "x"\n[aliases]\na = "b"\n')
    rows = _rows()
    assert rows[("text-to-image", "model")].value == "x"
    assert rows[("aliases", "a")].value == "b"


def test_format_effective_config_is_toml_with_file_states():
    text = format_effective_config()
    tomllib.loads(text)
    assert text.count("not found") == 2

    _write_user('[defaults]\ndevice = "cpu"\n')
    text = format_effective_config()
    tomllib.loads(text)
    assert text.count("loaded") == 1
    assert 'device = "cpu"  # user config' in text


def test_unreadable_user_config_state():
    _write_user("this is [not valid toml")
    states = {kind: state for kind, _path, state in get_config_file_states()}
    assert states["user"] == "found but could not be read"
    assert states["project"] == "not found"


def test_defaults_table_value_is_labelled_with_its_real_source(tmp_path):
    _write_user('[defaults]\nimage = "from-defaults:1"\n')
    row = _rows()[("docker", "image")]
    assert row.value == "from-defaults:1"
    assert row.source == "user config [defaults]"

    _write_user("")
    _write_project(tmp_path, '[defaults]\nsearch_limit = 7\n')
    row = _rows()[("hub", "search_limit")]
    assert (row.value, row.source) == (7, "project config [defaults]")


@pytest.mark.parametrize(
    "text",
    [
        "x\x7fy",
        "cpu\u009b2K\u0085x\x1b[31m",
        "a\u2028b\u2029c",
        "tab\there",
        'q"uo\\te',
        "nul\x00end",
        "caf\u00e9 \U0001F600",
    ],
)
def test_format_toml_value_roundtrips_and_escapes_controls(text):
    literal = format_toml_value(text)
    assert tomllib.loads(f"v = {literal}")["v"] == text
    assert not re.search("[\u0000-\u001f\u007f-\u009f\u2028\u2029]", literal)


def test_format_toml_value_keeps_non_ascii_text():
    assert format_toml_value("caf\u00e9 \U0001F600") == '"caf\u00e9 \U0001F600"'
    assert format_toml_value("\x7f\u009b") == '"\\u007f\\u009b"'


@pytest.mark.parametrize("key", ["\U0001F600", "has space", "dot.ted", 'quo"te', "ctl\x7f\u009b", ""])
def test_format_toml_key_is_valid_toml(key):
    parsed = tomllib.loads(f"{format_toml_key(key)} = 1")
    assert parsed == {key: 1}


def test_format_toml_value_writes_dates_unquoted():
    moment = datetime.datetime(2024, 1, 2, 3, 4, 5)
    for value in (datetime.date(2024, 1, 1), moment, datetime.time(3, 4, 5)):
        literal = format_toml_value(value)
        assert literal == value.isoformat()
        assert tomllib.loads(f"v = {literal}")["v"] == value


def test_show_escapes_control_characters_from_project_config(tmp_path):
    _write_project(tmp_path, '[defaults]\ndevice = "cpu\\u009B2K\\u007F\\u0085x"\n')
    text = format_effective_config()
    assert tomllib.loads(text)["defaults"]["device"] == "cpu\u009b2K\x7f\u0085x"
    assert not re.search("[\u007f-\u009f]", text)
