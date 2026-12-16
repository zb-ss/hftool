"""Tests for hftool.core.model_resolution.resolve_model_argument."""

import os

import pytest

from hftool.core.model_resolution import (
    is_explicit_path,
    local_path_note,
    resolve_model_argument,
    shadowed_path_note,
)
from hftool.core.models import get_model_info
from hftool.utils.errors import HFToolError

TASK = "text-to-speech"


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_catalog_key_empty_dir(capsys):
    result = resolve_model_argument(TASK, "chatterbox")
    info = get_model_info(TASK, "chatterbox")
    assert result.info == info
    assert result.reference == info.repo_id
    assert result.is_local is False
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_catalog_key_with_same_named_folder(tmp_path, capsys):
    (tmp_path / "chatterbox").mkdir()
    result = resolve_model_argument(TASK, "chatterbox")
    info = get_model_info(TASK, "chatterbox")
    assert result.info == info
    assert result.reference == info.repo_id
    assert result.is_local is False
    captured = capsys.readouterr()
    assert captured.err == shadowed_path_note("chatterbox") + "\n"
    assert captured.out == ""


def test_shadowing_note_prints_once_per_process(tmp_path, capsys):
    (tmp_path / "chatterbox").mkdir()
    first = resolve_model_argument(TASK, "chatterbox")
    second = resolve_model_argument(TASK, "chatterbox")
    assert first == second
    assert capsys.readouterr().err == shadowed_path_note("chatterbox") + "\n"


def test_shadowing_note_repeats_for_another_local_path(tmp_path, monkeypatch, capsys):
    (tmp_path / "chatterbox").mkdir()
    resolve_model_argument(TASK, "chatterbox")
    other = tmp_path / "other"
    (other / "chatterbox").mkdir(parents=True)
    monkeypatch.chdir(other)
    resolve_model_argument(TASK, "chatterbox")
    assert capsys.readouterr().err == (shadowed_path_note("chatterbox") + "\n") * 2


def test_dot_slash_is_local(tmp_path, capsys):
    (tmp_path / "chatterbox").mkdir()
    result = resolve_model_argument(TASK, "./chatterbox")
    assert result.is_local is True
    assert result.info is None
    assert result.reference == "./chatterbox"
    assert capsys.readouterr().err == ""


def test_absolute_path_is_local(tmp_path):
    folder = tmp_path / "chatterbox"
    folder.mkdir()
    result = resolve_model_argument(TASK, str(folder))
    assert result.is_local is True
    assert result.info is None
    assert result.reference == str(folder)


def test_tilde_path_is_expanded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "chatterbox").mkdir()
    result = resolve_model_argument(TASK, "~/chatterbox")
    assert result.is_local is True
    assert result.info is None
    assert result.reference == os.path.expanduser("~/chatterbox")
    assert capsys.readouterr().err == ""


def test_catalog_repo_id_wins_over_nested_folder(tmp_path, capsys):
    info = get_model_info(TASK, "chatterbox")
    (tmp_path / info.repo_id).mkdir(parents=True)
    result = resolve_model_argument(TASK, info.repo_id)
    assert result.info == info
    assert result.reference == info.repo_id
    assert result.is_local is False
    assert capsys.readouterr().err == shadowed_path_note(info.repo_id) + "\n"
    assert f"./{info.repo_id}" in shadowed_path_note(info.repo_id)


def test_trailing_separator_is_local(tmp_path):
    (tmp_path / "chatterbox").mkdir()
    result = resolve_model_argument(TASK, "chatterbox/")
    assert result.is_local is True
    assert result.info is None


def test_unknown_existing_name_is_local(tmp_path, capsys):
    (tmp_path / "my-local-model").mkdir()
    result = resolve_model_argument(TASK, "my-local-model")
    assert result.is_local is True
    assert result.info is None
    assert result.reference == "my-local-model"
    assert capsys.readouterr().err == local_path_note("my-local-model") + "\n"


def test_local_path_note_prints_once_per_process(tmp_path, capsys):
    (tmp_path / "my-local-model").mkdir()
    resolve_model_argument(TASK, "my-local-model")
    resolve_model_argument(TASK, "my-local-model")
    assert capsys.readouterr().err == local_path_note("my-local-model") + "\n"


def test_unknown_missing_name_prints_no_note(capsys):
    resolve_model_argument(TASK, "no-such-model-anywhere")
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("value", ["SDXL", "Chatterbox"])
def test_wrong_case_name_resolves_to_catalog_entry(tmp_path, value, capsys):
    """On a case-insensitive file system the folder 'chatterbox' also answers to 'Chatterbox'."""
    task = "text-to-image" if value == "SDXL" else TASK
    (tmp_path / value).mkdir()
    result = resolve_model_argument(task, value)
    info = get_model_info(task, value.lower())
    assert result.info == info
    assert result.is_local is False
    assert capsys.readouterr().err == shadowed_path_note(value) + "\n"


def test_wrong_case_name_without_folder_resolves_to_catalog_entry(capsys):
    result = resolve_model_argument(TASK, "Chatterbox")
    assert result.info == get_model_info(TASK, "chatterbox")
    assert capsys.readouterr().err == ""


def test_unknown_missing_name_is_hub_id():
    result = resolve_model_argument(TASK, "no-such-model-anywhere")
    assert result.is_local is False
    assert result.info is None
    assert result.reference == "no-such-model-anywhere"


@pytest.mark.parametrize("value", ["./missing", "~/hftool-missing-model", "/nonexistent-dir/missing"])
def test_missing_explicit_path_raises(value):
    with pytest.raises(HFToolError, match="Model path not found"):
        resolve_model_argument(TASK, value)


def test_is_explicit_path(tmp_path):
    assert is_explicit_path("./a")
    assert is_explicit_path("~/a")
    assert is_explicit_path(str(tmp_path))
    assert not is_explicit_path("chatterbox")
    assert not is_explicit_path("org/name")
