"""Tests for download progress reporting and config-driven auto-download."""

import io
import time
from pathlib import Path

import pytest

from hftool.core import download
from hftool.core.config import Config
from hftool.utils.errors import HFToolError


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("HFTOOL_CONFIG", str(config_dir))
    monkeypatch.setenv("HFTOOL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HFTOOL_DOWNLOAD_PROGRESS_POLL_SECONDS", "0.01")
    monkeypatch.delenv("HFTOOL_AUTO_DOWNLOAD", raising=False)
    # The real function makes a live Hub request.
    monkeypatch.setattr(download, "_resolve_head_revision", lambda repo_id, token: None)
    Config.reset()
    yield config_dir
    Config.reset()


def test_poll_interval_falls_back_to_catalog_default(monkeypatch, tmp_path):
    from hftool.core import config as config_module

    def broken(section, key, *args, **kwargs):
        return "not-a-number"

    monkeypatch.setattr(config_module, "get_runtime_setting", broken)
    waits = []

    class OneShot:
        def wait(self, interval):
            waits.append(interval)
            return True

    download._poll_download_progress(tmp_path, 0, lambda done, total: None, OneShot())
    assert waits == [1.0]


def _install_fake_snapshot(monkeypatch, chunk=1000, files=4, fail=False):
    def fake_snapshot_download(repo_id, local_dir, **kwargs):
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        for index in range(files):
            (target / f"part{index}.bin").write_bytes(b"x" * chunk)
            time.sleep(0.05)
        if fail:
            raise RuntimeError("boom")
        (target / "config.json").write_text("{}")
        return str(target)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)


def test_download_model_reports_non_decreasing_progress(monkeypatch):
    _install_fake_snapshot(monkeypatch)
    calls = []

    path = download.download_model(
        "org/model", progress_callback=lambda cur, tot: calls.append((cur, tot)), expected_bytes=4002
    )

    assert path.exists()
    assert len(calls) >= 2
    currents = [c for c, _ in calls]
    assert currents == sorted(currents)
    assert all(t == 4002 for _, t in calls)
    assert calls[-1] == (4002, 4002)


def test_download_model_swallows_callback_errors(monkeypatch):
    _install_fake_snapshot(monkeypatch)

    def bad_callback(current, total):
        raise ValueError("ignored")

    assert download.download_model("org/model", progress_callback=bad_callback, expected_bytes=10).exists()


def test_download_model_stops_poller_on_failure(monkeypatch):
    _install_fake_snapshot(monkeypatch, fail=True)
    calls = []

    with pytest.raises(RuntimeError):
        download.download_model("org/model", progress_callback=lambda c, t: calls.append(c), expected_bytes=100)

    settled = len(calls)
    time.sleep(0.1)
    assert len(calls) == settled


def test_with_progress_callback_prints_nothing(monkeypatch, capsys):
    _install_fake_snapshot(monkeypatch)
    calls = []

    path = download.download_model_with_progress(
        "org/model", size_gb=0.000001, progress_callback=lambda c, t: calls.append((c, t))
    )

    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert path.exists()
    assert calls


def test_without_callback_still_returns_path(monkeypatch, capsys):
    _install_fake_snapshot(monkeypatch)

    path = download.download_model_with_progress("org/model", size_gb=0.1)

    assert path == download.get_model_path("org/model")
    assert "Download complete" in capsys.readouterr().out


def _record_download(monkeypatch):
    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return Path("/unused")

    monkeypatch.setattr(download, "download_model_with_progress", fake_download)
    return seen


def test_ensure_model_available_uses_config_auto_download(monkeypatch, isolated_env):
    (isolated_env / "config.toml").write_text("[defaults]\nauto_download = true\n")
    Config.reset()
    seen = _record_download(monkeypatch)
    callback = lambda c, t: None  # noqa: E731

    download.ensure_model_available("org/model", 1.0, "t", "m", progress_callback=callback)

    assert seen["progress_callback"] is callback


def test_env_overrides_config_auto_download(monkeypatch, isolated_env):
    (isolated_env / "config.toml").write_text("[defaults]\nauto_download = true\n")
    monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", "0")
    Config.reset()
    seen = _record_download(monkeypatch)
    prompted = []
    monkeypatch.setattr(download, "_can_prompt", lambda: True)
    monkeypatch.setattr(download, "prompt_download", lambda **kw: prompted.append(kw) or Path("/p"))

    download.ensure_model_available("org/model", 1.0, "t", "m", auto_download=True)

    assert prompted and not seen


def test_no_terminal_and_auto_off_raises_clear_error(monkeypatch, isolated_env):
    monkeypatch.setattr(download, "_can_prompt", lambda: False)
    monkeypatch.setattr(download, "prompt_download", lambda **kw: pytest.fail("must not prompt"))
    seen = _record_download(monkeypatch)

    with pytest.raises(HFToolError) as error:
        download.ensure_model_available("org/model", 1.0, "text-to-image", "Test model")

    assert "HFTOOL_AUTO_DOWNLOAD=1" in str(error.value)
    assert "hftool download -t text-to-image" in str(error.value)
    assert not seen


@pytest.mark.parametrize("source", ["env", "config"])
def test_no_terminal_and_auto_on_downloads(monkeypatch, isolated_env, source):
    if source == "env":
        monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", "1")
    else:
        (isolated_env / "config.toml").write_text("[defaults]\nauto_download = true\n")
    Config.reset()
    monkeypatch.setattr(download, "_can_prompt", lambda: False)
    seen = _record_download(monkeypatch)

    download.ensure_model_available("org/model", 1.0, "text-to-image", "Test model")

    assert seen


def test_can_prompt_false_for_non_terminal_stdin(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert download._can_prompt() is False
    monkeypatch.setattr("sys.stdin", None)
    assert download._can_prompt() is False


def test_can_prompt_false_while_full_screen_ui_is_active(monkeypatch):
    class _Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", _Tty(""))
    assert download._can_prompt() is True
    download.set_full_screen_ui_active(True)
    try:
        assert download._can_prompt() is False
    finally:
        download.set_full_screen_ui_active(False)


def test_full_screen_ui_auto_off_raises_instead_of_prompting(monkeypatch, isolated_env):
    (isolated_env / "config.toml").write_text("[defaults]\nauto_download = false\n")
    Config.reset()
    monkeypatch.setattr("sys.stdin", type("T", (io.StringIO,), {"isatty": lambda self: True})(""))
    monkeypatch.setattr(download.click, "confirm", lambda *a, **kw: pytest.fail("must not prompt"))
    download.set_full_screen_ui_active(True)
    try:
        with pytest.raises(HFToolError) as error:
            download.ensure_model_available(
                "org/missing-model", 0.3, "text-to-speech", "Kokoro 82M", auto_download=True
            )
    finally:
        download.set_full_screen_ui_active(False)
    assert "HFTOOL_AUTO_DOWNLOAD=1" in str(error.value)


def _record_file_download(monkeypatch):
    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return Path("/unused")

    monkeypatch.setattr(download, "get_model_file_status", lambda *a, **kw: "not downloaded")
    monkeypatch.setattr(download, "download_model_file_with_progress", fake_download)
    return seen


def test_model_file_config_opt_in_downloads_without_prompt(monkeypatch, isolated_env):
    (isolated_env / "config.toml").write_text("[defaults]\nauto_download = true\n")
    Config.reset()
    seen = _record_file_download(monkeypatch)
    monkeypatch.setattr(download.click, "confirm", lambda *a, **kw: pytest.fail("must not prompt"))

    download.ensure_model_file_available("org/adapter", "a.safetensors", 0.5, "text-to-image", "Test model")

    assert seen


def test_model_file_no_terminal_and_auto_off_raises(monkeypatch, isolated_env):
    seen = _record_file_download(monkeypatch)
    monkeypatch.setattr(download, "_can_prompt", lambda: False)

    with pytest.raises(HFToolError) as error:
        download.ensure_model_file_available("org/adapter", "a.safetensors", 0.5, "text-to-image", "Test model")

    assert "HFTOOL_AUTO_DOWNLOAD=1" in str(error.value)
    assert not seen


def test_model_file_env_off_beats_config_and_asks(monkeypatch, isolated_env):
    (isolated_env / "config.toml").write_text("[defaults]\nauto_download = true\n")
    monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", "0")
    Config.reset()
    seen = _record_file_download(monkeypatch)
    monkeypatch.setattr(download, "_can_prompt", lambda: True)
    asked = []
    monkeypatch.setattr(download.click, "confirm", lambda *a, **kw: asked.append(a) or True)

    download.ensure_model_file_available("org/adapter", "a.safetensors", 0.5, "text-to-image", "Test model")

    assert asked and seen
