"""Optional source_sha256 verification for environment source archives."""

import hashlib
import io
import tarfile

import pytest

from hftool.core import environments
from hftool.core.models import EnvironmentSpec
from hftool.utils.errors import HFToolError


def _archive() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        payload = b"print('hi')\n"
        info = tarfile.TarInfo("proj/mod.py")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _spec(sha):
    return EnvironmentSpec(
        name="demo",
        description="",
        requirements=["pkg"],
        torch_requirements=[],
        pip_index_url=None,
        source_url="https://example.invalid/src.tar.gz",
        source_subdir=None,
        source_sha256=sha,
    )


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def _patch(monkeypatch):
    data = _archive()
    monkeypatch.setattr(environments.urllib.request, "urlopen", lambda *a, **k: _Response(data))
    monkeypatch.setattr(environments, "get_runtime_setting", lambda *a, **k: 5)
    return data


def test_matching_checksum_unpacks(tmp_path, _patch):
    root = environments._download_source(_spec(hashlib.sha256(_patch).hexdigest()), tmp_path)
    assert (root / "mod.py").exists()


def test_missing_checksum_still_works(tmp_path):
    assert environments._download_source(_spec(None), tmp_path).exists()


def test_mismatch_fails_closed(tmp_path):
    with pytest.raises(HFToolError, match="Checksum mismatch"):
        environments._download_source(_spec("0" * 64), tmp_path)
    assert not (tmp_path / "src").exists()


def test_fingerprint_depends_on_checksum():
    assert environments.environment_fingerprint(_spec("a" * 64)) != environments.environment_fingerprint(_spec(None))


def test_catalog_pins_ming_checksum():
    from hftool.core.models import get_environment_spec

    assert len(get_environment_spec("ming-tts").source_sha256 or "") == 64
