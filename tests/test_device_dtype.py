"""Tests for get_optimal_dtype with indexed CUDA devices."""

import types

import pytest

torch = pytest.importorskip("torch")


def _patch_info(monkeypatch, supports_bfloat16: bool) -> None:
    from hftool.core import device as device_mod

    monkeypatch.setattr(
        device_mod, "get_device_info", lambda *a, **k: types.SimpleNamespace(supports_bfloat16=supports_bfloat16)
    )


def test_indexed_cuda_matches_plain_cuda(monkeypatch):
    from hftool.core.device import get_optimal_dtype

    _patch_info(monkeypatch, True)
    assert get_optimal_dtype("cuda:1") is torch.bfloat16
    assert get_optimal_dtype("cuda:1") == get_optimal_dtype("cuda")


def test_indexed_cuda_without_bfloat16(monkeypatch):
    from hftool.core.device import get_optimal_dtype

    _patch_info(monkeypatch, False)
    assert get_optimal_dtype("cuda:0") is torch.float16


def test_cpu_is_float32():
    from hftool.core.device import get_optimal_dtype

    assert get_optimal_dtype("cpu") is torch.float32
