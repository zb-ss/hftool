"""VAE decode out-of-memory fallback and decode-room reservation (no GPU or weights needed)."""

import pytest

torch = pytest.importorskip("torch")

from hftool.core import video_decode  # noqa: E402
from hftool.core.video_placement import decode_min_tile_px as real_decode_min_tile_px  # noqa: E402
from hftool.core.video_decode import install_decode_fallback  # noqa: E402
from hftool.tasks.text_to_video import ImageToVideoTask, TextToVideoTask  # noqa: E402
from hftool.utils.errors import HFToolError  # noqa: E402


class FakeVae:
    """Decode fails with an out-of-memory error while the tile edge exceeds ``max_ok_px``."""

    def __init__(self, max_ok_px=100, error=None):
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_stride_height = 192
        self.tile_sample_stride_width = 192
        self.tile_latent_min_height = 16
        self.tile_latent_min_width = 16
        self.spatial_compression_ratio = 16
        self.use_tiling = False
        self.max_ok_px = max_ok_px
        self.error = error
        self.seen = []

    def decode(self, latents, return_dict=True):
        self.seen.append((latents, self.tile_sample_min_height))
        if self.error is not None:
            raise self.error
        if self.tile_sample_min_height > self.max_ok_px:
            raise torch.OutOfMemoryError("Tried to allocate 13.92 GiB")
        return ("decoded", latents)


class FakePipe:
    def __init__(self, vae):
        self.vae = vae


@pytest.fixture(autouse=True)
def floor_64(monkeypatch):
    import hftool.core.video_placement as placement

    monkeypatch.setattr(placement, "decode_min_tile_px", lambda: 64)
    monkeypatch.setattr(video_decode, "_free_gpu_memory", lambda: None)


def test_oom_retries_with_halved_tiles_and_same_latents():
    vae = FakeVae(max_ok_px=100)
    latents = object()
    install_decode_fallback(FakePipe(vae))
    assert vae.decode(latents, return_dict=False) == ("decoded", latents)
    assert [size for _, size in vae.seen] == [256, 128, 64]
    assert all(seen is latents for seen, _ in vae.seen)
    assert vae.use_tiling is True
    assert vae.tile_sample_min_height == vae.tile_sample_min_width == 64
    assert vae.tile_sample_stride_height == 48
    assert vae.tile_latent_min_height == 4  # sample // compression ratio


def test_smaller_tiles_are_kept_after_a_successful_retry():
    vae = FakeVae(max_ok_px=130)
    install_decode_fallback(FakePipe(vae))
    vae.decode(object())
    vae.decode(object())
    assert [size for _, size in vae.seen] == [256, 128, 128]


def test_retry_logs_one_line_per_halving(monkeypatch):
    lines = []
    monkeypatch.setattr(video_decode.console, "info", lines.append)
    vae = FakeVae(max_ok_px=130)
    install_decode_fallback(FakePipe(vae))
    vae.decode(object())
    assert lines == ["Out of VRAM while decoding; retrying the VAE decode with 128 px tiles"]


def test_floor_raises_with_suggestion():
    vae = FakeVae(max_ok_px=10)
    install_decode_fallback(FakePipe(vae))
    with pytest.raises(HFToolError) as raised:
        vae.decode(object())
    assert "Out of VRAM while decoding the video" in str(raised.value)
    assert "fewer frames" in raised.value.suggestion
    assert "--gpu all" in raised.value.suggestion
    assert [size for _, size in vae.seen] == [256, 128, 64]


def test_non_oom_error_propagates_unchanged():
    error = ValueError("bad latents")
    vae = FakeVae(error=error)
    install_decode_fallback(FakePipe(vae))
    with pytest.raises(ValueError) as raised:
        vae.decode(object())
    assert raised.value is error
    assert len(vae.seen) == 1


def test_runtime_error_out_of_memory_is_retried():
    vae = FakeVae(max_ok_px=100)
    original = vae.decode

    def hip_decode(latents, return_dict=True):
        if vae.tile_sample_min_height > 100:
            raise RuntimeError("HIP error: out of memory")
        return original(latents)

    vae.decode = hip_decode
    install_decode_fallback(FakePipe(vae))
    assert vae.decode(object())[0] == "decoded"


def test_wrapping_twice_does_not_double_wrap():
    vae = FakeVae()
    pipe = FakePipe(vae)
    assert install_decode_fallback(pipe) is True
    wrapper = vae.decode
    assert install_decode_fallback(pipe) is False
    assert vae.decode is wrapper


def test_vae_without_tile_attributes_raises_the_decode_error():
    class Bare:
        def decode(self, latents):
            raise torch.OutOfMemoryError("out of memory")

    pipe = FakePipe(Bare())
    install_decode_fallback(pipe)
    with pytest.raises(HFToolError) as raised:
        pipe.vae.decode(object())
    assert "Out of VRAM while decoding the video" in str(raised.value)


def test_pipeline_without_vae_is_left_alone():
    assert install_decode_fallback(object()) is False


@pytest.mark.parametrize("task_cls", [TextToVideoTask, ImageToVideoTask])
def test_load_pipeline_installs_the_fallback_for_text_and_image_to_video(monkeypatch, task_cls):
    pipe = FakePipe(FakeVae())
    monkeypatch.setattr(task_cls, "_load_placed_pipeline", lambda self, model, **kwargs: pipe)
    assert task_cls().load_pipeline("any") is pipe
    assert video_decode.decode_fallback_installed(pipe)


def test_new_keys_resolve_from_catalog_and_env(monkeypatch):
    from hftool.core.config import Config
    import hftool.core.video_placement as placement

    monkeypatch.delenv("HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX", raising=False)
    monkeypatch.setattr(placement, "decode_min_tile_px", real_decode_min_tile_px)
    Config.reset()
    assert placement.decode_min_tile_px() == 64
    monkeypatch.setenv("HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX", "32")
    Config.reset()
    assert placement.decode_min_tile_px() == 32
    Config.reset()


def test_container_runs_forward_the_new_keys(monkeypatch):
    from hftool.utils.docker import collect_explicit_placement_env

    env = collect_explicit_placement_env({
        "HFTOOL_VIDEO_PLACEMENT_DECODE_RESERVE_GB": "6",
        "HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX": "32",
    })
    assert env == {
        "HFTOOL_VIDEO_PLACEMENT_DECODE_RESERVE_GB": "6",
        "HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX": "32",
    }
