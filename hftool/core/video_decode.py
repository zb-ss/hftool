"""Out-of-memory fallback for the VAE decode of video pipelines.

The decode is the last step of a long run; running out of VRAM there must not throw the denoising
work away. The wrapper halves the VAE's spatial tile size and retries with the same latents.
"""

from typing import Any, Callable, Dict, List, Optional

from hftool.utils.errors import HFToolError
from hftool.utils.progress import console

_SAMPLE_ATTRS = (
    "tile_sample_min_height", "tile_sample_min_width", "tile_sample_stride_height", "tile_sample_stride_width",
)
_LATENT_ATTRS = (
    "tile_latent_min_height", "tile_latent_min_width", "tile_latent_stride_height", "tile_latent_stride_width",
)
_WRAPPED_MARKER = "_hftool_decode_fallback"


def decode_out_of_memory_error() -> HFToolError:
    """The user-facing error for a decode that cannot be made small enough."""
    return HFToolError(
        "Out of VRAM while decoding the video",
        suggestion=(
            "Use fewer frames or a lower resolution, or use the default placement (without --gpu all / "
            "HFTOOL_MULTI_GPU), which offloads the transformer before decoding."
        ),
    )


def current_tile_px(vae: Any) -> Optional[int]:
    """Largest spatial tile edge (pixels) the VAE decodes at once, or None without tile attributes."""
    sizes = [getattr(vae, name, None) for name in ("tile_sample_min_height", "tile_sample_min_width")]
    sizes = [size for size in sizes if isinstance(size, int) and size > 0]
    return max(sizes) if sizes else None


def _halved(value: int) -> int:
    return max(1, value // 2)


def halve_tile_size(vae: Any) -> int:
    """Halve every tile attribute the VAE has, keep them consistent and make sure tiling is on.

    Latent sizes are derived as sample // spatial_compression_ratio when the VAE has that ratio,
    otherwise halved like the rest. Returns the new tile edge in pixels.
    """
    ratio = getattr(vae, "spatial_compression_ratio", None)
    ratio = ratio if isinstance(ratio, int) and ratio > 0 else None
    for name in _SAMPLE_ATTRS:
        if isinstance(getattr(vae, name, None), int):
            setattr(vae, name, _halved(getattr(vae, name)))
    for name in _LATENT_ATTRS:
        if not isinstance(getattr(vae, name, None), int):
            continue
        sample_name = name.replace("latent", "sample")
        sample = getattr(vae, sample_name, None)
        if ratio is not None and isinstance(sample, int):
            setattr(vae, name, max(1, sample // ratio))
        else:
            setattr(vae, name, _halved(getattr(vae, name)))
    if hasattr(vae, "use_tiling"):
        vae.use_tiling = True
    return current_tile_px(vae) or 0


def _free_gpu_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _shrink_for_retry(vae: Any, floor_px: int) -> int:
    """Halve the tiles for one more attempt; raise the user-facing error when the floor is reached."""
    tile_px = current_tile_px(vae)
    if tile_px is None or tile_px // 2 < floor_px:
        raise decode_out_of_memory_error()
    _free_gpu_memory()
    new_px = halve_tile_size(vae)
    console.info(f"Out of VRAM while decoding; retrying the VAE decode with {new_px} px tiles")
    return new_px


def make_decode_with_fallback(vae: Any, decode: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a VAE decode so an out-of-memory error retries with smaller tiles (kept afterwards)."""
    from hftool.core.device import is_out_of_memory
    from hftool.core.video_placement import decode_min_tile_px

    def decode_with_fallback(*args: Any, **kwargs: Any) -> Any:
        while True:
            try:
                return decode(*args, **kwargs)
            except HFToolError:
                raise
            except Exception as error:
                if not is_out_of_memory(error):
                    raise
            # Recover outside the except clause: the caught error's traceback still references the failed
            # decode's tensors, so freeing memory inside it would leave them allocated for the retry.
            _shrink_for_retry(vae, decode_min_tile_px())

    setattr(decode_with_fallback, _WRAPPED_MARKER, True)
    return decode_with_fallback


def install_decode_fallback(pipe: Any) -> bool:
    """Wrap the pipeline VAE's decode once; returns True when this call installed the wrapper."""
    vae = getattr(pipe, "vae", None)
    decode = getattr(vae, "decode", None)
    if decode is None or getattr(decode, _WRAPPED_MARKER, False):
        return False
    vae.decode = make_decode_with_fallback(vae, decode)
    return True


def decode_fallback_installed(pipe: Any) -> bool:
    """True when the pipeline VAE's decode carries the fallback wrapper."""
    return bool(getattr(getattr(getattr(pipe, "vae", None), "decode", None), _WRAPPED_MARKER, False))


def tile_attributes(vae: Any) -> Dict[str, int]:
    """Current integer tile attributes of a VAE (for diagnostics and tests)."""
    names: List[str] = [*_SAMPLE_ATTRS, *_LATENT_ATTRS]
    return {name: getattr(vae, name) for name in names if isinstance(getattr(vae, name, None), int)}
