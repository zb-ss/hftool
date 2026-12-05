# Text-to-Video

> [Back to README](../README.md) | [All Tasks](../README.md#supported-tasks)

Generate videos with HunyuanVideo, Wan 2.2, CogVideoX, or other models:

```bash
# HunyuanVideo-1.5 (480p, ~2.5 second video)
hftool -t t2v -i "A person walking on a beach at sunset" -o beach.mp4

# With specific model and parameters
hftool -t t2v -m hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v \
       -i "A timelapse of clouds moving over a city" \
       -o clouds.mp4 \
       -- --num_frames 61 --num_inference_steps 30

# HunyuanVideo Image-to-Video
hftool -t i2v -m hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v \
       -i '{"image": "photo.jpg", "prompt": "The person waves hello"}' \
       -o animated.mp4

# Wan 2.2 5B (smaller model, short clip)
hftool -t t2v -m wan2.2-5b -i "A cat playing with a ball" -o cat.mp4
```

**Supported models** (see `hftool models -t t2v` for sizes and VRAM):
- `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v` - High quality 480p
- `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (wan2.2-5b), `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- `THUDM/CogVideoX-5b`
- `Lightricks/LTX-2` (ltx2, ltx2-i2v) - **legacy**, kept for existing users. About 87 GB to download
  (Diffusers components only).
  LTX-2.5 is not in the catalog yet: its Diffusers weights are licence-gated on Hugging Face and its 22B
  transformer plus text encoder need more VRAM than two 24 GB GPUs without quantization.

## GPU placement

Placement is automatic; you do not need `--gpu all`.

1. A video model runs on one GPU when it fits, starting with the GPU that has no display attached.
2. If it only fits the combined free VRAM of all discrete GPUs, it is spread over them.
3. Otherwise it uses model CPU offload.
4. Sequential CPU offload is a last resort: it is used only after out-of-memory retries or when
   `HFTOOL_CPU_OFFLOAD=2` is set.

Integrated graphics are never used.

The minimum VRAM shown by `hftool models -t t2v` is the VRAM needed to keep the whole model on the GPU.
Smaller GPUs still work through CPU offload, only slower.

Explicit choices win over automatic placement: `--gpu N` (a model too large for that GPU uses model CPU offload on it),
`--gpu all` or `HFTOOL_MULTI_GPU=1` (spread over all GPUs), and `HFTOOL_CPU_OFFLOAD` (an explicit `0` forbids
offloading, so a model that does not fit stops with an out-of-memory error and a suggestion;
`1` model offload, `2` sequential offload). An explicit `1` or `2`, or
`HFTOOL_MULTI_GPU=0`, also stops automatic sharding. `hftool docker run` forwards these settings, and the
`HFTOOL_OFFLOAD_MEMORY_*` and `HFTOOL_VIDEO_PLACEMENT_*` tunables, into the container.

If a model that was going to be sharded turns out to fit only one GPU, it loads on that GPU with your explicit
offload setting, after the same system RAM check. The `--dry-run` GPU line says "Multi-GPU explicitly requested"
only for `--gpu all`, a GPU list or your own `HFTOOL_MULTI_GPU` (also under `hftool docker run` and `hftool tui`);
sharding picked by automatic placement, which hftool marks internally with `HFTOOL_PLANNED_MULTI_GPU=1`, is
reported as chosen by automatic placement and yields to your explicit offload setting.

### VAE decode memory

If the VAE decode runs out of VRAM, hftool frees memory, halves the VAE tile size and retries the decode with the
same latents, so the denoising work is kept. It stops at `decode_min_tile_px` (default 64) and then reports "Out of
VRAM while decoding the video"; use fewer frames, a lower resolution or the default placement (without `--gpu all` or
`HFTOOL_MULTI_GPU`) in that case. The key lives in the `[video_placement]` table of the config and can be set with
`HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX`.

## System RAM check

Before any CPU offload, hftool compares the model size with the available system RAM and swap. If the run would
spill into swap, it stops with an error instead of filling the disk and freezing the machine. Use a smaller model,
a lower resolution or fewer frames, or a distilled or quantized variant.

| Setting | Default | Environment variable |
|---------|---------|----------------------|
| `model_ram_factor` | 1.2 | `HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR` |
| `min_available_after_load_gb` | 8.0 | `HFTOOL_OFFLOAD_MEMORY_MIN_AVAILABLE_AFTER_LOAD_GB` |
| `max_swap_spill_gb` | 4.0 | `HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB` |

`model_ram_factor` multiplies the size of the weights that will be loaded (each component counted once, even when
the folder also holds duplicate or alternative weight files) to give the RAM needed,
`min_available_after_load_gb` is the RAM kept free for the system, and `max_swap_spill_gb` is how much may
spill into swap
(never more than the swap that is free).
In the config file they live in the
`[offload_memory]` section of the user config. These thresholds are safety limits, so a project
`./.hftool/config.toml` cannot change them; only the user config and the environment variables above do.

The same rule applies before and after loading: the RAM that remains available once the weights are loaded may fall
short of `min_available_after_load_gb` by at most the permitted swap spill, so a run accepted before loading is not
refused afterwards unless memory really changed.

## LTX-2 (legacy) parameters

Pass after `--`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--seed` | random | Random seed for reproducibility |
| `--num_inference_steps` | 50 | Number of denoising steps |
| `--guidance_scale` | 3.0 | CFG guidance scale |
| `--num_frames` | 97 | Number of frames to generate |
| `--height` | 512 | Video height (must be divisible by 32) |
| `--width` | 768 | Video width (must be divisible by 32) |

**Note:** Requires system `ffmpeg` for video encoding.
