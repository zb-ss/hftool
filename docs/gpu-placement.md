# GPU Placement and Memory

> [Back to docs index](README.md)

hftool decides where a catalog model runs. You do not need `--gpu all`.

## Automatic order

1. **One GPU.** The one with the most free VRAM, with a penalty for the GPU that drives a display.
2. **Sharded** across GPUs, if the model does not fit on one and their combined headroom is enough.
3. **Model CPU offload**: parts of the model wait in system RAM. Slower.

A model fits a GPU when the free VRAM is at least its catalog minimum plus a safety reserve (2 GB by default).
`hftool info <model>` shows the minimum.

### After an out-of-memory error

When placement is automatic, hftool frees memory and retries with the next step:

1. sharded across all GPUs
2. model CPU offload
3. sequential CPU offload (slowest, least VRAM)

## Which models get it

- Catalog image and video models are planned as above.
- Other catalog models (TTS, ASR, vision-language, text) start on one GPU.
- Sharding and CPU offload are applied by the image and video tasks. The vision-language task can shard, but does
  not offload.
- Batch and benchmark runs do not plan placement.

## When hftool does not shard

- You pinned a GPU with `--gpu N`.
- `HFTOOL_MULTI_GPU=0`.
- You asked for CPU offload (`HFTOOL_CPU_OFFLOAD=1` or `2`).
- There is only one GPU.

Integrated GPUs are skipped when a discrete GPU exists.

## Overrides

Explicit choices win over automatic placement.

| Setting | Effect |
|---------|--------|
| `--gpu N` | Use that GPU. A video model too large for it uses model CPU offload; an image task stops and says so |
| `--gpu all`, `HFTOOL_MULTI_GPU=1` | Spread the model over all GPUs |
| `HFTOOL_CPU_OFFLOAD=1` | Model CPU offload |
| `HFTOOL_CPU_OFFLOAD=2` | Sequential CPU offload |
| `HFTOOL_CPU_OFFLOAD=0` | Never offload; a model that does not fit fails |

```bash
hftool -t t2i -i "A lighthouse" -o out.png --gpu all
HFTOOL_CPU_OFFLOAD=1 hftool -t t2i -i "A lighthouse" -o out.png
```

The two GPU selection values are config keys with matching variables (see [configuration.md](configuration.md)):

| Config key | Variable | Default |
|------------|----------|---------|
| `gpu_safety_reserve_gb` | `HFTOOL_GPU_SAFETY_RESERVE_GB` | 2.0 |
| `gpu_display_penalty_gb` | `HFTOOL_GPU_DISPLAY_PENALTY_GB` | 4.0 |

`--dry-run` shows the chosen GPU without running anything. `hftool docker run` passes these settings into the
container.

## Video: system RAM check

Before a video model is offloaded, hftool compares its size with the free system RAM and swap. A run that would
spill too far into swap stops with an error instead of freezing the machine. Use a smaller model, a lower
resolution or fewer frames.

| `[offload_memory]` key | Default | Variable |
|------------------------|---------|----------|
| `model_ram_factor` | 1.2 | `HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR` |
| `min_available_after_load_gb` | 8.0 | `HFTOOL_OFFLOAD_MEMORY_MIN_AVAILABLE_AFTER_LOAD_GB` |
| `max_swap_spill_gb` | 4.0 | `HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB` |

- `model_ram_factor`: the size of the weights to be loaded, times this, is the RAM needed.
- `min_available_after_load_gb`: RAM kept free for the system.
- `max_swap_spill_gb`: how much may go to swap, never more than the free swap.

These are safety limits: only the user config and the variables can change them, not a project config.

## Video: VAE decode retry

If decoding the video runs out of VRAM, hftool halves the VAE tile size and decodes again from the same latents, so
the generation work is kept. It stops at `decode_min_tile_px` (`[video_placement]`, default 64,
`HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX`). Then use fewer frames, a lower resolution or the default placement.

## Releasing GPU memory

hftool unloads the model and frees VRAM when a run ends, including after an error. Ctrl-C, SIGTERM and SIGHUP also
stop the containers and worker processes it started (see [docker.md](docker.md)). If the launcher was killed with
SIGKILL, a container may keep running:

```bash
hftool docker cleanup          # list hftool containers and ask before stopping them
hftool docker cleanup --yes
```
