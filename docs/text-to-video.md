# Text-to-Video

> [Back to docs index](README.md)

Generate video from text (`t2v`) or from an image and a prompt (`i2v`). In the
[TUI](tui.md), choose the task, pick a model and enter the prompt.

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

## Models

| Text-to-video | Image-to-video |
|---------------|----------------|
| `hunyuanvideo-1.5-480p` (default), `hunyuanvideo-1.5-720p` | `hunyuanvideo-1.5-480p-i2v` (default) |
| `wan2.2-5b`, `wan2.2-14b` | `wan2.2-5b-i2v`, `wan2.2-14b-i2v` |
| `wan2.1-1.3b`, `wan2.1-14b` | |
| `cogvideox-5b` | `cogvideox-5b-i2v` |
| `ltx2` (legacy) | `ltx2-i2v` (legacy) |

`hftool info <model>` shows the download size and VRAM. `ltx2` is about 87 GB.

## Default settings

| Family | Frames | Steps | Guidance | Resolution |
|--------|--------|-------|----------|------------|
| HunyuanVideo-1.5 | 61 | 50 | 6.0 | 848×480 |
| CogVideoX | 49 | 50 | 6.0 | model default |
| Wan | 81 | 50 | 5.0 | model default |
| LTX-2 | 97 | 50 | 3.0 | 768×512 |

## GPU memory

Placement is automatic; you do not need `--gpu all`. The catalog minimum VRAM is what it takes to keep the whole
model on the GPU. Smaller GPUs use CPU offload, which is slower. For the placement order, the system RAM check, the
VAE decode retry and the overrides, see [gpu-placement.md](gpu-placement.md).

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
