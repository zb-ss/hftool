# Hardware Guide

> [Back to docs index](README.md)

VRAM needs per model, and platform notes. To install drivers and PyTorch, see [GPU setup](gpu-setup.md).

## Platforms

| Platform | Support | Notes |
|----------|---------|-------|
| AMD ROCm | Primary target | Docker image published ([Docker guide](docker.md)) |
| NVIDIA CUDA | Supported | Native, or an image built from source |
| Apple Silicon (MPS) | Basic | Native only; uses `float16`; memory is shared with the system |
| CPU | Works, slowly | Use small models |

## Reading the Tables

- **Min** and **Rec** are the catalog's VRAM figures in GB. **Size** is the download in GB, counting only the files hftool loads.
- `hftool info <model>` shows them for one model. `hftool models -t <task>` lists a task's models.
- A model above one GPU's free VRAM can still run, sharded or with CPU offload. Offload needs enough system RAM. See
  [GPU placement](gpu-placement.md).

## Image

| Model | Size | Min | Rec | Notes |
|-------|------|-----|-----|-------|
| `sdxl` | 6.5 | 8 | 12 | Text-to-image and image-to-image |
| `sdxl-refiner` | 5.7 | 8 | 12 | Image-to-image |
| `sana-sprint-1.6b` | 9.7 | 10 | 12 | Fast drafts |
| `flux2-klein-4b` | 14.9 | 13 | 16 | Text-to-image and image-to-image |
| `z-image-turbo` | 32.9 | 16 | 18 | Text-to-image default |
| `z-image` | 20.5 | 16 | 18 | |
| `flux-schnell`, `flux-dev` | 31.4 | 24 | 28 | `flux-dev` is gated |
| `qwen-image-2512`, `qwen-image-2512-lightning` | 57.7 | 24 | 32 | |
| `qwen-image-edit` | 57 | 24 | 32 | Image-to-image default |
| `flux2-klein-9b` | 32.3 | 29 | 32 | Gated, non-commercial |

## Video

| Model | Size | Min | Rec |
|-------|------|-----|-----|
| `wan2.1-1.3b` | 28.9 | 17 | 22 |
| `cogvideox-5b`, `cogvideox-5b-i2v` | 20 | 24 | 30 |
| `wan2.2-5b`, `wan2.2-5b-i2v` | 31.9 | 26 | 33 |
| `hunyuanvideo-1.5-480p`, `hunyuanvideo-1.5-720p` | 49.7 | 38 | 48 |
| `hunyuanvideo-1.5-480p-i2v` | 50.5 | 39 | 49 |
| `wan2.1-14b` | 80.4 | 45 | 57 |
| `wan2.2-14b`, `wan2.2-14b-i2v` | 117.5 | 77 | 97 |
| `ltx2`, `ltx2-i2v` (legacy) | 86.7 | 78 | 98 |

## Speech

The catalog sets a VRAM figure only for `ming-tts-0.5b`.

| Model | Task | Size | Notes |
|-------|------|------|-------|
| `kokoro` | Text-to-speech | 0.33 | Default; runs on CPU |
| `phonon` | Text-to-speech | 0.21 | Fast on CPU |
| `ming-tts-0.5b` | Text-to-speech | 3 | Min 4.5, Rec 6; experimental |
| `chatterbox` | Text-to-speech | 3 | Voice cloning |
| `bark-small`, `bark` | Text-to-speech | 1.5, 4.2 | |
| `mms-tts-eng` | Text-to-speech | 0.14 | |
| `whisper-base` to `whisper-large-v3` | Speech-to-text | 0.27 to 3.1 | Smaller models suit CPU |

## Vision-Language and Text

The catalog sets no VRAM figure for these. Expect to need at least the size of the model.

| Models | Size |
|--------|------|
| `qwen3-vl-2b`, `qwen3-vl-4b`, `qwen3-vl-8b` | 4, 8, 16 |
| `internvl3.5-8b` | 17 |
| `qwen2.5-0.5b`, `llama-3.2-1b`, `llama-3.2-3b`, `mistral-7b` | 1 to 13.5 |

See [Vision-language](vision-language.md) and [Other tasks](other-tasks.md).
