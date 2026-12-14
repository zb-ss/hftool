# hftool Documentation

> [Back to README](../README.md)

## Getting started

| Page | What it covers |
|------|----------------|
| [Installation](installation.md) | Install paths for AMD (Docker), NVIDIA, Apple Silicon and CPU |
| [Install with an AI agent](ai-agent-install.md) | A copy-pastable prompt that lets a coding agent install hftool |
| [Terminal UI](tui.md) | The `hftool tui` screens and keys |
| [Docker](docker.md) | The published ROCm image, local builds, `hftool docker` commands |

## Using hftool

| Page | What it covers |
|------|----------------|
| [CLI reference](cli-reference.md) | Commands, options and task aliases |
| [Features](features.md) | File picker, history, dry runs, batch mode, completions |
| [Models](models.md) | Download, update and clean models; gated models; isolated environments |
| [Configuration](configuration.md) | The config file: locations, sections and keys |
| [Environment variables](environment.md) | Every `HFTOOL_*` variable and what Docker forwards |

## Hardware

| Page | What it covers |
|------|----------------|
| [GPU placement](gpu-placement.md) | How hftool picks GPUs, shards models, offloads and retries |
| [Hardware](hardware.md) | VRAM needs per model family, platform notes |
| [GPU setup](gpu-setup.md) | Native PyTorch for ROCm, CUDA, Apple MPS and CPU; troubleshooting |

## Task guides

| Page | What it covers |
|------|----------------|
| [Text-to-image](text-to-image.md) | Z-Image, Qwen Image, FLUX, SANA Sprint, SDXL |
| [Image-to-image](image-to-image.md) | Qwen Image Edit, FLUX.2 Klein, SDXL Refiner |
| [Text-to-video](text-to-video.md) | HunyuanVideo, Wan, CogVideoX, LTX-2, image-to-video |
| [Text-to-speech](text-to-speech.md) | Kokoro, Chatterbox voice cloning, Phonon, Ming TTS, Bark |
| [Speech-to-text](speech-to-text.md) | Whisper transcription |
| [Vision-language](vision-language.md) | Describe or ask about an image (`-t vlm`) |
| [Voiceover](voiceover.md) | Automatic, re-voice and script-based narration for videos |
| [Other tasks](other-tasks.md) | Text generation, classification and object detection |

## Help

- `hftool doctor` checks Python, PyTorch, the GPU, ffmpeg and the network.
- `hftool --help` and `hftool <command> --help` list every option.
- Bugs and questions: [GitHub Issues](https://github.com/zb-ss/hftool/issues).
