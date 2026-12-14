# hftool

Run Hugging Face models from a terminal UI or the command line: images,
video, speech, transcription and voiceovers. Built for AMD ROCm first; it also
runs on NVIDIA CUDA, Apple Silicon and CPU.

[![Watch the hftool demo](https://img.youtube.com/vi/oYANVmglEhs/maxresdefault.jpg)](https://www.youtube.com/watch?v=oYANVmglEhs)

## Install

**AMD GPU on Linux (recommended): Docker.** hftool runs models in a published
ROCm image, so the host needs no PyTorch or ROCm.

```bash
pipx install hftool
hftool docker pull      # the ROCm image, about 13 GB
hftool tui
```

**NVIDIA GPU, Apple Silicon or CPU: native install.**

```bash
pipx install "hftool[all]"
hftool doctor           # checks PyTorch, the GPU and ffmpeg
hftool tui --native
```

The [Installation Guide](docs/installation.md) covers every path in detail.

## Install with an AI agent

Paste this into Claude Code, Codex, Cursor or another coding agent:

```text
Install and set up hftool on this computer by following the agent prompt in
https://raw.githubusercontent.com/zb-ss/hftool/master/docs/ai-agent-install.md
Ask me before using sudo or downloading anything larger than 1 GB.
```

For agents without web access, copy the full prompt from
[docs/ai-agent-install.md](docs/ai-agent-install.md).

## Quick start

```bash
hftool tui                                                   # full-screen UI
hftool docker run -- -t t2i -i "A cat in space" -o cat.png   # CLI in Docker (AMD)
hftool -t t2i -i "A cat in space" -o cat.png                 # CLI, native install
hftool -t t2i -i "A cat in space" --dry-run                  # model, size, GPU; no download
```

hftool picks the GPU, and splits a model across GPUs or offloads it to the CPU
when it does not fit; see [GPU placement](docs/gpu-placement.md).

## Tasks

| Task | Alias | Models | Guide |
|------|-------|--------|-------|
| Text-to-image | `t2i` | Z-Image Turbo, Qwen Image 2512, FLUX.2 Klein 4B, SANA Sprint, FLUX.1, SDXL | [Guide](docs/text-to-image.md) |
| Image-to-image | `i2i` | Qwen Image Edit, FLUX.2 Klein 4B and 9B, SDXL Refiner | [Guide](docs/image-to-image.md) |
| Text-to-video | `t2v` | HunyuanVideo 1.5, Wan 2.1 and 2.2, CogVideoX, LTX-2 | [Guide](docs/text-to-video.md) |
| Image-to-video | `i2v` | HunyuanVideo 1.5 I2V, Wan 2.2 I2V, CogVideoX I2V, LTX-2 I2V | [Guide](docs/text-to-video.md) |
| Text-to-speech | `tts` | Kokoro, Chatterbox (voice cloning), Phonon, Ming TTS, Bark, MMS-TTS | [Guide](docs/text-to-speech.md) |
| Speech-to-text | `asr` | Whisper Large v3, v3 Turbo, Medium, Small, Base | [Guide](docs/speech-to-text.md) |
| Vision-language | `vlm` | Qwen 3 VL 2B, 4B and 8B, InternVL 3.5 8B | [Guide](docs/vision-language.md) |
| Voiceover | `vo` | Narration for a video: automatic, re-voice or from a script | [Guide](docs/voiceover.md) |
| Text generation and more | `llm` | Llama 3.2, Mistral 7B, Qwen 2.5; text and image classification, object detection | [Guide](docs/other-tasks.md) |

`hftool models -t <task>` lists every model with its download size.

## Documentation

- **Start:** [Installation](docs/installation.md), [Terminal UI](docs/tui.md),
  [Docker](docs/docker.md), [Install with an AI agent](docs/ai-agent-install.md)
- **Use:** [CLI reference](docs/cli-reference.md), [Features](docs/features.md),
  [Models](docs/models.md), [Configuration](docs/configuration.md),
  [Environment variables](docs/environment.md)
- **Hardware:** [GPU placement](docs/gpu-placement.md), [Hardware](docs/hardware.md),
  [GPU setup](docs/gpu-setup.md)

All pages: [docs/README.md](docs/README.md). Release notes:
[GitHub Releases](https://github.com/zb-ss/hftool/releases).

## Contributing

Bug reports, model requests and pull requests are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).

- [Report a bug](https://github.com/zb-ss/hftool/issues/new?template=bug_report.md)
- [Request a model](https://github.com/zb-ss/hftool/issues/new?template=model_request.md)

## License

MIT
