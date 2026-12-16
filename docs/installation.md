# Installation

> [Back to docs index](README.md)

Pick the path for your hardware:

| Hardware | Path | Models run in |
|----------|------|---------------|
| AMD GPU, Linux | [Docker](#amd-gpu-on-linux-docker) (recommended) | The published ROCm image |
| NVIDIA GPU, Linux | [Native](#nvidia-gpu-on-linux) | Host Python with CUDA PyTorch |
| Apple Silicon | [Native](#apple-silicon) | Host Python with Metal (MPS) |
| No GPU | [Native](#cpu-only) | Host Python on the CPU |

Would you rather let a coding agent do it? See [Install with an AI agent](ai-agent-install.md).

## Requirements

- Python 3.10 or newer (tested with 3.10 to 3.12) and [pipx](https://pipx.pypa.io/).
- Disk space for models: from 0.14 GB to over 100 GB per model, stored in
  `~/.hftool/models` (change it with `HFTOOL_MODELS_DIR`).
- Docker path: Docker Engine that works without `sudo`, and about 13 GB for the image.
- Native paths: `ffmpeg` on the host, for video output and MP3 audio.

## AMD GPU on Linux: Docker

The image carries a tested ROCm and PyTorch stack, isolated from your graphics
drivers. The host needs only the thin `hftool` package.

```bash
pipx install hftool
hftool docker pull      # ghcr.io/zb-ss/hftool:rocm, about 13 GB
hftool docker status    # GPU, image and Docker checks
hftool tui
```

- `hftool tui` and `hftool docker run -- <hftool arguments>` run inside the
  container. A plain `hftool -t ...` runs on the host and needs a native install.
- The container sees only the GPUs hftool selects; see [Docker](docker.md) and
  [GPU placement](gpu-placement.md).
- Inside Docker, hftool asks before downloading a missing model, as a native run
  does. See [Model management](models.md).

Upgrade both parts together:

```bash
pipx upgrade hftool
hftool docker update    # pulls the newest published image
```

To stay on one image version, set `image = "ghcr.io/zb-ss/hftool:rocm-<version>"`
in the `[docker]` section of your [config file](configuration.md).

## NVIDIA GPU on Linux

```bash
pipx install "hftool[all]"   # brings PyTorch with CUDA from PyPI
hftool doctor                # PyTorch and the GPU should be found
hftool tui --native
```

If `hftool doctor` reports no GPU, reinstall PyTorch with
`pipx runpip hftool install --force-reinstall torch torchvision torchaudio`,
or run the interactive wizard `hftool setup`.

## Apple Silicon

```bash
brew install ffmpeg pipx
pipx install "hftool[all]"
hftool doctor
hftool tui --native
```

## CPU only

```bash
pipx install "hftool[all]"
pipx runpip hftool uninstall -y torch torchvision torchaudio
pipx runpip hftool install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
hftool doctor
```

The CPU is slow for image and video models. Small models such as Kokoro
(text-to-speech) and Whisper Base (speech-to-text) work well.

## AMD GPU without Docker

A native ROCm install is possible but depends on your system's ROCm and
drivers:

```bash
pipx install "hftool[all]"
pipx runpip hftool uninstall -y torch torchvision torchaudio
pipx runpip hftool install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm10.0
hftool doctor
```

[GPU setup](gpu-setup.md) covers ROCm versions, `HSA_OVERRIDE_GFX_VERSION` and
troubleshooting.

## Smaller native installs

`hftool[all]` covers the common tasks. Model packages such as Kokoro and
Chatterbox install when you first use the model (the AMD ROCm Docker image
already includes both), and a voiceover from an `.srt` script also needs
`with_voiceover`. To install only what you use, pick extras:

| Extra | For |
|-------|-----|
| `with_t2i` | Text-to-image and image-to-image |
| `with_t2v` | Text-to-video and image-to-video |
| `with_tts_kokoro`, `with_tts_chatterbox`, `with_tts_phonon`, `with_tts` | Text-to-speech (Kokoro, Chatterbox, Phonon, Bark and MMS) |
| `with_stt` | Speech-to-text (Whisper) |
| `with_vlm` | Vision-language |
| `with_voiceover`, `with_auto_voiceover` | Voiceover from an `.srt` script; automatic voiceover (adds scene detection) |
| `with_tui` | The terminal UI |
| `with_interactive` | The `-I` wizard and the richer file picker |

Example: `pipx install "hftool[with_t2i,with_tui]"`.

## Without pipx

```bash
python3 -m venv ~/.venvs/hftool
~/.venvs/hftool/bin/pip install "hftool[all]"
~/.venvs/hftool/bin/hftool doctor
```

## PyTorch on first run

On a native install without PyTorch, the first task run offers to install the
right build. `hftool setup` runs the same wizard at any time.

## Uninstall

```bash
pipx uninstall hftool
docker image rm ghcr.io/zb-ss/hftool:rocm   # Docker path only
```

Models stay in `~/.hftool/models` and settings in `~/.hftool` until you delete
them.

## Development install

To work on hftool itself, see [CONTRIBUTING.md](../CONTRIBUTING.md).
