# Docker Guide

> [Back to README](../README.md) | [Installation](installation.md)

Docker is the normal hftool runtime on AMD. It supplies the supported
ROCm/PyTorch userspace while continuing to use the host's existing `amdgpu`
kernel driver, so no system ROCm stack or host graphics-driver replacement is
required.

**Benefits:**
- ROCm 10.2 isolated from system (won't affect gaming drivers)
- All dependencies pre-installed (no pip conflicts)
- Works on any Linux with Docker

## Docker Install

**Option 1: One-liner install (recommended)**
```bash
curl -fsSL https://raw.githubusercontent.com/zb-ss/hftool/master/install.sh | bash

# With options:
curl -fsSL ... | bash -s -- --platform rocm      # Force platform
curl -fsSL ... | bash -s -- --install-dir /usr/local/bin  # Custom dir
```

**Option 2: Manual setup via pip**
```bash
# Install hftool (thin CLI wrapper)
pip install hftool

# Run the setup wizard
hftool docker setup
```

The setup wizard will detect your GPU, build a Docker image, and configure hftool to run commands in the container.

## Published Image

A ready-made ROCm image is published to the GitHub Container Registry
(`ghcr.io/zb-ss/hftool`, tags `rocm` and `rocm-<version>`). Installs from
pip or pipx pull it automatically on first use, so no local build (about 20
minutes) is needed. Source checkouts keep building the image locally.

```bash
hftool docker pull      # fetch the published image
hftool docker update    # pull a newer image (or rebuild a local one)
```

To update from the TUI, open Settings (`s`), which shows the running image,
and choose **Update image**. After confirming, the TUI closes, the image is
updated on the host and the TUI restarts.

To pin a version, set the image in `~/.hftool/config.toml`:

```toml
[docker]
image = "ghcr.io/zb-ss/hftool:rocm-0.10.4"
```

or export `HFTOOL_DOCKER_IMAGE`. See [configuration.md](configuration.md) for
the other `[docker]` keys.

## Stopping and Leftover Containers

Every container that `hftool docker run` and `hftool tui` start runs with `--init`, a unique name
(`hftool-<pid>-<random>`) and the label `hftool.launcher=1`, so a stop signal reaches the program and a GPU is not held
after the run ends.

- Without a terminal (scripts, CI), Ctrl-C, `kill` (SIGTERM) or a closed terminal (SIGHUP) on the host makes hftool run
  `docker stop -t <seconds> <name>`, wait for the docker client and exit with 130, 143 or 129. The same happens after an
  unexpected error in the launcher. The wait is `stop_timeout_seconds` (default 10, see
  [configuration.md](configuration.md)).
- With a terminal (the TUI), Ctrl-C goes to the program in the container as usual. A SIGINT sent to the host process
  is ignored the first time (a second one stops the container); SIGTERM and SIGHUP stop it at once.
- If the launcher itself is killed with SIGKILL nothing can stop the container. List and stop such leftovers with:

```bash
hftool docker cleanup          # lists running hftool containers, asks before stopping them
hftool docker cleanup --yes    # stop without asking
```

## Manual Docker Commands

```bash
# Check Docker status
hftool docker status

# Pull the published image, or build locally
hftool docker pull
hftool docker build

# Run commands in Docker
hftool docker run -- -t t2i -i "A cat" -o cat.png

# GPU selection (AMD ROCm - uses device passthrough for reliable isolation)
hftool docker run --gpu 1 -- -t t2v -i "A cat" -o cat.mp4      # Use specific GPU
hftool docker run --gpu auto -- -t t2i -i "A cat" -o cat.png   # Auto-select non-display GPU
hftool docker run --gpu 0,1 -- -t t2v -m hunyuanvideo-1.5-480p -i "A cat" -o cat.mp4  # Multi-GPU

# Output files auto-open on host after generation completes
# Use --no-open to disable
hftool docker run -- -t t2i -i "A cat" -o cat.png --no-open
```

## Docker GPU Selection (AMD ROCm)

For multi-GPU AMD systems, hftool uses device passthrough to pass only selected GPU(s) to the container. This is more reliable than environment variable isolation:

```bash
# Interactive GPU selection (shown when multiple GPUs detected)
hftool docker run -- -t t2i -i "A cat" -o cat.png
#   Available GPUs:
#     [0] AMD Radeon RX 7900 XTX, 24.0GB (display)
#     [1] AMD Radeon RX 7900 XTX, 24.0GB
#   GPU> 1

# Explicit selection
hftool docker run --gpu 1 -- -t t2v -i "A cat" -o cat.mp4
```

| Option | Description |
|--------|-------------|
| `--gpu auto` | Select by model minimum, live free VRAM, reserve, and display pressure |
| `--gpu 0` | Use specific GPU by index |
| `--gpu 0,1` | Use multiple GPUs (multi-GPU mode) |
| (no option) | Interactive selection if multiple GPUs |

`hftool tui` is different by design: without an explicit `--gpu`, it exposes
all cards to the container so the TUI can recompute the best single card when
the selected model changes. Multi-GPU remains disabled until `--gpu all` is
explicitly requested.

For ROCm, hftool keeps physical and container identities distinct:

- `ROCR_VISIBLE_DEVICES` receives the selected physical host indices.
- `HIP_VISIBLE_DEVICES` receives the container-renumbered indices.
- `HFTOOL_PHYSICAL_GPU_INDICES` lets diagnostics explain the mapping.

For example, host GPU 1 is exposed as PyTorch `cuda:0`, while the TUI still
labels it as physical GPU 1. This avoids silently selecting host GPU 0 through
an incorrect double-renumbering.

## Environment Variables Passed to Docker

These environment variables are automatically passed through to the container:

| Variable | Description |
|----------|-------------|
| `HFTOOL_MODELS_DIR` | Custom models directory (mounted to `/models`); user config or environment only, a project `.hftool/config.toml` value is ignored with a warning |
| `HSA_OVERRIDE_GFX_VERSION` | AMD GPU architecture (e.g., `11.0.0` for RX 7900) |
| `HF_TOKEN` | HuggingFace token for gated models |
| `HFTOOL_DEBUG` | Enable debug output |
| `HFTOOL_LOG_FILE` | Log file path (directory is mounted) |

## Docker Files

| File | Purpose |
|------|---------|
| `docker/Dockerfile.rocm` | AMD ROCm 10.2.0 + PyTorch 2.15.0 (Ubuntu 24.04, Python 3.12) |
| `docker/Dockerfile.cuda` | NVIDIA CUDA 12.4 |
| `docker/Dockerfile.cpu` | CPU-only fallback |
| `docker/docker-compose.yml` | Easy GPU passthrough |

See [docker/README.md](../docker/README.md) for detailed Docker documentation.
