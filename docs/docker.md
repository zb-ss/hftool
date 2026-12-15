# Docker Guide

> [Back to docs index](README.md)

`hftool tui` and `hftool docker run` run hftool in a container. The plain CLI (`hftool -t ...`) runs natively and
needs PyTorch on your machine ([GPU setup](gpu-setup.md)).

The container brings its own GPU libraries and PyTorch. It uses your host's GPU kernel driver, so you do not need to
install or replace ROCm on the host.

| Platform | Image | How you get it | GPU access |
|----------|-------|----------------|------------|
| AMD ROCm | `ghcr.io/zb-ss/hftool` | Pulled, or built from a source checkout | `/dev/kfd` and the render devices |
| NVIDIA CUDA | `hftool:cuda` | Built from a source checkout only | `--gpus` (needs nvidia-container-toolkit) |
| CPU | `hftool:cpu` | Built from a source checkout only | None |

Docker GPU passthrough is not supported on Apple Silicon. Run natively there.

## Published ROCm Image

A pipx or pip install on AMD Linux uses the published image. It is a large download, pulled automatically on first
use. See [Installation](installation.md).

```bash
hftool docker status    # hardware, Docker, and which image is used
hftool docker pull      # fetch the published image
hftool docker update    # pull a newer image, or rebuild a local one
hftool doctor           # also reports the image and running hftool containers
```

In the TUI, open Settings (`s`) and choose **Update image**. See [Terminal UI](tui.md).

The published tags are `rocm` and `rocm-<version>`. To pin a version, set it in `~/.hftool/config.toml`:

```toml
[docker]
image = "ghcr.io/zb-ss/hftool:rocm-<version>"
```

You can also set `HFTOOL_DOCKER_IMAGE`. The other `[docker]` keys are in [Configuration](configuration.md).

## Build from a Source Checkout

This is the only Docker route for NVIDIA and CPU. A source checkout also builds locally on AMD.

```bash
git clone https://github.com/zb-ss/hftool
cd hftool
pip install -e .
hftool docker build
```

| Option | Effect |
|--------|--------|
| `-p, --platform rocm\|cuda\|cpu` | Platform to build (default: detected) |
| `-f, --force` | Rebuild without asking if the image exists |
| `--no-cache` | Build without the Docker cache |

The install must be editable (`-e`), because the build needs the `docker/` directory of the checkout.

## Run Commands in the Container

```bash
hftool docker run -- -t t2i -i "A cat" -o cat.png
hftool docker run --gpu 1 -- -t t2v -i "A cat" -o cat.mp4
hftool docker run --gpu 0,1 -- -t t2v -m hunyuanvideo-1.5-480p -i "A cat" -o cat.mp4
```

With `-o`, the output file opens on the host when the run finishes. Add `--no-open` after `--` to stop that.

`hftool docker setup` is an optional wizard. It detects your hardware and fetches or builds the image. It does not
change how `hftool -t ...` runs. `hftool doctor` reads the saved mode: in Docker mode, or when the image is
already present, it reports a missing host PyTorch as optional.

### GPU selection

| Option | Description |
|--------|-------------|
| `--gpu auto` | hftool chooses |
| `--gpu 1` | One GPU by index |
| `--gpu 0,1` | These GPUs, with the model sharded across them |
| `--gpu all` | All discrete GPUs, with the model sharded across them |
| (none) | On AMD with several GPUs: a picker in a terminal, automatic placement otherwise |

`HFTOOL_GPU` sets the same value. `hftool tui` without `--gpu` passes every discrete GPU to the container and chooses
per model. For how hftool chooses, see [GPU placement](gpu-placement.md).

On AMD, only the selected GPUs' render devices are passed in. hftool also sets:

| Variable | Value |
|----------|-------|
| `ROCR_VISIBLE_DEVICES` | The passed GPUs as the container numbers them (from 0, in PCI order) |
| `HIP_VISIBLE_DEVICES` | The same GPUs in preference order, so the preferred one is `cuda:0` |
| `HFTOOL_PHYSICAL_GPU_INDICES` | The host indices, for display |

## Files, Models and Outputs

The container runs as your user, so output files belong to you.

| Host | Container | Purpose |
|------|-----------|---------|
| Current directory | `/workspace` | Relative input and output paths |
| Your home directory | `/home/host` | File picker |
| `~/.hftool` (or `HFTOOL_CONFIG`) | `/data/hftool` | Config, history, models |
| `~/.cache/huggingface` (or `HF_HOME`) | `/data/huggingface` | Hugging Face cache |
| Your models directory, if set | `/models` | Downloaded models |
| Parent of an absolute or `~` `-o` path | `/output` | Output file |

Your whole home directory is visible inside the container.

Models are stored in `~/.hftool/models` unless you set `HFTOOL_MODELS_DIR` or `models_dir` in your user config. See
[Model management](models.md).

If files in the Hugging Face cache belong to another user (for example root), hftool first runs a short root
container that changes their owner to you.

## Forwarded Variables

`hftool docker run` and `hftool tui` pass these from your environment (including `~/.hftool/.env`):

| Variables | Purpose |
|-----------|---------|
| `HF_TOKEN` | Gated models |
| `HF_HUB_*` (selected), `HUGGINGFACE_HUB_CACHE` | Hugging Face Hub behaviour |
| `OPENAI_API_KEY`, `GOOGLE_API_KEY` | Cloud vision models for voiceover |
| `HSA_OVERRIDE_GFX_VERSION` | AMD architecture override |
| `HFTOOL_CPU_OFFLOAD`, `HFTOOL_MULTI_GPU` | Placement choices |
| `HFTOOL_OFFLOAD_MEMORY_*`, `HFTOOL_VIDEO_PLACEMENT_*` | Placement tuning (numbers) |
| `HFTOOL_DEBUG`, `HFTOOL_LOG_FILE` | Logging (the log directory is mounted) |
| `HFTOOL_AUTO_DOWNLOAD` | Download confirmation, only when you set it |

`HFTOOL_AUTO_DOWNLOAD` is passed only when you set it to `1` or `0` (also `true`/`false`, `yes`/`no`). Otherwise
the container reads `auto_download` from your user config and asks before downloading a missing model. A run without a
terminal (a script, CI or a pipe) cannot ask: it stops with an error unless auto-download is on. Set
`HFTOOL_AUTO_DOWNLOAD=1` for that run, or download first with `hftool docker run -- download -t <task>`. All variables
are described in [Environment variables](environment.md).

## Stopping and Leftover Containers

- In a script or CI, Ctrl-C, SIGTERM or SIGHUP on the host stops the container. hftool exits with 130, 143 or 129.
- In a terminal, Ctrl-C goes to the program in the container. A second SIGINT sent to the host process, or SIGTERM or
  SIGHUP, stops the container.
- The wait before Docker kills it is `stop_timeout_seconds` (default 10).

If the launcher was killed with SIGKILL, the container can keep running and holding the GPU:

```bash
hftool docker cleanup          # list running hftool containers and ask before stopping them
hftool docker cleanup --yes    # stop without asking
```

## Legacy: install.sh

`install.sh` in the repository root is a legacy installer and is not recommended. It builds the image locally from a
clone and installs a Docker-only wrapper at `~/.local/bin/hftool`, which replaces a pipx-installed `hftool`.
