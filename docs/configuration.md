# Configuration Guide

hftool supports flexible configuration through multiple sources, allowing you to set defaults and override them as needed.

## Configuration Priority

Configuration is resolved in this order (highest to lowest priority):

1. **CLI arguments** - Command line flags always win
2. **Environment variables** - `HFTOOL_*` variables
3. **Project config** - `./.hftool/config.toml` in current directory
4. **User config** - `<config dir>/config.toml`
5. **Built-in defaults** - Sensible defaults for all options (including the packaged model catalog)

The config directory (`<config dir>`) is `$HFTOOL_CONFIG` when that variable is set, otherwise `~/.hftool`. Inside the Docker runtime it is the mounted `~/.hftool` of the host.

## Config File Locations

| Location | Purpose |
|----------|---------|
| `~/.hftool/config.toml` | User-level defaults (applies everywhere) |
| `./.hftool/config.toml` | Project-specific overrides |
| `~/.hftool/models/` | Default model cache directory |
| `~/.hftool/history.json` | Command history for interactive mode |
| `~/.hftool/custom-models.json` | Models installed from the Hugging Face Hub (Find screen) |
| `~/.hftool/envs/` | Isolated model environments (see [models.md](models.md)) |
| `~/.hftool/benchmarks.json` | Performance benchmark results |

## Config File Format (TOML)

```toml
# ~/.hftool/config.toml

# Default settings for all tasks
[defaults]
# Default output directory for generated files
output_dir = "~/AI/outputs"

# Default device selection: auto, cuda, cpu, mps
device = "auto"

# Auto-download models without prompting
auto_download = false

# Open generated files automatically
auto_open = false

# Default inference settings
steps = 30
guidance = 7.5
seed = -1  # -1 = random

# Task-specific overrides
[text-to-image]
model = "zimage"
width = 1024
height = 1024
steps = 25

[text-to-video]
model = "wan2.2-5b"
fps = 24
duration = 5.0

[text-to-speech]
model = "bark"
voice = "v2/en_speaker_6"

[automatic-speech-recognition]
model = "whisper-large-v3"
language = "auto"

# Model aliases (shortcuts)
[aliases]
sdxl = "stabilityai/stable-diffusion-xl-base-1.0"
flux = "black-forest-labs/FLUX.1-schnell"
```

## Settings Saved from the TUI

The TUI Settings screen (`s` on the home screen) saves device, dtype, models
directory and auto-download to the `[defaults]` section of
`<config dir>/config.toml` (button or `ctrl+s`). Saved values are loaded on the
next start. Comments and unrelated sections in the file are kept. A setting
whose `HFTOOL_*` environment variable is set is shown with that value and
cannot be edited.

```toml
[defaults]
device = "auto"
dtype = "bfloat16"
models_dir = "~/AI/models"
auto_download = true
```

> **User-only settings:** `auto_download` (like the `[docker]` section and the hub ignore patterns) is read
> only from `~/.hftool/config.toml` or `HFTOOL_AUTO_DOWNLOAD`. A value in a project `./.hftool/config.toml`
> is ignored, so a checked-out project cannot switch off the download confirmation.

## Docker, Hub, Download, Offload Memory and Video Placement Sections

```toml
[docker]
# Full image reference to use; overrides everything below
image = "ghcr.io/zb-ss/hftool:rocm-0.10.4"
# auto (default): local build in a source checkout, published image otherwise
# local | registry
image_source = "auto"
registry_image = "ghcr.io/zb-ss/hftool"
registry_tag_template = "{platform}"      # also accepts {version}
local_image_template = "hftool:{platform}"
stop_timeout_seconds = 10                 # seconds a container gets to exit after SIGTERM before it is killed

[hub]
search_limit = 30              # results per Find search
vram_overhead_factor = 1.2     # estimated VRAM = weights size x factor
license_filters = ["apache-2.0", "mit"]   # licences offered in the Find screen
# Files never downloaded for Hub-installed models: alternative weight formats
# and framework exports
ignore_patterns = ["*.onnx", "*.gguf", "onnx/*", "tf_model*"]
# Additionally skipped when the repository has safetensors weights, or when
# pickle weights are not allowed
pickle_patterns = ["*.bin", "*.pt", "*.pth", "*.ckpt", "*.pkl"]

[offload_memory]               # safety limits for CPU-offloaded video runs; see text-to-video.md
model_ram_factor = 1.2
min_available_after_load_gb = 8.0
max_swap_spill_gb = 4.0

[video_placement]
shard_working_reserve_gb = 4.0 # VRAM kept free per GPU when a video model is sharded
shard_min_budget_gb = 1.0     # GPUs with a smaller weight budget are left out of sharding
decode_min_tile_px = 64       # smallest VAE tile edge the out-of-memory decode retry may fall back to

[download]
progress_poll_seconds = 1.0    # how often download progress is refreshed
source_timeout_seconds = 120   # timeout for downloading an isolated environment's source archive

[environment_runner]
log_tail_lines = 20            # worker output lines kept for an isolated environment's error message

[custom_models]
min_size_gb = 0.1              # smallest size recorded for a Hub-installed model
```

Each key can also be set through an environment variable; see
[environment.md](environment.md). For the two list keys an environment variable
(`HFTOOL_HUB_IGNORE_PATTERNS`, `HFTOOL_HUB_PICKLE_PATTERNS`) holds a single
pattern that replaces the whole list; set several patterns in the config file.

The `[docker]`, `[offload_memory]` and `[video_placement]` sections and the `[hub]` keys
`ignore_patterns` and `pickle_patterns` are honoured only from the user config (`<config dir>/config.toml`) and from
environment variables. The same keys in a project config
(`./.hftool/config.toml`) are ignored, so a working directory cannot choose
which Docker image runs or re-enable skipped weight files. The other `[hub]`
and `[download]` keys follow the normal priority order.

`models_dir` is read from `HFTOOL_MODELS_DIR` or the user config only, for native runs and for the directory
that `hftool docker run` and `hftool tui` bind-mount into the container. A `models_dir` in a project config is
ignored with a one-line warning, so a checked-out project cannot choose which directory is read or cleaned.

## Per-Model Configuration

You can configure settings for specific models:

```toml
# Model-specific settings
[models."stabilityai/stable-diffusion-xl-base-1.0"]
steps = 30
guidance = 7.5
scheduler = "euler"

[models."Lightricks/LTX-Video"]
steps = 50
guidance = 3.5
fps = 24

[models."suno/bark"]
voice = "v2/en_speaker_6"
```

## Environment Variables

All settings can also be set via environment variables. See [environment.md](environment.md) for the complete list.

Common pattern:
- Config key `auto_download` → Environment variable `HFTOOL_AUTO_DOWNLOAD`
- Config key `models_dir` → Environment variable `HFTOOL_MODELS_DIR`

## Example Configurations

### Minimal Setup (AMD GPU)

```toml
# ~/.hftool/config.toml
[defaults]
auto_download = true
output_dir = "~/AI"
```

### Multi-GPU Workstation

```toml
# ~/.hftool/config.toml
[defaults]
auto_download = true
multi_gpu = true

[text-to-video]
# Large video models benefit from multi-GPU
model = "hunyuan"
```

### Low-VRAM Setup (8GB GPU)

```toml
# ~/.hftool/config.toml
[defaults]
cpu_offload = 1

[text-to-image]
model = "sdxl"  # Works well on 8GB
steps = 20
```

### CI/CD Pipeline

```bash
# Environment variables for headless operation
export HFTOOL_AUTO_DOWNLOAD=1
export HFTOOL_QUIET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HFTOOL_AUTO_OPEN=0
```

## Validating Configuration

Check your current configuration:

```bash
# Show loaded config files
hftool doctor

# Test with dry-run
hftool -t t2i -i "test" -o test.png --dry-run
```

## Creating Config Directory

```bash
# Create config directory structure
mkdir -p ~/.hftool

# Copy example config
cat > ~/.hftool/config.toml << 'EOF'
[defaults]
auto_download = false
output_dir = "~/AI"

[text-to-image]
model = "zimage"
steps = 25
EOF
```
