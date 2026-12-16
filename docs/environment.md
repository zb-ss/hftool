# Environment Variables

> [Back to docs index](README.md)

Variables override [config files](configuration.md). Command-line options override variables.
For GPU driver and PyTorch variables (`HSA_OVERRIDE_GFX_VERSION`, `MIOPEN_LOG_LEVEL`,
`PYTORCH_ALLOC_CONF`, `CUDA_VISIBLE_DEVICES`) see [GPU setup](gpu-setup.md).

## The .env File

hftool loads `~/.hftool/.env` at startup. This path does not follow `HFTOOL_CONFIG`.
A `.env` in the current directory is not read; hftool prints a one-line warning.
Variables already set in your shell win.

```bash
# ~/.hftool/.env
HFTOOL_MODELS_DIR=/data/models
HFTOOL_AUTO_DOWNLOAD=1
```

See [`.env.example`](../.env.example) for a template.

## Core

| Variable | Default | Description |
|----------|---------|-------------|
| `HFTOOL_CONFIG` | `~/.hftool` | Config directory |
| `HFTOOL_MODELS_DIR` | `~/.hftool/models` | Model storage |
| `HFTOOL_AUTO_DOWNLOAD` | unset (ask) | `1` downloads without asking; `0` overrides `auto_download = true`. Without a terminal a missing model is an error unless this is on |
| `HFTOOL_INPUT_LITERAL` | `0` | `1`, `true` or `yes` uses the `-i` value of a text task as text exactly as given and never reads it as a file (same as `--input-literal`); `0`, `false`, `no` or empty keeps the default; any other value is an error, also inside Docker |
| `HFTOOL_DEVICE` | `auto` | Device when `--device` is `auto` |
| `HFTOOL_DTYPE` | unset | Data type when `--dtype` is not given |
| `HFTOOL_MODEL` | unset | Model when `-m` is not given (applies to every task) |
| `HFTOOL_AUTO_OPEN` | unset | `1` or `0`; unset opens media files (native runs) |
| `HFTOOL_INTERACTIVE` | `0` | `1` starts the wizard when no task is given |
| `HFTOOL_DEBUG` | `0` | `1` shows all warnings |
| `HFTOOL_LOG_FILE` | unset | Also write warnings and debug messages to this file |
| `HFTOOL_QUIET` | `0` | Silences some progress messages; see also `-q` |
| `HFTOOL_ATTENTION_BACKEND` | unset | Diffusers attention backend (default: PyTorch SDPA) |
| `HFTOOL_TORCH_COMPILE` | `0` | `1` enables `torch.compile` |
| `HFTOOL_ROCM_PATH` | unset | Extra ROCm library path, for example Ollama's |

## Docker and Hub

| Variable | Default | Description |
|----------|---------|-------------|
| `HFTOOL_DOCKER_IMAGE` | unset | Exact image, for example `ghcr.io/zb-ss/hftool:rocm-<version>` |
| `HFTOOL_DOCKER_IMAGE_SOURCE` | `auto` | `auto` builds in a source checkout, else pulls; `local`; `registry` |
| `HFTOOL_DOCKER_REGISTRY_IMAGE` | `ghcr.io/zb-ss/hftool` | Image name without tag |
| `HFTOOL_DOCKER_REGISTRY_TAG_TEMPLATE` | `{platform}` | Tag; also accepts `{version}` |
| `HFTOOL_DOCKER_LOCAL_IMAGE_TEMPLATE` | `hftool:{platform}` | Tag of a local build |
| `HFTOOL_DOCKER_STOP_TIMEOUT_SECONDS` | `10` | Time to exit before a container is killed |
| `HFTOOL_HUB_SEARCH_LIMIT` | `30` | Results per Find search |
| `HFTOOL_HUB_VRAM_OVERHEAD_FACTOR` | `1.2` | VRAM estimate multiplier |
| `HFTOOL_HUB_IGNORE_PATTERNS` | catalog list | One pattern, replaces the list |
| `HFTOOL_HUB_PICKLE_PATTERNS` | catalog list | One pattern, replaces the list |
| `HFTOOL_DOWNLOAD_PROGRESS_POLL_SECONDS` | `1.0` | Progress refresh interval |
| `HFTOOL_DOWNLOAD_SOURCE_TIMEOUT_SECONDS` | `120` | Environment source archive timeout |
| `HFTOOL_ENVIRONMENT_RUNNER_LOG_TAIL_LINES` | `20` | Log lines kept for environment errors |
| `HFTOOL_CUSTOM_MODELS_MIN_SIZE_GB` | `0.1` | Smallest size recorded for a Hub model |
| `HF_XET_HIGH_PERFORMANCE` | unset | `1` enables high-performance Xet downloads in `huggingface_hub` (forwarded to Docker along with other `HF_XET_*` variables) |

## Placement and Offload

How these interact is explained in [GPU placement](gpu-placement.md).

| Variable | Default | Description |
|----------|---------|-------------|
| `HFTOOL_GPU` | unset | Same values as `--gpu`: `auto`, `all`, `0`, `0,1` |
| `HFTOOL_MULTI_GPU` | unset (automatic) | `1` or `balanced` shards across GPUs; `0` forbids it |
| `HFTOOL_CPU_OFFLOAD` | unset (automatic) | `0` never, `1` model offload, `2` sequential offload |
| `HFTOOL_GPU_SAFETY_RESERVE_GB` | `2.0` | VRAM kept free when choosing a GPU |
| `HFTOOL_GPU_DISPLAY_PENALTY_GB` | `4.0` | Penalty for a GPU driving a display |
| `HFTOOL_OFFLOAD_MEMORY_MODEL_RAM_FACTOR` | `1.2` | RAM needed, as a multiple of model files |
| `HFTOOL_OFFLOAD_MEMORY_MIN_AVAILABLE_AFTER_LOAD_GB` | `8.0` | RAM kept free |
| `HFTOOL_OFFLOAD_MEMORY_MAX_SWAP_SPILL_GB` | `4.0` | Swap allowed before refusing a video run |
| `HFTOOL_VIDEO_PLACEMENT_SHARD_WORKING_RESERVE_GB` | `4.0` | VRAM kept free per GPU when sharding video |
| `HFTOOL_VIDEO_PLACEMENT_SHARD_MIN_BUDGET_GB` | `1.0` | Skip GPUs with a smaller budget |
| `HFTOOL_VIDEO_PLACEMENT_DECODE_MIN_TILE_PX` | `64` | Smallest VAE tile on decode retry |

## Voiceover and Cloud VLM

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | unset | For `openai/...` VLM models |
| `GOOGLE_API_KEY` | unset | For `google/...` VLM models |
| `HFTOOL_CLOUD_VLM_TIMEOUT_MS` | `120000` | Google request timeout (minimum 10000) |
| `HFTOOL_CLOUD_VLM_TIMEOUT_S` | unset | Same in seconds; `_MS` wins |
| `HFTOOL_SCRIPT_GEN_TIMEOUT_S` | `240` | Script generation timeout in the TUI |
| `EDITOR`, `VISUAL` | unset | Editor for script review |

## Hugging Face

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | Token for [gated models](models.md#gated-models) |
| `HUGGINGFACE_TOKEN` | Used if `HF_TOKEN` is unset (native runs) |
| `HF_HOME` | Hugging Face cache directory |
| `HF_HUB_OFFLINE` | `1` stops Hub network access |
| `HF_HUB_DISABLE_PROGRESS_BARS` | `1` hides download progress bars |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | `1` hides the symlink warning |
| `HUGGINGFACE_HUB_CACHE` | Hub cache location |

## Forwarded into Docker

`hftool docker run` and `hftool tui` pass only these from the host:

- `HFTOOL_CPU_OFFLOAD`, `HFTOOL_MULTI_GPU`, `HFTOOL_OFFLOAD_MEMORY_*`, `HFTOOL_VIDEO_PLACEMENT_*` (valid values only)
- `HFTOOL_DEBUG`, `HFTOOL_LOG_FILE` (its directory is mounted)
- `HF_TOKEN`, `HF_HUB_OFFLINE`, `HF_HUB_DISABLE_PROGRESS_BARS`, `HF_HUB_DISABLE_SYMLINKS_WARNING`, `HUGGINGFACE_HUB_CACHE`
- `OPENAI_API_KEY`, `GOOGLE_API_KEY`
- `HFTOOL_AUTO_DOWNLOAD` (`1`/`0`, `true`/`false`, `yes`/`no`; only when you set it)
- `HFTOOL_INPUT_LITERAL` (only when you set it; any value you set is forwarded, and the container rejects an unknown one).
  `hftool --input-literal docker run ...` and `hftool --input-literal tui` set it to `1` in the container.
  History and the "To reproduce" line keep `--input-literal`, so a rerun never reads the text as a file.
- `HSA_OVERRIDE_GFX_VERSION` (ROCm)
- `HFTOOL_CONFIG`, `HFTOOL_MODELS_DIR`, `HF_HOME`: the directories are mounted

When `HFTOOL_AUTO_DOWNLOAD` is not set, the container uses `auto_download` from your user config and asks before
downloading. `HFTOOL_GPU` and the `HFTOOL_DOCKER_*` settings act on the host.
