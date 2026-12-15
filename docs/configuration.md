# Configuration

> [Back to docs index](README.md)

Set defaults in TOML files. Variables are listed in [environment.md](environment.md).

## Priority

Highest first:

1. Command-line options
2. `HFTOOL_*` environment variables
3. Project config: `./.hftool/config.toml`
4. User config: `<config dir>/config.toml`
5. Built-in defaults and the model catalog

## Config Directory and Files

`<config dir>` is `$HFTOOL_CONFIG` if set, otherwise `~/.hftool`. Docker mounts it into the container.

| File | Purpose |
|------|---------|
| `<config dir>/config.toml` | User config |
| `./.hftool/config.toml` | Project config |
| `~/.hftool/.env` | [Environment variables loaded at startup](environment.md#the-env-file) (always this path) |
| `<config dir>/history.json` | Command history |
| `<config dir>/custom-models.json` | Models installed from the Hub |
| `<config dir>/envs/` | [Isolated environments](models.md#isolated-environments) |
| `<config dir>/benchmarks.json` | Benchmark results |
| `<config dir>/docker.conf` | Docker or native mode chosen in setup |
| `~/.hftool/models/` | Models (change with `models_dir`) |

## The config Command

```bash
hftool config init           # write a commented template to <config dir>/config.toml
hftool config init --force   # overwrite an existing file
hftool config show           # effective settings, their source, and which files were loaded
hftool config edit           # open the user config in $VISUAL or $EDITOR
```

`init` refuses to overwrite an existing file without `--force`. In the template every setting is commented out and
shows its default or an example, so the new file changes nothing until you uncomment a line.

`show` prints TOML. Each line ends with a comment naming the source: `default`, `user config`, `project config` or
`env HFTOOL_...`. The header lists the user and project config paths with `loaded`, `not found` or
`found but could not be read`. Command-line options are not shown, because they apply to one run. Settings that are
not set and have no default are left out. [User config only](#user-config-only) settings never show a project value.

`edit` creates the file from the template when it is missing. It uses `$VISUAL` first and then `$EDITOR`, and stops
with an error when neither is set.

All three commands honour `$HFTOOL_CONFIG`.

## Defaults

```toml
[defaults]
device = "auto"          # auto, cuda, mps, cpu
dtype = "bfloat16"       # bfloat16, float16, float32
```

| Key | Description |
|-----|-------------|
| `device` | Device when `--device` is `auto` |
| `dtype` | Data type |
| `models_dir` | Where models are stored (user config only) |
| `auto_download` | `true` downloads missing models without asking; the default is to ask (user config only; applies in Docker too) |
| `interactive` | `true` starts the wizard when you run `hftool` with no task |
| `gpu_safety_reserve_gb` | VRAM kept free when choosing a GPU (default 2.0) |
| `gpu_display_penalty_gb` | Penalty for a GPU driving a display (default 4.0) |

## Task Sections

Name a section after the full task name, not an alias. `model`, `device` and `dtype` set that
task's defaults. Every other key is passed to the model as a parameter, so use the real parameter name.

```toml
[text-to-image]
model = "z-image-turbo"
num_inference_steps = 8
width = 1024
height = 1024

[text-to-video]
model = "wan2.2-5b"
num_inference_steps = 40

[automatic-speech-recognition]
model = "whisper-large-v3-turbo"
```

## Model Aliases

```toml
[aliases]
fast-image = "z-image-turbo"
my-whisper = "openai/whisper-large-v3"
```

Then run `hftool -t t2i -m fast-image -i "A cat"`.

## Settings Saved from the TUI

The Settings screen (`s`) writes device, dtype, models directory and auto-download to `[defaults]`
in the user config. Comments and other sections are kept. A setting controlled by an environment
variable is shown but cannot be edited. In Docker, auto-download can be edited unless you set
`HFTOOL_AUTO_DOWNLOAD` yourself.

## Docker, Hub, Download, Offload Memory and Video Placement Sections

You only need these to change built-in behavior. Each key also has a variable named
`HFTOOL_<SECTION>_<KEY>`.

| Key | Default | Description |
|-----|---------|-------------|
| `[docker] image` | unset | Full image reference; overrides the keys below |
| `[docker] image_source` | `auto` | `auto`, `local` or `registry` |
| `[docker] registry_image` | `ghcr.io/zb-ss/hftool` | Image name without tag |
| `[docker] registry_tag_template` | `{platform}` | Also accepts `{version}` |
| `[docker] local_image_template` | `hftool:{platform}` | Tag of a local build |
| `[docker] stop_timeout_seconds` | `10` | Time to exit before a container is killed |
| `[hub] search_limit` | `30` | Results per Find search |
| `[hub] vram_overhead_factor` | `1.2` | Estimated VRAM = weight size × factor |
| `[hub] license_filters` | list | Licenses offered in the Find screen |
| `[hub] ignore_patterns` | list | Files never downloaded for Hub models |
| `[hub] pickle_patterns` | list | Pickle files skipped or refused |
| `[offload_memory] model_ram_factor` | `1.2` | RAM needed, as a multiple of model files |
| `[offload_memory] min_available_after_load_gb` | `8.0` | RAM kept free |
| `[offload_memory] max_swap_spill_gb` | `4.0` | Swap allowed before refusing |
| `[video_placement] shard_working_reserve_gb` | `4.0` | VRAM kept free per GPU when sharding |
| `[video_placement] shard_min_budget_gb` | `1.0` | Skip GPUs with a smaller budget |
| `[video_placement] decode_min_tile_px` | `64` | Smallest VAE tile on decode retry |
| `[download] progress_poll_seconds` | `1.0` | Progress refresh interval |
| `[download] source_timeout_seconds` | `120` | Timeout for an environment's source archive |
| `[environment_runner] log_tail_lines` | `20` | Log lines kept for environment errors |
| `[custom_models] min_size_gb` | `0.1` | Smallest size recorded for a Hub model |
| `[tui] input_extensions` | table | File types per input kind in the TUI picker |

```toml
[docker]
image = "ghcr.io/zb-ss/hftool:rocm-<version>"   # pins one version

[hub]
search_limit = 50
```

A list you set replaces the whole built-in list. A list variable such as
`HFTOOL_HUB_IGNORE_PATTERNS` holds only one pattern.

### User config only

A project config cannot change these: `models_dir`, `auto_download`, `[docker]`,
`[offload_memory]`, `[video_placement]`, `[hub] ignore_patterns` and `[hub] pickle_patterns`.
This way a checked-out directory cannot choose the Docker image or the models directory.

## Check Your Setup

```bash
hftool config show                               # effective settings and their source
hftool doctor                                    # shows which config files exist
hftool -t t2i -i "test" -o test.png --dry-run    # preview a run
```
