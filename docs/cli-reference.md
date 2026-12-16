# CLI Reference

> [Back to docs index](README.md)

Run `hftool <command> --help` for the full help of a command.

## Running a Task

```bash
hftool -t <task> -i <input> [-m <model>] [-o <output>] [-- model_args]
```

| Option | Description |
|--------|-------------|
| `-t, --task` | Task name or alias |
| `-m, --model` | Model name or path (task default if omitted) |
| `-i, --input` | Text, file path, or [`@` file reference](features.md#file-picker) |
| `--input-literal` | Use the `-i` value of a text task as text exactly as given, never as a file or `@` reference; same as `HFTOOL_INPUT_LITERAL=1` |
| `-o, --output-file` | Output path (auto-generated if omitted) |
| `-d, --device` | `auto` (default), `cuda`, `mps`, `cpu` |
| `-g, --gpu` | `auto`, `all`, `0`, `1`, `0,1`; see [GPU placement](gpu-placement.md) |
| `--dtype` | `bfloat16`, `float16`, `float32` |
| `--seed` | Random seed |
| `--interactive` | JSON input builder |
| `-I, --interactive-wizard` | Full interactive wizard |
| `--dry-run` | Preview without downloading or loading |
| `--batch` | Directory, or text file listing input files |
| `--batch-json` | JSON file with a list of inputs; see [Batch mode](features.md#batch-mode) |
| `--batch-output-dir` | Output directory for `--batch` |
| `--open / --no-open` | Open the output file, or don't |
| `-q, --quiet` | Quiet mode |
| `--json` | Print the result as JSON |
| `--embed-metadata / --no-embed-metadata` | Embed generation metadata (default: on) |
| `-v, --verbose` | Verbose output |
| `--list-tasks` | List tasks and aliases |

`hftool run` is the subcommand form. It takes `-t`, `-m`, `-i`, `-o`, `-d`, `-g`, `--dtype`, `--seed`,
`--interactive`, `--dry-run` and `--open/--no-open`.

### Model names and local paths

`-m` takes a catalog model name (see `hftool models -t <task>`), a Hugging Face repo id, or a local path.
A catalog name always wins: `-m sdxl` uses the catalog model even when a file or folder called `sdxl` is in
the current directory, and hftool prints a note to say so. To load a local model, write it as a path:
`./sdxl`, `~/models/sdxl` or an absolute path. A name that matches no catalog model is loaded from disk
when it exists there (with a note), and is otherwise treated as a Hugging Face repo id.

### Task aliases

| Alias | Task |
|-------|------|
| `t2i` | text-to-image |
| `i2i`, `img2img` | image-to-image |
| `t2v` | text-to-video |
| `i2v` | image-to-video |
| `tts` | text-to-speech |
| `asr`, `stt`, `speech-to-text` | automatic-speech-recognition |
| `vo` | voiceover |
| `vlm` | [vision-language](vision-language.md) |
| `llm` | text-generation |

### Model arguments and seeds

Arguments after `--` go to the model:

```bash
hftool -t t2i -i "A cat" -o cat.png -- --num_inference_steps 20 --guidance_scale 7.5
```

A top-level `--seed` wins over a `--seed` passed after `--`. Without either, a random seed is drawn.

Speech-to-text also reads `--format` (`text`, `json` or `srt`) from these arguments to choose the transcript format;
see [Speech-to-text](speech-to-text.md#output-formats).

### Opening output files

Native runs open image, audio and video output; `HFTOOL_AUTO_OPEN` changes that.
`hftool docker run` opens the `-o` file on the host after a successful run unless you pass `--no-open`.

Settings can also come from [config files](configuration.md) and [environment variables](environment.md).

## tui

Starts the [terminal UI](tui.md). It runs in Docker by default.

| Option | Description |
|--------|-------------|
| `--native` | Run without Docker (needs local dependencies) |
| `-g, --gpu` | GPU selection |

## docker

See the [Docker guide](docker.md).

| Command | Options | Description |
|---------|---------|-------------|
| `docker status` | | Docker, hardware and image status |
| `docker setup` | `--mode docker\|native` | Setup wizard, or set the mode directly |
| `docker pull` | `-p rocm\|cuda\|cpu` | Pull the published image |
| `docker build` | `-p rocm\|cuda\|cpu`, `-f`, `--no-cache` | Build the image |
| `docker update` | | Pull, or rebuild a local image |
| `docker run -- <args>` | `-g, --gpu` | Run hftool in the container |
| `docker cleanup` | `-y` | Stop hftool containers still running |

```bash
hftool docker run -- -t t2i -i "A cat" -o cat.png
```

## models, download, info, status, clean

See [model management](models.md).

| Command | Option | Description |
|---------|--------|-------------|
| `models` | `-t, --task` | Filter by task |
| | `-d, --downloaded` | Only downloaded models |
| | `--json` | JSON output |
| `download` | `-t, --task` | Download the task's default model |
| | `-m, --model` | Short name or repo ID |
| | `--all` | Default models of all tasks |
| | `-f, --force` | Download again |
| | `--resume / --no-resume` | Resume partial downloads (default: on) |
| `info <model>` | `--json` | Model details |
| `status` | | Models directory, downloads, disk usage |
| `clean` | `-m, --model` | Delete a model (repeatable) |
| | `--all` | Delete all downloaded models |
| | `-s, --select` | Interactive selection (also the default) |
| | `-y, --yes` | Skip confirmation |

## env

Manages [isolated environments](models.md#isolated-environments).

| Command | Option | Description |
|---------|--------|-------------|
| `env list` | | Name, fingerprint, size, state |
| `env remove <name>` | `--stale` | Only stale or incomplete directories |
| | `-y, --yes` | Skip confirmation |

## config

Creates, shows and edits the user config. See [configuration](configuration.md#the-config-command).

| Command | Option | Description |
|---------|--------|-------------|
| `config init` | `-f, --force` | Write the template user config; `--force` overwrites |
| `config show` | | Effective settings, their source and the config files found |
| `config edit` | | Open the user config in `$VISUAL` or `$EDITOR` |

## voiceover

See the [voiceover guide](voiceover.md). Pick one of `--auto`, `--revoice` or `--script`.

| Option | Description |
|--------|-------------|
| `--auto` | Video to narration (VLM analysis, then TTS) |
| `--revoice` | Re-voice existing narration |
| `-s, --script` | SRT or JSON script file |
| `-v, --video` | Input video |
| `-o, --output` | Output file (required): `.mp4` with video, `.wav` without |
| `--tts-model` | `kokoro` (default), `phonon`, `chatterbox`; checked against the catalog (not `ming-tts-0.5b`) |
| `--voice` | Voice name (default: the model's voice); a script segment's `voice` overrides it |
| `--voice-ref` | Reference audio for cloning (Chatterbox) |
| `--exaggeration` | Chatterbox emotion control (default 0.4); a script segment's `emotion` overrides it |
| `--keep-audio` | Duck the original audio instead of removing it |
| `--normalize-script` | Strip caption markup before TTS |
| `--fit-narration` | Prevent overlap and extend the video tail to fit speech |
| `--segments-dir` | Directory for segment WAV files |
| `--regenerate` | Generate every segment again instead of reusing unchanged ones |
| `--vlm-model` | Local name, or `openai/...`, `google/...` |
| `--style` | `tutorial`, `presentation`, `demo`, `casual`, `formal` |
| `--scene-threshold` | Scene detection sensitivity (default 3.0) |
| `--no-scene-grouping` | Use raw visual cuts |
| `--no-edit` | Skip the script editor |
| `--save-script` | Save the generated script |
| `-d, --device`, `--dtype` | Device and data type |

## history

Records command-line task runs. TUI and `voiceover` runs are not recorded.

| Option | Description |
|--------|-------------|
| `-n, --limit` | Entries to show (default 10) |
| `--rerun ID` | Run an entry again, after confirmation |
| `--clear` | Clear history, after confirmation |
| `--json` | JSON output |

History is stored in `history.json` in the [config directory](configuration.md#config-directory-and-files).

## benchmark

Runs real inference and reports load time, inference time and VRAM.

| Option | Description |
|--------|-------------|
| `-t, --task`, `-m, --model` | What to benchmark |
| `--all` | All downloaded models |
| `--skip-large` | Skip models over 15 GB |
| `-d, --device`, `--dtype` | Device and data type |
| `--json` | JSON output |

## completion

```bash
hftool completion bash        # print the script (bash, zsh, fish)
hftool completion --install   # detect the shell and install
```

Restart the shell afterwards.

## doctor

Checks Python, PyTorch, GPU, Docker, ffmpeg, network, optional features and config files.

When hftool runs through Docker, a missing host PyTorch is reported as optional instead of an error. The Docker check
shows the saved mode, the image (name, source, present or not, version) and the running hftool containers. Doctor
treats hftool as running through Docker when the mode saved by `hftool docker setup` is `docker`, or when no mode is
saved and the image is present. A saved `native` mode keeps the PyTorch error. Doctor never pulls an image or starts
a container.

| Option | Description |
|--------|-------------|
| `--json` | JSON output |

Exit codes: 0 = passed, 1 = warnings, 2 = errors.

## setup

`hftool setup` detects your hardware and installs or reinstalls the matching PyTorch build.
