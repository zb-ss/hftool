# Terminal UI

> [Back to docs index](README.md)

`hftool tui` is the full-screen interface for choosing models, running tasks and managing downloads.

## Start

```bash
hftool tui              # native on Apple Silicon, Docker elsewhere
hftool tui --gpu 1      # one GPU; also: auto, all, 0,1
hftool tui --native     # without Docker, using the local Python environment
```

In Docker mode, hftool gets the image if it is missing and starts the TUI inside it (see [docker.md](docker.md)).
Without `--gpu`, the container sees all discrete GPUs. On Apple Silicon, once the local TUI dependencies
are installed, `hftool tui` starts natively whether Docker is available or not. To run natively on other
platforms, use `hftool tui --native`. See [Installation](installation.md) for the local dependencies.

## Home

A task list grouped by category, next to a system panel with the GPUs, free VRAM, the GPU that automatic placement
would pick, and PyTorch and Docker status. Press Enter on a task to open it. Voiceover opens its own
[screen](#voiceover).

| Key | Action |
|-----|--------|
| `m` | Models |
| `f` | Find models on the Hugging Face Hub |
| `s` | Settings |
| `q` | Quit |

## Task

Pick a model in the table and read its details. Then set the input file and/or prompt, the model options, the
output path, seed, device, GPU and dtype.

| Key | Action |
|-----|--------|
| `Ctrl+G` | Generate |
| `Esc` | Back |

- An empty output path is filled in automatically.
- A run stops before loading if the GPU does not have enough headroom. See
  [gpu-placement.md](gpu-placement.md).
- A missing model is downloaded after you confirm. With `auto_download = true` in the user config it downloads
  without asking. With `false`, download it from the Models screen.

## Generation

Shows the stage, progress and log, then the result: output path, seed, time and, for text tasks, the start of the
text.

| Key | Action |
|-----|--------|
| `Esc` | Cancel a running task; press again to go back |

## Models

Lists catalog and custom models with their status, licence, VRAM and update state, plus disk usage.
See [models.md](models.md).

| Key | Action |
|-----|--------|
| `d` | Download |
| `x` | Delete (asks first; a custom model is also removed from the list) |
| `r` | Refresh the list |
| `u` | Check for updates |
| `a` | Apply an update |
| `Esc` | Back |

## Find

Search the Hugging Face Hub by name, task, licence and maximum size. "Fits my VRAM" hides models that do not fit.

| Key | Action |
|-----|--------|
| `i` or Enter | Install the selected repository |
| `Esc` | Back |

The install dialog shows the size, licence and VRAM estimate and asks which task the model is for.

- Gated models need the licence accepted on Hugging Face and an `HF_TOKEN`.
- Repositories without safetensors are refused unless you switch on "Allow pickle weights (unsafe)".
- Hub models are not verified by hftool.

## Settings

Device, default dtype, models directory and auto-download. Values are saved to the user config
(see [configuration.md](configuration.md)). A field set by an `HFTOOL_*` variable is disabled.

| Key | Action |
|-----|--------|
| `Ctrl+S` | Save |
| `Esc` | Back |

In Docker, the screen also shows the image and an "Update image" button. If your launcher does not support it, run
`hftool docker update` on the host.

## Voiceover

Choose a mode (Auto, Re-voice or From Script), then the video, script and output paths.

- TTS: Kokoro or Chatterbox. Chatterbox accepts a voice reference file.
- Vision-language model (Auto mode): local, or online from Google Gemini or OpenAI.
- Capture interval: automatic, or a fixed number of seconds.
- Segments: reuse unchanged segments (default) or regenerate all. Segment audio is kept in `voiceover_segments` next
  to the output between runs (see [voiceover.md](voiceover.md#reusing-segments)).
- Auto and Re-voice show the script in an editor before speech is generated, with Continue, Save Script,
  Load Script, View Keyframes and Cancel.
- JSON scripts loaded in From Script mode, and the Auto and Re-voice script editor, may set `voice` and
  `emotion` per segment (see [voiceover.md](voiceover.md#per-segment-voice-and-emotion)).

| Key | Action |
|-----|--------|
| `Esc` | Cancel a running job, or go back |

The screen has no keep-audio or fit-narration setting and no Phonon voices. Use the CLI for those
(see [voiceover.md](voiceover.md)).

## File picker

Opened by the Browse buttons. Type at least two characters to search (globs work), type a full path and press
Enter, or browse the tree. `Esc` cancels. In Docker it starts in your home directory, mounted into the container.

Confirmation dialogs take `y`, `n` or `Esc`.

## Selecting text in Docker

Selected text is copied automatically only when running natively. In Docker, hold Shift while dragging to use your
terminal's own selection.
