# Features & UX

> [Back to docs index](README.md)

- [Terminal UI](#terminal-ui)
- [File Picker](#file-picker)
- [Interactive Input](#interactive-input)
- [Batch Mode](#batch-mode)
- [Dry-Run Mode](#dry-run-mode)

## Terminal UI

`hftool tui` is the primary interface and runs in Docker by default.
See the [TUI guide](tui.md) for screens and keys.

## File Picker

Use `@` in `-i` / `--input` to pick a file instead of typing its path.

| Syntax | What it lists |
|--------|---------------|
| `@` | Files in the current directory |
| `@.` | Files in the current directory and subdirectories (3 levels) |
| `@~` | Files in your home directory |
| `@/path/` | Files in that directory |
| `@*.ext` | Files matching a glob pattern |
| `@@` | Recent files from history |

```bash
hftool -t asr -i @ -o transcript.txt
hftool -t asr -i '@*.wav' -o transcript.txt
hftool -t asr -i @/home/user/recordings/ -o transcript.txt
```

- The list is filtered by the task's file type, for example audio files for `asr`.
- Hidden files are skipped.
- If nothing matches, the command stops with an error.
- With `InquirerPy` you select with the arrow keys. Without it you get a numbered list.

```bash
pip install "hftool[with_interactive]"
# pipx
pipx runpip hftool install InquirerPy
```

## Interactive Input

### JSON builder

Image-to-image and image-to-video take several values. The builder asks for them one by one:

```bash
hftool -t i2i --interactive -o output.png
hftool -t i2i -i '@?' -o output.png       # same builder
```

For image-to-image it asks for `image`, `prompt`, `negative_prompt`, `strength`,
`guidance_scale` and `num_inference_steps`. Press Enter to skip an optional value.
Other tasks have no builder and stop with an error.

### Wizard

`hftool -I` walks you through task, model, input, output, device, seed and extra parameters.

## Batch Mode

`--batch` runs one task over many input files. Give it a directory, or a text file with one file path per line.

```bash
hftool -t asr -i batch --batch recordings/ --batch-output-dir transcripts/
```

- `-i` is required by the command line, but its value is ignored in batch mode.
- Output files are named after the input files. Without `--batch-output-dir` they are written next to them.
- `--dry-run` does not apply: a batch always runs.
- `--batch` lists files to read, so with literal mode on and a text task, each listed path is used as the text itself and is not read as a file. hftool prints a note in this case.

### JSON batch

`--batch-json` takes a JSON file with an array of entries. Each entry needs `input` and may have `output`, `params`
(extra parameters for that entry) and `literal`. `"literal": true` uses that entry's `input` as text exactly as given
for a text task, like `--input-literal`. It can turn the mode on for one entry but not off. A value that is not `true`
or `false` makes hftool skip the entry with a warning.

```json
[
  {"input": "notes/meeting.txt", "output": "meeting-summary.txt"},
  {"input": "Text from a user, used as it is.", "output": "user-summary.txt", "literal": true}
]
```

```bash
hftool -t summarization --batch-json items.json
```

## Dry-Run Mode

`--dry-run` shows what a run would use. It downloads and loads nothing.

```bash
hftool -t t2i -i "A cat in space" -o cat.png --dry-run
```

Sample output:

```
Dry run (no download or model load)
  Task: text-to-image
  Model: Z-Image Turbo (z-image-turbo)
  Repository: Tongyi-MAI/Z-Image-Turbo
  Revision: f332072aa78be7aecdf3ee76d5c247082da564a6
  Catalog: default · Local: downloaded
  Download: ~32.90 GB
  VRAM: 16.0 GB minimum · 18.0 GB recommended
  Dtype: bfloat16
  License: Apache-2.0
  GPU: No GPU visible.
  Defaults: {'num_inference_steps': 8, 'guidance_scale': 0.0, 'height': 1024, 'width': 1024}
  Dependencies: diffusers>=0.40.0
```

The `GPU:` line depends on the machine. Add `--json` for machine-readable output.

## More

| Topic | Page |
|-------|------|
| All commands and options | [CLI reference](cli-reference.md) |
| Command history, shell completion, diagnostics | [history](cli-reference.md#history), [completion](cli-reference.md#completion), [doctor](cli-reference.md#doctor) |
| Automatic GPU placement and GPU memory release | [GPU placement](gpu-placement.md) |
| Describing images | [Vision-language](vision-language.md) |
