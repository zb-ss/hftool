# Vision-Language

> [Back to docs index](README.md)

`-t vlm` (alias of `vision-language`) asks a model a question about an image, or answers a text prompt.

```bash
hftool -t vlm -i photo.jpg -o answer.txt
hftool -t vlm -i '{"image": "chart.png", "prompt": "What does this chart show?"}' -o answer.txt
hftool -t vlm -m qwen3-vl-2b -i "Explain what a VAE is." -o answer.txt
```

## Models

| Short name | Download |
|------------|----------|
| `qwen3-vl-8b` (default) | 16 GB |
| `qwen3-vl-4b` | 8 GB |
| `qwen3-vl-2b` | 4 GB |
| `internvl3.5-8b` | 17 GB |

Run `hftool models -t vlm` for the current list.

## Input

| `-i` value | Result |
|------------|--------|
| Path to an existing image | Uses the default prompt, "Describe this image in detail." |
| Any other text | Text-only prompt |
| JSON object | Image and prompt |

JSON keys:

- `image` or `image_path`: the image file. With a list, only the first is used. A missing file is an error.
- `prompt` or `text`: the question. Without it, the default prompt is used.

## Output

The answer is written to the `-o` file as plain text. It is at most 1024 new tokens; change that after `--`:

```bash
hftool -t vlm -i photo.jpg -o answer.txt -- --max_new_tokens 200
```

Large images are scaled down to about 262,000 pixels before the model reads them.

## Terminal UI

In the [TUI](tui.md), this task needs an image file; the prompt is optional. Use the CLI for text-only prompts.

## In voiceovers

Auto-voiceover uses these models, or a cloud model, to describe video frames. See
[voiceover.md](voiceover.md#vision-language-models).
