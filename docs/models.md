# Model Management

> [Back to docs index](README.md)

hftool ships with a model catalog. The TUI and CLI read the same definitions: repository,
revision, dtype, default settings, license, status and VRAM needs.

## List Models

```bash
hftool models                  # all models
hftool models -t t2i           # one task
hftool models --downloaded     # only downloaded
hftool info z-image-turbo      # details of one model
```

Each model is marked `default`, `recommended`, `standard`, `legacy` or `experimental`.
Some examples from the catalog:

| Task | Models |
|------|--------|
| Text-to-image | `z-image-turbo` (default), `flux2-klein-4b`, `sana-sprint-1.6b`, `qwen-image-2512-lightning` |
| Text-to-video | `hunyuanvideo-1.5-480p` (default), `wan2.1-1.3b`, `wan2.2-5b` |
| Text-to-speech | `kokoro` (default), `chatterbox`, `phonon`, `ming-tts-0.5b` |
| Vision-language | `qwen3-vl-2b`, `qwen3-vl-4b`, `qwen3-vl-8b` (default), `internvl3.5-8b` |

Many catalog models are pinned to a tested revision. Some also skip files in the repository
that hftool does not need.

## Download Models

```bash
hftool download -t t2i                        # default model of a task
hftool download -t t2i -m sdxl                # one model
hftool download -m openai/whisper-large-v3    # by repo ID
hftool download --all                         # default models of all tasks
hftool download -t t2i -f                     # download again
```

Interrupted downloads resume. For models with an adapter, such as `qwen-image-2512-lightning`,
hftool downloads the base model and the one declared adapter file.

Catalog models download only the files hftool loads. Duplicate weight formats (Flax, TensorFlow, ONNX, OpenVINO),
single-file checkpoints next to a Diffusers layout and original-release checkpoints are skipped. SDXL downloads and
loads the fp16 weights. A model downloaded with an earlier version keeps its extra files and still works. Delete it and
download it again to free the space.

hftool asks before downloading a missing model, natively and in Docker (`hftool docker run` and the TUI).
Set `HFTOOL_AUTO_DOWNLOAD=1`, or `auto_download = true` in the user config, to skip the question. A run without a
terminal cannot ask: it stops with an error unless auto-download is on or the model was downloaded first.

## Find Models on the Hugging Face Hub

In the [TUI](tui.md), press `f` to search the Hub and `i` to install a result.
You can filter by task, license, maximum size and whether the model fits your VRAM.

- Hub models are **unverified**. They may fail to load or need extra options.
- They are recorded with their revision in `custom-models.json` in the config directory.
- Other weight formats (ONNX, GGUF, TensorFlow, Flax and similar) are skipped.
- Pickle weights (`.bin`, `.pt`, `.ckpt` and similar) are skipped when the repository has safetensors.
- A repository without safetensors is refused unless you switch on **Allow pickle weights (unsafe)**.
  Pickle files can run code when loaded.

The skipped patterns are [configurable](configuration.md#docker-hub-download-offload-memory-and-video-placement-sections).

## Update and Delete in the TUI

In the model browser (`m`), `u` checks for new revisions, `a` applies an update and `x` deletes a model.
Updates and deletion ask first. Catalog models follow the revision pinned by the catalog.
Unpinned and Hub models follow the upstream default branch.

## Isolated Environments

Some models need package versions that conflict with the main installation. Such a model runs in
its own virtual environment, which shares the installed PyTorch.
For example, `ming-tts-0.5b` uses one:

```bash
hftool -t tts -m ming-tts-0.5b -i "Hello there" -o hello.wav
```

The first run builds the environment. This takes a few minutes and needs network access.
Environments are stored in `envs/` in the config directory. Docker and native installs each build their own.

```bash
hftool env list
hftool env remove ming-tts          # asks for confirmation
hftool env remove ming-tts -y       # no confirmation
hftool env remove ming-tts --stale  # only stale and incomplete ones
```

| State | Meaning |
|-------|---------|
| `ready` | Matches the current catalog definition |
| `stale` | Built for another definition, or not in the catalog |
| `incomplete` | An interrupted build |
| `unknown` | Not checked yet; checked on next use |

A removed environment is rebuilt when next needed. One built by another installation stays
`ready`; remove it if you don't need it.

## Disk Usage and Clean Up

```bash
hftool status                        # downloaded models and disk usage
hftool clean                         # pick from a numbered list
hftool clean -m whisper-large-v3 -m z-image-turbo
hftool clean --all                   # add -y to skip confirmation
```

The interactive list accepts numbers and ranges, such as `1,3-5`, or `all`.

## Storage Location

Models are stored in `~/.hftool/models/`. Change it with `HFTOOL_MODELS_DIR`:

```bash
HFTOOL_MODELS_DIR=/mnt/storage/models hftool download -t t2i
```

To make it permanent, set `models_dir` in your [user config](configuration.md) or put the variable
in [`~/.hftool/.env`](environment.md#the-env-file).

## Gated Models

Some models, such as `flux-dev` and `flux2-klein-9b`, require you to accept a license on Hugging Face.

1. Open the model page, for example <https://huggingface.co/black-forest-labs/FLUX.2-klein-9B>.
2. Accept the license.
3. Create a token at <https://huggingface.co/settings/tokens>. Use a **Read** token, or a
   fine-grained token with access to public gated repositories.
4. Run `hf auth login`, or set `HF_TOKEN` in your shell or in `~/.hftool/.env`.

If a gated download fails with "cannot find the requested files", check the token permissions.
