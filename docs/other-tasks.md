# Other Tasks

> [Back to docs index](README.md)

Text and image tasks that run through Transformers. For text tasks, `-i` takes
the text itself or the path of an existing UTF-8 text file, whose content is
then used as the input. A value that does not name an existing file is used as
text as it is. A file that is not UTF-8 text, or is empty, is rejected with an
error. System files (under `/proc`, `/sys` or `/dev`) and files over the size
limit (10 MiB by default) are rejected. A value that only looks like a path but
does not exist is used as text, and a short note on stderr says so. Inside the
Docker container only the working directory and the home directory are visible,
so a path elsewhere is used as text. Image tasks take an image path.

A script or service that passes text it did not write should turn the file lookup off, because a value that happens
to be the path of a readable file would be read. `--input-literal`, or `HFTOOL_INPUT_LITERAL=1` in the environment,
makes hftool use the `-i` value exactly as given: no file is read, no note is printed, and a value starting with `@`
is not treated as a file reference. The flag only turns the mode on; to turn it off, unset the variable (or set it
to `0`). Tasks that take an image, audio or video file ignore the setting. `hftool docker run` forwards the variable.

```bash
HFTOOL_INPUT_LITERAL=1 hftool -t text-classification -i "$UNTRUSTED_TEXT"
hftool -t text-classification -i "$UNTRUSTED_TEXT" --input-literal
```

| Task | Models |
|------|--------|
| `text-generation` (`llm`) | `llama-3.2-1b` (default), `llama-3.2-3b`, `mistral-7b`, `qwen2.5-0.5b` |
| `text-classification` | `distilbert-sst2` |
| `summarization` | `bart-cnn` |
| `translation` | `opus-mt-en-de` (default), `opus-mt-en-fr`, `opus-mt-en-es` |
| `image-classification` | `vit-base` |
| `object-detection` | `detr-resnet-50` |

```bash
hftool -t llm -m qwen2.5-0.5b -i "Explain quantum computing in simple terms:" \
    -o response.txt -- --max_new_tokens 200

hftool -t text-classification -i "I really enjoyed this." -o sentiment.json

hftool -t text-classification -i review.txt -o sentiment.json

hftool -t summarization -i article.txt -o summary.txt

hftool -t translation -m opus-mt-en-fr -i "Hello, how are you?" -o french.txt -- --num_beams 4

hftool -t image-classification -i photo.jpg -o result.json

hftool -t object-detection -i street.jpg -o detections.json
```

Summarization and translation write plain text. Generation options such as
`--max_new_tokens`, `--max_length` and `--num_beams` go after `--`. Input longer
than the model's limit is cut to the limit and a note is printed. Both tasks
work with Transformers 4.45+ and 5.

Models that expect a task prefix (T5 style) get it automatically, and the
generation settings the model ships for the task are used unless you set them.
For translation, only a model with a single language-pair entry gets its
prefix. Multilingual models such as NLLB or M2M100 take the languages after
`--`: `-- --src_lang eng_Latn --tgt_lang fra_Latn`.

Llama models are licence-gated on Hugging Face: accept the licence and set
`HF_TOKEN`.

## Removed in 0.11.0

The `image-to-text` and `question-answering` (`qa`) tasks were removed because
Transformers 5 no longer provides their pipelines. To caption or describe an
image, or to ask about it, use [vision-language](vision-language.md), for
example:

```bash
hftool -t vlm -i photo.jpg -o caption.txt
```
