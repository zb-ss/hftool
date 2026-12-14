# Other Tasks

> [Back to docs index](README.md)

Text and image tasks that run through Transformers. `-i` takes the text itself,
or an image path for image tasks. A text file path is not read.

| Task | Models |
|------|--------|
| `text-generation` (`llm`) | `llama-3.2-1b` (default), `llama-3.2-3b`, `mistral-7b`, `qwen2.5-0.5b` |
| `text-classification` | `distilbert-sst2` |
| `image-classification` | `vit-base` |
| `object-detection` | `detr-resnet-50` |

```bash
hftool -t llm -m qwen2.5-0.5b -i "Explain quantum computing in simple terms:" \
    -o response.txt -- --max_new_tokens 200

hftool -t text-classification -i "I really enjoyed this." -o sentiment.json

hftool -t image-classification -i photo.jpg -o result.json

hftool -t object-detection -i street.jpg -o detections.json
```

Llama models are licence-gated on Hugging Face: accept the licence and set
`HF_TOKEN`.

To describe an image or ask about it, use [vision-language](vision-language.md).
