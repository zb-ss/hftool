# Contributing to hftool

Thank you for your interest in contributing to hftool! This guide will help you get started.

## Development Setup

```bash
git clone https://github.com/zb-ss/hftool.git
cd hftool
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,all]"

# Replace the default PyTorch build if needed:
# AMD ROCm: .venv/bin/pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm10.0
# CPU only: .venv/bin/pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Run the tests
.venv/bin/pytest tests/ -q
```

In a source checkout, `hftool docker build` builds the image locally
(`hftool:rocm`, `hftool:cuda` or `hftool:cpu`) from `docker/`, and `hftool tui`
and `hftool docker run` use that local image.

## Adding a New Model

Models are defined in the packaged catalog, `hftool/catalog/models-v1.toml`.
hftool validates the catalog when it loads it.

### Step 1: Add a Catalog Entry

Add a table under the task the model belongs to. Copy a similar entry and
adjust it, for example:

```toml
[tasks."text-to-image".models."your-model"]
repo_id = "organization/model-name"
revision = "<full commit hash on the Hugging Face Hub>"
name = "Your Model"
model_type = "diffusers"          # diffusers, transformers or custom
size_gb = 9.7                     # download size after the ignore patterns, in GiB (bytes / 1024^3)
default = false
description = "One line shown in `hftool models`"
status = "standard"               # recommended, standard, legacy or experimental
license = "Apache-2.0"
commercial_use = true
min_vram_gb = 10.0
recommended_vram_gb = 12.0
dtype = "bfloat16"
pipeline_class = "YourPipeline"   # when DiffusionPipeline cannot pick it
dependencies = ["diffusers>=0.40.0"]

[tasks."text-to-image".models."your-model".inference]
num_inference_steps = 20
```

Image-to-image entries must always set `pipeline_class` to a pipeline whose call accepts `image` (for example
`StableDiffusionXLImg2ImgPipeline`), because a repository's default pipeline may be text-to-image and would silently
ignore the input image. A catalog test enforces this against `IMAGE_CONDITIONED_PIPELINES` in
`tests/test_model_catalog.py`; add a new class there once you have checked that its call accepts `image`.

Pin `revision` to a commit so every user downloads the same files.

Add `ignore_patterns` for weight copies the loader does not read (never patterns that remove the only weights).
Entries that share a `repo_id` must use the same `revision`, `ignore_patterns`, load `variant` and `size_gb`; a catalog
test enforces it. `python scripts/check_catalog_downloads.py --model your-model --list-files` (needs network) shows what
would be downloaded, the computed size and any missing loader files.

### Step 2: Test Your Model

```bash
pytest tests/test_model_catalog.py -q     # catalog validation
python scripts/check_catalog_downloads.py --model your-model --list-files   # needs network
hftool models -t text-to-image            # the model is listed
hftool -t t2i -m your-model -i "A test prompt" --dry-run
hftool -t t2i -m your-model -i "A test prompt" -o test.png
```

### Step 3: Custom Task Handler (if needed)

Most models work with the existing task handlers. If your model needs special handling:

1. Check if it works with the existing handler first
2. If not, add model-specific logic to the appropriate task handler in `hftool/tasks/`

Example for a model needing custom loading in `text_to_image.py`:

```python
def load_pipeline(self, model: str, **kwargs) -> Any:
    model_lower = model.lower()
    
    # Add custom handling for your model
    if "your-model" in model_lower:
        return self._load_your_model(model, **kwargs)
    
    # ... existing code
```

## Adding a New Task

To add an entirely new task type:

### Step 1: Create Task Handler

Create a new file `hftool/tasks/your_task.py`:

```python
"""Your task description."""

from typing import Any, Dict, Optional
from hftool.tasks.base import BaseTask, TextInputMixin  # or other mixins

class YourTask(TextInputMixin, BaseTask):
    """Handler for your task.
    
    Supported models:
    - model-a (org/model-a)
    - model-b (org/model-b)
    """
    
    def load_pipeline(self, model: str, **kwargs) -> Any:
        """Load model/pipeline."""
        # Your loading logic
        pass
    
    def get_default_kwargs(self) -> Dict[str, Any]:
        """Default inference parameters."""
        return {}
    
    def run_inference(self, pipeline: Any, input_data: Any, **kwargs) -> Any:
        """Run inference."""
        # Your inference logic
        pass
    
    def save_output(self, result: Any, output_path: str, **kwargs) -> str:
        """Save results to file."""
        # Your save logic
        pass


def create_task(device: str = "auto", dtype: Optional[str] = None) -> YourTask:
    """Factory function."""
    return YourTask(device=device, dtype=dtype)
```

### Step 2: Register the Task

Edit `hftool/core/registry.py`:

```python
TASK_REGISTRY = {
    # ... existing tasks
    "your-task": {
        "module": "hftool.tasks.your_task",
        "description": "Your task description",
        "input_type": "text",  # or "image", "audio", etc.
        "output_type": "image",  # or "text", "audio", "video"
    },
}

TASK_ALIASES = {
    # ... existing aliases
    "yt": "your-task",  # Short alias
}
```

### Step 3: Add Models

Add your models to the catalog as `[tasks."your-task".models."<name>"]` tables, as shown above.

## Model Selection Guidelines

When adding models, consider:

1. **Quality vs Size**: Include both lightweight and full-quality options
2. **Licensing**: Prefer models with permissive licenses (MIT, Apache 2.0)
3. **Popularity**: Well-maintained models with active communities
4. **Hardware**: Test on both NVIDIA and AMD if possible

## Code Style

- **Python 3.10+** with type hints
- **snake_case** for variables/functions, **PascalCase** for classes
- Run the tests that cover your change before submitting: `pytest tests/ -q`
- Keep functions focused and under 50 lines when possible

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/add-new-model`
3. Make your changes
4. Add tests if applicable
5. Run the tests that cover your change: `pytest tests/<file> -q` (CI runs the full suite)
6. Commit with a descriptive message
7. Push and create a Pull Request

## Requesting New Models

If you'd like a model added but can't contribute code:

1. Open an issue with the "model request" label
2. Include:
   - HuggingFace model URL
   - What task it performs
   - Why it would be valuable (quality, speed, unique capabilities)

## Questions?

Open an issue or start a discussion. We're happy to help!
