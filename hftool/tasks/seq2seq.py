"""Summarization and translation through the Transformers model-level API."""

import sys
from typing import Any, Dict, Optional

from hftool.tasks.base import BaseTask, TextInputMixin, consume_seed

# Tokenizers without a configured limit report a huge sentinel instead of a real length.
MAX_PLAUSIBLE_INPUT_TOKENS = 1_000_000

# The library's built-in generation max_length; it means "the model set no output length".
LIBRARY_DEFAULT_MAX_LENGTH = 20

_DTYPE_NAMES = ("bfloat16", "float16", "float32")

# Generation settings a model's task_specific_params may carry; user options override them.
_TASK_PARAM_GENERATION_KEYS = (
    "num_beams",
    "max_length",
    "min_length",
    "length_penalty",
    "no_repeat_ngram_size",
    "early_stopping",
)
# A user-set new-token budget replaces the matching total-length default from the model.
_LENGTH_KEY_OVERRIDDEN_BY = {"max_length": "max_new_tokens", "min_length": "min_new_tokens"}


class Seq2SeqTask(TextInputMixin, BaseTask):
    """Text-to-text tasks (summarization, translation) on AutoModelForSeq2SeqLM.

    Uses the model-level API (tokenizer + generate), which exists in
    Transformers 4.45+ and 5.x. The pipelines for these tasks were removed in 5.x.
    """

    def __init__(self, device: str = "auto", dtype: Optional[str] = None, task_name: Optional[str] = None):
        super().__init__(device, dtype)
        self.task_name = task_name

    def validate_input(self, input_data: Any) -> str:
        """Read a text file named by the input, else use the value as literal text."""
        if isinstance(input_data, str):
            from hftool.io.input_loader import load_text

            input_data = load_text(input_data)
        return super().validate_input(input_data)

    def load_pipeline(self, model: str, **kwargs) -> Dict[str, Any]:
        """Load the tokenizer and the seq2seq model."""
        from hftool.utils.deps import check_dependencies

        check_dependencies(["transformers", "torch"])

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from hftool.core.device import detect_device

        device = self.device if self.device != "auto" else detect_device()
        if device == "mps":
            device = "cpu"  # these tasks have always run on CPU when the device is mps

        tokenizer = _load_tokenizer(AutoTokenizer, model)
        model_obj = AutoModelForSeq2SeqLM.from_pretrained(model, **kwargs)
        model_obj = model_obj.to(device)
        if self.dtype in _DTYPE_NAMES:
            model_obj = model_obj.to(dtype=getattr(torch, self.dtype))
        return {"tokenizer": tokenizer, "model": model_obj}

    def run_inference(self, pipeline: Any, input_data: Any, **kwargs) -> str:
        """Generate text; every keyword except ``seed`` and the handled options goes to ``generate()``."""
        consume_seed(kwargs)
        import torch

        tokenizer = pipeline["tokenizer"]
        model = pipeline["model"]
        kwargs.pop("truncation", None)  # input is always cut to the model limit
        self._apply_language_options(tokenizer, kwargs)
        kwargs = self._with_task_defaults(model, kwargs)
        input_data = self._task_prefix(model) + input_data
        limit = self._max_input_tokens(tokenizer, model)
        self._note_if_truncated(tokenizer, input_data, limit)
        encoded = tokenizer(input_data, return_tensors="pt", truncation=True, max_length=limit)
        inputs = {name: tensor.to(model.device) for name, tensor in encoded.items()}
        with torch.no_grad():
            output_ids = model.generate(**inputs, **self._generation_kwargs(model, kwargs))
        texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return "\n".join(text.strip() for text in texts)

    def _task_params(self, model: Any) -> Dict[str, Any]:
        """The model's task_specific_params entry for this task, or {} when there is no single match.

        Translation models such as T5 key their entries per language pair
        ("translation_en_to_de"); with several pairs there is no safe choice, so none is used.
        """
        params = getattr(getattr(model, "config", None), "task_specific_params", None)
        if not self.task_name or not isinstance(params, dict):
            return {}
        matches = [
            value
            for key, value in params.items()
            if (key == self.task_name or key.startswith(f"{self.task_name}_")) and isinstance(value, dict)
        ]
        return matches[0] if len(matches) == 1 else {}

    def _task_prefix(self, model: Any) -> str:
        """Prefix the model expects before the input (T5 style), from its config."""
        prefix = getattr(getattr(model, "config", None), "prefix", None)
        if not isinstance(prefix, str):
            prefix = self._task_params(model).get("prefix")
        return prefix if isinstance(prefix, str) else ""

    def _with_task_defaults(self, model: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Add the model's task-specific generation settings as defaults under the user's options."""
        merged = dict(kwargs)
        for key, value in self._task_params(model).items():
            if key not in _TASK_PARAM_GENERATION_KEYS or key in merged:
                continue
            if _LENGTH_KEY_OVERRIDDEN_BY.get(key) in merged:
                continue
            merged[key] = value
        return merged

    def _apply_language_options(self, tokenizer: Any, kwargs: Dict[str, Any]) -> None:
        """Handle src_lang/tgt_lang for multilingual models; they never reach ``generate()``."""
        from hftool.utils.errors import HFToolError

        src_lang = kwargs.pop("src_lang", None)
        tgt_lang = kwargs.pop("tgt_lang", None)
        if src_lang is not None:
            if not hasattr(tokenizer, "src_lang"):
                raise HFToolError(
                    "This model does not support the src_lang option",
                    suggestion="Remove '--src_lang'; it only applies to multilingual models such as NLLB or M2M100.",
                )
            tokenizer.src_lang = src_lang
        if tgt_lang is None:
            return
        if "forced_bos_token_id" in kwargs:
            return
        kwargs["forced_bos_token_id"] = self._target_language_id(tokenizer, tgt_lang)

    @staticmethod
    def _target_language_id(tokenizer: Any, tgt_lang: str) -> int:
        """Token id that makes the model translate into ``tgt_lang``."""
        from hftool.utils.errors import HFToolError

        if callable(getattr(tokenizer, "get_lang_id", None)):
            lang_id = tokenizer.get_lang_id(tgt_lang)
        elif callable(getattr(tokenizer, "convert_tokens_to_ids", None)):
            lang_id = tokenizer.convert_tokens_to_ids(tgt_lang)
        else:
            raise HFToolError(
                "This model does not support the tgt_lang option",
                suggestion="Remove '--tgt_lang'; it only applies to multilingual models such as NLLB or M2M100.",
            )
        if lang_id is None or lang_id == getattr(tokenizer, "unk_token_id", None):
            raise HFToolError(
                f"Unknown target language '{tgt_lang}' for this model (tgt_lang)",
                suggestion="Use the language code the model's tokenizer defines, for example 'fra_Latn' or 'fr'.",
            )
        return lang_id

    def _max_input_tokens(self, tokenizer: Any, model: Any) -> int:
        """Input token limit from the tokenizer, then the model config, then the catalog."""
        tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        if isinstance(tokenizer_limit, int) and 1 <= tokenizer_limit <= MAX_PLAUSIBLE_INPUT_TOKENS:
            return tokenizer_limit
        config_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        if isinstance(config_limit, int) and config_limit > 0:
            return config_limit
        from hftool.core.models import get_catalog_runtime_config

        return int(get_catalog_runtime_config("seq2seq")["fallback_max_input_tokens"])

    def _note_if_truncated(self, tokenizer: Any, text: str, limit: int) -> None:
        """Tell the user when the input is cut to the model's limit."""
        length = len(tokenizer(text, truncation=True, max_length=limit + 1)["input_ids"])
        if length > limit:
            print(
                f"Note: the input is longer than this model's limit of {limit} tokens; "
                f"only the first {limit} tokens are used.",
                file=sys.stderr,
                flush=True,
            )

    def _generation_kwargs(self, model: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Add a fallback output length only when neither user nor model sets one."""
        gen_kwargs = dict(kwargs)
        if "max_length" in gen_kwargs or "max_new_tokens" in gen_kwargs:
            return gen_kwargs
        config = getattr(model, "generation_config", None)
        model_max_length = getattr(config, "max_length", None)
        model_sets_length = getattr(config, "max_new_tokens", None) is not None or (
            model_max_length is not None and model_max_length != LIBRARY_DEFAULT_MAX_LENGTH
        )
        if model_sets_length:
            return gen_kwargs
        from hftool.core.models import get_catalog_runtime_config

        gen_kwargs["max_new_tokens"] = int(get_catalog_runtime_config("seq2seq")["fallback_max_new_tokens"])
        return gen_kwargs

    def save_output(self, result: Any, output_path: str, **kwargs) -> str:
        """Write the result as UTF-8 plain text, whatever the extension."""
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(str(result))
        return output_path


def _load_tokenizer(auto_tokenizer: Any, model: str) -> Any:
    """Load the tokenizer; name the missing package when a SentencePiece tokenizer cannot be built."""
    try:
        return auto_tokenizer.from_pretrained(model)
    except ValueError as error:
        import importlib.util

        # Without sentencepiece, Marian/T5-style tokenizers fail with a list of every supported config class.
        if "AutoTokenizer" not in str(error) or importlib.util.find_spec("sentencepiece") is not None:
            raise
        from hftool.utils.errors import HFToolError

        raise HFToolError(
            "This model's tokenizer needs the sentencepiece package, which is not installed",
            suggestion="Install it with: pip install sentencepiece (pipx: pipx inject hftool sentencepiece)",
        ) from error


def create_task(device: str = "auto", dtype: Optional[str] = None, task_name: Optional[str] = None) -> Seq2SeqTask:
    """Create a summarization/translation task."""
    return Seq2SeqTask(device=device, dtype=dtype, task_name=task_name)
