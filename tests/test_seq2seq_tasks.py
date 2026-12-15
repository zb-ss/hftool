"""Tests for the seq2seq (summarization/translation) task, with a fake tokenizer and model."""

import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
import torch


class FakeTokenizer:
    def __init__(self, model_max_length=512):
        self.model_max_length = model_max_length
        self.calls = []

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
        self.calls.append(
            {"text": text, "return_tensors": return_tensors, "truncation": truncation, "max_length": max_length}
        )
        ids = list(range(len(text.split())))
        if truncation and max_length is not None:
            ids = ids[:max_length]
        if return_tensors == "pt":
            tensor = torch.tensor([ids])
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}
        return {"input_ids": ids}

    def batch_decode(self, ids, skip_special_tokens=False):
        return ["  decoded one "] * int(getattr(self, "n_out", 1))


class FakeModel:
    def __init__(self, generation_config="unset", config=None):
        self.device = torch.device("cpu")
        self.config = config if config is not None else SimpleNamespace()
        if generation_config != "unset":
            self.generation_config = generation_config
        self.to_calls = []
        self.generate_kwargs = None

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        return self

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return torch.tensor([[1, 2, 3]])


def _gen_config(max_length=None, max_new_tokens=None):
    return SimpleNamespace(max_length=max_length, max_new_tokens=max_new_tokens)


def _runtime():
    from hftool.core.models import get_catalog_runtime_config

    return get_catalog_runtime_config("seq2seq")


@pytest.fixture
def task():
    from hftool.tasks.seq2seq import create_task

    return create_task(device="cpu")


def _run(task, text="a b c", model=None, tokenizer=None, **kwargs):
    model = model or FakeModel(generation_config=_gen_config(max_length=142))
    tokenizer = tokenizer or FakeTokenizer()
    result = task.run_inference({"tokenizer": tokenizer, "model": model}, text, **kwargs)
    return result, model, tokenizer


class TestFactory:
    def test_create_task(self):
        from hftool.tasks.seq2seq import Seq2SeqTask, create_task

        task = create_task(device="cpu", dtype="float16")
        assert isinstance(task, Seq2SeqTask)
        assert task.device == "cpu"
        assert task.dtype == "float16"

    def test_import_does_not_import_transformers(self):
        code = "import sys, hftool.tasks.seq2seq; sys.exit(1 if 'transformers' in sys.modules else 0)"
        assert subprocess.run([sys.executable, "-c", code]).returncode == 0


class TestLoadPipeline:
    @pytest.fixture
    def fake_transformers(self, monkeypatch):
        calls = {}
        model = FakeModel()

        class Tok:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                calls["tok"] = (args, kwargs)
                return "tokenizer"

        class Mod:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                calls["model"] = (args, kwargs)
                return model

        fake = types.ModuleType("transformers")
        fake.AutoTokenizer = Tok
        fake.AutoModelForSeq2SeqLM = Mod
        monkeypatch.setitem(sys.modules, "transformers", fake)
        monkeypatch.setattr("hftool.utils.deps.check_dependencies", lambda *a, **k: True)
        return calls, model

    def test_loads_both_and_moves_model(self, fake_transformers):
        from hftool.tasks.seq2seq import create_task

        calls, model = fake_transformers
        pipe = create_task(device="cpu").load_pipeline("some/model", low_cpu_mem_usage=True)
        assert calls["tok"] == (("some/model",), {})
        assert calls["model"] == (("some/model",), {"low_cpu_mem_usage": True})
        assert pipe == {"tokenizer": "tokenizer", "model": model}
        assert model.to_calls == [(("cpu",), {})]

    def test_dtype_applied_with_to(self, fake_transformers):
        from hftool.tasks.seq2seq import create_task

        _, model = fake_transformers
        create_task(device="cpu", dtype="float16").load_pipeline("m")
        assert ((), {"dtype": torch.float16}) in model.to_calls

    def test_unknown_dtype_left_alone(self, fake_transformers):
        from hftool.tasks.seq2seq import create_task

        _, model = fake_transformers
        create_task(device="cpu", dtype="int4").load_pipeline("m")
        assert len(model.to_calls) == 1


class TestRunInference:
    def test_kwargs_forwarded_and_seed_dropped(self, task):
        result, model, _ = _run(task, seed=5, max_length=9, num_beams=2)
        assert model.generate_kwargs["max_length"] == 9
        assert model.generate_kwargs["num_beams"] == 2
        assert "seed" not in model.generate_kwargs
        assert "max_new_tokens" not in model.generate_kwargs
        assert isinstance(result, str)

    def test_model_output_length_kept(self, task):
        _, model, _ = _run(task, model=FakeModel(generation_config=_gen_config(max_length=142)))
        assert "max_new_tokens" not in model.generate_kwargs

    def test_library_default_gets_fallback(self, task):
        _, model, _ = _run(task, model=FakeModel(generation_config=_gen_config(max_length=20)))
        assert model.generate_kwargs["max_new_tokens"] == _runtime()["fallback_max_new_tokens"]

    def test_missing_generation_config_gets_fallback(self, task):
        _, model, _ = _run(task, model=FakeModel())
        assert model.generate_kwargs["max_new_tokens"] == _runtime()["fallback_max_new_tokens"]

    def test_truncation_note(self, task, capsys):
        tokenizer = FakeTokenizer(model_max_length=8)
        _run(task, text=" ".join(["w"] * 30), tokenizer=tokenizer)
        assert "8 tokens" in capsys.readouterr().err
        assert tokenizer.calls[-1]["truncation"] is True
        assert tokenizer.calls[-1]["max_length"] == 8
        assert tokenizer.calls[-1]["return_tensors"] == "pt"

    def test_short_input_no_note(self, task, capsys):
        _run(task, text="a b", tokenizer=FakeTokenizer(model_max_length=8))
        assert capsys.readouterr().err == ""

    def test_config_limit_when_tokenizer_has_sentinel(self, task):
        model = FakeModel(
            generation_config=_gen_config(max_length=142),
            config=SimpleNamespace(max_position_embeddings=16),
        )
        tokenizer = FakeTokenizer(model_max_length=int(1e30))
        _run(task, model=model, tokenizer=tokenizer)
        assert tokenizer.calls[-1]["max_length"] == 16

    def test_runtime_limit_when_nothing_declared(self, task):
        tokenizer = FakeTokenizer(model_max_length=int(1e30))
        _run(task, tokenizer=tokenizer)
        assert tokenizer.calls[-1]["max_length"] == _runtime()["fallback_max_input_tokens"]

    def test_sequences_joined_with_newline(self, task):
        tokenizer = FakeTokenizer()
        tokenizer.n_out = 2
        result, _, _ = _run(task, tokenizer=tokenizer)
        assert result == "decoded one\ndecoded one"


class TestInputAndOutput:
    def test_save_output_plain_text_any_extension(self, task, tmp_path):
        for name in ("out.txt", "out.json"):
            path = tmp_path / name
            assert task.save_output("héllo", str(path)) == str(path)
            assert path.read_text(encoding="utf-8") == "héllo"

    def test_validate_input(self, task, tmp_path):
        f = tmp_path / "in.txt"
        f.write_text("file content\n", encoding="utf-8")
        assert task.validate_input(str(f)) == "file content"
        assert task.validate_input("plain text") == "plain text"
        assert task.validate_input(str(tmp_path / "missing.txt")) == str(tmp_path / "missing.txt")
        with pytest.raises(ValueError):
            task.validate_input("   ")

    def test_execute_end_to_end(self, task, tmp_path):
        f = tmp_path / "in.txt"
        f.write_text("one two three", encoding="utf-8")
        out = tmp_path / "out.txt"
        tokenizer = FakeTokenizer()
        task._pipeline = {"tokenizer": tokenizer, "model": FakeModel(generation_config=_gen_config(max_length=142))}
        task.execute("m", str(f), str(out), seed=3)
        assert out.read_text(encoding="utf-8") == "decoded one"
        assert tokenizer.calls[-1]["text"] == "one two three"


class TestRegistry:
    @pytest.mark.parametrize("name", ["summarization", "translation"])
    def test_handler_and_factory(self, name):
        from hftool.core.executor import create_task_handler
        from hftool.core.registry import get_task_config
        from hftool.tasks.seq2seq import Seq2SeqTask

        config = get_task_config(name)
        assert config.handler == "hftool.tasks.seq2seq"
        assert isinstance(create_task_handler(name, config, "cpu", None), Seq2SeqTask)

    def test_text_classification_stays_generic(self):
        from hftool.core.executor import create_task_handler
        from hftool.core.registry import get_task_config
        from hftool.tasks.transformers_generic import TransformersGenericTask

        config = get_task_config("text-classification")
        assert isinstance(create_task_handler("text-classification", config, "cpu", None), TransformersGenericTask)


class LangTokenizer(FakeTokenizer):
    """Tokenizer with a src_lang attribute and token-id language codes (NLLB style)."""

    unk_token_id = 3

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.src_lang = "eng_Latn"
        self.seen_src_lang = []

    def __call__(self, text, **kwargs):
        self.seen_src_lang.append(self.src_lang)
        return super().__call__(text, **kwargs)

    def convert_tokens_to_ids(self, token):
        return {"fra_Latn": 77}.get(token, self.unk_token_id)


class M2MTokenizer(LangTokenizer):
    """Tokenizer that resolves target languages through get_lang_id (M2M100 style)."""

    def get_lang_id(self, lang):
        return {"fr": 55}.get(lang, self.unk_token_id)


def _model_with(task_params=None, prefix=None):
    config = SimpleNamespace(task_specific_params=task_params)
    if prefix is not None:
        config.prefix = prefix
    return FakeModel(generation_config=_gen_config(max_length=142), config=config)


class TestPrefixAndTaskParams:
    def _summ(self):
        from hftool.tasks.seq2seq import create_task

        return create_task(device="cpu", task_name="summarization")

    def _trans(self):
        from hftool.tasks.seq2seq import create_task

        return create_task(device="cpu", task_name="translation")

    def test_config_prefix_prepended(self):
        _, _, tokenizer = _run(self._summ(), text="a b", model=_model_with(prefix="summarize: "))
        assert tokenizer.calls[-1]["text"] == "summarize: a b"

    def test_task_specific_prefix_prepended(self):
        params = {"summarization": {"prefix": "summarize: ", "num_beams": 4}}
        _, model, tokenizer = _run(self._summ(), text="a b", model=_model_with(params))
        assert tokenizer.calls[-1]["text"] == "summarize: a b"
        assert model.generate_kwargs["num_beams"] == 4

    def test_user_options_beat_task_defaults(self):
        params = {"summarization": {"num_beams": 4, "max_length": 99, "min_length": 5}}
        _, model, _ = _run(self._summ(), model=_model_with(params), num_beams=2, max_new_tokens=7)
        assert model.generate_kwargs["num_beams"] == 2
        assert model.generate_kwargs["max_new_tokens"] == 7
        assert "max_length" not in model.generate_kwargs
        assert model.generate_kwargs["min_length"] == 5

    def test_non_generation_task_keys_are_not_forwarded(self):
        params = {"summarization": {"prefix": "p: ", "unknown_key": 1}}
        _, model, _ = _run(self._summ(), model=_model_with(params))
        assert "unknown_key" not in model.generate_kwargs
        assert "prefix" not in model.generate_kwargs

    def test_single_translation_entry_is_used(self):
        params = {"translation_en_to_de": {"prefix": "translate English to German: "}}
        _, _, tokenizer = _run(self._trans(), text="hi", model=_model_with(params))
        assert tokenizer.calls[-1]["text"] == "translate English to German: hi"

    def test_several_translation_entries_are_skipped(self):
        params = {
            "translation_en_to_de": {"prefix": "to German: "},
            "translation_en_to_fr": {"prefix": "to French: "},
        }
        _, _, tokenizer = _run(self._trans(), text="hi", model=_model_with(params))
        assert tokenizer.calls[-1]["text"] == "hi"

    def test_no_task_name_uses_no_task_params(self, task):
        params = {"summarization": {"prefix": "summarize: "}}
        _, _, tokenizer = _run(task, text="a b", model=_model_with(params))
        assert tokenizer.calls[-1]["text"] == "a b"

    def test_truncation_option_is_ignored(self, task):
        _, model, _ = _run(task, truncation=True)
        assert "truncation" not in model.generate_kwargs


class TestLanguageOptions:
    def test_src_and_tgt_lang_nllb_style(self, task):
        tokenizer = LangTokenizer()
        _, model, _ = _run(task, tokenizer=tokenizer, src_lang="deu_Latn", tgt_lang="fra_Latn")
        assert set(tokenizer.seen_src_lang) == {"deu_Latn"}
        assert model.generate_kwargs["forced_bos_token_id"] == 77
        assert "src_lang" not in model.generate_kwargs
        assert "tgt_lang" not in model.generate_kwargs

    def test_get_lang_id_preferred(self, task):
        _, model, _ = _run(task, tokenizer=M2MTokenizer(), tgt_lang="fr")
        assert model.generate_kwargs["forced_bos_token_id"] == 55

    def test_unknown_target_language_raises(self, task):
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError) as exc_info:
            _run(task, tokenizer=LangTokenizer(), tgt_lang="xx_XX")
        assert "tgt_lang" in str(exc_info.value)

    def test_src_lang_unsupported_raises(self, task):
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError) as exc_info:
            _run(task, src_lang="en")
        assert "src_lang" in str(exc_info.value)

    def test_tgt_lang_unsupported_raises(self, task):
        from hftool.utils.errors import HFToolError

        class Bare:
            model_max_length = 512

            def __call__(self, text, **kwargs):
                return FakeTokenizer()(text, **kwargs)

        with pytest.raises(HFToolError) as exc_info:
            _run(task, tokenizer=Bare(), tgt_lang="fr")
        assert "tgt_lang" in str(exc_info.value)

    def test_user_forced_bos_wins(self, task):
        _, model, _ = _run(task, tokenizer=LangTokenizer(), tgt_lang="fra_Latn", forced_bos_token_id=5)
        assert model.generate_kwargs["forced_bos_token_id"] == 5


class _FailingAutoTokenizer:
    """Stands in for AutoTokenizer when a SentencePiece tokenizer cannot be built."""

    @staticmethod
    def from_pretrained(model):
        raise ValueError("Unrecognized configuration class MarianConfig to build an AutoTokenizer.")


class TestTokenizerLoading:
    def test_missing_sentencepiece_is_named(self, monkeypatch):
        import importlib.util

        from hftool.tasks.seq2seq import _load_tokenizer
        from hftool.utils.errors import HFToolError

        real_find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *args: None if name == "sentencepiece" else real_find_spec(name, *args),
        )
        with pytest.raises(HFToolError) as excinfo:
            _load_tokenizer(_FailingAutoTokenizer, "some/model")
        assert "sentencepiece" in str(excinfo.value)
        assert "sentencepiece" in excinfo.value.suggestion

    def test_other_errors_are_not_rewritten(self, monkeypatch):
        import importlib.util

        from hftool.tasks.seq2seq import _load_tokenizer

        monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: object())
        with pytest.raises(ValueError, match="AutoTokenizer"):
            _load_tokenizer(_FailingAutoTokenizer, "some/model")


class TestCatalogEntries:
    @pytest.mark.parametrize("model_name", ["opus-mt-en-de", "opus-mt-en-fr", "opus-mt-en-es"])
    def test_marian_models_declare_sentencepiece_and_skip_other_frameworks(self, model_name):
        from hftool.core.models import get_model_info

        info = get_model_info("translation", model_name)
        assert any(dep.startswith("sentencepiece") for dep in info.pip_dependencies)
        for pattern in ("*.msgpack", "*.h5", "*.ot"):
            assert pattern in info.ignore_patterns
        assert "*.bin" not in info.ignore_patterns  # these repositories ship only PyTorch pickle weights

    def test_bart_cnn_downloads_only_the_safetensors_weights(self):
        from hftool.core.models import get_model_info

        info = get_model_info("summarization", "bart-cnn")
        for pattern in ("*.msgpack", "*.h5", "*.ot", "*.bin"):
            assert pattern in info.ignore_patterns
