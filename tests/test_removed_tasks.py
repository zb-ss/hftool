"""Tests for removed tasks (image-to-text, question-answering)."""

import click
import pytest

REMOVED_NAMES = ["image-to-text", "question-answering", "qa"]


@pytest.fixture
def hermetic_home(tmp_path, monkeypatch):
    """Keep config and history off the real user dir, and make any download attempt fail the test."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / ".hftool"))
    monkeypatch.delenv("HFTOOL_AUTO_DOWNLOAD", raising=False)

    def fail(*args, **kwargs):
        raise AssertionError("a removed task must never reach the download gate")

    for name in (
        "ensure_model_available",
        "ensure_model_file_available",
        "download_model",
        "download_model_with_progress",
        "download_model_file_with_progress",
        "prompt_download",
    ):
        monkeypatch.setattr(f"hftool.core.download.{name}", fail, raising=False)
    return tmp_path


class TestRemovedTasksRegistry:
    def test_removed_tasks_not_registered(self):
        from hftool.core.registry import TASK_ALIASES, TASK_REGISTRY

        assert "image-to-text" not in TASK_REGISTRY
        assert "question-answering" not in TASK_REGISTRY
        assert "qa" not in TASK_ALIASES

    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_get_task_config_raises_removed(self, name):
        from hftool.core.registry import get_task_config
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError) as exc_info:
            get_task_config(name)
        assert "removed" in str(exc_info.value)

    def test_image_to_text_points_to_vlm(self):
        from hftool.core.registry import get_task_config
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError) as exc_info:
            get_task_config("image-to-text")
        assert "hftool -t vlm" in str(exc_info.value)

    @pytest.mark.parametrize("name", ["question-answering", "qa"])
    def test_question_answering_message(self, name):
        from hftool.core.registry import get_task_config
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError) as exc_info:
            get_task_config(name)
        assert "question-answering" in str(exc_info.value)

    def test_unknown_task_still_value_error(self):
        from hftool.core.registry import get_task_config

        with pytest.raises(ValueError):
            get_task_config("no-such-task")

    def test_kept_tasks_resolve(self):
        from hftool.core.registry import get_task_config

        assert get_task_config("summarization") is not None
        assert get_task_config("translation") is not None


class TestRemovedTasksCatalog:
    def test_removed_tasks_not_in_catalog(self):
        from hftool.core.models import MODEL_REGISTRY

        assert "image-to-text" not in MODEL_REGISTRY
        assert "question-answering" not in MODEL_REGISTRY

    def test_removed_models_absent(self):
        from hftool.core.models import MODEL_REGISTRY

        removed = {"blip-captioning", "blip-captioning-large", "distilbert-squad"}
        for models in MODEL_REGISTRY.values():
            assert not removed & set(models)

    def test_kept_models_present(self):
        from hftool.core.models import MODEL_REGISTRY

        assert "bart-cnn" in MODEL_REGISTRY["summarization"]
        for name in ("opus-mt-en-de", "opus-mt-en-fr", "opus-mt-en-es"):
            assert name in MODEL_REGISTRY["translation"]


class TestRemovedTasksExecutor:
    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_execute_task_fails_early(self, name, monkeypatch):
        from hftool.core.config import Config
        from hftool.core.executor import TaskRequest, execute_task

        def fail_get(*args, **kwargs):
            raise AssertionError("config must not be consulted")

        monkeypatch.setattr(Config, "get", fail_get)
        result = execute_task(TaskRequest(task_name=name, input_data="x"))
        assert result.success is False
        assert "removed" in result.error
        if name == "image-to-text":
            assert "vlm" in result.error


class TestRemovedTasksCli:
    def test_run_task_command_exits_with_message(self, monkeypatch, capsys):
        from hftool.cli.commands.task import run_task_command
        from hftool.core.history import History

        class FakeHistory:
            def __init__(self):
                self.calls = []

            def add(self, **kwargs):
                self.calls.append(kwargs)

        fake = FakeHistory()
        monkeypatch.setattr(History, "get", classmethod(lambda cls: fake))

        ctx = click.Context(click.Command("run"), obj={})
        with pytest.raises(SystemExit) as exc_info:
            run_task_command(
                ctx, task="qa", model=None, input_data="x", output_file=None,
                device="auto", dtype=None, seed=None, interactive=False, verbose=False,
            )
        assert exc_info.value.code == 1
        assert "removed" in capsys.readouterr().err
        assert len(fake.calls) == 1
        assert fake.calls[0]["success"] is False


class TestRemovedTasksBenchmark:
    def test_no_question_answering_prompt(self):
        from hftool.core.benchmark import STANDARD_TEST_PROMPTS

        assert "question-answering" not in STANDARD_TEST_PROMPTS


class TestRemovedTasksModelListing:
    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_get_models_for_task_raises_removed(self, name):
        from hftool.core.models import get_models_for_task
        from hftool.utils.errors import HFToolError

        with pytest.raises(HFToolError) as exc_info:
            get_models_for_task(name)
        assert "removed" in str(exc_info.value)

    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_models_command_prints_removal(self, name):
        from click.testing import CliRunner
        from hftool.cli.commands.models import models_command as models

        result = CliRunner().invoke(models, ["-t", name], obj={})
        assert result.exit_code == 1
        assert "removed" in result.output
        assert "Unknown task" not in result.output


class TestRemovedTasksLookupContract:
    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_required_vram_lookup_falls_through(self, name):
        from hftool.utils.docker import get_required_vram_from_args

        assert get_required_vram_from_args(["-t", name, "-i", "x"]) is None

    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_removed_error_is_value_error(self, name):
        from hftool.core.registry import RemovedTaskError, raise_if_task_removed
        from hftool.utils.errors import HFToolError

        with pytest.raises(RemovedTaskError) as exc_info:
            raise_if_task_removed(name)
        assert isinstance(exc_info.value, HFToolError)
        assert isinstance(exc_info.value, ValueError)

        caught = None
        try:
            raise_if_task_removed(name)
        except ValueError as error:  # the lookup-helper contract
            caught = error
        assert isinstance(caught, RemovedTaskError)

    @pytest.mark.parametrize("name", REMOVED_NAMES)
    def test_benchmark_removed_task_gives_clean_error(self, name, hermetic_home, monkeypatch):
        from hftool.core.benchmark import run_benchmark
        from hftool.core.registry import RemovedTaskError

        with pytest.raises(RemovedTaskError) as exc_info:
            run_benchmark(name, "distilbert-squad", verbose=False)
        assert "removed" in str(exc_info.value)
        if name == "image-to-text":
            assert "vlm" in str(exc_info.value)

    def test_benchmark_command_exits_with_message(self, hermetic_home):
        from click.testing import CliRunner
        from hftool.cli.commands.tools import benchmark_command

        result = CliRunner().invoke(benchmark_command, ["-t", "qa", "-m", "distilbert-squad"], obj={})
        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "removed" in result.output
        assert "Suggestion:" in result.output


class TestSuggestionsAreShown:
    def test_executor_appends_suggestion(self, hermetic_home):
        from hftool.core.executor import TaskRequest, execute_task

        result = execute_task(TaskRequest(task_name="image-to-text", input_data="x"))
        assert result.success is False
        assert "\nSuggestion: " in result.error

    def test_run_command_prints_suggestion(self, hermetic_home, monkeypatch, capsys):
        from hftool.cli.commands.task import run_task_command
        from hftool.core.history import History

        class FakeHistory:
            def add(self, **kwargs):
                pass

        monkeypatch.setattr(History, "get", classmethod(lambda cls: FakeHistory()))
        ctx = click.Context(click.Command("run"), obj={})
        with pytest.raises(SystemExit):
            run_task_command(
                ctx, task="image-to-text", model=None, input_data="x", output_file=None,
                device="auto", dtype=None, seed=None, interactive=False, verbose=False,
            )
        assert "Suggestion:" in capsys.readouterr().err

    def test_models_command_prints_suggestion(self):
        from click.testing import CliRunner
        from hftool.cli.commands.models import models_command as models

        result = CliRunner().invoke(models, ["-t", "qa"], obj={})
        assert "Suggestion:" in result.output
