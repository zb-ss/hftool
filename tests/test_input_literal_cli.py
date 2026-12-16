"""Tests for --input-literal: CLI flag, "@" bypass, batch JSON key and environment scoping."""

import json
import os

import click
import pytest
from click.testing import CliRunner

from hftool.cli.commands.task import run_task_command

ENV = "HFTOOL_INPUT_LITERAL"


@pytest.fixture
def seen(monkeypatch, tmp_path):
    """Replace the task runner with a recorder of input_data and the literal variable at call time."""
    calls = []

    def fake_run_task(**kwargs):
        calls.append({"input_data": kwargs["input_data"], "env": os.environ.get(ENV)})
        return kwargs.get("output_file")

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr("hftool.cli.commands.task._run_task", fake_run_task)
    monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda *a, **kw: tmp_path)
    monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **kw: None)
    return calls


def _run(task="text-classification", input_data="hello", obj=None, **kwargs):
    ctx = click.Context(click.Command("hftool"), obj={"extra_args": (), **(obj or {})})
    run_task_command(
        ctx=ctx, task=task, model="test-model", input_data=input_data, output_file=None,
        device="cpu", dtype=None, seed=None, interactive=False, verbose=False, **kwargs,
    )


class TestEnvironmentScoping:
    def test_flag_sets_variable_during_run_and_removes_it_after(self, seen):
        _run(input_literal=True)
        assert seen[0]["env"] == "1"
        assert ENV not in os.environ

    def test_flag_overrides_zero_and_restores_it(self, seen, monkeypatch):
        monkeypatch.setenv(ENV, "0")
        _run(input_literal=True)
        assert seen[0]["env"] == "1"
        assert os.environ[ENV] == "0"

    def test_default_leaves_variable_unset(self, seen):
        _run()
        assert seen[0]["env"] is None


class TestAtReferenceBypass:
    @pytest.fixture
    def resolver(self, monkeypatch):
        resolved = []

        def fake_resolve(value, task=None):
            resolved.append(value)
            return "/marker/path"

        monkeypatch.setattr("hftool.io.file_picker.resolve_file_reference", fake_resolve)
        return resolved

    def test_flag_keeps_at_value_for_text_task(self, seen, resolver):
        _run(input_data="@notes", input_literal=True)
        assert resolver == []
        assert seen[0]["input_data"] == "@notes"

    def test_variable_keeps_at_value_for_text_task(self, seen, resolver, monkeypatch):
        monkeypatch.setenv(ENV, "1")
        _run(input_data="@notes")
        assert resolver == []
        assert seen[0]["input_data"] == "@notes"

    def test_guided_builder_marker_is_text_when_literal(self, seen, resolver):
        _run(input_data="@?", input_literal=True)
        assert seen[0]["input_data"] == "@?"

    def test_default_resolves_at_reference(self, seen, resolver):
        _run(input_data="@notes")
        assert resolver == ["@notes"]
        assert seen[0]["input_data"] == "/marker/path"

    def test_image_task_still_resolves_when_literal(self, seen, resolver):
        _run(task="image-classification", input_data="@pic", input_literal=True)
        assert resolver == ["@pic"]
        assert seen[0]["input_data"] == "/marker/path"


class TestBatchJson:
    def _batch(self, tmp_path):
        batch_file = tmp_path / "batch.json"
        batch_file.write_text(json.dumps([
            {"input": "first", "literal": True},
            {"input": "second"},
        ]))
        return {"batch_json": str(batch_file)}

    def test_item_key_scopes_literal_mode_to_that_item(self, seen, tmp_path):
        _run(input_data=None, obj=self._batch(tmp_path))
        assert [c["env"] for c in seen] == ["1", None]

    def test_flag_makes_every_item_literal(self, seen, tmp_path):
        _run(input_data=None, obj=self._batch(tmp_path), input_literal=True)
        assert [c["env"] for c in seen] == ["1", "1"]

    def test_non_boolean_literal_entry_is_skipped(self, tmp_path):
        from hftool.core.batch import load_batch_json

        batch_file = tmp_path / "batch.json"
        batch_file.write_text(json.dumps([
            {"input": "bad", "literal": "yes"},
            {"input": "good", "literal": False},
        ]))
        entries = load_batch_json(str(batch_file))
        assert [e["input"] for e in entries] == ["good"]


class TestBatchNote:
    NOTE = "each --batch entry is used as the text itself"

    @pytest.mark.parametrize("task,literal,expected", [
        ("text-classification", True, True),
        ("text-classification", False, False),
        ("image-classification", True, False),
    ])
    def test_note_on_stderr(self, seen, monkeypatch, tmp_path, capsys, task, literal, expected):
        batch_dir = tmp_path / "inputs"
        batch_dir.mkdir()
        (batch_dir / "a.txt").write_text("hello")
        monkeypatch.setattr("hftool.core.batch.process_batch", lambda *a, **kw: ([], 0, 0))
        try:
            _run(task=task, obj={"batch": str(batch_dir)}, input_literal=literal)
        except SystemExit:
            pass
        assert (self.NOTE in capsys.readouterr().err) is expected


class TestFlagParsing:
    @pytest.fixture
    def recorded(self, monkeypatch):
        calls = []
        monkeypatch.setattr("hftool.cli.commands.task.run_task_command", lambda *a, **kw: calls.append(kw))
        return calls

    @pytest.mark.parametrize("args", [
        ["-t", "text-classification", "-i", "x", "--input-literal", "--dry-run"],
        ["run", "-t", "text-classification", "-i", "x", "--input-literal", "--dry-run"],
        ["--input-literal", "run", "-t", "text-classification", "-i", "x", "--dry-run"],
    ])
    def test_flag_reaches_run_task_command(self, recorded, args):
        from hftool.cli.main import main

        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert recorded[-1]["input_literal"] is True

    @pytest.mark.parametrize("args", [
        ["-t", "text-classification", "-i", "x", "--dry-run"],
        ["run", "-t", "text-classification", "-i", "x", "--dry-run"],
    ])
    def test_default_is_false(self, recorded, args):
        from hftool.cli.main import main

        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert recorded[-1]["input_literal"] is False



class TestGroupFlagFromContext:
    """The group-level flag reaches run_task_command through ctx.obj, without a keyword."""

    @pytest.fixture
    def resolver(self, monkeypatch):
        resolved = []
        monkeypatch.setattr(
            "hftool.io.file_picker.resolve_file_reference", lambda value, task=None: resolved.append(value) or "/x"
        )
        return resolved

    def test_context_flag_alone_makes_the_run_literal(self, seen, resolver):
        _run(input_data="@notes", obj={"input_literal": True})
        assert resolver == []
        assert seen[0]["input_data"] == "@notes"
        assert seen[0]["env"] == "1"

    def test_auto_wizard_recursion_keeps_the_flag(self, monkeypatch):
        from hftool.cli.main import main

        calls = []
        monkeypatch.setattr("hftool.io.interactive_mode.check_interactive_mode", lambda ctx, wizard: True)
        monkeypatch.setattr(
            "hftool.io.interactive_mode.run_interactive_mode",
            lambda **kw: {
                "task": "text-classification", "model": "m", "input_data": "x", "output_file": None,
                "device": "cpu", "dtype": None, "seed": None,
            },
        )
        monkeypatch.setattr("hftool.cli.commands.setup.ensure_pytorch_ready", lambda *a, **kw: True)
        monkeypatch.setattr("hftool.cli.commands.task.run_task_command", lambda *a, **kw: calls.append(kw))

        result = CliRunner().invoke(main, ["--input-literal"])

        assert result.exit_code == 0, result.output
        assert calls[-1]["input_literal"] is True


class TestReproductionAndHistory:
    def _run_with_output(self, tmp_path, input_data="@notes", **kwargs):
        ctx = click.Context(click.Command("hftool"), obj={"extra_args": ()})
        run_task_command(
            ctx=ctx, task="text-classification", model="test-model", input_data=input_data,
            output_file=str(tmp_path / "out.txt"), device="cpu", dtype=None, seed=7, interactive=False,
            verbose=False, **kwargs,
        )

    def test_reproduction_line_keeps_the_flag(self, seen, tmp_path, capsys):
        self._run_with_output(tmp_path, input_literal=True)
        assert "--input-literal" in capsys.readouterr().out.split("To reproduce:")[1]

    def test_reproduction_line_keeps_the_variable(self, seen, tmp_path, capsys, monkeypatch):
        monkeypatch.setenv(ENV, "1")
        self._run_with_output(tmp_path)
        assert "--input-literal" in capsys.readouterr().out.split("To reproduce:")[1]

    def test_reproduction_line_without_literal_mode(self, seen, tmp_path, capsys):
        self._run_with_output(tmp_path, input_data="hello")
        assert "--input-literal" not in capsys.readouterr().out.split("To reproduce:")[1]

    def test_success_is_stored_in_history(self, seen):
        from hftool.core.history import History

        _run(input_literal=True)
        entry = History.get().get_all()[-1]
        assert entry.input_literal is True
        assert entry.to_command().count("--input-literal") == 1

    def test_failure_is_stored_in_history(self, monkeypatch):
        from hftool.core.history import History

        monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **kw: None)
        monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("boom")))
        with pytest.raises(SystemExit):
            _run(input_literal=True)
        entry = History.get().get_all()[-1]
        assert entry.success is False
        assert entry.input_literal is True

    def test_default_run_is_not_literal_in_history(self, seen):
        from hftool.core.history import History

        _run()
        entry = History.get().get_all()[-1]
        assert entry.input_literal is False
        assert "--input-literal" not in entry.to_command()

    def test_old_history_file_without_the_key_loads(self, tmp_path):
        from hftool.core.history import History

        history_file = tmp_path / "hftool_config" / "history.json"
        history_file.parent.mkdir(parents=True)
        history_file.write_text(json.dumps({"next_id": 2, "entries": [{"id": 1, "task": "tts", "input_data": "hi"}]}))
        History.reset()
        entry = History.get().get_by_id(1)
        assert entry.input_literal is False

    @pytest.mark.parametrize("stored,obj,expected", [
        (True, {}, True),
        (False, {"input_literal": True}, True),
        (False, {}, False),
    ])
    def test_rerun_passes_the_setting(self, monkeypatch, stored, obj, expected):
        from hftool.cli.main import main
        from hftool.core.history import History

        entry_id = History.get().add(
            task="text-classification", model="m", input_data="@notes", output_file=None, device="cpu",
            dtype=None, seed=None, extra_args={}, success=True, input_literal=stored,
        )
        calls = []
        monkeypatch.setattr("hftool.cli.commands.task.run_task_command", lambda *a, **kw: calls.append(kw))
        args = (["--input-literal"] if obj else []) + ["history", "--rerun", str(entry_id)]

        result = CliRunner().invoke(main, args, input="y\n")

        assert result.exit_code == 0, result.output
        assert calls[-1]["input_literal"] is expected


class TestContainerPropagation:
    ENV_VALUE = {"HFTOOL_INPUT_LITERAL": "1"}

    def test_docker_run_group_flag_sets_container_env(self, monkeypatch):
        from hftool.cli.main import main
        from hftool.utils import docker as dk

        hw = type("HW", (), {"docker_available": True, "platform": dk.GPUPlatform.CPU})()
        calls = []
        monkeypatch.setattr(dk, "detect_hardware", lambda: hw)
        monkeypatch.setattr(dk, "run_in_docker", lambda *a, **kw: calls.append(kw) or (0, None))

        result = CliRunner().invoke(main, ["--input-literal", "docker", "run", "-t", "tts", "-i", "x"])
        assert result.exit_code == 0, result.output
        assert calls[-1]["extra_env"] == self.ENV_VALUE

        CliRunner().invoke(main, ["docker", "run", "-t", "tts", "-i", "x"])
        assert calls[-1]["extra_env"] is None

    def test_tui_group_flag_sets_container_env(self, monkeypatch):
        from hftool.cli.commands import tui as tui_cmd
        from hftool.cli.main import main
        from hftool.utils import docker as dk

        calls = []
        monkeypatch.delenv("HFTOOL_IN_DOCKER", raising=False)
        hw = type("HW", (), {"docker_available": True, "platform": dk.GPUPlatform.CPU})()
        monkeypatch.setattr(dk, "detect_hardware", lambda: hw)
        monkeypatch.setattr(dk, "run_in_docker", lambda *a, **kw: calls.append(kw) or (0, None))
        monkeypatch.setattr(tui_cmd, "_run_native_tui", lambda: None)

        CliRunner().invoke(main, ["--input-literal", "tui"])
        assert calls[-1]["extra_env"]["HFTOOL_INPUT_LITERAL"] == "1"

        CliRunner().invoke(main, ["tui"])
        assert "HFTOOL_INPUT_LITERAL" not in calls[-1]["extra_env"]

    def test_container_command_orders_group_flag_after_host_value(self, monkeypatch):
        from hftool.utils import docker as dk

        monkeypatch.setenv("HFTOOL_INPUT_LITERAL", "0")
        args = dk._input_literal_env_args() + dk._container_env_args(
            "hftool:cpu", "/m", {"HFTOOL_INPUT_LITERAL": "1"}, False, False, False
        )
        assert args.index("HFTOOL_INPUT_LITERAL=1") > args.index("HFTOOL_INPUT_LITERAL=0")
