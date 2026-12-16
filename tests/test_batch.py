"""Tests for batch processing functionality."""

import os
import json
import tempfile
from pathlib import Path

import pytest


class TestBatch:
    """Tests for hftool.core.batch module."""
    
    def test_batch_result_dataclass(self):
        """BatchResult should be a valid dataclass."""
        from hftool.core.batch import BatchResult
        from dataclasses import asdict
        
        result = BatchResult(
            input_file="input.txt",
            output_file="output.png",
            success=True,
            execution_time=1.5,
        )
        
        assert result.input_file == "input.txt"
        assert result.output_file == "output.png"
        assert result.success is True
        
        # Can convert to dict
        result_dict = asdict(result)
        assert result_dict["input_file"] == "input.txt"
    
    def test_load_batch_inputs_from_file(self):
        """load_batch_inputs should read from a text file."""
        from hftool.core.batch import load_batch_inputs
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tmp:
            tmp.write("file1.png\n")
            tmp.write("file2.png\n")
            tmp.write("# comment\n")
            tmp.write("file3.png\n")
            tmp_file = tmp.name
        
        try:
            # Create dummy files
            for i in range(1, 4):
                with open(f"file{i}.png", "w") as f:
                    f.write("dummy")
            
            inputs = load_batch_inputs(tmp_file)
            
            # Should have 3 files (comment line ignored)
            assert len(inputs) == 3
            assert "file1.png" in inputs[0]
            assert "file2.png" in inputs[1]
            assert "file3.png" in inputs[2]
            
            # Cleanup dummy files
            for i in range(1, 4):
                if os.path.exists(f"file{i}.png"):
                    os.unlink(f"file{i}.png")
        
        finally:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)
    
    def test_load_batch_inputs_from_directory(self):
        """load_batch_inputs should list files from directory."""
        from hftool.core.batch import load_batch_inputs
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            for i in range(3):
                (Path(tmpdir) / f"file{i}.png").write_text("dummy")
            
            inputs = load_batch_inputs(tmpdir, file_pattern="*.png")
            
            assert len(inputs) == 3
            assert all(str(Path(tmpdir)) in inp for inp in inputs)
    
    def test_load_batch_inputs_nonexistent(self):
        """load_batch_inputs should raise for nonexistent path."""
        from hftool.core.batch import load_batch_inputs
        
        with pytest.raises(ValueError, match="not found"):
            load_batch_inputs("/nonexistent/path")
    
    def test_load_batch_json_valid(self):
        """load_batch_json should parse JSON array."""
        from hftool.core.batch import load_batch_json
        
        batch_data = [
            {"input": "prompt 1", "output": "out1.png"},
            {"input": "prompt 2", "output": "out2.png", "params": {"seed": 42}},
        ]
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(batch_data, tmp)
            tmp_file = tmp.name
        
        try:
            entries = load_batch_json(tmp_file)
            
            assert len(entries) == 2
            assert entries[0]["input"] == "prompt 1"
            assert entries[1]["params"]["seed"] == 42
        
        finally:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)
    
    def test_load_batch_json_literal_key(self, capsys):
        """load_batch_json keeps boolean 'literal' entries and skips other types."""
        from hftool.core.batch import load_batch_json

        batch_data = [
            {"input": "a", "literal": True},
            {"input": "b", "literal": False},
            {"input": "c", "literal": "yes"},
            {"input": "d", "literal": 1},
            {"input": "e"},
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(batch_data, tmp)
            tmp_file = tmp.name

        try:
            entries = load_batch_json(tmp_file)
        finally:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)

        assert [e["input"] for e in entries] == ["a", "b", "e"]
        assert entries[0]["literal"] is True
        assert entries[1]["literal"] is False
        assert "literal" not in entries[2]
        err = capsys.readouterr().err
        assert err.count("'literal' must be true or false") == 2

    def test_load_batch_json_invalid_structure(self):
        """load_batch_json should raise for invalid JSON structure."""
        from hftool.core.batch import load_batch_json
        
        # Not an array
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump({"key": "value"}, tmp)
            tmp_file = tmp.name
        
        try:
            with pytest.raises(ValueError, match="must be an array"):
                load_batch_json(tmp_file)
        
        finally:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)
    
    def test_load_batch_json_too_large(self):
        """load_batch_json should raise for files too large."""
        from hftool.core.batch import load_batch_json
        
        # Create a file that appears too large
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            # Write 11MB of data
            data = [{"input": "x" * 10000}] * 100
            json.dump(data, tmp)
            tmp_file = tmp.name
        
        try:
            # Check file size first
            file_size = os.path.getsize(tmp_file)
            if file_size > 10 * 1024 * 1024:
                with pytest.raises(ValueError, match="too large"):
                    load_batch_json(tmp_file)
        
        finally:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)
    
    def test_generate_output_filename_with_input_name(self):
        """generate_output_filename should use input filename."""
        from hftool.core.batch import generate_output_filename
        
        output = generate_output_filename(
            input_path="/path/to/input.txt",
            index=0,
            output_dir=None,
            output_extension=".png",
            use_input_name=True,
        )
        
        assert "input.png" in output
        assert "/path/to/input.png" == output
    
    def test_generate_output_filename_with_index(self):
        """generate_output_filename should use index for numbering."""
        from hftool.core.batch import generate_output_filename
        
        output = generate_output_filename(
            input_path="/path/to/input.txt",
            index=5,
            output_dir=None,
            output_extension=".png",
            use_input_name=False,
        )
        
        assert "0005.png" in output
    
    def test_generate_output_filename_with_output_dir(self):
        """generate_output_filename should respect output_dir."""
        from hftool.core.batch import generate_output_filename
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output = generate_output_filename(
                input_path="/path/to/input.txt",
                index=0,
                output_dir=tmpdir,
                output_extension=".png",
                use_input_name=True,
            )
            
            assert tmpdir in output
            assert "input.png" in output

    def test_batch_json_executes_each_entry_once_with_params(self, tmp_path, monkeypatch):
        """--batch-json must run each entry as a single task without re-entering batch mode."""
        from types import SimpleNamespace
        import click
        from hftool.cli.commands.task import run_task_command

        batch_file = tmp_path / "batch.json"
        batch_file.write_text(json.dumps([
            {"input": "first prompt", "output": str(tmp_path / "one.png"), "params": {"steps": 10}},
            {"input": "second prompt", "output": str(tmp_path / "two.png"), "params": {"steps": 25}},
        ]))

        calls = []

        def fake_run_task(**kwargs):
            calls.append(kwargs)
            return kwargs["output_file"]

        monkeypatch.setattr("hftool.cli.commands.task._run_task", fake_run_task)
        monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda *a, **kw: tmp_path)
        monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **kw: None)

        ctx = click.Context(click.Command("hftool"), obj={"batch_json": str(batch_file), "extra_args": ()})
        run_task_command(
            ctx=ctx,
            task="t2i",
            model="test-model",
            input_data=None,
            output_file=None,
            device="cpu",
            dtype=None,
            seed=None,
            interactive=False,
            verbose=False,
        )

        assert len(calls) == 2
        assert calls[0]["input_data"] == "first prompt"
        assert calls[0]["output_file"] == str(tmp_path / "one.png")
        assert calls[0]["steps"] == 10
        assert calls[1]["input_data"] == "second prompt"
        assert calls[1]["output_file"] == str(tmp_path / "two.png")
        assert calls[1]["steps"] == 25

    def test_batch_and_batch_json_dry_run_without_input_flag(self, tmp_path, monkeypatch):
        """--batch and --batch-json should honor --dry-run and not require -i."""
        from click.testing import CliRunner
        from hftool.cli.main import main

        f1 = tmp_path / "one.txt"
        f2 = tmp_path / "two.txt"
        f1.write_text("first")
        f2.write_text("second")
        batch_txt = tmp_path / "inputs.txt"
        batch_txt.write_text(f"{f1}\n{f2}\n")

        batch_json = tmp_path / "inputs.json"
        batch_json.write_text(json.dumps([
            {"input": "json one"},
            {"input": "json two"},
        ]))

        monkeypatch.setattr(
            "hftool.core.batch.process_batch",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("process_batch should not run on --dry-run")),
        )

        runner = CliRunner()

        res_txt = runner.invoke(main, ["-t", "t2i", "--batch", str(batch_txt), "--dry-run"])
        assert res_txt.exit_code == 0, res_txt.output
        assert f"Dry run: {f1}" in res_txt.output
        assert f"Dry run: {f2}" in res_txt.output
        assert "2 succeeded, 0 failed" in res_txt.output

        res_json = runner.invoke(main, ["-t", "t2i", "--batch-json", str(batch_json), "--dry-run"])
        assert res_json.exit_code == 0, res_json.output
        assert "Processing: json one" in res_json.output
        assert "Processing: json two" in res_json.output
        assert "2 succeeded, 0 failed" in res_json.output

        res_txt_json = runner.invoke(main, ["-t", "t2i", "--batch", str(batch_txt), "--dry-run", "--json"])
        assert res_txt_json.exit_code == 0, res_txt_json.output
        parsed_txt = json.loads(res_txt_json.output)
        assert parsed_txt["batch_mode"] == "file"
        assert parsed_txt["total"] == 2
        assert parsed_txt["succeeded"] == 2
        assert len(parsed_txt["results"]) == 2

        res_json_json = runner.invoke(main, ["-t", "t2i", "--batch-json", str(batch_json), "--dry-run", "--json"])
        assert res_json_json.exit_code == 0, res_json_json.output
        parsed_json = json.loads(res_json_json.output)
        assert parsed_json["batch_mode"] == "json"
        assert parsed_json["total"] == 2
        assert parsed_json["succeeded"] == 2
        assert len(parsed_json["results"]) == 2


def test_process_batch_passes_catalog_patterns_to_the_download(monkeypatch, tmp_path):
    from hftool.core import batch
    from hftool.core.models import get_model_info

    info = get_model_info("text-to-speech", "chatterbox")
    captured = {}

    def fake_ensure(**kwargs):
        captured.update(kwargs)
        return tmp_path

    monkeypatch.setattr("hftool.core.download.ensure_model_available", fake_ensure)
    monkeypatch.setattr(batch, "_make_item_runner", lambda *a, **kw: (lambda i, o: None))

    batch.process_batch("tts", [], "chatterbox", "cpu", None, None, ".wav", {}, verbose=False)

    assert info.ignore_patterns
    assert captured["ignore_patterns"] == info.ignore_patterns
    assert captured["revision"] == info.revision


def test_process_batch_catalog_repo_id_wins_over_same_shaped_local_folder(monkeypatch, tmp_path):
    from hftool.core import batch
    from hftool.core.models import get_model_info

    info = get_model_info("text-to-speech", "chatterbox")
    (tmp_path / info.repo_id).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_ensure(**kwargs):
        captured.update(kwargs)
        return tmp_path

    monkeypatch.setattr("hftool.core.download.ensure_model_available", fake_ensure)
    monkeypatch.setattr(batch, "_make_item_runner", lambda *a, **kw: (lambda i, o: None))

    batch.process_batch("tts", [], info.repo_id, "cpu", None, None, ".wav", {}, verbose=False)

    assert captured["repo_id"] == info.repo_id
    assert captured["revision"] == info.revision
    assert captured["ignore_patterns"] == info.ignore_patterns


def test_process_batch_explicit_local_path_skips_the_download(monkeypatch, tmp_path):
    from hftool.core import batch

    (tmp_path / "my-local-model").mkdir()
    monkeypatch.chdir(tmp_path)
    calls = []
    loaded = []

    monkeypatch.setattr(
        "hftool.core.download.ensure_model_available", lambda **kw: calls.append(kw) or tmp_path
    )

    def fake_runner(*args, **kwargs):
        loaded.append(args[3])
        return lambda i, o: None

    monkeypatch.setattr(batch, "_make_item_runner", fake_runner)

    batch.process_batch("tts", [], "./my-local-model", "cpu", None, None, ".wav", {}, verbose=False)

    assert calls == []
    assert loaded == ["./my-local-model"]
