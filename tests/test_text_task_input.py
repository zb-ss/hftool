"""Text tasks on the generic handler read a file named by -i."""

import json

import pytest


def _task(name):
    from hftool.tasks.transformers_generic import create_task

    return create_task(task_name=name, device="cpu")


class TestValidateInput:
    @pytest.mark.parametrize("task_name", ["text-classification", "text-generation"])
    def test_file_content_is_returned(self, tmp_path, task_name):
        review = tmp_path / "review.txt"
        review.write_text("Great product", encoding="utf-8")
        assert _task(task_name).validate_input(str(review)) == "Great product"

    @pytest.mark.parametrize("task_name", ["text-classification", "text-generation"])
    def test_literal_text_is_unchanged(self, task_name):
        task = _task(task_name)
        assert task.validate_input("plain words") == "plain words"
        assert task.validate_input("missing/review.txt") == "missing/review.txt"

    def test_image_task_keeps_path(self, tmp_path):
        note = tmp_path / "note.txt"
        note.write_text("text", encoding="utf-8")
        assert _task("image-classification").validate_input(str(note)) == str(note)


class TestExecute:
    def test_pipeline_receives_file_content(self, tmp_path):
        review = tmp_path / "review.txt"
        review.write_text("Loved it", encoding="utf-8")
        out_json = tmp_path / "result.json"
        seen = []
        task = _task("text-classification")
        task._pipeline = lambda data, **kw: seen.append(data) or [{"label": "POSITIVE", "score": 0.9}]

        task.execute("m", str(review), str(out_json), seed=1)

        assert seen == ["Loved it"]
        assert json.loads(out_json.read_text(encoding="utf-8"))[0]["label"] == "POSITIVE"

    def test_non_utf8_file_is_rejected(self, tmp_path):
        from hftool.utils.errors import HFToolError

        bad = tmp_path / "bad.txt"
        bad.write_bytes(b"\xff\xfe\x00\xd8")
        with pytest.raises(HFToolError):
            _task("text-classification").validate_input(str(bad))


class TestLoadTextGuards:
    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("HFTOOL_IN_DOCKER", raising=False)

    def test_relative_path_error_names_the_file(self, tmp_path, monkeypatch):
        from hftool.io.input_loader import load_text
        from hftool.utils.errors import HFToolError

        (tmp_path / "notes").mkdir()
        (tmp_path / "notes" / "review.txt").write_text("   ", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(HFToolError) as exc_info:
            load_text("notes/review.txt")
        assert "review.txt" in str(exc_info.value)
        assert "notesreview" not in str(exc_info.value)

    def test_system_file_is_rejected(self, tmp_path, monkeypatch):
        from hftool.io import input_loader
        from hftool.utils.errors import HFToolError

        target = tmp_path / "pseudo.txt"
        target.write_text("secret", encoding="utf-8")
        monkeypatch.setattr(input_loader, "_is_system_path", lambda path: path == str(target))
        with pytest.raises(HFToolError) as exc_info:
            input_loader.load_text(str(target))
        assert "system file" in str(exc_info.value)

    @pytest.mark.parametrize("prefix", ["/proc", "/sys", "/dev"])
    def test_system_prefixes_are_detected(self, prefix):
        from hftool.io.input_loader import _is_system_path

        assert _is_system_path(prefix + "/anything")
        assert not _is_system_path("/home/example/notes.txt")

    def test_symlink_into_system_path_is_detected(self, tmp_path, monkeypatch):
        import os

        from hftool.io import input_loader

        monkeypatch.setattr(os.path, "realpath", lambda path: "/proc/self/environ")
        assert input_loader._is_system_path(str(tmp_path / "link.txt"))

    def test_oversized_file_is_rejected_before_reading(self, tmp_path, monkeypatch):
        from hftool.io import input_loader
        from hftool.utils.errors import HFToolError

        big = tmp_path / "big.txt"
        big.write_text("x" * 100, encoding="utf-8")
        monkeypatch.setattr(input_loader, "_max_text_file_bytes", lambda: 50)
        monkeypatch.setattr("builtins.open", lambda *a, **k: pytest.fail("file must not be read"))
        with pytest.raises(HFToolError) as exc_info:
            input_loader.load_text(str(big))
        assert "100 bytes" in str(exc_info.value)
        assert "50 bytes" in str(exc_info.value)

    def test_limit_comes_from_catalog(self):
        from hftool.io.input_loader import _max_text_file_bytes

        assert _max_text_file_bytes() == 10485760

    def test_limit_falls_back_when_table_absent(self, monkeypatch):
        from hftool.io import input_loader

        monkeypatch.setattr("hftool.core.models.get_catalog_runtime_config", lambda section: {})
        assert input_loader._max_text_file_bytes() == input_loader._FALLBACK_MAX_TEXT_FILE_BYTES

    def test_file_at_limit_is_read(self, tmp_path, monkeypatch):
        from hftool.io import input_loader

        ok = tmp_path / "ok.txt"
        ok.write_text("x" * 50, encoding="utf-8")
        monkeypatch.setattr(input_loader, "_max_text_file_bytes", lambda: 50)
        assert input_loader.load_text(str(ok)) == "x" * 50

    def test_missing_path_like_value_prints_note(self, capsys):
        from hftool.io.input_loader import load_text

        assert load_text("docs/missing-article.txt") == "docs/missing-article.txt"
        err = capsys.readouterr().err
        assert "no file was found" in err
        assert "docs/missing-article.txt" in err
        assert "container" not in err

    def test_bare_text_filename_prints_note(self, capsys):
        from hftool.io.input_loader import load_text

        load_text("article.md")
        assert "no file was found" in capsys.readouterr().err

    @pytest.mark.parametrize("prompt", ["red/blue cat", "a cat on a sofa.", "and/or", "see notes/ today", "1/2"])
    def test_ordinary_prompt_prints_no_note(self, capsys, prompt):
        from hftool.io.input_loader import load_text

        assert load_text(prompt) == prompt
        captured = capsys.readouterr()
        assert captured.err == ""
        assert captured.out == ""

    def test_docker_absolute_path_note_mentions_visible_dirs(self, capsys, monkeypatch):
        from hftool.io.input_loader import load_text

        monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
        load_text("/data/missing/article.txt")
        err = capsys.readouterr().err
        assert "working directory and the home directory" in err

    def test_existing_file_prints_no_note(self, tmp_path, capsys):
        from hftool.io.input_loader import load_text

        f = tmp_path / "a.txt"
        f.write_text("hello", encoding="utf-8")
        assert load_text(str(f)) == "hello"
        assert capsys.readouterr().err == ""
