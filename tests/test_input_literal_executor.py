"""TaskRequest.input_literal scopes literal text input around the task handler."""

import os
from types import SimpleNamespace

import pytest

from hftool.core import executor
from hftool.core.config import Config

ENV_NAME = "HFTOOL_INPUT_LITERAL"


@pytest.fixture
def seen(monkeypatch, tmp_path):
    """Run execute_task with a fake handler; return the list of values the handler saw."""
    local_model = tmp_path / "model"
    local_model.mkdir()
    config = SimpleNamespace(_config={}, get_value=lambda key, *, default, **kw: default,
                             resolve_model_alias=lambda value: value)
    monkeypatch.setattr(Config, "get", lambda: config)
    monkeypatch.setattr("hftool.core.history.History.get", lambda: SimpleNamespace(add=lambda **kwargs: None))
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda **kw: local_model)
    monkeypatch.delenv(ENV_NAME, raising=False)

    values = []

    def fake_handler(*args):
        values.append(os.environ.get(ENV_NAME))
        return "ok"

    monkeypatch.setattr(executor, "_run_task_handler", fake_handler)
    return values, str(local_model)


def _run(model, **kwargs):
    return executor.execute_task(executor.TaskRequest(
        task_name="text-generation", model=model, input_data="hello", device="cpu",
        embed_metadata=False, **kwargs,
    ))


def test_default_is_false():
    assert executor.TaskRequest(task_name="x").input_literal is False


def test_literal_request_sets_and_restores_environment(seen):
    values, model = seen
    result = _run(model, input_literal=True)
    assert result.success, result.error
    assert values == ["1"]
    assert ENV_NAME not in os.environ


def test_default_request_leaves_environment_alone(seen):
    values, model = seen
    result = _run(model)
    assert result.success, result.error
    assert values == [None]
    assert ENV_NAME not in os.environ


class TestLiteralScopeSafety:
    ENV = "HFTOOL_INPUT_LITERAL"

    def test_nested_scopes_restore_only_on_the_last_exit(self, monkeypatch):
        from hftool.io.input_loader import literal_text_input

        monkeypatch.setenv(self.ENV, "0")
        with literal_text_input(True):
            with literal_text_input(True):
                assert os.environ[self.ENV] == "1"
            assert os.environ[self.ENV] == "1"
        assert os.environ[self.ENV] == "0"

    def test_overlapping_threads_keep_literal_mode_on(self, monkeypatch):
        import threading

        from hftool.io.input_loader import literal_text_input

        monkeypatch.delenv(self.ENV, raising=False)
        a_entered, b_entered, a_exited = threading.Event(), threading.Event(), threading.Event()
        seen_in_b = []

        def run_a():
            with literal_text_input(True):
                a_entered.set()
                assert b_entered.wait(5)
            a_exited.set()

        def run_b():
            assert a_entered.wait(5)
            with literal_text_input(True):
                b_entered.set()
                assert a_exited.wait(5)
                seen_in_b.append(os.environ.get(self.ENV))

        threads = [threading.Thread(target=run_a), threading.Thread(target=run_b)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)

        assert seen_in_b == ["1"]
        assert self.ENV not in os.environ

    def test_exception_in_nested_scope_still_restores(self, monkeypatch):
        from hftool.io.input_loader import literal_text_input

        monkeypatch.setenv(self.ENV, "false")
        with pytest.raises(RuntimeError):
            with literal_text_input(True):
                with literal_text_input(True):
                    raise RuntimeError("boom")
        assert os.environ[self.ENV] == "false"
        with literal_text_input(True):
            assert os.environ[self.ENV] == "1"
        assert os.environ[self.ENV] == "false"
