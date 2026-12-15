"""CLI and executor output provenance using synthetic images and no inference."""

from types import SimpleNamespace

from click.testing import CliRunner
from PIL import Image
import pytest

from hftool.cli.commands import task
from hftool.core import executor
from hftool.core.config import Config
from hftool.core.metadata import read_metadata
from hftool.core.models import get_model_info


@pytest.mark.parametrize("catalog", [True, False])
def test_cli_matches_executor_output_provenance(monkeypatch, tmp_path, catalog):
    local_model = tmp_path / "model"
    local_model.mkdir()
    model = "sdxl" if catalog else str(local_model)
    config = SimpleNamespace(_config={}, get_value=lambda key, *, default, **kw: default,
                             resolve_model_alias=lambda value: value)
    monkeypatch.setattr(Config, "get", lambda: config)
    monkeypatch.setattr("hftool.core.history.History.get", lambda: SimpleNamespace(add=lambda **kwargs: None))
    monkeypatch.setattr("hftool.cli.commands.setup.ensure_pytorch_ready", lambda: True)
    monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **k: True)
    monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
    monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda **kw: local_model)

    def fake_output(path):
        Image.new("RGB", (2, 2)).save(path)
        return "synthetic"

    monkeypatch.setattr(task, "_run_task", lambda **kw: fake_output(kw["output_file"]))
    monkeypatch.setattr(executor, "_run_task_handler", lambda *a: fake_output(a[5]))
    prompt, seed = "synthetic sample", 121
    cli, engine = tmp_path / "cli.png", tmp_path / "engine.png"
    args = ["-t", "text-to-image", "-m", model, "-i", prompt, "-o", str(cli), "-d", "cpu", "--seed", str(seed)]
    cli_result = CliRunner().invoke(task.run_command, args, obj={"open": False, "extra_args": ["--num_inference_steps", "7"]})
    assert cli_result.exit_code == 0, (cli_result.output, cli_result.exception)
    result = executor.execute_task(executor.TaskRequest(
        task_name="text-to-image", model=model, input_data=prompt, output_path=str(engine),
        device="cpu", seed=seed, embed_metadata=True, extra_kwargs={"num_inference_steps": 7},
    ))
    assert result.success, result.error
    cli_meta, engine_meta = read_metadata(str(cli)), read_metadata(str(engine))
    assert cli_meta["seed"] == engine_meta["seed"] == seed
    assert cli_meta["num_inference_steps"] == engine_meta["num_inference_steps"] == 7
    ap = cli_meta["generation_params"].get("catalog")
    bp = engine_meta["generation_params"].get("catalog")
    assert ap == bp
    if catalog:
        info = get_model_info("text-to-image", model)
        assert ap["repo_id"] == info.repo_id
        assert ap["revision"] == info.revision
        assert ap["inference_defaults"] == dict(info.inference_defaults)
    else:
        assert ap is None
