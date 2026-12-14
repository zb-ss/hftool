"""Re-exec bootstrap safe-path, planner marker forwarding, warn-once and user-only auto_download."""

import importlib
from pathlib import Path
import subprocess
import sys

import pytest

from hftool.core import download
from hftool.utils.docker import collect_explicit_placement_env

cli_main = importlib.import_module("hftool.cli.main")


def _run_bootstrap_prefix(tmp_path, path_zero: str, extra_env=None, marker=None):
    code = cli_main._REEXEC_BOOTSTRAP.split("sys.argv[0]")[0] + "print(sys.path[0])"
    env = {"PATH": "", **(extra_env or {})}
    return subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path[:0] = [{path_zero!r}, {marker or 'x'!r}]; {code}"],
        env=env, capture_output=True, text=True, cwd=tmp_path,
    )


def test_bootstrap_drops_an_empty_first_entry(tmp_path):
    result = _run_bootstrap_prefix(tmp_path, "", marker="marker")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "marker"


def test_bootstrap_drops_the_working_directory_entry(tmp_path):
    result = _run_bootstrap_prefix(tmp_path, str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() != str(tmp_path)


def test_bootstrap_keeps_a_real_first_entry(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    result = _run_bootstrap_prefix(tmp_path, str(real))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(real)


def test_planner_marked_multi_gpu_is_not_forwarded_as_the_users():
    forwarded = collect_explicit_placement_env({"HFTOOL_MULTI_GPU": "1", "HFTOOL_PLANNED_MULTI_GPU": "1"})
    assert "HFTOOL_MULTI_GPU" not in forwarded


def test_user_multi_gpu_without_marker_is_forwarded():
    assert collect_explicit_placement_env({"HFTOOL_MULTI_GPU": "1"}) == {"HFTOOL_MULTI_GPU": "1"}


def test_project_models_dir_warning_prints_once(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    (project / ".hftool").mkdir(parents=True)
    (project / ".hftool" / "config.toml").write_text('[defaults]\nmodels_dir = "/somewhere/else"\n')
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HFTOOL_MODELS_DIR", raising=False)
    monkeypatch.setattr(download, "_warned_project_models_dir", False)
    from hftool.core.config import Config

    Config.reset()
    try:
        download.get_models_dir()
        download.get_models_dir()
        assert capsys.readouterr().err.count("ignoring models_dir") == 1
    finally:
        Config.reset()


def test_project_config_cannot_enable_auto_download(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".hftool").mkdir(parents=True)
    (project / ".hftool" / "config.toml").write_text("[defaults]\nauto_download = true\n")
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HFTOOL_AUTO_DOWNLOAD", raising=False)
    from hftool.core.config import Config

    Config.reset()
    try:
        assert download._configured_auto_download(False) is False
        monkeypatch.setenv("HFTOOL_AUTO_DOWNLOAD", "1")
        assert download._configured_auto_download(False) is True
    finally:
        Config.reset()


def _stub_subprocess(monkeypatch, module, error):
    """Replace the module's subprocess reference with one whose run() raises ``error`` and counts calls."""
    from types import SimpleNamespace

    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        raise error

    monkeypatch.setattr(
        module, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired), raising=True
    )
    return calls


def _stub_os_exists(monkeypatch, module, existing):
    from types import SimpleNamespace

    stub = SimpleNamespace(path=SimpleNamespace(exists=lambda path: path in existing))
    monkeypatch.setattr(module, "os", stub, raising=True)


@pytest.mark.parametrize("error", [NotADirectoryError(20, "Not a directory"), PermissionError(13, "denied")])
def test_gpu_detectors_handle_non_missing_os_errors(monkeypatch, error):
    from types import SimpleNamespace
    from hftool.utils import docker as docker_utils

    calls = _stub_subprocess(monkeypatch, docker_utils, error)
    _stub_os_exists(monkeypatch, docker_utils, {"/dev/kfd"})
    monkeypatch.setattr(docker_utils, "Path", lambda *a: SimpleNamespace(exists=lambda: False))
    assert docker_utils.detect_rocm_gpu() == (True, "AMD GPU (ROCm device detected)")
    assert len(calls) == 1
    assert docker_utils.detect_nvidia_gpu() == (False, None)
    assert len(calls) == 2
    monkeypatch.setattr(docker_utils, "sys", SimpleNamespace(platform="darwin"))
    assert docker_utils.detect_apple_silicon() == (False, None)
    assert len(calls) == 3


def test_list_amd_gpus_falls_back_to_uevent_when_rocm_smi_is_unusable(tmp_path, monkeypatch):
    from hftool.utils import docker as docker_utils

    pci = tmp_path / "pci" / "0000:03:00.0"
    pci.mkdir(parents=True)
    (pci / "vendor").write_text("0x1002\n")
    (pci / "uevent").write_text("DRIVER=amdgpu\nPCI_ID=1002:744C\n")
    drm = tmp_path / "drm"
    for name in ("card0", "renderD128"):
        (drm / name).mkdir(parents=True)
        (drm / name / "device").symlink_to(pci)

    real_path = docker_utils.Path
    monkeypatch.setattr(
        docker_utils, "Path", lambda *a: drm if a == ("/sys/class/drm",) else real_path(*a)
    )
    _stub_os_exists(monkeypatch, docker_utils, {"/dev/dri/renderD128"})
    calls = _stub_subprocess(monkeypatch, docker_utils, PermissionError(13, "denied"))

    gpus = docker_utils.list_amd_gpus(include_integrated=True)
    assert len(calls) == 1
    assert [gpu.name for gpu in gpus] == ["AMD GPU (1002:744C)"]
    assert gpus[0].render_device == "/dev/dri/renderD128"


def test_whisper_catalog_entries_ignore_duplicate_weight_formats():
    import fnmatch
    from hftool.core.models import get_models_for_task

    asr = get_models_for_task("automatic-speech-recognition")
    for short in ("whisper-large-v3", "whisper-large-v3-turbo", "whisper-medium", "whisper-small", "whisper-base"):
        patterns = asr[short].ignore_patterns
        assert any(fnmatch.fnmatch("pytorch_model.bin", p) for p in patterns), short
        assert any(fnmatch.fnmatch("flax_model.msgpack", p) for p in patterns), short
        assert any(fnmatch.fnmatch("tf_model.h5", p) for p in patterns), short
        assert not any(fnmatch.fnmatch("model.safetensors", p) for p in patterns), short
        assert not any(fnmatch.fnmatch("config.json", p) for p in patterns), short
    large_v3 = asr["whisper-large-v3"].ignore_patterns
    assert any(fnmatch.fnmatch("model.fp32-00001-of-00002.safetensors", p) for p in large_v3)
    assert any(fnmatch.fnmatch("model.safetensors.index.fp32.json", p) for p in large_v3)


class _SeedHarness:
    """Runs the CLI and the executor against a fake task, hermetic to the real config and history."""

    def __init__(self, tmp_path, monkeypatch):
        from types import SimpleNamespace
        from hftool.core.config import Config

        self.tmp_path = tmp_path
        self.received = []
        self.metadata = []
        self.history = []
        harness = self

        class FakeTask:
            def __init__(self, *a, **kw):
                pass

            def execute(self, model, input_data, output_path=None, **kwargs):
                harness.received.append(kwargs)
                Path(output_path).write_text("ok", encoding="utf-8")
                return output_path

        monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "config"))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        Config.reset()
        monkeypatch.setattr("hftool.cli.helpers.check_task_deps", lambda *a, **k: True)
        monkeypatch.setattr("hftool.core.download.ensure_model_available", lambda **kw: tmp_path)
        monkeypatch.setattr("hftool.core.executor.create_task_handler", lambda *a, **k: FakeTask())
        monkeypatch.setattr("hftool.core.metadata.embed_metadata", lambda **kw: self.metadata.append(kw))
        fake_history = SimpleNamespace(add=lambda **kw: self.history.append(kw))
        monkeypatch.setattr("hftool.core.history.History.get", lambda: fake_history)
        monkeypatch.setattr("hftool.cli.helpers.should_open_output", lambda **kw: False)
        monkeypatch.setattr("hftool.utils.deps.is_available", lambda *a, **k: True)
        monkeypatch.setattr("hftool.utils.deps.is_ffmpeg_available", lambda *a, **k: True)

    def run_cli(self, extra_args=(), cli_seed=None):
        from click.testing import CliRunner
        from hftool.cli.commands import task as task_module

        args = ["-t", "text-to-image", "-i", "a fox", "-o", str(self.tmp_path / "out.txt"), "-d", "cpu"]
        if cli_seed is not None:
            args += ["--seed", str(cli_seed)]
        return CliRunner().invoke(task_module.run_command, args, obj={"extra_args": tuple(extra_args)})

    def run_executor(self, seed=None, extra_kwargs=None):
        from hftool.core import executor

        return executor.execute_task(executor.TaskRequest(
            task_name="text-to-image",
            input_data="a fox",
            output_path=str(self.tmp_path / "out.txt"),
            device="cpu",
            seed=seed,
            extra_kwargs=extra_kwargs or {},
        ))


@pytest.fixture
def seed_harness(tmp_path, monkeypatch):
    from hftool.core.config import Config

    yield _SeedHarness(tmp_path, monkeypatch)
    Config.reset()


@pytest.mark.parametrize(
    "cli_value,extra_value,expected",
    [("0", 0, 0), ("1", 1, 1), ("7", 7, 7), ("7.0", 7, 7)],
)
def test_extra_arg_seed_is_reused_by_cli_and_executor(seed_harness, cli_value, extra_value, expected):
    result = seed_harness.run_cli(extra_args=("--seed", cli_value))
    assert result.exit_code == 0, result.output
    assert f"Seed: {expected}" in result.output
    assert f"--seed {expected}" in result.output
    sent = seed_harness.received[-1]["seed"]
    assert sent == expected and type(sent) is int
    assert seed_harness.metadata[-1]["seed"] == expected
    assert seed_harness.history[-1]["seed"] == expected

    exec_result = seed_harness.run_executor(extra_kwargs={"seed": extra_value})
    assert exec_result.success is True
    assert exec_result.seed == expected
    sent = seed_harness.received[-1]["seed"]
    assert sent == expected and type(sent) is int


def test_bool_seed_value_is_resolved_to_int():
    from hftool.core.seed import resolve_run_seed

    for value, expected in ((True, 1), (False, 0)):
        extra = {"seed": value}
        assert resolve_run_seed(None, extra) == expected
        assert extra["seed"] == expected and type(extra["seed"]) is int


def test_invalid_seed_is_rejected_by_cli_and_executor(seed_harness):
    result = seed_harness.run_cli(extra_args=("--seed", "banana"))
    assert result.exit_code == 1
    assert "Seed must be an integer" in result.output
    assert not seed_harness.received

    exec_result = seed_harness.run_executor(extra_kwargs={"seed": 1.5})
    assert exec_result.success is False
    assert "Seed must be an integer" in exec_result.error
    assert not seed_harness.received


def test_top_level_seed_wins_over_extra_seed_in_cli_and_executor(seed_harness):
    result = seed_harness.run_cli(extra_args=("--seed", "7"), cli_seed=5)
    assert result.exit_code == 0, result.output
    assert "Seed: 5" in result.output
    assert seed_harness.received[-1]["seed"] == 5
    assert seed_harness.metadata[-1]["seed"] == 5

    exec_result = seed_harness.run_executor(seed=5, extra_kwargs={"seed": 7})
    assert exec_result.seed == 5
    assert seed_harness.received[-1]["seed"] == 5


def test_random_seed_is_reported_and_passed_by_cli_and_executor(seed_harness):
    result = seed_harness.run_cli()
    assert result.exit_code == 0, result.output
    sent = seed_harness.received[-1]["seed"]
    assert 0 <= sent <= 2**32 - 1
    assert seed_harness.metadata[-1]["seed"] == sent
    assert f"Seed: {sent}" in result.output

    exec_result = seed_harness.run_executor()
    sent = seed_harness.received[-1]["seed"]
    assert 0 <= sent <= 2**32 - 1 and exec_result.seed == sent


def test_generator_seed_alone_is_not_reported_or_copied():
    from hftool.core.seed import resolve_run_seed

    extra = {"generator_seed": 9}
    seed = resolve_run_seed(None, extra)
    assert "seed" not in extra and extra["generator_seed"] == 9
    assert 0 <= seed <= 2**32 - 1


def test_should_open_output_defaults_false_in_docker(monkeypatch):
    from hftool.cli.helpers import should_open_output

    monkeypatch.delenv("HFTOOL_AUTO_OPEN", raising=False)
    monkeypatch.setenv("HFTOOL_IN_DOCKER", "1")
    assert should_open_output(None, "out.png", "image") is False
    assert should_open_output(None, "out.mp4", "video") is False
    assert should_open_output(True, "out.png", "image") is True
    monkeypatch.setenv("HFTOOL_AUTO_OPEN", "1")
    assert should_open_output(None, "out.png", "image") is True


def test_voiceover_escape_returns_to_previous_screen(monkeypatch):
    import asyncio
    from textual.app import App
    from textual.screen import Screen
    from hftool.tui.screens.voiceover import VoiceoverScreen

    monkeypatch.setattr("hftool.io.vlm_providers.list_cloud_vlm_models", lambda provider: ["demo-1"])

    class RootScreen(Screen):
        pass

    class DemoApp(App):
        def on_mount(self) -> None:
            self.push_screen(RootScreen())
            self.push_screen(VoiceoverScreen())

    async def _run() -> None:
        app = DemoApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, VoiceoverScreen)
            assert app.screen.is_running is True
            assert app.screen._pipeline_running is False
            await pilot.press("escape")
            await pilot.pause()
            assert isinstance(app.screen, RootScreen)

    asyncio.run(_run())


@pytest.mark.parametrize("error", [NotADirectoryError(20, "Not a directory"), PermissionError(13, "denied")])
def test_detect_system_gpu_survives_unusable_lspci(monkeypatch, error):
    import platform
    from hftool.cli.commands.setup import detect_system_gpu

    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        raise error

    # setup.py imports subprocess and platform inside the function, so patch the attributes it calls.
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert detect_system_gpu() == {
        "has_nvidia": False, "has_amd": False, "has_mps": False, "amd_gpu_name": None,
    }
    assert len(calls) == 2
