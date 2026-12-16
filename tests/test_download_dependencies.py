"""Tests for dependency auto-install behavior in download helpers."""

from types import SimpleNamespace


def test_install_pip_dependencies_never_uses_pipx_and_keeps_torch_pins(monkeypatch, tmp_path):
    """Even with pipx on PATH and a pipx-style interpreter, the protected pip path is used."""
    import sys

    from hftool.core import download

    commands = []
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("torch==2.6.0\n")

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr(download, "_write_torch_constraints", lambda: str(constraints))
    monkeypatch.setattr(sys, "executable", "/venvs/pipx/venvs/hftool/bin/python")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/pipx" if name == "pipx" else None)
    monkeypatch.setattr("subprocess.run", fake_run)

    ok = download.install_pip_dependencies(["kokoro>=0.8.0"])

    assert ok is True
    assert commands == [
        [sys.executable, "-m", "pip", "install", "--upgrade", "kokoro>=0.8.0", "-c", str(constraints)]
    ]
    assert all(cmd[0] != "pipx" for cmd in commands)


def test_install_pip_dependencies_returns_false_when_pip_fails(monkeypatch):
    """Dependency installation should fail loudly when pip install fails."""
    from hftool.core import download

    def fake_run(cmd, capture_output=True, text=True):
        return SimpleNamespace(returncode=1, stdout="", stderr="install failed")

    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)

    ok = download.install_pip_dependencies(["kokoro>=0.8.0"])

    assert ok is False


def test_download_model_with_progress_raises_if_dependency_install_fails(monkeypatch):
    """Model download should stop if required pip dependencies failed to install."""
    from hftool.core import download

    monkeypatch.setattr(download, "install_pip_dependencies", lambda deps: False)

    try:
        download.download_model_with_progress(
            repo_id="hexgrad/Kokoro-82M",
            size_gb=0.3,
            pip_dependencies=["kokoro>=0.8.0"],
        )
        assert False, "Expected RuntimeError when dependency install fails"
    except RuntimeError as exc:
        assert "Failed to install required dependencies" in str(exc)


def test_install_pip_dependencies_retries_with_break_system_packages(monkeypatch):
    """PEP 668 environments should retry pip with --break-system-packages."""
    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        if "--break-system-packages" in cmd:
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="externally-managed-environment")

    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)

    ok = download.install_pip_dependencies(["kokoro>=0.8.0"])

    assert ok is True
    assert len(commands) == 2
    assert "--break-system-packages" in commands[1]


def _constraints_file(tmp_path):
    path = tmp_path / "constraints.txt"
    path.write_text("torch==2.6.0\n")
    return str(path)


def _fake_metadata(monkeypatch, requires, installed=None, asked=None):
    import importlib.metadata

    installed = installed or {}

    def fake_requires(name):
        if asked is not None:
            asked.append(name)
        return requires

    def fake_version(name):
        if name in installed:
            return installed[name]
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.requires", fake_requires)
    monkeypatch.setattr("importlib.metadata.version", fake_version)


def test_install_pip_dependencies_falls_back_when_constrained_install_fails_to_build(monkeypatch, tmp_path):
    """A build failure under the torch constraints should trigger the --no-deps fallback."""
    import sys

    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        if "--upgrade" in cmd:
            err = "ERROR: Failed to build 'numpy' when getting requirements to build wheel"
            return SimpleNamespace(returncode=1, stdout="", stderr=err)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    monkeypatch.setattr(download, "_write_torch_constraints", lambda: constraints)
    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)
    _fake_metadata(monkeypatch, [])

    ok = download.install_pip_dependencies(["chatterbox-tts>=0.1.2"])

    assert ok is True
    assert commands[1] == [sys.executable, "-m", "pip", "install", "--no-deps", "chatterbox-tts>=0.1.2"]


def test_install_pip_dependencies_skips_fallback_without_torch_constraints(monkeypatch):
    """Without a torch constraints file there is nothing to protect, so no fallback runs."""
    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        return SimpleNamespace(returncode=1, stdout="", stderr="install failed")

    monkeypatch.setattr(download, "_write_torch_constraints", lambda: None)
    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)

    ok = download.install_pip_dependencies(["chatterbox-tts>=0.1.2"])

    assert ok is False
    assert len(commands) == 1
    assert "--no-deps" not in commands[0]


def test_torch_protection_evaluates_environment_markers(monkeypatch, tmp_path):
    """Sub-dependencies with a false marker are skipped; true ones lose the marker text."""
    from hftool.core import download

    commands = []
    asked = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    requires = [
        "torch==2.6.0",
        "nvidia-cublas-cu12==12.4.5",
        "librosa==0.11.0",
        'numpy<1.26; python_version < "3.0"',
        'omegaconf; python_version >= "3.0"',
        'gradio==6.8.0; extra == "demo"',
        "Resemble_Perth~=1.0",
    ]
    monkeypatch.setattr("subprocess.run", fake_run)
    _fake_metadata(monkeypatch, requires, asked=asked)

    download._install_with_torch_protection("chatterbox-tts>=0.1.2", constraints)

    assert asked[0] == "chatterbox-tts"
    assert commands[0][-2:] == ["--no-deps", "chatterbox-tts>=0.1.2"]
    assert [cmd[-1] for cmd in commands[1:]] == ["librosa==0.11.0", "omegaconf", "Resemble_Perth~=1.0"]
    for cmd in commands[1:]:
        assert "-c" in cmd


def test_torch_protection_keeps_installed_packages_at_their_version(monkeypatch, tmp_path):
    """An installed package is never replaced, even when its version breaks the new pin."""
    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    monkeypatch.setattr("subprocess.run", fake_run)
    _fake_metadata(monkeypatch, ["transformers==5.2.0", "librosa==0.11.0"], installed={"transformers": "4.57.0"})

    download._install_with_torch_protection("chatterbox-tts>=0.1.2", constraints)

    assert not any(arg.startswith("transformers") for cmd in commands for arg in cmd)
    assert any(cmd[-1] == "librosa==0.11.0" for cmd in commands)


def test_torch_protection_removes_package_and_fails_when_a_sub_dependency_fails(monkeypatch, tmp_path, capsys):
    """A sub-dependency failing both attempts removes the package and returns a failed result."""
    import sys

    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        if cmd[-1] == "librosa==0.11.0":
            return SimpleNamespace(returncode=1, stdout="", stderr="no matching distribution")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    monkeypatch.setattr("subprocess.run", fake_run)
    _fake_metadata(monkeypatch, ["librosa==0.11.0", "omegaconf"])

    proc = download._install_with_torch_protection("chatterbox-tts>=0.1.2", constraints)

    assert proc.returncode != 0
    assert "librosa==0.11.0" in proc.stderr
    assert "omegaconf" not in proc.stderr
    assert commands[-1] == [sys.executable, "-m", "pip", "uninstall", "-y", "chatterbox-tts"]
    assert "Warning: could not install: librosa==0.11.0." in capsys.readouterr().err


def test_install_pip_dependencies_fails_when_a_sub_dependency_cannot_be_installed(monkeypatch, tmp_path, capsys):
    """The dependency is reported as failed, and the package is uninstalled so the next run retries."""
    import sys

    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        if "--upgrade" in cmd or cmd[-1] == "librosa==0.11.0":
            return SimpleNamespace(returncode=1, stdout="", stderr="Failed to build")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    monkeypatch.setattr(download, "_write_torch_constraints", lambda: constraints)
    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)
    _fake_metadata(monkeypatch, ["librosa==0.11.0"])

    ok = download.install_pip_dependencies(["chatterbox-tts>=0.1.2"])

    assert ok is False
    assert [sys.executable, "-m", "pip", "uninstall", "-y", "chatterbox-tts"] in commands
    err = capsys.readouterr().err
    assert "librosa==0.11.0" in err
    assert "Failed to install required dependencies: chatterbox-tts>=0.1.2" in err
    assert "Please install manually" in err


def _tree_env(monkeypatch, tree, installed=None, pip_fails=()):
    """Mock pip and metadata for a requirement tree; return the list of pip commands run.

    A successful install makes the package's metadata appear. A package in *pip_fails*
    fails both pip attempts but still leaves its metadata behind (a partial install).
    """
    import importlib.metadata

    present = set(installed or ())
    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        spec = cmd[-1]
        name = spec.split("=")[0].split(">")[0].split("<")[0]
        if name in pip_fails or name in tree:
            present.add(name)
        return SimpleNamespace(returncode=1 if name in pip_fails else 0, stdout="", stderr="")

    def fake_version(name):
        if name in present:
            return "1.0"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("importlib.metadata.requires", lambda name: tree.get(name, []))
    monkeypatch.setattr("importlib.metadata.version", fake_version)
    return commands


def _installed_names(commands):
    return [cmd[-1] for cmd in commands if "-c" in cmd or "--no-deps" in cmd]


def test_install_deps_recursive_walks_requirements_of_installed_package(monkeypatch, tmp_path):
    """An installed package whose own requirement is missing gets that requirement installed."""
    from hftool.core import download

    commands = _tree_env(monkeypatch, {"s3tokenizer": ["onnx"], "onnx": []}, installed={"s3tokenizer"})

    failed = download._install_deps_recursive(["s3tokenizer"], _constraints_file(tmp_path), frozenset())

    assert failed == []
    assert _installed_names(commands) == ["onnx"]


def test_install_deps_recursive_walks_children_of_partial_install(monkeypatch, tmp_path):
    """A package that fails to install but leaves metadata is failed, and its children are tried."""
    from hftool.core import download

    tree = {"gradio": ["nodeenv"], "nodeenv": []}
    commands = _tree_env(monkeypatch, tree, pip_fails={"gradio"})

    failed = download._install_deps_recursive(["gradio"], _constraints_file(tmp_path), frozenset())

    assert failed == ["gradio"]
    assert "nodeenv" in _installed_names(commands)


def test_install_deps_recursive_installs_chain_deeper_than_three_levels(monkeypatch, tmp_path):
    """A dependency chain of six packages is installed completely."""
    from hftool.core import download

    tree = {"pkg-a": ["pkg-b"], "pkg-b": ["pkg-c"], "pkg-c": ["pkg-d"], "pkg-d": ["pkg-e"],
            "pkg-e": ["pkg-f"], "pkg-f": []}
    _tree_env(monkeypatch, tree)
    import importlib.metadata

    failed = download._install_deps_recursive(["pkg-a"], _constraints_file(tmp_path), frozenset())

    assert failed == []
    assert all(importlib.metadata.version(n) for n in tree)


def test_install_deps_recursive_terminates_on_requirement_cycle(monkeypatch, tmp_path):
    """Packages that require each other are visited once each."""
    from hftool.core import download

    commands = _tree_env(monkeypatch, {"pkg-a": ["pkg-b"], "pkg-b": ["pkg-a"]})

    failed = download._install_deps_recursive(["pkg-a"], _constraints_file(tmp_path), frozenset())

    assert failed == []
    assert _installed_names(commands) == ["pkg-a", "pkg-b"]


def test_install_deps_recursive_reports_unvisited_specs_when_safety_cap_is_hit(monkeypatch, tmp_path):
    """Replaces the old max-rounds test: past the package cap, the unvisited spec is reported failed."""
    from hftool.core import download

    tree = {"pkg-a": ["pkg-b"], "pkg-b": ["pkg-c"], "pkg-c": []}
    _tree_env(monkeypatch, tree)

    failed = download._install_deps_recursive(
        ["pkg-a"], _constraints_file(tmp_path), frozenset(), max_packages=2
    )

    assert failed == ["pkg-c"]


def test_install_pip_dependencies_runs_fallback_after_break_system_packages_retry_fails(monkeypatch, tmp_path):
    """A build failure on the PEP 668 retry still triggers the fallback, with the flag on every command."""
    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        if "--upgrade" in cmd and "--break-system-packages" not in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="externally-managed-environment")
        if "--upgrade" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="Failed to build 'numpy'")
        if cmd[-1] == "librosa==0.11.0" and "--no-deps" not in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="conflict")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    monkeypatch.setattr(download, "_write_torch_constraints", lambda: constraints)
    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)
    _fake_metadata(monkeypatch, ["librosa==0.11.0", "omegaconf"])
    monkeypatch.setattr(
        "importlib.metadata.requires",
        lambda name: ["librosa==0.11.0", "omegaconf"] if name == "chatterbox-tts" else [],
    )

    ok = download.install_pip_dependencies(["chatterbox-tts>=0.1.2"])

    assert ok is True
    fallback = commands[2:]
    assert any("--no-deps" in cmd and cmd[-1] == "chatterbox-tts>=0.1.2" for cmd in fallback)
    assert len(fallback) >= 4
    assert all("--break-system-packages" in cmd for cmd in fallback)


def test_torch_protection_reports_installed_version_kept_outside_the_pin(monkeypatch, tmp_path, capsys):
    """An installed package outside the pin is reported once and never reinstalled."""
    from hftool.core import download

    commands = []

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    constraints = _constraints_file(tmp_path)
    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    _fake_metadata(monkeypatch, ["transformers==5.2.0"], installed={"transformers": "4.57.0"})

    download._install_with_torch_protection("chatterbox-tts>=0.1.2", constraints)

    err = capsys.readouterr().err
    assert err.count("Keeping installed transformers 4.57.0 (requested: transformers==5.2.0)") == 1
    assert len(commands) == 1
    assert not any("transformers" in arg for arg in commands[0])


def _fake_distributions(monkeypatch, dists, versions):
    """Mock installed distributions as ``(name, version)`` pairs; *versions* is what is imported."""
    import importlib.metadata

    monkeypatch.setattr(
        "importlib.metadata.distributions",
        lambda: [SimpleNamespace(metadata={"Name": name}, version=version) for name, version in dists],
    )

    def fake_version(name):
        from packaging.utils import canonicalize_name

        key = canonicalize_name(name)
        if key in versions:
            return versions[key]
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.version", fake_version)


def test_write_installed_constraints_pins_each_project_once_at_imported_version(monkeypatch):
    """Duplicate canonical names give one line with the imported version; nameless entries are skipped."""
    import os

    from hftool.core import download

    _fake_distributions(
        monkeypatch,
        [("Tomlkit", "0.13.0"), ("tomlkit", "0.14.0"), ("My_Pkg", "2.0"), (None, "1.0"), ("ghost", "1.0")],
        {"tomlkit": "0.14.0", "my-pkg": "2.0", "torch": "2.6.0"},
    )

    path = download._write_installed_constraints()
    try:
        lines = open(path).read().splitlines()
    finally:
        os.remove(path)

    assert lines == ["my-pkg==2.0", "tomlkit==0.14.0", "torch==2.6.0"]


def _constraints_seen(monkeypatch, commands_out, fail=lambda cmd: False):
    """Mock pip so every ``-c`` file is read at run time; return the contents seen per command."""
    seen = {}

    def fake_run(cmd, capture_output=True, text=True):
        commands_out.append(cmd)
        if "-c" in cmd:
            seen[tuple(cmd)] = open(cmd[cmd.index("-c") + 1]).read()
        failed = fail(cmd)
        return SimpleNamespace(returncode=1 if failed else 0, stdout="", stderr="conflict" if failed else "")

    monkeypatch.setattr("subprocess.run", fake_run)
    return seen


def test_torch_protection_pins_installed_packages_and_removes_the_file(monkeypatch, tmp_path):
    """Sub-dependency installs are constrained to all installed packages, new package included."""
    import os

    from hftool.core import download

    commands = []
    seen = _constraints_seen(monkeypatch, commands)
    _fake_distributions(
        monkeypatch,
        [("tomlkit", "0.14.0"), ("torch", "2.6.0"), ("chatterbox-tts", "0.1.2")],
        {"tomlkit": "0.14.0", "torch": "2.6.0", "chatterbox-tts": "0.1.2"},
    )
    monkeypatch.setattr("importlib.metadata.requires", lambda name: ["gradio==6.8.0"])
    torch_only = _constraints_file(tmp_path)

    download._install_with_torch_protection("chatterbox-tts>=0.1.2", torch_only)

    sub_cmd = next(cmd for cmd in commands if cmd[-1] == "gradio==6.8.0")
    path = sub_cmd[sub_cmd.index("-c") + 1]
    assert path != torch_only
    content = seen[tuple(sub_cmd)].splitlines()
    assert {"tomlkit==0.14.0", "torch==2.6.0", "chatterbox-tts==0.1.2"} <= set(content)
    assert not os.path.exists(path)


def test_torch_protection_retries_conflicting_sub_dependency_without_deps_and_keeps_installed(
    monkeypatch, tmp_path, capsys
):
    """A constrained install failing on an installed pin drops to --no-deps; installed children are kept."""
    from hftool.core import download

    commands = []
    _constraints_seen(monkeypatch, commands, fail=lambda cmd: "-c" in cmd and cmd[-1] == "gradio==6.8.0")
    present = {"tomlkit": "0.14.0"}
    _fake_distributions(monkeypatch, [("tomlkit", "0.14.0")], present)
    tree = {"chatterbox-tts": ["gradio==6.8.0"], "gradio": ["tomlkit<0.14.0"]}

    def fake_requires(name):
        return tree.get(name, [])

    monkeypatch.setattr("importlib.metadata.requires", fake_requires)
    original_run = __import__("subprocess").run  # the pip mock installed above

    def run_and_register(cmd, capture_output=True, text=True):
        proc = original_run(cmd, capture_output=capture_output, text=text)
        if "--no-deps" in cmd and cmd[-1] == "gradio==6.8.0":
            present["gradio"] = "6.8.0"
        return proc

    monkeypatch.setattr("subprocess.run", run_and_register)

    proc = download._install_with_torch_protection("chatterbox-tts>=0.1.2", _constraints_file(tmp_path))

    assert proc.returncode == 0
    assert any("--no-deps" in cmd and cmd[-1] == "gradio==6.8.0" for cmd in commands)
    assert not any(cmd[-1].startswith("tomlkit") for cmd in commands)
    assert "Keeping installed tomlkit 0.14.0 (requested: tomlkit<0.14.0)" in capsys.readouterr().err


def test_install_pip_dependencies_top_level_install_keeps_torch_only_constraints(monkeypatch, tmp_path):
    """The first ``pip install --upgrade`` uses the torch-only file, not the all-installed pins."""
    from hftool.core import download

    commands = []
    torch_only = _constraints_file(tmp_path)

    def fake_run(cmd, capture_output=True, text=True):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(download, "_write_torch_constraints", lambda: torch_only)
    monkeypatch.setattr(download, "check_dependency_satisfied", lambda dep: False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("subprocess.run", fake_run)

    assert download.install_pip_dependencies(["chatterbox-tts>=0.1.2"]) is True

    assert commands[0][commands[0].index("-c") + 1] == torch_only
    assert "--upgrade" in commands[0]


def _failing_download(calls):
    def fake_download(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("Failed to install required dependencies for hexgrad/Kokoro-82M: kokoro>=0.8.0")

    return fake_download


def _assert_clean_dependency_error(result):
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Error: Failed to install required dependencies" in result.stderr
    assert "Traceback" not in result.output + result.stderr


def test_download_command_model_path_reports_dependency_failure_without_traceback(monkeypatch):
    """`hftool download -m` exits 1 with a one-line error when the dependency install fails."""
    from click.testing import CliRunner

    from hftool.cli.commands.models import download_command

    calls = []
    monkeypatch.setattr("hftool.core.download.download_model_with_progress", _failing_download(calls))

    result = CliRunner().invoke(download_command, ["-t", "tts", "-m", "kokoro"], obj={})

    assert calls and calls[0]["pip_dependencies"] == ["kokoro>=0.8.0"]
    _assert_clean_dependency_error(result)


def test_download_command_default_model_path_reports_dependency_failure_without_traceback(monkeypatch):
    """`hftool download -t` exits 1 with a one-line error when the dependency install fails."""
    from click.testing import CliRunner

    from hftool.cli.commands.models import download_command

    calls = []
    monkeypatch.setattr("hftool.core.download.download_model_with_progress", _failing_download(calls))

    result = CliRunner().invoke(download_command, ["-t", "tts"], obj={})

    assert calls
    _assert_clean_dependency_error(result)
