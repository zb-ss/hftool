"""Coverage for catalog runtime sections and isolated environment specs."""

from pathlib import Path

import pytest

from hftool.core.models import (
    CatalogError,
    get_catalog_runtime_config,
    get_environment_spec,
    read_model_catalog,
)

_BASE = """
[catalog]
version = 1

{runtime}

[tasks."text-to-speech".models."demo"]
repo_id = "org/demo"
name = "Demo"
model_type = "custom"
size_gb = 1.0
description = "demo"
{model_extra}
"""

_ENV = """
[runtime.environments."demo-env"]
description = "Demo environment"
requirements = ["transformers==4.46.3"]
{env_extra}
"""


def _write(tmp_path: Path, runtime: str = "", model_extra: str = "") -> Path:
    path = tmp_path / "catalog.toml"
    path.write_text(_BASE.format(runtime=runtime, model_extra=model_extra), encoding="utf-8")
    return path


def test_packaged_catalog_exposes_runtime_sections():
    docker = get_catalog_runtime_config("docker")
    assert docker["registry_tag_template"] == "{platform}"
    assert docker["local_image_template"] == "hftool:{platform}"
    assert docker["image_source"] == "auto"
    assert docker["registry_image"]

    hub = get_catalog_runtime_config("hub")
    assert hub["search_limit"] == 30
    assert hub["vram_overhead_factor"] == 1.2
    assert "apache-2.0" in hub["license_filters"]

    download = get_catalog_runtime_config("download")
    assert download["progress_poll_seconds"] == 1.0
    assert download["source_timeout_seconds"] == 120

    assert get_catalog_runtime_config("environment_runner")["log_tail_lines"] == 20
    assert get_catalog_runtime_config("custom_models")["min_size_gb"] == 0.1

    assert get_catalog_runtime_config("vision_language")["default_prompt"]
    extensions = get_catalog_runtime_config("tui")["input_extensions"]
    assert {"image", "audio", "video"} <= set(extensions)
    assert ".png" in extensions["image"]


def test_environment_and_model_parse(tmp_path):
    runtime = _ENV.format(
        env_extra='torch_requirements = ["torch"]\n'
        'pip_index_url = "https://example.com/simple"\n'
        'source_url = "https://example.com/src.zip"\n'
        'source_subdir = "pkg/sub"'
    )
    catalog = read_model_catalog(_write(tmp_path, runtime, 'environment = "demo-env"'))
    spec = catalog.environments["demo-env"]
    assert spec.requirements == ["transformers==4.46.3"]
    assert spec.torch_requirements == ["torch"]
    assert spec.source_subdir == "pkg/sub"
    assert catalog.models["text-to-speech"]["demo"].environment == "demo-env"


def test_get_environment_spec_unknown_name():
    with pytest.raises(ValueError):
        get_environment_spec("does-not-exist")


def test_unknown_environment_rejected(tmp_path):
    with pytest.raises(CatalogError, match="unknown environment"):
        read_model_catalog(_write(tmp_path, "", 'environment = "missing"'))


def test_http_source_url_rejected(tmp_path):
    runtime = _ENV.format(env_extra='source_url = "http://example.com/src.zip"')
    with pytest.raises(CatalogError, match="https://"):
        read_model_catalog(_write(tmp_path, runtime))


def test_empty_requirements_rejected(tmp_path):
    runtime = _ENV.replace('["transformers==4.46.3"]', "[]").format(env_extra="")
    with pytest.raises(CatalogError, match="requirements"):
        read_model_catalog(_write(tmp_path, runtime))


def test_environment_with_dependencies_rejected(tmp_path):
    model_extra = 'environment = "demo-env"\ndependencies = ["foo"]'
    with pytest.raises(CatalogError, match="environment's requirements"):
        read_model_catalog(_write(tmp_path, _ENV.format(env_extra=""), model_extra))


@pytest.mark.parametrize("subdir", ["../x", "/abs"])
def test_bad_source_subdir_rejected(tmp_path, subdir):
    runtime = _ENV.format(env_extra=f'source_subdir = "{subdir}"')
    with pytest.raises(CatalogError, match="source_subdir"):
        read_model_catalog(_write(tmp_path, runtime))
