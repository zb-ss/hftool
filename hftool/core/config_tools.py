"""Helpers behind ``hftool config``: the settings table, the config template and the effective-settings view.

``SETTING_SPECS`` lists every key the code reads from the config files. The commented template and the
effective-settings view are both generated from it, so neither can document a key nothing reads, and default
values come from the packaged catalog instead of being copied here.
"""

from __future__ import annotations

import datetime
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

from hftool.core.config import Config, _write_atomic, get_user_config_path
from hftool.utils.errors import HFToolError


@dataclass(frozen=True)
class SettingSpec:
    """One setting the code reads from a config file."""

    section: str
    key: str
    description: str
    user_only: bool = False
    default: Any = None  # Built-in default that lives at a call site (not in the catalog)
    example: Any = None  # Shown in the template when there is no default


def _specs(section: str, user_only: bool, *rows: Tuple[str, str]) -> Tuple[SettingSpec, ...]:
    return tuple(SettingSpec(section, key, description, user_only) for key, description in rows)


SETTING_SPECS: Tuple[SettingSpec, ...] = (
    SettingSpec("defaults", "device", "Device when --device is auto: auto, cuda, mps, cpu", default="auto"),
    SettingSpec("defaults", "dtype", "Data type: bfloat16, float16, float32", example="bfloat16"),
    SettingSpec("defaults", "models_dir", "Where models are stored", user_only=True, example="~/.hftool/models"),
    SettingSpec("defaults", "auto_download", "Download models without asking", user_only=True, example=True),
    SettingSpec(
        "defaults", "interactive", "true starts the wizard when hftool is run with no task", default=False
    ),
    SettingSpec("defaults", "gpu_safety_reserve_gb", "VRAM in GB kept free when choosing a GPU"),
    SettingSpec("defaults", "gpu_display_penalty_gb", "Penalty in GB for a GPU that drives a display"),
    SettingSpec(
        "docker", "image", "Full image reference; overrides the keys below", user_only=True,
        example="<registry>/<image>:<tag>",
    ),
    *_specs(
        "docker", True,
        ("image_source", "auto, local or registry"),
        ("registry_image", "Image name without tag"),
        ("registry_tag_template", "Tag of the published image; accepts {platform} and {version}"),
        ("local_image_template", "Tag of a local build; accepts {platform}"),
        ("stop_timeout_seconds", "Seconds a container gets to exit before it is killed"),
    ),
    *_specs(
        "hub", False,
        ("search_limit", "Results per Find search"),
        ("vram_overhead_factor", "Estimated VRAM is the weight size times this factor"),
        ("license_filters", "Licenses offered in the Find screen"),
    ),
    *_specs(
        "hub", True,
        ("ignore_patterns", "Files never downloaded for Hub models"),
        ("pickle_patterns", "Pickle files skipped or refused"),
    ),
    *_specs(
        "offload_memory", True,
        ("model_ram_factor", "RAM needed, as a multiple of the model files"),
        ("min_available_after_load_gb", "RAM in GB kept free"),
        ("max_swap_spill_gb", "Swap in GB allowed before a run is refused"),
    ),
    *_specs(
        "video_placement", True,
        ("shard_working_reserve_gb", "VRAM in GB kept free per GPU when sharding"),
        ("shard_min_budget_gb", "GPUs with a smaller budget in GB are skipped"),
        ("decode_min_tile_px", "Smallest VAE tile on decode retry"),
    ),
    *_specs(
        "download", False,
        ("progress_poll_seconds", "Progress refresh interval"),
        ("source_timeout_seconds", "Timeout for an environment's source archive"),
    ),
    *_specs("environment_runner", False, ("log_tail_lines", "Log lines kept for environment errors")),
    *_specs("custom_models", False, ("min_size_gb", "Smallest size in GB recorded for a Hub model")),
    *_specs("tui", False, ("input_extensions", "File types per input kind in the TUI picker")),
)

_GPU_CATALOG_KEYS = {
    "gpu_safety_reserve_gb": "safety_reserve_gb",
    "gpu_display_penalty_gb": "display_penalty_gb",
}
_TASK_ENV_KEYS = ("model", "device", "dtype")
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")

_TEMPLATE_HEADER = """\
# hftool user configuration
#
# Every setting below is commented out and shows its built-in default or an example.
# Remove the leading "# " from a setting line to change it.
# Priority, highest first: command-line options, HFTOOL_* environment variables,
# project config (./.hftool/config.toml), this file, built-in defaults.
# See the effective values with: hftool config show
"""

_TEMPLATE_FOOTER = """
# Per-task defaults: name a section after the full task name (see: hftool --list-tasks).
# model, device and dtype set that task's defaults; every other key is passed to the model.
[text-to-image]
# model = "<model name from: hftool models -t text-to-image>"
# num_inference_steps = 8

# Short names for models, used with -m.
[aliases]
# my-model = "<model name or Hub repo id>"
"""


def get_setting_default(spec: SettingSpec) -> Any:
    """Return the built-in or catalog default of a setting, or None when it has none."""
    if spec.default is not None:
        return spec.default
    from hftool.core.models import get_catalog_runtime_config

    if spec.section == "defaults":
        catalog_key = _GPU_CATALOG_KEYS.get(spec.key)
        if catalog_key is None:
            return None
        return get_catalog_runtime_config("gpu_selection").get(catalog_key)
    return get_catalog_runtime_config(spec.section).get(spec.key)


_TOML_NAMED_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}
# Quote, backslash and every character TOML forbids raw or a terminal may act on (C0, DEL, C1, line separators).
_TOML_ESCAPE_CHARS = re.compile('["\\\\\u0000-\u001f\u007f-\u009f\u2028\u2029]')


def _quote_toml_string(text: str) -> str:
    """Return ``text`` as a basic TOML string; control characters become \\uXXXX, other text stays as is."""

    def escape(match: "re.Match[str]") -> str:
        char = match.group()
        return _TOML_NAMED_ESCAPES.get(char) or f"\\u{ord(char):04x}"

    return '"' + _TOML_ESCAPE_CHARS.sub(escape, text) + '"'


def format_toml_key(key: str) -> str:
    """Return a TOML key, quoted when it is not a bare key."""
    return key if _BARE_KEY.match(key) else _quote_toml_string(key)


def format_toml_value(value: Any) -> str:
    """Return ``value`` as a TOML literal (bool before int, inline tables for dicts)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return _quote_toml_string(value)
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        items = ", ".join(f"{format_toml_key(str(k))} = {format_toml_value(v)}" for k, v in value.items())
        return "{ " + items + " }" if items else "{}"
    return _quote_toml_string(str(value))


def _spec_sections() -> List[str]:
    sections: List[str] = []
    for spec in SETTING_SPECS:
        if spec.section not in sections:
            sections.append(spec.section)
    return sections


def build_user_config_template() -> str:
    """Return the commented user config template, generated from ``SETTING_SPECS``."""
    lines = [_TEMPLATE_HEADER.rstrip("\n")]
    for section in _spec_sections():
        lines += ["", f"[{section}]"]
        for spec in (s for s in SETTING_SPECS if s.section == section):
            default = get_setting_default(spec)
            shown = default if default is not None else spec.example
            lines += [f"# {spec.description}", f"# {spec.key} = {format_toml_value(shown)}"]
    return "\n".join(lines) + "\n" + _TEMPLATE_FOOTER


def write_user_config_template(force: bool = False) -> Path:
    """Write the template to the user config path; refuse to overwrite unless ``force``."""
    path = get_user_config_path()
    if path.exists() and not force:
        raise HFToolError(
            "The user config file already exists",
            suggestion=f"Use --force to overwrite {path}, or edit it with: hftool config edit",
        )
    try:
        _write_atomic(path, build_user_config_template())
    except OSError as error:
        raise HFToolError(
            "Could not write the user config file",
            suggestion=f"Check the permissions of {path.parent}",
            original_error=error,
        ) from error
    Config.reset()
    return path


@dataclass(frozen=True)
class EffectiveSetting:
    """A resolved setting with the place its value came from."""

    section: str
    key: str
    value: Any
    source: str


def _find_spec(section: str, key: str) -> Optional[SettingSpec]:
    for spec in SETTING_SPECS:
        if spec.section == section and spec.key == key:
            return spec
    return None


def _is_user_only(section: str, key: str) -> bool:
    spec = _find_spec(section, key)
    if spec is not None:
        return spec.user_only
    section_specs = [s for s in SETTING_SPECS if s.section == section]
    return bool(section_specs) and all(s.user_only for s in section_specs)


def _env_var_name(section: str, key: str, spec_sections: List[str]) -> Optional[str]:
    if section == "defaults":
        name = f"HFTOOL_{key.upper()}"
    elif section in spec_sections:
        name = f"HFTOOL_{section.upper()}_{key.upper()}"
    elif section != "aliases" and key in _TASK_ENV_KEYS:
        name = f"HFTOOL_{key.upper()}"
    else:
        return None
    return name if Config.ENV_VAR_PATTERN.match(name) else None


def _section_table(source: Any, section: str) -> dict:
    table = source.get(section)
    return table if isinstance(table, dict) else {}


def _inherited_source(user: dict, merged: dict, user_only: bool, section: str, key: str) -> str:
    """Source of a value that is not in its own section: the ``[defaults]`` table, else the built-in default."""
    if section != "defaults":
        table = _section_table(user if user_only else merged, "defaults")
        if key in table:
            user_defaults = _section_table(user, "defaults")
            in_user = key in user_defaults and user_defaults[key] == table[key]
            return "user config [defaults]" if user_only or in_user else "project config [defaults]"
    return "default"


def _resolve_setting(
    config: Config, merged: dict, user: dict, section: str, key: str, spec_sections: List[str]
) -> Optional[EffectiveSetting]:
    spec = _find_spec(section, key)
    user_only = _is_user_only(section, key)
    table = _section_table(user if user_only else merged, section)
    env_name = _env_var_name(section, key, spec_sections)
    if env_name is not None:
        value = config.get_value(
            key,
            task=None if section == "defaults" else section,
            default=get_setting_default(spec) if spec is not None else None,
            env_var=env_name,
            user_only=user_only,
        )
    else:
        value = table.get(key)
    if value is None:
        return None
    if env_name is not None and env_name in os.environ:
        source = f"env {env_name}"
    elif key in table:
        same_in_user = key in _section_table(user, section) and _section_table(user, section)[key] == table[key]
        source = "user config" if user_only or same_in_user else "project config"
    else:
        source = _inherited_source(user, merged, user_only, section, key)
    return EffectiveSetting(section, key, value, source)


def get_effective_settings() -> List[EffectiveSetting]:
    """Resolve every known and configured setting: environment > project > user > default."""
    config = Config.get()
    merged = config.get_all_config()
    user = config.get_user_config()
    spec_sections = _spec_sections()
    rows: List[EffectiveSetting] = []

    def add(section: str, keys: List[str]) -> None:
        for key in keys:
            row = _resolve_setting(config, merged, user, section, key, spec_sections)
            if row is not None:
                rows.append(row)

    for section in spec_sections:
        keys = [s.key for s in SETTING_SPECS if s.section == section]
        keys += [k for k in _section_table(merged, section) if k not in keys]
        add(section, keys)
    for section, table in merged.items():
        if section not in spec_sections and isinstance(table, dict):
            add(section, list(table))
    return rows


def get_config_file_states() -> List[Tuple[str, Path, str]]:
    """Return (kind, path, state) for the user and project config files."""
    loaded = Config.get().get_config_paths()
    candidates = (
        ("user", get_user_config_path()),
        ("project", Path.cwd() / ".hftool" / "config.toml"),
    )
    states: List[Tuple[str, Path, str]] = []
    for kind, path in candidates:
        if loaded.get(kind) is not None:
            state = "loaded"
        elif not path.exists():
            state = "not found"
        else:
            state = "found but could not be read"
        states.append((kind, path, state))
    return states


def format_effective_config() -> str:
    """Return the effective configuration as TOML with a source comment per setting."""
    lines = [
        "# hftool effective configuration",
        "# Priority, highest first: command-line options, HFTOOL_* environment variables, "
        "project config, user config, defaults.",
        "# Command-line options apply to one run and are not shown here.",
        "#",
    ]
    for kind, path, state in get_config_file_states():
        lines.append(f"# {kind.capitalize()} config: {path} ({state})")
    current: Optional[str] = None
    for row in get_effective_settings():
        if row.section != current:
            current = row.section
            lines += ["", f"[{format_toml_key(row.section)}]"]
        lines.append(f"{format_toml_key(row.key)} = {format_toml_value(row.value)}  # {row.source}")
    return "\n".join(lines) + "\n"
