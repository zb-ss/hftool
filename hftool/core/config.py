"""Configuration management for hftool.

Supports TOML config files with priority chain:
1. CLI arguments (highest priority)
2. Environment variables (HFTOOL_*)
3. Project config (./.hftool/config.toml)
4. User config (~/.hftool/config.toml)
5. Built-in defaults (lowest priority)
"""

import copy
import os
import re
from pathlib import Path
from typing import Any, Optional, Dict

# Try to use stdlib tomllib (Python 3.11+), fallback to tomli
try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib  # type: ignore
    except ImportError:
        tomllib = None  # type: ignore


_SAFE_NAME = re.compile(r'^[A-Za-z0-9_-]+$')


def get_config_dir() -> Path:
    """Return the hftool config directory.

    ``$HFTOOL_CONFIG`` when set and non-empty (inside Docker this is the
    mounted config directory), otherwise ``~/.hftool``.
    """
    env_dir = os.environ.get("HFTOOL_CONFIG")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".hftool"


def get_user_config_path() -> Path:
    """Return the path of the user config file."""
    return get_config_dir() / "config.toml"


def _apply_values(table, values: Dict[str, Any]) -> None:
    """Set each value in a TOML table; ``None`` removes the key."""
    for key, value in values.items():
        if value is None:
            if key in table:
                del table[key]
        else:
            table[key] = value


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def save_user_config(section: str, values: Dict[str, Any]) -> Path:
    """Persist values into one table of the user config file.

    Existing comments and unrelated keys are preserved. A value of ``None``
    removes the key. The write is atomic.

    Raises:
        ValueError: If the section or a key name is not ``[A-Za-z0-9_-]+``.
        HFToolError: If tomlkit is not installed.
    """
    if not _SAFE_NAME.match(section or ""):
        raise ValueError(f"Invalid config section name: {section!r}")
    for key in values:
        if not isinstance(key, str) or not _SAFE_NAME.match(key):
            raise ValueError(f"Invalid config key name: {key!r}")

    try:
        import tomlkit
    except ImportError as e:
        from hftool.utils.errors import HFToolError
        raise HFToolError(
            "tomlkit is required to save settings",
            suggestion="pip install tomlkit",
            original_error=e,
        ) from e

    path = get_user_config_path()
    # Parse errors propagate on purpose: never overwrite a file we cannot read.
    if path.exists():
        document = tomlkit.parse(path.read_text(encoding="utf-8"))
    else:
        document = tomlkit.document()

    if section not in document:
        document[section] = tomlkit.table()
    _apply_values(document[section], values)
    _write_atomic(path, tomlkit.dumps(document))
    Config.reset()
    return path


def get_runtime_setting(
    section: str, key: str, env_var: Optional[str] = None, user_only: bool = False
) -> Any:
    """Resolve a runtime setting: env > config ``[section]`` > catalog default.

    With ``user_only`` the project-level ``./.hftool/config.toml`` is ignored. Use it
    for security-sensitive settings (which Docker image to run, which files to skip
    as unsafe) that an untrusted working directory must not be able to change.
    """
    from hftool.core.models import get_catalog_runtime_config

    default = get_catalog_runtime_config(section).get(key)
    return Config.get().get_value(
        key,
        task=section,
        default=default,
        env_var=env_var or f"HFTOOL_{section.upper()}_{key.upper()}",
        user_only=user_only,
    )


class Config:
    """Configuration manager for hftool (singleton)."""
    
    _instance: Optional["Config"] = None
    
    # Security: Maximum config file size (1MB)
    MAX_CONFIG_SIZE = 1024 * 1024
    
    # Security: Environment variable name pattern (must start with HFTOOL_)
    ENV_VAR_PATTERN = re.compile(r'^HFTOOL_[A-Z0-9_]+$')
    
    def __init__(self):
        """Initialize configuration manager."""
        # The user-only copy is what security-sensitive settings read (no project overrides).
        self._config, self._user_only_config = {}, {}  # type: Dict[str, Any], Dict[str, Any]
        self._user_config_path: Optional[Path] = None
        self._project_config_path: Optional[Path] = None
        self._loaded = False
    
    @classmethod
    def get(cls) -> "Config":
        """Get the singleton Config instance.
        
        Returns:
            Config instance
        """
        if cls._instance is None:
            cls._instance = Config()
            cls._instance._load_config()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance (mainly for testing)."""
        cls._instance = None
    
    def _read_config_file(self, path: Path, kind: str) -> Optional[Dict[str, Any]]:
        """Parse a TOML config file; None when it is absent, too large or unreadable (warned, not fatal)."""
        import sys

        if not path.exists():
            return None
        try:
            # Security: Check file size before parsing (M-1)
            file_size = path.stat().st_size
            if file_size > self.MAX_CONFIG_SIZE:
                print(
                    f"Warning: Config file {path} is too large ({file_size} bytes, max {self.MAX_CONFIG_SIZE})",
                    file=sys.stderr
                )
                return None
            with open(path, "rb") as f:
                return tomllib.load(f)
        except Exception as e:
            # Log error but don't fail - config is optional
            print(f"Warning: Failed to load {kind} config from {path}: {e}", file=sys.stderr)
            return None

    def _load_config(self) -> None:
        """Load config from all sources (user + project)."""
        if self._loaded:
            return
        
        if tomllib is None:
            # Config files not supported - continue without them
            self._loaded = True
            return
        
        # Load user config first
        user_config = self._read_config_file(get_user_config_path(), "user")
        if user_config is not None:
            self._config = user_config
            self._user_only_config = copy.deepcopy(user_config)
            self._user_config_path = get_user_config_path()

        # Load project config (overrides user config)
        project_config_path = Path.cwd() / ".hftool" / "config.toml"
        project_config = self._read_config_file(project_config_path, "project")
        if project_config is not None:
            self._merge(project_config)
            self._project_config_path = project_config_path

        self._loaded = True
    
    def _merge(self, new_config: Dict[str, Any]) -> None:
        """Merge new config into existing config (new values override).
        
        Args:
            new_config: Configuration dict to merge
        """
        for key, value in new_config.items():
            if isinstance(value, dict) and key in self._config and isinstance(self._config[key], dict):
                # Merge nested dicts
                self._config[key] = {**self._config[key], **value}
            else:
                # Override value
                self._config[key] = value
    
    def get_value(
        self,
        key: str,
        task: Optional[str] = None,
        default: Any = None,
        env_var: Optional[str] = None,
        user_only: bool = False,
    ) -> Any:
        """Get config value with fallback chain.
        
        Priority order:
        1. Environment variable (if env_var specified)
        2. Task-specific config (if task specified)
        3. Defaults section in config
        4. Provided default value
        
        Args:
            key: Configuration key to look up
            task: Task name for task-specific config
            default: Default value if not found
            env_var: Environment variable name to check (auto-generated if None)
            user_only: Ignore the project config; read only the user config
        
        Returns:
            Configuration value
        """
        config = self._user_only_config if user_only else self._config
        # Check environment variable first
        if env_var is None:
            env_var = f"HFTOOL_{key.upper()}"
        
        # Security: Validate environment variable name (M-2)
        if not self.ENV_VAR_PATTERN.match(env_var):
            # Invalid env var name - skip and continue to next priority
            env_value = None
        else:
            env_value = os.environ.get(env_var)
        
        if env_value is not None:
            return self._parse_env_value(env_value)
        
        # Task-specific config, then the defaults section, then the provided default
        for section in (task, "defaults"):
            table = config.get(section) if section else None
            if isinstance(table, dict) and key in table:
                return table[key]
        return default
    
    def _parse_env_value(self, value: str) -> Any:
        """Parse environment variable value to appropriate type.
        
        Args:
            value: String value from environment
        
        Returns:
            Parsed value (bool, int, float, or str)
        """
        # Boolean
        if value.lower() in ("true", "yes", "1"):
            return True
        if value.lower() in ("false", "no", "0"):
            return False
        
        # Integer
        try:
            return int(value)
        except ValueError:
            pass
        
        # Float
        try:
            return float(value)
        except ValueError:
            pass
        
        # String
        return value
    
    def resolve_model_alias(self, alias: str) -> str:
        """Resolve a model alias to repo_id.
        
        Args:
            alias: Short name or alias for a model
        
        Returns:
            Resolved repo_id (or original alias if not found)
        """
        aliases = self._config.get("aliases", {})
        if not isinstance(aliases, dict):
            return alias
        
        return aliases.get(alias, alias)
    
    def get_path(self, key: str, default: Optional[str] = None) -> Optional[Path]:
        """Get a path from config and expand it.
        
        Args:
            key: Path key in config
            default: Default path if not found
        
        Returns:
            Expanded Path object or None
        
        Raises:
            ValueError: If resolved path is outside user's home directory
        """
        path_str = self.get_value(key, default=default)
        if path_str is None:
            return None
        
        # Expand user path
        resolved_path = Path(path_str).expanduser().resolve()
        
        # Security: Validate path is within safe boundaries (H-1)
        # Allow paths within home directory or /tmp
        home_dir = Path.home().resolve()
        tmp_dir = Path("/tmp").resolve()
        
        try:
            # Check if path is relative to home or /tmp
            is_in_home = resolved_path.is_relative_to(home_dir)
        except ValueError:
            is_in_home = False
        
        try:
            is_in_tmp = resolved_path.is_relative_to(tmp_dir)
        except ValueError:
            is_in_tmp = False
        
        if not (is_in_home or is_in_tmp):
            raise ValueError(
                f"Path '{path_str}' resolves to '{resolved_path}' which is outside "
                f"allowed directories (home: {home_dir}, /tmp: {tmp_dir})"
            )
        
        return resolved_path
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get the entire config dict.
        
        Returns:
            Complete configuration dictionary
        """
        return self._config.copy()

    def get_user_config(self) -> Dict[str, Any]:
        """Get the user-level config dict without project overrides."""
        return copy.deepcopy(self._user_only_config)
    
    def has_config_file(self) -> bool:
        """Check if any config file was loaded.
        
        Returns:
            True if a config file was loaded
        """
        return self._user_config_path is not None or self._project_config_path is not None
    
    def get_config_paths(self) -> Dict[str, Optional[Path]]:
        """Get paths to loaded config files.
        
        Returns:
            Dict with 'user' and 'project' keys containing Path objects or None
        """
        return {
            "user": self._user_config_path,
            "project": self._project_config_path,
        }
