"""``hftool config`` - create, show and edit the hftool configuration file."""

from __future__ import annotations

import functools
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable

import click

from hftool.utils.errors import HFToolError


def _handle_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    """Show an HFToolError the way the rest of the CLI does and exit with status 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except HFToolError as error:
            error.display()
            raise SystemExit(1)

    return wrapper


def _find_editor(path: Path) -> str:
    """Return the editor command from $VISUAL, else $EDITOR."""
    for name in ("VISUAL", "EDITOR"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    raise HFToolError(
        "No editor is set",
        suggestion=f"Set $VISUAL or $EDITOR (for example: export EDITOR=nano), or open the file yourself: {path}",
    )


def _launch_editor(editor: str, path: Path) -> None:
    """Run the editor on the file without a shell and check its exit status."""
    try:
        code = subprocess.call([*shlex.split(editor), str(path)])
    except (OSError, ValueError) as error:
        raise HFToolError(
            f"Could not start the editor: {editor}",
            suggestion="Check the value of $VISUAL or $EDITOR",
            original_error=error,
        )
    if code != 0:
        raise HFToolError(f"The editor exited with status {code}")


def _check_saved_config(path: Path) -> None:
    """Fail when the saved file is not valid TOML, because hftool ignores such a file."""
    from hftool.core.config import tomllib

    if tomllib is None:
        return
    try:
        with open(path, "rb") as handle:
            tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        raise HFToolError(
            "The user config is not valid TOML",
            suggestion=f"{error}. hftool ignores the file until it is fixed: hftool config edit",
        ) from error
    except (OSError, UnicodeDecodeError) as error:
        raise HFToolError(
            f"The user config could not be read: {path}",
            suggestion=f"{error}. hftool ignores the file until it is a readable UTF-8 TOML file: hftool config edit",
        ) from error


@click.group("config")
def config_command() -> None:
    """Create, show and edit the hftool configuration file."""


@config_command.command("init")
@click.option("--force", "-f", is_flag=True, help="Overwrite an existing config file")
@_handle_errors
def config_init_command(force: bool) -> None:
    """Write a commented template to the user config file."""
    from hftool.core.config_tools import write_user_config_template

    path = write_user_config_template(force=force)
    click.echo(f"Created {path}")
    click.echo("Edit it with: hftool config edit")


@config_command.command("show")
@_handle_errors
def config_show_command() -> None:
    """Show the effective settings, where each comes from and which config files were loaded."""
    from hftool.core.config_tools import format_effective_config

    click.echo(format_effective_config())


@config_command.command("edit")
@_handle_errors
def config_edit_command() -> None:
    """Open the user config in $VISUAL or $EDITOR (created from the template if missing)."""
    from hftool.core.config import get_user_config_path
    from hftool.core.config_tools import write_user_config_template

    path = get_user_config_path()
    if not path.exists():
        write_user_config_template()
        click.echo(f"Created {path}")
    _launch_editor(_find_editor(path), path)
    _check_saved_config(path)
    click.echo(f"Saved {path}")
