"""``hftool env`` - inspect and remove isolated runtime environments."""

from __future__ import annotations

import click

from hftool.cli.helpers import format_size


@click.group("env")
def env_command() -> None:
    """Manage isolated runtime environments for models with conflicting dependencies."""


@env_command.command("list")
def env_list_command() -> None:
    """List environments with size, fingerprint and state (ready, stale, incomplete, unknown)."""
    from hftool.core.environments import get_envs_dir, list_environments

    entries = list_environments()
    if not entries:
        click.echo(f"No environments in {get_envs_dir()}")
        return
    total = 0
    for entry in entries:
        total += entry["size_bytes"]
        click.echo(
            f"{entry['name']:<24} {entry['fingerprint']:<14} "
            f"{format_size(entry['size_bytes']):>10}  {entry['state']}"
        )
    click.echo(f"Total: {format_size(total)}")


@env_command.command("remove")
@click.argument("name")
@click.option(
    "--stale", "only_stale", is_flag=True,
    help="Only remove stale or incomplete directories (never ready or unknown ones)",
)
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
def env_remove_command(name: str, only_stale: bool, yes: bool) -> None:
    """Remove the environment NAME (it is rebuilt on next use)."""
    from hftool.core.environments import is_stale_entry, list_environments, remove_environment

    targets = [
        e for e in list_environments()
        if e["name"] == name and (not only_stale or is_stale_entry(e))
    ]
    if not targets:
        click.echo(f"No matching environment named '{name}'.")
        return
    size = sum(e["size_bytes"] for e in targets)
    click.echo(f"This will delete {len(targets)} director{'y' if len(targets) == 1 else 'ies'} ({format_size(size)})")
    if not yes and not click.confirm("Are you sure?"):
        click.echo("Cancelled.")
        return
    for path in remove_environment(name, only_stale=only_stale):
        click.echo(f"Deleted: {path}")
