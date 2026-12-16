"""TUI command — launch the interactive terminal user interface.

By default, the TUI runs inside Docker for deterministic dependencies
(correct PyTorch/ROCm version, textual, etc.). Use --native to bypass Docker.
"""

import os
import sys

import click


@click.command("tui")
@click.option("--native", is_flag=True, help="Run TUI natively (skip Docker, requires local dependencies)")
@click.option("--gpu", "-g", default=None, envvar="HFTOOL_GPU",
              help="GPU(s) to use: 'auto', 'all', '0', '1', '0,1'")
@click.pass_context
def tui_command(ctx: click.Context, native: bool, gpu: str | None):
    """Launch interactive TUI (Terminal User Interface).

    Runs natively on Apple Silicon and inside Docker by default elsewhere.
    On Apple Silicon, install the local TUI dependencies first.

    \b
    Examples:
      hftool tui                       # Launch TUI (native on Apple Silicon)
      hftool tui --native              # Launch TUI natively (dev mode)
      hftool tui --gpu 1               # Use specific GPU
    """
    # If already inside Docker, launch TUI directly
    if os.environ.get("HFTOOL_IN_DOCKER"):
        _run_native_tui()
        return

    # Native mode — bypass Docker
    if native:
        _run_native_tui()
        return

    # Default: route through Docker
    _run_docker_tui(gpu, input_literal=bool(ctx.obj and ctx.obj.get("input_literal")))


def _run_native_tui():
    """Launch TUI directly in current environment."""
    try:
        from hftool.tui.app import HFToolApp
    except ImportError:
        click.echo("Error: Textual is required for the TUI.", err=True)
        click.echo("Install with: pip install textual", err=True)
        sys.exit(1)
    app = HFToolApp()
    app.run()
    raise SystemExit(app.return_code or 0)


def _docker_tui_loop(hw, gpu: str | None, gpu_indices, auto_gpu: bool, input_literal: bool = False) -> None:
    """Run the in-container TUI; an image-update request refreshes the image and restarts it."""
    from hftool.utils.docker import IMAGE_UPDATE_EXIT_CODE, detect_hardware, run_in_docker, update_image

    extra_env = {"HFTOOL_LAUNCHER_FEATURES": "image-update"}
    if input_literal:
        # Overrides a forwarded host value: the group-level flag always wins
        extra_env["HFTOOL_INPUT_LITERAL"] = "1"

    while True:
        exit_code, _ = run_in_docker(
            ["tui", "--native"],
            hw,
            gpu_indices=gpu_indices,
            tty=True,
            multi_gpu=bool(gpu) and (gpu.strip().lower() == "all" or "," in gpu),
            auto_placement=auto_gpu,
            extra_env=extra_env,
        )
        if exit_code != IMAGE_UPDATE_EXIT_CODE:
            raise SystemExit(exit_code)

        # The TUI asked for an image update: it has no Docker access, so do it here.
        click.echo("Updating the hftool Docker image...")
        if not update_image(hw):
            click.echo("Image update failed; restarting with the current image.", err=True)
        hw = detect_hardware()


def _run_docker_tui(gpu: str | None, input_literal: bool = False):
    """Launch TUI inside Docker container."""
    from hftool.utils.docker import (
        detect_hardware, GPUPlatform,
        parse_gpu_arg,
    )

    hw = detect_hardware()

    if hw.platform == GPUPlatform.MPS:
        click.echo("Note: Docker GPU passthrough is not supported on Apple Silicon.", err=True)
        click.echo("Launching TUI natively instead...", err=True)
        click.echo("")
        _run_native_tui()
        return

    if not hw.docker_available:
        click.echo("Error: Docker is not installed or not running.", err=True)
        click.echo("")
        click.echo("Options:", err=True)
        click.echo("  1. Install Docker: https://docs.docker.com/get-docker/", err=True)
        click.echo("  2. Run natively:   hftool tui --native", err=True)
        sys.exit(1)

    # Parse GPU selection
    gpu_indices = None
    auto_gpu = not gpu or gpu.strip().lower() == "auto"
    if not auto_gpu:
        gpu_indices = parse_gpu_arg(gpu, hw.platform)
    # With no explicit --gpu, expose every discrete card to the TUI. Each task then
    # uses live free VRAM and its catalog minimum to choose one GPU (the non-display
    # card first), and shards or offloads to system RAM only when the model needs it.

    # Launch TUI inside Docker — pass "tui --native" so the container
    # doesn't try to nest another Docker layer
    # The TUI is a full-screen Textual app — it always needs a pseudo-TTY.
    _docker_tui_loop(hw, gpu, gpu_indices, auto_gpu, input_literal)
