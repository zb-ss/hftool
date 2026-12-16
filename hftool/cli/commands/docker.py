"""Docker commands — status, setup, build, run, cleanup."""

import os
import sys
from typing import Optional

import click

from hftool.cli.helpers import get_console


# =============================================================================
# DOCKER COMMAND GROUP
# =============================================================================

@click.group("docker", invoke_without_command=True, context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True,
))
@click.pass_context
def docker_command(ctx: click.Context):
    """Manage Docker-based execution for isolated GPU environments.

    Docker mode provides:
    - Pre-configured ROCm 10.2 or CUDA environment
    - All dependencies pre-installed (no pip conflicts)
    - Isolated from system libraries (safe for gaming systems)

    \b
    Examples:
      hftool docker status          # Check Docker setup
      hftool docker setup           # Interactive setup wizard
      hftool docker run -- -t t2i -i "A cat" -o cat.png
    """
    if ctx.invoked_subcommand is None:
        # Show status by default
        ctx.invoke(docker_status)


def _print_image_status(console, hw) -> None:
    """Print the recommended image, where it comes from and whether it is present."""
    from hftool.utils.docker import resolve_image

    choice = resolve_image(hw.platform)
    console.print(f"  Recommended Image: {hw.recommended_image}")
    console.print(f"  Image Source: {choice.source} ({choice.name})")
    missing_hint = "hftool docker build" if choice.source == "local" else "hftool docker pull"
    console.print(f"  Image Available: {'Yes' if hw.image_available else f'No (run: {missing_hint})'}")


@docker_command.command("status")
def docker_status():
    """Show Docker and hardware status."""
    from hftool.utils.docker import detect_hardware, get_docker_preference

    console = get_console()
    hw = detect_hardware()
    pref = get_docker_preference()

    console.print("\n[bold]Hardware Detection[/bold]")
    console.print(f"  Platform: {hw.platform.value.upper()}")
    if hw.gpu_name:
        console.print(f"  GPU: {hw.gpu_name}")
    console.print(f"  GPU Available: {'Yes' if hw.gpu_available else 'No'}")

    console.print("\n[bold]Docker Status[/bold]")
    console.print(f"  Docker Installed: {'Yes' if hw.docker_available else 'No'}")
    console.print(f"  Docker Compose: {'Yes' if hw.docker_compose_available else 'No'}")

    if hw.docker_available and hw.recommended_image:
        _print_image_status(console, hw)

    console.print("\n[bold]Mode Preference[/bold]")
    if pref:
        console.print(f"  Current: {pref}")
    else:
        console.print("  Current: Not set (run: hftool docker setup)")

    if hw.platform.value == "mps":
        console.print("\n[yellow]Note:[/yellow] Apple Silicon works best with native installation.")
        console.print("Docker GPU passthrough is not well supported on macOS.")


def _prepare_image(console, hw) -> None:
    """Fetch or build the image if needed, the same way run_in_docker does."""
    from hftool.utils.docker import build_image, pull_image, resolve_image

    image_choice = resolve_image(hw.platform)
    if hw.image_available:
        console.print(f"\nImage {hw.recommended_image} is ready!")
    elif image_choice.source == "local":
        console.print(f"\nBuilding {hw.recommended_image}...")
        console.print("This may take 10-15 minutes on first run.\n")

        if build_image(hw.platform):
            console.print(f"\n[green]Successfully built {hw.recommended_image}[/green]")
        else:
            console.print("\n[red]Failed to build image.[/red]")
            console.print("Try building manually:")
            console.print("  cd <hftool-repo>")
            console.print(f"  docker build -f docker/Dockerfile.{hw.platform.value} -t {hw.recommended_image} .")
    else:
        console.print(f"\nPulling {image_choice.name} (large download, first run only)...\n")
        if pull_image(image_choice.name):
            console.print(f"\n[green]Pulled {image_choice.name}[/green]")
        else:
            console.print(f"\n[red]Failed to pull {image_choice.name}.[/red]")
            console.print("Check the network and try again: hftool docker pull")


@docker_command.command("setup")
@click.option("--mode", type=click.Choice(["docker", "native"]), help="Set mode without wizard")
def docker_setup(mode: Optional[str]):
    """Interactive setup wizard for Docker mode.

    Detects your hardware and helps configure the optimal execution environment.
    """
    from hftool.utils.docker import (
        detect_hardware, set_docker_preference, GPUPlatform
    )

    console = get_console()
    hw = detect_hardware()

    if mode:
        # Direct mode setting
        set_docker_preference(mode)
        console.print(f"Mode set to: [bold]{mode}[/bold]")
        return

    console.print("\n[bold cyan]hftool Setup Wizard[/bold cyan]\n")

    # Hardware detection
    console.print("[bold]Detecting hardware...[/bold]")
    if hw.gpu_available:
        console.print(f"  Found: [green]{hw.gpu_name}[/green] ({hw.platform.value.upper()})")
    else:
        console.print("  [yellow]No GPU detected - will use CPU[/yellow]")

    # Docker check
    if not hw.docker_available:
        console.print("\n[yellow]Docker is not installed.[/yellow]")
        console.print("For the easiest experience, install Docker:")
        console.print("  https://docs.docker.com/get-docker/")
        console.print("\nAlternatively, use native mode (manual dependency management).")

        if click.confirm("\nContinue with native mode?", default=True):
            set_docker_preference("native")
            console.print("\nMode set to: [bold]native[/bold]")
            _show_native_install_instructions(hw)
        return

    # MPS special case
    if hw.platform == GPUPlatform.MPS:
        console.print("\n[yellow]Note:[/yellow] Apple Silicon (MPS) works best with native installation.")
        console.print("Docker GPU passthrough is limited on macOS.")
        set_docker_preference("native")
        console.print("\nMode set to: [bold]native[/bold]")
        _show_native_install_instructions(hw)
        return

    # Offer choices
    console.print("\n[bold]Choose execution mode:[/bold]\n")

    console.print("  [1] [green]Docker (Recommended)[/green]")
    console.print("      - All dependencies pre-configured")
    console.print("      - ROCm 10.2 isolated from system")
    console.print("      - Won't affect gaming/other apps")
    console.print(f"      - Image size: ~15GB for {hw.platform.value}")
    console.print("")
    console.print("  [2] Native")
    console.print("      - Uses system Python environment")
    console.print("      - Manual dependency management")
    console.print("      - May conflict with other packages")
    console.print("")

    choice = click.prompt("Select", type=click.Choice(["1", "2"]), default="1")

    if choice == "1":
        set_docker_preference("docker")
        console.print("\nMode set to: [bold]docker[/bold]")

        _prepare_image(console, hw)

        console.print("\n[bold]You're all set![/bold]")
        console.print("Run hftool in the container with:")
        console.print("  hftool docker run -- <hftool arguments>")
        console.print("  hftool tui")
        console.print("\nExample:")
        console.print('  hftool docker run -- -t t2i -i "A sunset over mountains" -o sunset.png')
        console.print("\nA plain hftool -t ... command still runs natively on this machine.")
    else:
        set_docker_preference("native")
        console.print("\nMode set to: [bold]native[/bold]")
        _show_native_install_instructions(hw)


_PIP_TORCH = "  pip install torch torchvision torchaudio"


def _show_native_install_instructions(hw):
    """Show platform-specific native installation instructions."""
    from hftool.utils.docker import GPUPlatform

    console = get_console()
    console.print("\n[bold]Native Installation Instructions:[/bold]\n")

    if hw.platform == GPUPlatform.ROCM:
        console.print("For AMD ROCm:")
        console.print("  pip install hftool[all]")
        console.print("  pip uninstall torch torchvision torchaudio -y")
        console.print(f"{_PIP_TORCH} --index-url https://download.pytorch.org/whl/rocm10.0")
        console.print("\nNote: System ROCm 7.1+ requires building PyTorch from source or using Docker.")

    elif hw.platform == GPUPlatform.CUDA:
        console.print("For NVIDIA CUDA:")
        console.print("  pip install hftool[all]")
        console.print("  pip install torch torchvision torchaudio")

    elif hw.platform == GPUPlatform.MPS:
        console.print("For Apple Silicon (MPS):")
        console.print("  pip install hftool[all]")
        console.print("  pip install torch torchvision torchaudio")

    else:
        console.print("For CPU-only:")
        console.print("  pip install hftool[all]")
        console.print(f"{_PIP_TORCH} --index-url https://download.pytorch.org/whl/cpu")


def _build_platform(console, platform: Optional[str]):
    """The platform to build for: the one asked for, else the detected one (MPS builds the CPU image)."""
    from hftool.utils.docker import GPUPlatform, detect_hardware

    if platform:
        return GPUPlatform(platform)
    target_platform = detect_hardware().platform
    if target_platform == GPUPlatform.MPS:
        console.print("[yellow]MPS platform doesn't use Docker. Building CPU image instead.[/yellow]")
        return GPUPlatform.CPU
    return target_platform


@docker_command.command("build")
@click.option("--platform", "-p", type=click.Choice(["rocm", "cuda", "cpu"]), help="Platform to build")
@click.option("--force", "-f", is_flag=True, help="Force rebuild even if image exists")
@click.option("--no-cache", is_flag=True, help="Disable Docker cache (rebuilds from scratch)")
def docker_build(platform: Optional[str], force: bool, no_cache: bool):
    """Build the hftool Docker image for your platform."""
    from hftool.utils.docker import build_image, check_image_available

    console = get_console()
    target_platform = _build_platform(console, platform)
    from hftool.utils.docker import get_local_image_name

    image_name = get_local_image_name(target_platform)

    # Check if already exists
    if not force and check_image_available(image_name):
        console.print(f"Image {image_name} already exists.")
        if not click.confirm("Rebuild?"):
            return

    console.print(f"Building {image_name}...")
    if no_cache:
        console.print("[yellow]Building without cache (this will take longer)[/yellow]")
    console.print("This may take 10-15 minutes.\n")

    if build_image(target_platform, no_cache=no_cache):
        console.print(f"\n[green]Successfully built {image_name}[/green]")
    else:
        console.print(f"\n[red]Failed to build {image_name}[/red]")
        console.print("\nMake sure you're in the hftool source directory with docker/ folder.")
        raise SystemExit(1)


@docker_command.command("pull")
@click.option(
    "--platform", "-p", type=click.Choice(["rocm", "cuda", "cpu"]), help="Platform to pull (default: detected)"
)
def docker_pull(platform: Optional[str]):
    """Pull the published hftool Docker image (no local build needed)."""
    from hftool.utils.docker import (
        GPUPlatform, ImageChoice, detect_hardware, get_registry_image_name, is_platform_published, pull_image,
        resolve_image,
    )

    console = get_console()
    target_platform = GPUPlatform(platform) if platform else detect_hardware().platform
    if target_platform == GPUPlatform.MPS:
        target_platform = GPUPlatform.CPU
    choice = resolve_image(target_platform)
    if choice.source != "override" and not is_platform_published(target_platform):
        console.print(f"[red]No published image for platform '{target_platform.value}'.[/red]")
        console.print("Build it locally with: hftool docker build")
        raise SystemExit(1)
    if choice.source == "local":
        choice = ImageChoice(get_registry_image_name(target_platform), "registry")

    console.print(f"Pulling {choice.name}...")
    if pull_image(choice.name):
        console.print(f"[green]Pulled {choice.name}[/green]")
    else:
        console.print(f"[red]Failed to pull {choice.name}[/red]")
        raise SystemExit(1)


@docker_command.command("update")
def docker_update():
    """Refresh the Docker image (pull the published one, or rebuild a local one)."""
    from hftool.utils.docker import detect_hardware, resolve_image, update_image

    console = get_console()
    hw = detect_hardware()
    choice = resolve_image(hw.platform)
    console.print(f"Updating {choice.name} (source: {choice.source})...")
    if update_image(hw):
        console.print(f"[green]Updated {choice.name} ({choice.source})[/green]")
    else:
        console.print(f"[red]Failed to update {choice.name}[/red]")
        raise SystemExit(1)


def _list_leftover_containers(console) -> list:
    """The running launcher containers; exits with an error when Docker cannot be queried."""
    from hftool.utils.docker_launch import list_launcher_containers

    try:
        return list_launcher_containers()
    except (OSError, RuntimeError) as error:
        console.print(f"[red]Could not list Docker containers: {error}[/red]")
        raise SystemExit(1)


@docker_command.command("cleanup")
@click.option("--yes", "-y", is_flag=True, help="Stop the containers without asking")
def docker_cleanup(yes: bool):
    """Stop hftool containers that are still running (for example after a killed launcher).

    Lists the running containers that hftool started (label hftool.launcher=1) and stops them,
    which frees the GPUs they hold. Asks first unless --yes is given.
    """
    from hftool.utils.docker_launch import stop_containers

    console = get_console()
    containers = _list_leftover_containers(console)
    if not containers:
        console.print("No running hftool containers found.")
        return
    for name, image, status in containers:
        console.print(f"  {name}  {image}  {status}")
    if not yes and not click.confirm(f"Stop {len(containers)} container(s)?", default=False):
        console.print("Nothing stopped.")
        return
    if not stop_containers([name for name, _, _ in containers]):
        console.print("[red]Docker could not stop every container.[/red]")
        raise SystemExit(1)
    console.print(f"[green]Stopped {len(containers)} container(s).[/green]")


@docker_command.command("run", context_settings=dict(
    ignore_unknown_options=True,
))
@click.option("--gpu", "-g", default=None, envvar="HFTOOL_GPU",
              help="GPU(s) to use: 'auto', 'all', '0', '1', '0,1' (passed to container)")
@click.argument("hftool_args", nargs=-1, required=False)
@click.pass_context
def docker_run(ctx: click.Context, gpu: Optional[str], hftool_args: tuple):
    """Run hftool command inside Docker container.

    Pass hftool arguments after the run command (use -- to separate if needed).
    Uses device passthrough to pass only selected GPU(s) to the container.

    \b
    Examples:
      hftool docker run -t t2i -i "A cat" -o cat.png
      hftool docker run --gpu 1 -- -t t2v -i "A cat" -o cat.mp4
      hftool docker run --gpu auto -- -t t2i -i "A cat" -o cat.png
      hftool docker run --help
    """
    import subprocess
    import platform
    from hftool.utils.docker import (
        detect_hardware, run_in_docker, GPUPlatform,
        parse_gpu_arg, interactive_gpu_select, list_amd_gpus, plan_amd_gpus
    )

    hw = detect_hardware()

    if not hw.docker_available:
        click.echo("Error: Docker is not installed.", err=True)
        raise SystemExit(1)

    # Combine explicit args, context args, and any args after `--` (which the
    # top-level group strips out of sys.argv into ctx.obj["extra_args"] before
    # Click parses). Resolve this before GPU selection so auto mode can account
    # for the selected catalog model's minimum VRAM.
    extra_args = list(ctx.obj.get("extra_args", ())) if ctx.obj else []
    args = list(hftool_args) + list(ctx.args) + extra_args
    if not args:
        args = ["--help"]

    from hftool.utils.docker import get_required_vram_from_args

    required_vram_gb = get_required_vram_from_args(args)

    # Parse GPU selection. An explicit list of several GPUs means "shard across them".
    gpu_indices = None
    use_auto_plan = False
    multi_gpu = bool(gpu) and (gpu.strip().lower() == "all" or "," in gpu)
    if gpu and gpu.strip().lower() == "auto" and hw.platform == GPUPlatform.ROCM:
        use_auto_plan = True
    elif gpu:
        # Explicit GPU specified via --gpu (or HFTOOL_GPU env var)
        gpu_indices = parse_gpu_arg(gpu, hw.platform, required_vram_gb)
    elif hw.platform == GPUPlatform.ROCM:
        gpus = list_amd_gpus()
        if sys.stdin.isatty() and len(gpus) > 1:
            # Interactive terminal with multiple AMD GPUs: offer a picker
            gpu_indices = interactive_gpu_select(hw.platform)
            if gpu_indices is None:
                # User cancelled
                raise SystemExit(0)
        elif len(gpus) == 1:
            # Single GPU - use it
            gpu_indices = [gpus[0].index]
        elif len(gpus) > 1:
            # Headless/CI with multiple GPUs and no selection: never block on a
            # prompt — place the model automatically instead.
            use_auto_plan = True

    cpu_offload = False
    auto_placement = False
    if use_auto_plan:
        # Secondary (non-display) GPU first; shard across GPUs if the model does not
        # fit on one; offload to system RAM if it does not fit on all of them.
        plan = plan_amd_gpus(list_amd_gpus(), required_vram_gb)
        if plan is not None:
            gpu_indices = plan.indices
            multi_gpu = multi_gpu or plan.multi_gpu
            cpu_offload = plan.cpu_offload
            auto_placement = True
            click.echo(f"GPU placement: {plan.reason}", err=True)

    # Check for --no-open flag
    no_open = "--no-open" in args

    # run_in_docker handles path translation and returns the host output path
    exit_code, host_path = run_in_docker(
        list(args),
        hw,
        gpu_indices=gpu_indices,
        multi_gpu=multi_gpu,
        cpu_offload=cpu_offload,
        auto_placement=auto_placement,
        # The group-level flag must reach the container, overriding a forwarded host value
        extra_env={"HFTOOL_INPUT_LITERAL": "1"} if ctx.obj and ctx.obj.get("input_literal") else None,
    )

    # Handle output file (auto-open, fix permissions)
    if exit_code == 0 and host_path:

        if os.path.exists(host_path):
            # Fix ownership to current user (Docker creates as root)
            try:
                uid = os.getuid()
                gid = os.getgid()
                file_stat = os.stat(host_path)
                # Only chown if owned by root (uid 0)
                if file_stat.st_uid == 0:
                    # Try chown directly first (works if user has sudo NOPASSWD)
                    subprocess.run(
                        ["sudo", "-n", "chown", f"{uid}:{gid}", host_path],
                        capture_output=True,
                        timeout=5,
                    )
            except Exception:
                pass  # Silently fail - user can fix manually

            # Auto-open output file on host
            if not no_open:
                try:
                    system = platform.system()
                    if system == "Darwin":
                        subprocess.run(["open", host_path], check=False)
                    elif system == "Linux":
                        subprocess.run(["xdg-open", host_path], check=False,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    elif system == "Windows":
                        os.startfile(host_path)
                except Exception:
                    pass  # Silently fail if can't open

    raise SystemExit(exit_code)


# =============================================================================
# FIRST-RUN DETECTION
# =============================================================================

def check_first_run_setup():
    """Check if this is a first run and Docker setup is needed.

    Returns True if the user chose Docker mode and setup succeeded,
    False if native mode was chosen or setup failed.
    """
    from hftool.utils.docker import get_docker_preference

    pref = get_docker_preference()
    if pref is not None:
        # Already configured
        return pref == "docker"

    # First run - only prompt if running a task that needs GPU
    # For now, just return False to use native mode
    # The user can run 'hftool docker setup' to configure
    return False
