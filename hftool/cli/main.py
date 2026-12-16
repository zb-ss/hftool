#!/usr/bin/env python3
"""hftool CLI - Command-line interface for Hugging Face models.

Supports:
- Text-to-Image (Z-Image, SDXL, FLUX)
- Text-to-Video (HunyuanVideo, CogVideoX, Wan2.2)
- Text-to-Speech (VibeVoice, Bark, MMS-TTS)
- Speech-to-Text (Whisper)
- And other transformers pipeline tasks
"""

import os
import sys
import warnings
import logging
from typing import Optional

from hftool.utils.placement_env import PLANNED_MULTI_GPU_ENV

# Load .env file FIRST (before ROCm setup) so env vars can be configured there
try:
    from dotenv import load_dotenv
    # Explicit path only: python-dotenv's own search depends on how the interpreter was started
    # (a `-c` re-exec searches the working directory), so never let it look there.
    load_dotenv(os.path.expanduser("~/.hftool/.env"))  # ~/.hftool/.env
except ImportError:
    pass  # python-dotenv not installed, skip


def _first_dotenv_upward(start_dir: str) -> Optional[str]:
    """First dotenv file walking up from start_dir, as python-dotenv's find_dotenv does (existence only)."""
    current = os.path.abspath(start_dir)
    while True:
        candidate = os.path.join(current, ".env")
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def _warn_ignored_project_env() -> None:
    """Warn once on stderr about dotenv files that are no longer read (existence checks only).

    Covers the working directory and the file the old bare load_dotenv() found walking up from this
    package (a source checkout root). Skipped for the GPU re-exec child (the parent already warned)
    and for shell completion, which must print nothing.
    """
    if os.environ.get("HFTOOL_IN_DOCKER") or {"-q", "--quiet"} & set(sys.argv[1:]):
        return
    if os.environ.get("_HFTOOL_GPU_REEXEC") or os.environ.get("_HFTOOL_COMPLETE"):
        return
    home_env = os.path.abspath(os.path.expanduser("~/.hftool/.env"))
    cwd_env = os.path.abspath(".env")
    package_env = _first_dotenv_upward(os.path.dirname(os.path.abspath(__file__)))
    paths = list(dict.fromkeys(p for p in (cwd_env, package_env) if p and p != home_env and os.path.isfile(p)))
    if not paths:
        return
    where = ["in the current directory" if p == cwd_env else f"at {p}" for p in paths]
    print(f"hftool: ignoring .env {', '.join(where)} (not read); "
          "put settings in ~/.hftool/.env instead.", file=sys.stderr)


_warn_ignored_project_env()

# =============================================================================
# Warning and Logging Configuration
# =============================================================================
# By default, suppress noisy warnings from dependencies (diffusers, transformers, torch)
# Enable debug mode with HFTOOL_DEBUG=1 in .env or environment to see all warnings
# Optionally log to file with HFTOOL_LOG_FILE=~/.hftool/hftool.log
_debug_mode = os.environ.get("HFTOOL_DEBUG", "").lower() in ("1", "true", "yes")
_log_file = os.environ.get("HFTOOL_LOG_FILE", "")

# Setup file logging if configured
_file_handler = None
if _log_file:
    _log_file = os.path.expanduser(_log_file)
    os.makedirs(os.path.dirname(_log_file) or ".", exist_ok=True)

    # Create file handler for capturing everything
    _file_handler = logging.FileHandler(_log_file, mode="a", encoding="utf-8")
    _file_handler.setLevel(logging.DEBUG)
    _file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))

    # Add to root logger
    logging.getLogger().addHandler(_file_handler)
    logging.getLogger().setLevel(logging.DEBUG)

    # Capture warnings to the log file
    logging.captureWarnings(True)

    # Log startup
    _logger = logging.getLogger("hftool")
    _logger.info(f"hftool started - logging to {_log_file}")
    _logger.debug(f"Debug mode: {_debug_mode}")
    _logger.debug(f"Python: {sys.version}")
    _logger.debug(f"Working dir: {os.getcwd()}")

if not _debug_mode:
    # Suppress common non-breaking warnings from console (still logged to file if enabled)
    warnings.filterwarnings("ignore", message=".*expandable_segments not supported.*")
    warnings.filterwarnings("ignore", message=".*hipBLASLt on an unsupported architecture.*")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
    warnings.filterwarnings("ignore", message=".*config attributes.*were passed to.*but are not expected.*")
    warnings.filterwarnings("ignore", message=".*guidance_scale.*is passed.*but ignored.*")
    warnings.filterwarnings("ignore", message=".*Some parameters are on the meta device.*")

    # Suppress transformers/diffusers logging to console but allow file logging
    for _lib_name in ("transformers", "diffusers"):
        _lib_logger = logging.getLogger(_lib_name)
        _lib_logger.setLevel(logging.DEBUG)  # Capture everything
        # Remove any existing console handlers and add a NullHandler for console
        _lib_logger.handlers = []
        if _file_handler:
            _lib_logger.addHandler(_file_handler)
        # Add null handler to prevent "No handler found" warnings
        _lib_logger.addHandler(logging.NullHandler())
        # Stop records bubbling to the root logger's default stderr handler.
        # Otherwise transformers' import-time "None of PyTorch ... were found,
        # Models won't be available" record prints on every host CLI call in a
        # torch-less venv (e.g. the pipx wrapper used for `hftool docker run`).
        _lib_logger.propagate = False

    # Advisory warning shown by transformers when no DL backend is installed.
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    # Set environment variables to suppress library-specific console output
    # These are checked by diffusers/transformers before printing warnings
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

# =============================================================================
# ROCm Setup (for AMD GPU users without system-wide ROCm)
# =============================================================================
# Enable by setting HFTOOL_ROCM_PATH in your .env file or environment.
# If Ollama is installed, you can use its bundled ROCm libraries:
#   HFTOOL_ROCM_PATH=/usr/local/lib/ollama/rocm
#   HSA_OVERRIDE_GFX_VERSION=11.0.0  # For RX 7900 XTX/XT (gfx1100)
#
# GFX versions: gfx1100=RX 7900, gfx1101=RX 7800/7700, gfx1102=RX 7600
#               gfx1030=RX 6900/6800, gfx1031=RX 6700, gfx1032=RX 6600
_rocm_path = os.environ.get("HFTOOL_ROCM_PATH", "")
if _rocm_path and os.path.isdir(_rocm_path):
    _ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if _rocm_path not in _ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{_rocm_path}:{_ld_path}".rstrip(":")

# Configure ROCm/HIP memory allocation early (before PyTorch is imported)
# This helps prevent OOM errors with large images
if "PYTORCH_HIP_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Suppress noisy MIOpen warnings that spill onto the terminal
# (e.g., "MIOpen(HIP): Warning [IsEnoughWorkspace] Solver <GemmFwdRest>...")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "4")  # 4 = errors only

# =============================================================================
# GPU Selection Re-exec
# =============================================================================
# CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES must be set BEFORE torch is imported.
# Since torch may be imported by other modules, we parse --gpu early and re-exec
# if needed, so the env vars are set before any Python code runs.
#
# This is skipped in Docker (HFTOOL_IN_DOCKER=1) because Docker controls GPU
# visibility through device passthrough.

# The command line as typed: _extract_extra_args() trims sys.argv later, but a re-exec must keep every argument.
_ORIGINAL_ARGV = list(sys.argv)


def _gpu_value_from_args(args, environ) -> Optional[str]:
    """The GPU selection from --gpu, --gpu=, -g or HFTOOL_GPU, read before click parses argv."""
    for i, arg in enumerate(args):
        if arg in ("--gpu", "-g") and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith("--gpu="):
            return arg.split("=", 1)[1]
    return environ.get("HFTOOL_GPU") or None


# Drops the working directory from sys.path before importing, so a package planted there cannot shadow hftool.
# Only an entry that is the working directory is removed: under PYTHONSAFEPATH sys.path[0] is a real entry.
_REEXEC_BOOTSTRAP = (
    "import os, sys; sys.path[:1] = [] if sys.path and sys.path[0] in ('', os.getcwd()) else sys.path[:1]; "
    "sys.argv[0] = 'hftool'; from hftool.cli import main; main()"
)


def _reexec_command(args) -> list:
    """Interpreter command line that re-runs the CLI without the working directory on sys.path."""
    return [sys.executable, "-c", _REEXEC_BOOTSTRAP, *args]


def _gpu_reexec_if_needed():
    """Check for --gpu argument and re-exec with GPU env vars if needed."""
    # Skip in Docker - Docker handles GPU visibility
    if os.environ.get("HFTOOL_IN_DOCKER"):
        return

    # Skip if we already re-exec'd (prevent infinite loop)
    if os.environ.get("_HFTOOL_GPU_REEXEC"):
        return

    args = _ORIGINAL_ARGV[1:]
    gpu_value = _gpu_value_from_args(args, os.environ)

    if not gpu_value:
        return

    if gpu_value == "all":
        os.environ["HFTOOL_MULTI_GPU"] = "1"
        os.environ["_HFTOOL_GPU_REEXEC"] = "1"
        os.execv(sys.executable, _reexec_command(args))

    # Determine the platform without importing torch. Device visibility must
    # be finalized before anything imports it.
    is_rocm = bool(
        os.path.exists("/opt/rocm") or
        os.path.exists("/dev/kfd") or
        os.environ.get("ROCM_PATH") or
        os.environ.get("HIP_PATH") or
        os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    )

    cpu_offload = False
    multi_gpu = gpu_value == "all" or "," in gpu_value
    if gpu_value == "auto":
        if not is_rocm:
            return
        try:
            from hftool.utils.docker import (
                get_required_vram_from_args,
                list_amd_gpus,
                plan_amd_gpus,
            )

            # Non-display GPU first, then shard across GPUs, then offload to RAM.
            plan = plan_amd_gpus(list_amd_gpus(), get_required_vram_from_args(args))
            if plan is None:
                return
            gpu_indices = plan.indices
            cpu_offload = plan.cpu_offload
            multi_gpu = plan.multi_gpu
        except (ImportError, OSError, ValueError):
            return
    else:
        try:
            gpu_indices = [int(value.strip()) for value in gpu_value.split(",")]
        except ValueError:
            return

    if any(index < 0 for index in gpu_indices):
        return

    # gpu_indices is in preference order. ROCr filters by physical index; HIP then
    # lists the survivors in preference order, so the preferred GPU is cuda:0.
    by_pci = sorted(gpu_indices)
    physical_devices = ",".join(str(index) for index in gpu_indices)
    if is_rocm:
        os.environ["ROCR_VISIBLE_DEVICES"] = ",".join(str(index) for index in by_pci)
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(
            str(by_pci.index(index)) for index in gpu_indices
        )
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = physical_devices
    os.environ["HFTOOL_PHYSICAL_GPU_INDICES"] = physical_devices

    # Shard only when asked for several GPUs, or when auto placement needs it.
    if multi_gpu:
        if gpu_value == "auto" and "HFTOOL_MULTI_GPU" not in os.environ:
            # The planner chose sharding; a value the user exported stays theirs.
            os.environ[PLANNED_MULTI_GPU_ENV] = "1"
        os.environ["HFTOOL_MULTI_GPU"] = "1"
    if cpu_offload:
        os.environ.setdefault("HFTOOL_CPU_OFFLOAD", "1")
    if gpu_value == "auto":
        os.environ["HFTOOL_AUTO_PLACEMENT"] = "1"

    os.environ["_HFTOOL_GPU_REEXEC"] = "1"
    os.execv(sys.executable, _reexec_command(args))

import click  # noqa: E402 - kept after the GPU helpers so they stay import-light

# Import shell completion functions
from hftool.core.completion import (  # noqa: E402
    complete_tasks,
    complete_models,
    complete_devices,
    complete_dtypes,
    complete_input,
)

# Suppress known harmless warnings from dependencies
# - PyTorch CUDA warning when using ROCm or CPU
# - Deprecation warnings from diffusers internals
warnings.filterwarnings("ignore", message="User provided device_type of 'cuda', but CUDA is not available")
warnings.filterwarnings("ignore", message="`torch_dtype` is deprecated")


# =============================================================================
# CLI GROUP
# =============================================================================

def _extract_extra_args():
    """Extract arguments after -- from sys.argv before Click processes them."""
    try:
        idx = sys.argv.index("--")
        extra = sys.argv[idx + 1:]
        # Remove -- and everything after from sys.argv so Click doesn't see them
        sys.argv = sys.argv[:idx]
        return extra
    except ValueError:
        return []

# Extract extra args BEFORE Click parses (this modifies sys.argv)
_EXTRA_ARGS_CACHE = _extract_extra_args()


class _GpuReexecGroup(click.Group):
    """The hftool entry point: applies the GPU selection (re-exec) when run, never when imported."""

    def main(self, args=None, **kwargs):
        if args is None:  # a real command line; programmatic callers (tests, runners) pass args
            _gpu_reexec_if_needed()
        return super().main(args, **kwargs)


def _get_docker_image_version() -> Optional[str]:
    """Return the local Docker image's OCI version label when running on a Docker host."""
    import shutil

    if os.environ.get("HFTOOL_IN_DOCKER") or not shutil.which("docker"):
        return None
    try:
        from hftool.utils.docker import detect_hardware, get_image_version_label

        hw = detect_hardware()
        if hw.image_available and hw.recommended_image:
            return get_image_version_label(hw.recommended_image)
    except Exception:
        pass
    return None


def _version_callback(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    if not value or ctx.resilient_parsing:
        return
    from hftool import __version__

    line = f"hftool, version {__version__}"
    docker_version = _get_docker_image_version()
    if docker_version:
        line = f"{line} (docker image {docker_version})"
    click.echo(line)
    ctx.exit()


@click.group(cls=_GpuReexecGroup, invoke_without_command=True)
@click.option(
    "--version",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=_version_callback,
    help="Show the version and exit.",
)
@click.option(
    "--task", "-t", default=None, shell_complete=complete_tasks,
    help="Task to perform (e.g., text-to-image, tts, asr)",
)
@click.option(
    "--model", "-m", default=None, shell_complete=complete_models,
    help="Model name or path (uses task default if not specified)",
)
@click.option(
    "--input", "-i", "input_data", default=None, shell_complete=complete_input,
    help="Input data (text, file path, @ reference, @? for guided JSON input, @*.ext for glob)",
)
@click.option(
    "--input-literal", is_flag=True,
    help="Use the -i value of a text task as text as it is, never as a file or @ reference",
)
@click.option("--output-file", "-o", default=None, help="Output file path (auto-generated if omitted)")
@click.option(
    "--device", "-d", default="auto", shell_complete=complete_devices,
    help="Device to use (auto, cuda, mps, cpu)",
)
@click.option(
    "--gpu", "-g", default=None, envvar="HFTOOL_GPU",
    help="GPU(s) to use: 'auto' (smart default), 'all', '0', '1', '0,1' (multi-GPU)",
)
@click.option("--dtype", default=None, shell_complete=complete_dtypes, help="Data type (bfloat16, float16, float32)")
@click.option("--seed", type=int, default=None, help="Random seed for reproducible generation")
@click.option("--interactive", is_flag=True, help="Interactive mode for complex inputs (JSON builder)")
@click.option(
    "-I", "--interactive-wizard", "wizard", is_flag=True,
    help="Full interactive wizard (select task, model, input, etc.)",
)
@click.option(
    "--dry-run", is_flag=True,
    help="Preview operation without executing (shows model info, VRAM estimate, parameters)",
)
@click.option("--batch", default=None, help="Batch mode: process multiple inputs from file or directory")
@click.option("--batch-json", default=None, help="Batch mode: process inputs from JSON array file")
@click.option("--batch-output-dir", default=None, help="Output directory for batch processing")
@click.option(
    "--open/--no-open", default=None,
    help="Open output file with default application (auto-detected by default)",
)
@click.option("--list-tasks", is_flag=True, help="List all available tasks")
@click.option("--quiet", "-q", is_flag=True, help="Quiet mode (only output file path)")
@click.option("--json", "output_json", is_flag=True, help="Output result as JSON")
@click.option(
    "--embed-metadata/--no-embed-metadata", default=True,
    help="Embed generation metadata in output files (default: enabled)",
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def main(
    ctx: click.Context,
    task: Optional[str],
    model: Optional[str],
    input_data: Optional[str],
    input_literal: bool,
    output_file: Optional[str],
    device: str,
    gpu: Optional[str],
    dtype: Optional[str],
    seed: Optional[int],
    interactive: bool,
    wizard: bool,
    dry_run: bool,
    batch: Optional[str],
    batch_json: Optional[str],
    batch_output_dir: Optional[str],
    open: Optional[bool],
    list_tasks: bool,
    quiet: bool,
    output_json: bool,
    embed_metadata: bool,
    verbose: bool,
):
    """hftool - Run Hugging Face models from the command line.

    \b
    QUICK START:
      hftool -t t2i -i "A cat in space" -o cat.png
      hftool -t t2i -i @ -o cat.png              # Interactive file picker
      hftool -t asr -i @*.wav -o transcript.txt  # Glob pattern

    \b
    CONFIGURATION:
      hftool config init                         # Create default config
      hftool config show                         # View current config
      hftool config edit                         # Edit in $VISUAL or $EDITOR

    \b
    PREVIEW & HISTORY:
      hftool -t t2i -i "A cat" --dry-run         # Preview without running
      hftool history                             # View command history
      hftool history --rerun 5                   # Re-run command #5

    \b
    FILE PICKER (@ syntax):
      @           Interactive file picker
      @.          Pick from current directory
      @~          Pick from home directory
      @/path/     Pick from specific directory
      @*.wav      Files matching glob pattern
      @@          Recent files from history

    \b
    INTERACTIVE MODE:
      hftool -I                                  # Full interactive wizard
      hftool --interactive-wizard                # Same as above
      hftool -t i2i --interactive                # Guided JSON builder (i2i and i2v only)
      hftool -t i2v -i @?                       # Same builder via -i @?

    \b
    MANAGE MODELS:
      hftool models                    # List available models
      hftool models -t text-to-image   # List models for a task
      hftool download -t t2i           # Download default model for task
      hftool download -t t2i -m sdxl   # Download specific model

    \b
    EXAMPLES:
      # Text-to-Image with Z-Image
      hftool -t text-to-image -i "A cat in space" -o cat.png

    \b
      # Interactive file selection
      hftool -t t2i -i @ -o output.png

    \b
      # Pass extra arguments (after --)
      hftool -t t2i -i "A cat" -o cat.png -- --num_inference_steps 20

    \b
      # Reproducible generation with seed
      hftool -t t2i -i "A cat" -o cat.png --seed 42
    """
    from hftool.cli.helpers import list_tasks_display
    from hftool.cli.commands.setup import ensure_pytorch_ready

    # Store options in context for subcommands
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    ctx.obj["open"] = open
    ctx.obj["seed"] = seed
    ctx.obj["input_literal"] = input_literal
    ctx.obj["gpu"] = gpu
    ctx.obj["interactive"] = interactive
    ctx.obj["quiet"] = quiet
    ctx.obj["output_json"] = output_json
    ctx.obj["embed_metadata"] = embed_metadata
    ctx.obj["dry_run"] = dry_run
    ctx.obj["batch"] = batch
    ctx.obj["batch_json"] = batch_json
    ctx.obj["batch_output_dir"] = batch_output_dir
    ctx.obj["extra_args"] = tuple(_EXTRA_ARGS_CACHE)

    # Handle --list-tasks
    if list_tasks:
        list_tasks_display()
        return

    # Handle --interactive-wizard / -I (full wizard mode)
    if wizard:
        from hftool.io.interactive_mode import run_interactive_mode, check_interactive_mode
        from hftool.cli.commands.task import run_task_command

        # Ensure PyTorch is installed before running wizard
        if not dry_run and not ensure_pytorch_ready():
            sys.exit(1)

        try:
            params = run_interactive_mode(quiet=quiet, output_json=output_json)

            # Run the task with wizard parameters
            run_task_command(
                ctx=ctx,
                task=params["task"],
                model=params["model"],
                input_data=params["input_data"],
                input_literal=input_literal,
                output_file=params["output_file"],
                device=params["device"],
                dtype=params["dtype"],
                seed=params["seed"],
                interactive=False,
                verbose=verbose,
                quiet=params.get("quiet", quiet),
                output_json=params.get("output_json", output_json),
                embed_metadata=embed_metadata,
                open_output=open,
                wizard_extra_kwargs=params.get("extra_kwargs"),
                gpu=params.get("gpu", gpu),
                dry_run=dry_run,
            )
        except click.Abort:
            sys.exit(0)
        return

    # Check if interactive mode should be auto-enabled via config/env
    if ctx.invoked_subcommand is None and task is None:
        from hftool.io.interactive_mode import check_interactive_mode

        if check_interactive_mode(ctx, wizard):
            # Recursively call with wizard enabled
            ctx.invoke(main, wizard=True, quiet=quiet, output_json=output_json,
                      verbose=verbose, embed_metadata=embed_metadata, open=open,
                      input_literal=input_literal)
            return

        # Show help if not in interactive mode
        click.echo(ctx.get_help())
        return

    # If subcommand is invoked (like 'models', 'download', etc.), let it handle everything
    if ctx.invoked_subcommand is not None:
        return

    # Run task (legacy behavior for -t flag)
    if task is not None:
        from hftool.cli.commands.task import run_task_command

        # Handle interactive mode or missing input
        if input_data is None and not interactive and not (batch or batch_json):
            click.echo("Error: Missing option '--input' / '-i' (or use --interactive).", err=True)
            sys.exit(1)

        # Ensure PyTorch is installed before running tasks
        if not dry_run and not ensure_pytorch_ready():
            sys.exit(1)

        run_task_command(
            ctx=ctx,
            task=task,
            model=model,
            input_data=input_data,
            input_literal=input_literal,
            output_file=output_file,
            device=device,
            dtype=dtype,
            seed=seed,
            interactive=interactive,
            verbose=verbose,
            quiet=quiet,
            output_json=output_json,
            embed_metadata=embed_metadata,
            open_output=open,
            gpu=gpu,
            dry_run=dry_run,
        )


# =============================================================================
# Register all subcommands
# =============================================================================
# Import command objects from modules and add them to the main group.
# This avoids circular imports since command modules don't import main.

from hftool.cli.commands.setup import setup_command  # noqa: E402
from hftool.cli.commands.task import run_command  # noqa: E402
from hftool.cli.commands.history import history_command  # noqa: E402
from hftool.cli.commands.models import (  # noqa: E402
    models_command,
    download_command,
    status_command,
    info_command,
    clean_command,
)
from hftool.cli.commands.docker import docker_command  # noqa: E402
from hftool.cli.commands.tools import (  # noqa: E402
    benchmark_command,
    completion_command,
    doctor_command,
)
from hftool.cli.commands.voiceover import voiceover_command  # noqa: E402
from hftool.cli.commands.tui import tui_command  # noqa: E402
from hftool.cli.commands.env import env_command  # noqa: E402
from hftool.cli.commands.config import config_command  # noqa: E402

main.add_command(setup_command)
main.add_command(run_command)
main.add_command(history_command)
main.add_command(models_command)
main.add_command(download_command)
main.add_command(status_command)
main.add_command(info_command)
main.add_command(clean_command)
main.add_command(docker_command)
main.add_command(benchmark_command)
main.add_command(completion_command)
main.add_command(doctor_command)
main.add_command(voiceover_command)
main.add_command(tui_command)
main.add_command(env_command)
main.add_command(config_command)


if __name__ == "__main__":
    main()
