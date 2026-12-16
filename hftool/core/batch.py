"""Batch processing utilities for hftool.

Process multiple inputs from files or directories with parallel execution support.
"""

import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
import click


@dataclass
class BatchResult:
    """Result of processing a single batch item."""
    
    input_file: str
    output_file: Optional[str]
    success: bool
    error: Optional[str] = None
    execution_time: Optional[float] = None


def load_batch_inputs(
    batch_source: str,
    file_pattern: Optional[str] = None,
) -> List[str]:
    """Load batch inputs from file or directory.
    
    Args:
        batch_source: File path or directory path
        file_pattern: Optional glob pattern for filtering files
    
    Returns:
        List of input file paths
    """
    path = Path(batch_source)
    
    # Security: Validate path exists (M-3)
    if not path.exists():
        raise ValueError(f"Batch source not found: {batch_source}")
    
    inputs = []
    
    if path.is_file():
        # Read list from file
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    inputs.append(line)
    
    elif path.is_dir():
        # Glob directory
        if file_pattern:
            inputs = [str(p) for p in path.glob(file_pattern)]
        else:
            # Get all files (not directories)
            inputs = [str(p) for p in path.iterdir() if p.is_file()]
    
    else:
        raise ValueError(f"Invalid batch source: {batch_source}")
    
    # Security: Validate all input files exist and are regular files (M-3)
    validated_inputs = []
    for input_path in inputs:
        try:
            p = Path(input_path).resolve()
            if p.exists() and p.is_file():
                validated_inputs.append(str(p))
            else:
                click.echo(f"Warning: Skipping invalid input: {input_path}", err=True)
        except Exception as e:
            click.echo(f"Warning: Skipping invalid path {input_path}: {e}", err=True)
    
    return validated_inputs


def load_batch_json(batch_file: str) -> List[Dict[str, Any]]:
    """Load batch inputs from JSON array file.
    
    Each entry should be a dictionary with at least "input" key.
    Optional keys: "output", "params" (dict of extra parameters), "literal" (true: for a text task use
    "input" as the text itself, never as a file)
    
    Args:
        batch_file: Path to JSON file
    
    Returns:
        List of input dictionaries
    """
    # Security: Validate file exists and size (M-3)
    path = Path(batch_file)
    
    if not path.exists():
        raise ValueError(f"Batch file not found: {batch_file}")
    
    if not path.is_file():
        raise ValueError(f"Batch file is not a regular file: {batch_file}")
    
    # Check file size (max 10MB for JSON)
    file_size = path.stat().st_size
    max_size = 10 * 1024 * 1024  # 10MB
    if file_size > max_size:
        raise ValueError(f"Batch file too large: {file_size} bytes (max {max_size})")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise ValueError("Batch JSON must be an array")
    
    # Validate entries
    validated = []
    for i, entry in enumerate(data):
        if not isinstance(entry, dict):
            click.echo(f"Warning: Skipping entry {i}: not a dictionary", err=True)
            continue
        
        if "input" not in entry:
            click.echo(f"Warning: Skipping entry {i}: missing 'input' key", err=True)
            continue

        if "literal" in entry and not isinstance(entry["literal"], bool):
            click.echo(f"Warning: Skipping entry {i}: 'literal' must be true or false", err=True)
            continue

        validated.append(entry)
    
    return validated


def generate_output_filename(
    input_path: str,
    index: int,
    output_dir: Optional[str],
    output_extension: str,
    prefix: str = "",
    use_input_name: bool = True,
) -> str:
    """Generate output filename for batch processing.
    
    Args:
        input_path: Input file path
        index: Index in batch (0-based)
        output_dir: Output directory (None = same as input)
        output_extension: Extension for output file (e.g., ".png", ".mp3")
        prefix: Optional prefix for output filename
        use_input_name: Use input filename as base (True) or use numbers (False)
    
    Returns:
        Output file path
    """
    input_p = Path(input_path)
    
    if use_input_name:
        # Use input filename as base
        base_name = input_p.stem
        output_name = f"{prefix}{base_name}{output_extension}"
    else:
        # Use index numbers
        output_name = f"{prefix}{index:04d}{output_extension}"
    
    # Determine output directory
    if output_dir:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / output_name
    else:
        # Same directory as input
        output_path = input_p.parent / output_name
    
    return str(output_path)


def _make_item_runner(resolved_task, task_config, model_info, model_to_load, device, dtype, filtered_kwargs):
    """Return ``run(input_path, output_path)``; the task handler is created once and reused."""
    from hftool.core.executor import build_model_runtime_kwargs, create_task_handler

    if model_info and model_info.environment:
        from hftool.core.environments import run_task_in_environment
        load_kwargs, infer_kwargs = build_model_runtime_kwargs(model_info, None)

        def run_in_environment(input_path, output_path):
            return run_task_in_environment(
                model_info.environment,
                task_name=resolved_task,
                model=model_to_load,
                input_data=input_path,
                output_path=output_path,
                device=device,
                dtype=dtype,
                load_kwargs=load_kwargs,
                infer_kwargs=infer_kwargs,
                extra_kwargs=filtered_kwargs,
            )

        return run_in_environment

    task_handler = create_task_handler(resolved_task, task_config, device, dtype)

    def run_in_process(input_path, output_path):
        return task_handler.execute(
            model=model_to_load, input_data=input_path, output_path=output_path, **filtered_kwargs
        )

    return run_in_process


def process_batch(
    task: str,
    inputs: List[str],
    model: Optional[str],
    device: str,
    dtype: Optional[str],
    output_dir: Optional[str],
    output_extension: str,
    extra_kwargs: Dict[str, Any],
    prefix: str = "",
    use_input_names: bool = True,
    continue_on_error: bool = True,
    verbose: bool = True,
) -> tuple:
    """Process batch of inputs sequentially.
    
    Args:
        task: Task to perform
        inputs: List of input file paths
        model: Model to use
        device: Device
        dtype: Data type
        output_dir: Output directory (None = same as input)
        output_extension: Output file extension
        extra_kwargs: Extra parameters to pass
        prefix: Prefix for output filenames
        use_input_names: Use input filenames (True) or numbers (False)
        continue_on_error: Continue processing on error
        verbose: Show progress
    
    Returns:
        Tuple of (results, success_count, failure_count)
    """
    import time
    from hftool.core.registry import get_task_config, TASK_ALIASES
    from hftool.core.models import get_default_model_info
    from hftool.core.model_resolution import resolve_model_argument
    from hftool.core.download import ensure_model_available
    
    # Resolve task
    resolved_task = TASK_ALIASES.get(task, task)
    task_config = get_task_config(resolved_task)
    
    # Get model info
    model_is_local = False
    if model is None:
        model_info = get_default_model_info(resolved_task)
        model_repo_id = model_info.repo_id
    else:
        resolved_model = resolve_model_argument(resolved_task, model)
        model_info = resolved_model.info
        model_repo_id = resolved_model.reference
        model_is_local = resolved_model.is_local

    # Ensure model is available
    if not model_is_local:
        model_path = ensure_model_available(
            repo_id=model_repo_id,
            size_gb=model_info.size_gb if model_info else 5.0,
            task_name=resolved_task,
            model_name=model or "default",
            gated=getattr(model_info, 'gated', False) if model_info else False,
            revision=model_info.revision if model_info else None,
            ignore_patterns=model_info.ignore_patterns if model_info else None,
        )
        model_to_load = str(model_path)
    else:
        model_to_load = model_repo_id
    
    # Load task handler once (reuse for all inputs)
    if verbose:
        click.echo(f"Loading model: {model_to_load}")
    
    filtered_kwargs = {k: v for k, v in extra_kwargs.items() if not k.startswith("_")}
    run_one = _make_item_runner(
        resolved_task, task_config, model_info, model_to_load, device, dtype, filtered_kwargs
    )

    # Process inputs
    results = []
    success_count = 0
    failure_count = 0
    
    for i, input_path in enumerate(inputs):
        if verbose:
            click.echo(f"\n[{i+1}/{len(inputs)}] Processing: {Path(input_path).name}")
        
        # Generate output filename
        output_path = generate_output_filename(
            input_path,
            i,
            output_dir,
            output_extension,
            prefix,
            use_input_names,
        )
        
        start_time = time.time()
        
        try:
            result = run_one(input_path, output_path)

            exec_time = time.time() - start_time
            
            if verbose:
                click.echo(f"  ✓ Success - Output: {output_path} ({exec_time:.2f}s)")
            
            results.append(BatchResult(
                input_file=input_path,
                output_file=output_path,
                success=True,
                execution_time=exec_time,
            ))
            success_count += 1
            
        except Exception as e:
            exec_time = time.time() - start_time
            
            if verbose:
                click.echo(click.style(f"  ✗ Failed: {e}", fg="red"), err=True)
            
            results.append(BatchResult(
                input_file=input_path,
                output_file=None,
                success=False,
                error=str(e),
                execution_time=exec_time,
            ))
            failure_count += 1
            
            if not continue_on_error:
                click.echo("Stopping batch processing due to error.", err=True)
                break
    
    return (results, success_count, failure_count)
