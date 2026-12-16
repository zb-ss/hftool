"""Input loading utilities for hftool.

Handles loading various input types: text, images, audio, video, URLs.
"""

import contextlib
import os
import re
import threading
from enum import Enum, auto
from typing import Any, Iterator, Optional

import click


def translate_docker_path(path: str) -> str:
    """Translate host paths to container paths when running in Docker.

    When running in Docker, the user's home directory is mounted at /home/host.
    This function translates absolute paths starting with the real home directory
    to the container mount point.

    Args:
        path: Original file path (may be host path)

    Returns:
        Translated path for container, or original path if not in Docker
        or path doesn't need translation.

    Environment Variables Used:
        HFTOOL_IN_DOCKER: Set to "1" when running in Docker
        HFTOOL_REAL_HOME: Original host home path (e.g., /home/user)
        HFTOOL_HOST_HOME: Container mount point (e.g., /home/host)
    """
    # Only translate in Docker environment
    if os.environ.get("HFTOOL_IN_DOCKER") != "1":
        return path

    real_home = os.environ.get("HFTOOL_REAL_HOME")
    host_home = os.environ.get("HFTOOL_HOST_HOME", "/home/host")

    if not real_home:
        return path

    # Resolve symlinks and normalize path
    try:
        # Use os.path.realpath to resolve symlinks
        resolved_path = os.path.realpath(path)
    except (OSError, ValueError):
        resolved_path = path

    # Check if path starts with real home directory
    if resolved_path.startswith(real_home + os.sep) or resolved_path == real_home:
        # Translate to container path
        relative = resolved_path[len(real_home):]
        translated = host_home + relative
        return translated

    # Path is not in home directory - return original
    # (may be in /workspace or other mounted location)
    return path


class InputType(Enum):
    """Types of input data."""
    TEXT = auto()
    IMAGE = auto()
    AUDIO = auto()
    VIDEO = auto()
    AUTO = auto()  # Auto-detect based on content


def detect_input_type(input_str: str) -> InputType:
    """Detect the type of input based on the string content.
    
    Args:
        input_str: Input string (could be text, file path, or URL)
    
    Returns:
        Detected InputType
    """
    # Translate path if in Docker before checking existence
    check_path = translate_docker_path(input_str)

    # Check if it's a file path
    if os.path.exists(check_path):
        ext = os.path.splitext(input_str)[1].lower()
        
        # Image extensions
        if ext in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}:
            return InputType.IMAGE
        
        # Audio extensions
        if ext in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".aac"}:
            return InputType.AUDIO
        
        # Video extensions
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}:
            return InputType.VIDEO
        
        # Text files
        if ext in {".txt", ".md", ".json", ".csv"}:
            return InputType.TEXT
    
    # Check if it's a URL
    if input_str.startswith(("http://", "https://")):
        # Try to detect type from URL extension
        url_path = input_str.split("?")[0]  # Remove query params
        ext = os.path.splitext(url_path)[1].lower()
        
        if ext in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}:
            return InputType.IMAGE
        if ext in {".wav", ".mp3", ".flac", ".ogg"}:
            return InputType.AUDIO
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            return InputType.VIDEO
        
        # Default URLs to images (common case for HF datasets)
        return InputType.IMAGE
    
    # Default to text
    return InputType.TEXT


def load_input(
    input_data: str,
    input_type: InputType = InputType.AUTO,
    **kwargs
) -> Any:
    """Load input data from various sources.
    
    Args:
        input_data: Input string (text, file path, or URL)
        input_type: Expected input type (or AUTO to detect)
        **kwargs: Additional arguments for specific loaders
    
    Returns:
        Loaded data (str, PIL.Image, audio array, etc.)
    
    Raises:
        ValueError: If input cannot be loaded
    """
    if input_type == InputType.AUTO:
        input_type = detect_input_type(input_data)
    
    if input_type == InputType.TEXT:
        return load_text(input_data)
    elif input_type == InputType.IMAGE:
        return load_image(input_data, **kwargs)
    elif input_type == InputType.AUDIO:
        return load_audio(input_data, **kwargs)
    elif input_type == InputType.VIDEO:
        return load_video(input_data, **kwargs)
    else:
        raise ValueError(f"Unknown input type: {input_type}")


# Pseudo-filesystems: reading them yields endless or sensitive data, never a user's text file.
_SYSTEM_PATH_PREFIXES = ("/proc", "/sys", "/dev")

# Used only when the packaged catalog has no [runtime.text_input] table.
_FALLBACK_MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024

_TEXT_FILE_EXTENSIONS = (".txt", ".md", ".json", ".csv", ".srt")
_FILE_EXTENSION_PATTERN = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")

LITERAL_INPUT_ENV = "HFTOOL_INPUT_LITERAL"
_LITERAL_INPUT_ON_VALUES = ("1", "true", "yes")
_LITERAL_INPUT_OFF_VALUES = ("0", "false", "no")


def is_literal_text_input() -> bool:
    """True when HFTOOL_INPUT_LITERAL asks for the -i value of a text task to be used as text, never as a file.

    Raises HFToolError for a non-empty value that is not a recognised boolean, so a safety switch never fails open.
    """
    value = os.environ.get(LITERAL_INPUT_ENV, "").strip().lower()
    if value in _LITERAL_INPUT_ON_VALUES:
        return True
    if value and value not in _LITERAL_INPUT_OFF_VALUES:
        from hftool.utils.errors import HFToolError

        raise HFToolError(
            f"{LITERAL_INPUT_ENV} has the unrecognised value '{value}'",
            suggestion="Set it to 1 to use the -i value as text as it is, or to 0 or unset it to allow a file path.",
        )
    return False


_literal_scope_lock = threading.Lock()
_literal_scope_depth = 0
_literal_scope_previous: Optional[str] = None


@contextlib.contextmanager
def literal_text_input(enabled: bool) -> Iterator[None]:
    """Turn literal text input on for the enclosed run; False leaves the environment's own setting in place.

    The choice travels in HFTOOL_INPUT_LITERAL so that load_text and an isolated-environment worker
    subprocess both see it. Scopes are re-entrant and thread-safe: the first one to enter records the
    previous value and sets "1", later ones only count, and the last one to exit restores the recorded
    value. While any literal scope is active, every run in the process sees literal mode on (fails closed).
    """
    if not enabled:
        yield
        return
    global _literal_scope_depth, _literal_scope_previous
    with _literal_scope_lock:
        if _literal_scope_depth == 0:
            _literal_scope_previous = os.environ.get(LITERAL_INPUT_ENV)
            os.environ[LITERAL_INPUT_ENV] = "1"
        _literal_scope_depth += 1
    try:
        yield
    finally:
        with _literal_scope_lock:
            _literal_scope_depth -= 1
            if _literal_scope_depth == 0:
                if _literal_scope_previous is None:
                    os.environ.pop(LITERAL_INPUT_ENV, None)
                else:
                    os.environ[LITERAL_INPUT_ENV] = _literal_scope_previous
                _literal_scope_previous = None


def _is_system_path(path: str) -> bool:
    """True when the resolved path lies under a pseudo-filesystem such as /proc."""
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        return False
    return any(resolved == prefix or resolved.startswith(prefix + "/") for prefix in _SYSTEM_PATH_PREFIXES)


def _max_text_file_bytes() -> int:
    """Largest text input file in bytes, from the packaged catalog runtime config."""
    from hftool.core.models import get_catalog_runtime_config

    value = get_catalog_runtime_config("text_input").get("max_file_bytes", _FALLBACK_MAX_TEXT_FILE_BYTES)
    return int(value)


def _format_size(size_bytes: int) -> str:
    """Human-readable size for error messages."""
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MiB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KiB"
    return f"{size_bytes} bytes"


def _read_text_file(path: str, display_name: str) -> str:
    """Read a UTF-8 text file, raising HFToolError for system, oversized, unreadable, non-UTF-8 or empty files.

    ``display_name`` is shown in messages; pass a name without directories,
    because HFToolError rewrites ``/segment`` runs in its message.
    """
    from hftool.utils.errors import HFToolError

    if _is_system_path(path):
        raise HFToolError(
            f"Input '{display_name}' is a system file, not a text file; pass the text itself",
            suggestion="Pass the text itself to -i, or the path of a regular text file.",
        )
    limit = _max_text_file_bytes()
    try:
        size = os.stat(path).st_size
    except OSError as error:
        raise HFToolError(
            f"Cannot read input file '{display_name}': {error.strerror}",
            suggestion="Check the file permissions, or pass the text itself to -i.",
            original_error=error,
        ) from error
    if size > limit:
        raise HFToolError(
            f"Input file '{display_name}' is {_format_size(size)}, over the limit of {_format_size(limit)}",
            suggestion="Pass a smaller file, or split the text into parts.",
        )
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            content = f.read()
    except UnicodeDecodeError as error:
        raise HFToolError(
            f"Input file '{display_name}' is not UTF-8 text",
            suggestion="Pass a UTF-8 text file, or pass the text itself to -i.",
            original_error=error,
        ) from error
    except OSError as error:
        raise HFToolError(
            f"Cannot read input file '{display_name}': {error.strerror}",
            suggestion="Check the file permissions, or pass the text itself to -i.",
            original_error=error,
        ) from error
    if not content.strip():
        raise HFToolError(
            f"Input file '{display_name}' is empty",
            suggestion="Pass a file with text in it, or pass the text itself to -i.",
        )
    return content


def _looks_like_file_path(value: str) -> bool:
    """True for a single token that reads like a path to a text file, not like a prompt."""
    if not value or any(char.isspace() for char in value):
        return False
    extension = _FILE_EXTENSION_PATTERN.search(os.path.basename(value))
    if extension is None:
        return False
    if value.lower().endswith(_TEXT_FILE_EXTENSIONS):
        return True
    return "/" in value or os.sep in value


def _note_literal_path(value: str) -> None:
    """Tell the user that a path-like value was used as the text itself."""
    message = f"Note: no file was found at '{value}', so the value is used as the text itself."
    if os.environ.get("HFTOOL_IN_DOCKER") == "1" and os.path.isabs(value):
        message += " Inside the container only the working directory and the home directory are visible."
    click.echo(message, err=True)


def load_text(input_data: str) -> str:
    """Load text input from a file or a literal string.

    Rule: a value with a line break is literal text. Otherwise, if the
    (stripped) value names an existing regular file (Docker host paths are
    translated), the file is read as UTF-8 and its content returned. Anything
    else (missing path, directory, ordinary prompt) is returned unchanged; a
    value that only looks like a file path prints a one-line note to stderr.
    With HFTOOL_INPUT_LITERAL on (or ``--input-literal``) the value is returned
    unchanged and no note is printed.

    Args:
        input_data: Text string or path to text file

    Returns:
        Text content

    Raises:
        HFToolError: If the named file is a system file, over the size limit,
            not UTF-8, unreadable, or empty
    """
    if is_literal_text_input():
        return input_data
    if "\n" in input_data or "\r" in input_data:
        return input_data

    candidate = input_data.strip()
    path = translate_docker_path(candidate)
    if not os.path.isfile(path):
        if _looks_like_file_path(candidate):
            _note_literal_path(candidate)
        return input_data
    return _read_text_file(path, os.path.basename(candidate))


def load_image(input_data: str, **kwargs) -> Any:
    """Load image from file path or URL.
    
    Args:
        input_data: Image file path or URL
        **kwargs: Additional arguments (e.g., mode for conversion)
    
    Returns:
        PIL.Image object
    
    Raises:
        ImportError: If PIL is not available
        ValueError: If image cannot be loaded
    """
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("PIL is required for image loading. Install with: pip install Pillow")
    
    # URL
    if input_data.startswith(("http://", "https://")):
        try:
            import requests
            from io import BytesIO
            
            response = requests.get(input_data, timeout=30)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
        except ImportError:
            raise ImportError("requests is required for URL loading. Install with: pip install requests")
        except Exception as e:
            raise ValueError(f"Failed to load image from URL: {e}")
    
    # Local file - translate path if in Docker
    else:
        translated_path = translate_docker_path(input_data)

        if os.path.isfile(translated_path):
            try:
                image = Image.open(translated_path)
            except Exception as e:
                raise ValueError(f"Failed to load image from file: {e}")
        else:
            # Provide helpful error message
            if os.environ.get("HFTOOL_IN_DOCKER") == "1" and translated_path != input_data:
                raise ValueError(
                    f"Image not found: {input_data}\n"
                    f"Translated to: {translated_path}\n"
                    f"Ensure the file exists and is accessible in the container."
                )
            raise ValueError(f"Image not found: {input_data}")
    
    # Convert mode if specified
    mode = kwargs.get("mode")
    if mode and image.mode != mode:
        image = image.convert(mode)
    
    return image


def load_audio(
    input_data: str,
    sample_rate: Optional[int] = None,
    **kwargs
) -> Any:
    """Load audio from file path.
    
    Args:
        input_data: Audio file path
        sample_rate: Target sample rate (if resampling is needed)
        **kwargs: Additional arguments
    
    Returns:
        Tuple of (audio_array, sample_rate) or just the file path
        depending on what's needed by the downstream task
    """
    # Translate path if in Docker
    translated_path = translate_docker_path(input_data)

    if not os.path.isfile(translated_path):
        if os.environ.get("HFTOOL_IN_DOCKER") == "1" and translated_path != input_data:
            raise ValueError(
                f"Audio file not found: {input_data}\n"
                f"Translated to: {translated_path}"
            )
        raise ValueError(f"Audio file not found: {input_data}")

    # Return translated path for downstream processing
    return translated_path


def load_audio_array(
    input_data: str,
    sample_rate: int = 16000,
) -> tuple:
    """Load audio as numpy array with resampling.
    
    Args:
        input_data: Audio file path
        sample_rate: Target sample rate
    
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    try:
        import soundfile as sf
    except ImportError:
        raise ImportError("soundfile is required for audio loading. Install with: pip install soundfile")
    
    audio, sr = sf.read(input_data)
    
    # Resample if needed
    if sr != sample_rate:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        except ImportError:
            # If librosa not available, warn but continue
            import warnings
            warnings.warn(
                f"Audio sample rate is {sr}Hz but {sample_rate}Hz is expected. "
                "Install librosa for automatic resampling."
            )
    
    return audio, sample_rate


def load_video(input_data: str, **kwargs) -> str:
    """Load video file path.
    
    Args:
        input_data: Video file path
        **kwargs: Additional arguments
    
    Returns:
        Video file path (video processing is done by downstream tasks)
    """
    # Translate path if in Docker
    translated_path = translate_docker_path(input_data)

    if not os.path.isfile(translated_path):
        if os.environ.get("HFTOOL_IN_DOCKER") == "1" and translated_path != input_data:
            raise ValueError(
                f"Video file not found: {input_data}\n"
                f"Translated to: {translated_path}"
            )
        raise ValueError(f"Video file not found: {input_data}")

    return translated_path
