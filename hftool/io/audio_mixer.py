"""Audio mixer for voiceover pipeline.

Handles placing TTS audio segments at timestamps and merging with video
using FFmpeg. Ported from the POC at local/poc/voiceover_generate.py.
"""

import os
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SegmentAudio:
    """A generated audio segment with its target timestamp."""

    path: str
    start_ms: int
    segment_id: int


def check_ffmpeg() -> bool:
    """Verify ffmpeg is available on the system.

    Returns:
        True if ffmpeg is available

    Raises:
        HFToolError: If ffmpeg is not found
    """
    from hftool.utils.deps import check_ffmpeg as _check_ffmpeg
    return _check_ffmpeg()


def get_media_duration_ms(path: str) -> int:
    """Return the duration of an audio or video file in milliseconds via ffprobe.

    Args:
        path: Path to the media file.

    Returns:
        Duration in milliseconds.

    Raises:
        HFToolError: If the file is missing or ffprobe fails.
    """
    from hftool.utils.errors import HFToolError

    if not os.path.exists(path):
        raise HFToolError(f"Media file not found: {path}")

    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except FileNotFoundError:
        raise HFToolError(
            "ffprobe not found. FFmpeg must be installed.",
            suggestion="Install ffmpeg (it ships with the Docker images).",
        )

    out = (result.stdout or "").strip()
    if result.returncode != 0 or not out:
        raise HFToolError(
            f"Could not read audio duration for {path}.",
            suggestion="Ensure the segment WAV is valid.",
        )
    try:
        return round(float(out) * 1000)
    except ValueError:
        raise HFToolError(f"Unexpected ffprobe duration output: {out!r}")


def fit_segment_placement(
    starts_ms: List[int],
    durations_ms: List[int],
    gap_ms: int = 150,
) -> List[int]:
    """Reflow segment start times so synthesized speech never overlaps.

    Each segment keeps its requested start unless that would collide with the
    previous segment's actual end; in that case it is pushed back to
    ``previous_end + gap_ms``. The first segment always keeps its start.

    This uses the *actual* synthesized durations (not the SRT window), so a clip
    that is longer than its caption window shifts later segments instead of
    bleeding over them.

    Args:
        starts_ms: Requested start time (ms) of each segment, in order.
        durations_ms: Actual synthesized duration (ms) of each segment.
        gap_ms: Minimum silent gap inserted between back-to-back segments.

    Returns:
        New start times (ms), one per segment, guaranteed non-overlapping.
    """
    placed: List[int] = []
    prev_end: Optional[int] = None
    for start, dur in zip(starts_ms, durations_ms):
        s = start if prev_end is None else max(start, prev_end + gap_ms)
        placed.append(s)
        prev_end = s + dur
    return placed


def merge_segments(
    segments: List[SegmentAudio],
    output_path: str,
    sample_rate: int = 24000,
    timeout: int = 300,
) -> str:
    """Place WAV segments at their timestamps and merge into one audio track.

    Uses FFmpeg adelay to position each segment, amix to combine them
    (normalize=0 to prevent volume reduction), and loudnorm for broadcast
    loudness normalization.

    Args:
        segments: List of SegmentAudio with paths and start timestamps
        output_path: Path for the merged WAV output
        sample_rate: Output sample rate (default 24000)
        timeout: FFmpeg timeout in seconds

    Returns:
        Path to the merged audio file

    Raises:
        HFToolError: If FFmpeg fails or no segments provided
    """
    from hftool.utils.errors import HFToolError

    if not segments:
        raise HFToolError("No audio segments to merge.")

    check_ffmpeg()

    # Verify all segment files exist
    for seg in segments:
        if not os.path.exists(seg.path):
            raise HFToolError(
                f"Segment file not found: {seg.path}",
                suggestion=f"Segment {seg.segment_id} was not generated. Re-run to generate missing segments.",
            )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Build FFmpeg filter complex
    inputs = []
    filter_parts = []

    for i, seg in enumerate(segments):
        # Segments are WAV files written by hftool; naming the format means a reused file is never probed as
        # anything else.
        inputs.extend(["-f", "wav", "-i", seg.path])
        filter_parts.append(f"[{i}]adelay={seg.start_ms}|{seg.start_ms}[d{i}]")

    mix_inputs = "".join(f"[d{i}]" for i in range(len(segments)))
    filter_parts.append(
        f"{mix_inputs}amix=inputs={len(segments)}:duration=longest:normalize=0[m]"
    )
    filter_parts.append("[m]loudnorm=I=-16:TP=-1.5:LRA=11[out]")

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[out]",
        "-ar", str(sample_rate),
        "-ac", "1",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    if result.returncode != 0:
        stderr_tail = result.stderr[-500:] if result.stderr else "No error output"
        raise HFToolError(
            f"FFmpeg merge failed: {stderr_tail}",
            suggestion="Check that all segment WAV files are valid.",
        )

    return output_path


def merge_with_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    keep_original: bool = False,
    tail_pad_ms: int = 0,
    timeout: int = 300,
) -> str:
    """Combine narration audio with a video file.

    Args:
        video_path: Path to input video
        audio_path: Path to narration audio (WAV or other)
        output_path: Path for output video
        keep_original: If True, duck original audio to 30% and mix.
            If False, strip original audio and use narration only.
        tail_pad_ms: Extend the video by holding the last frame for this many
            milliseconds so narration that runs past the original end is not
            cut off. 0 (default) keeps the original length and stream-copies
            the video; >0 forces a re-encode (tpad cannot stream-copy).
        timeout: FFmpeg timeout in seconds

    Returns:
        Path to the output video

    Raises:
        HFToolError: If FFmpeg fails
    """
    from hftool.utils.errors import HFToolError

    check_ffmpeg()

    if not os.path.exists(video_path):
        raise HFToolError(f"Video file not found: {video_path}")
    if not os.path.exists(audio_path):
        raise HFToolError(f"Audio file not found: {audio_path}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    pad_ms = max(0, tail_pad_ms)
    pad_s = pad_ms / 1000.0
    # tpad holds the final frame; it requires re-encoding (no stream copy).
    video_in = f"[0:v]tpad=stop_mode=clone:stop_duration={pad_s:.3f}[v]" if pad_ms else None
    vmap = "[v]" if pad_ms else "0:v"
    vcodec = ["-c:v", "libx264", "-pix_fmt", "yuv420p"] if pad_ms else ["-c:v", "copy"]

    # When tail-padding we bound the output with an explicit "-t" target rather
    # than "-shortest": apad produces an infinite stream, and -shortest can let
    # that audio run away (ffmpeg aborts with a spurious "No space left on
    # device") instead of stopping at the held-frame end. With a known target
    # both the tpad'd video and the apad'd audio are cut cleanly at the same point.
    if pad_ms:
        target_s = (get_media_duration_ms(video_path) + pad_ms) / 1000.0
        bound = ["-t", f"{target_s:.3f}"]
    else:
        bound = ["-shortest"]

    if keep_original:
        # Mix: duck original to 30%, narration at full volume. When the tail is
        # extended, pad the original audio with silence and take the longest so
        # narration over the held frame survives; otherwise keep the original
        # length (duration=first).
        if pad_ms:
            parts = [
                video_in,
                "[1:a]aresample=48000[narr]",
                "[0:a]apad[oa]",
                "[oa][narr]amix=inputs=2:duration=longest:weights=0.3 1[aout]",
            ]
            filter_complex = ";".join(parts)
        else:
            filter_complex = (
                "[1:a]aresample=48000[narr];"
                "[0:a][narr]amix=inputs=2:duration=first:weights=0.3 1[aout]"
            )
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex", filter_complex,
            "-map", vmap, "-map", "[aout]",
            *vcodec, "-c:a", "aac", "-b:a", "192k",
            *bound,
            output_path,
        ]
    else:
        # Replace: strip original audio, pad narration to match video length.
        # apad adds silence after the narration ends so the video is not
        # truncated.
        audio_chain = "[1:a]apad[a]"
        filter_complex = f"{video_in};{audio_chain}" if video_in else audio_chain
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex", filter_complex,
            "-map", vmap, "-map", "[a]",
            *vcodec, "-c:a", "aac", "-b:a", "192k",
            *bound,
            output_path,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    if result.returncode != 0:
        stderr_tail = result.stderr[-500:] if result.stderr else "No error output"
        raise HFToolError(
            f"FFmpeg video merge failed: {stderr_tail}",
            suggestion="Check that video and audio files are valid.",
        )

    return output_path
