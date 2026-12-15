"""Voiceover command — generate voiceover from video or script."""

import sys
from typing import Optional

import click


@click.command("voiceover")
@click.option("--script", "-s", default=None, help="Path to SRT or JSON script file (Entry Point C)")
@click.option("--auto", "mode_auto", is_flag=True, help="Auto-generate voiceover from video (Entry Point A)")
@click.option("--revoice", "mode_revoice", is_flag=True, help="Re-voice existing narration (Entry Point B)")
@click.option("--video", "-v", default=None, help="Path to input video")
@click.option("--output", "-o", required=True, help="Output file path (.mp4 with --video, .wav without)")
@click.option("--tts-model", default="kokoro", help="TTS model: kokoro (default), phonon, chatterbox")
@click.option("--voice", default=None,
              help="Voice name for the TTS model (default: the model's catalog voice, e.g. af_heart for "
                   "kokoro, Hadley for phonon)")
@click.option("--keep-audio", is_flag=True, help="Duck original video audio instead of stripping")
@click.option("--normalize-script", is_flag=True,
              help="Strip caption markup (leading 'N. ', bullets, markdown, spaced em/en dashes) before TTS")
@click.option("--fit-narration", is_flag=True,
              help="Use actual synth durations to prevent segment overlap and extend the video tail "
                   "(hold last frame) so the final segment isn't cut off")
@click.option("--segments-dir", default=None, help="Directory to store/find segment WAV files")
@click.option("--regenerate", is_flag=True,
              help="Generate every segment again instead of reusing unchanged segment WAV files")
@click.option("--voice-ref", default=None, help="Reference audio for voice cloning (Chatterbox only)")
@click.option("--exaggeration", type=float, default=0.4, help="Emotion control for Chatterbox (default: 0.4)")
@click.option("--vlm-model", default="qwen3-vl-8b",
              help="VLM model: local name or provider/model (openai/gpt-4o, google/gemini-2.5-flash)")
@click.option("--style", type=click.Choice(["tutorial", "presentation", "demo", "casual", "formal"]), default="tutorial", help="Narration style for auto mode")
@click.option("--scene-threshold", type=float, default=3.0, help="Scene detection sensitivity (default: 3.0)")
@click.option("--no-scene-grouping", is_flag=True, default=False, help="Skip VLM scene grouping (use raw visual cuts)")
@click.option("--no-edit", is_flag=True, help="Skip editor review of generated script")
@click.option("--save-script", default=None, help="Save generated script to file path")
@click.option("--device", "-d", default="auto", help="Device to use (auto, cuda, mps, cpu)")
@click.option("--dtype", default=None, help="Data type (bfloat16, float16, float32)")
@click.pass_context
def voiceover_command(
    ctx: click.Context,
    script: Optional[str],
    mode_auto: bool,
    mode_revoice: bool,
    video: Optional[str],
    output: str,
    tts_model: str,
    voice: Optional[str],
    keep_audio: bool,
    normalize_script: bool,
    fit_narration: bool,
    segments_dir: Optional[str],
    regenerate: bool,
    voice_ref: Optional[str],
    exaggeration: float,
    vlm_model: str,
    style: str,
    scene_threshold: float,
    no_scene_grouping: bool,
    no_edit: bool,
    save_script: Optional[str],
    device: str,
    dtype: Optional[str],
):
    """Generate voiceover from video or script.

    Three modes of operation:

    \b
    --auto     Auto-generate voiceover: video → VLM analysis → TTS → merge
    --revoice  Re-voice existing narration: video → ASR → TTS → merge
    --script   Manual script (SRT/JSON) → TTS → merge

    \b
    Examples:
      # Entry Point A: Auto-voiceover from video
      hftool voiceover --auto --video demo.mp4 --output final.mp4

      # Auto with options
      hftool voiceover --auto --video demo.mp4 --output final.mp4 \\
          --style presentation --no-edit

      # Docker two-phase workflow
      hftool voiceover --auto --video demo.mp4 --output final.mp4 \\
          --save-script script.json --no-edit

      # Entry Point B: Re-voice existing narration
      hftool voiceover --revoice --video tutorial.mp4 --output revoiced.mp4

      # Entry Point C: Manual script
      hftool voiceover --script timing.srt --video input.mp4 --output final.mp4

      # Keep original audio (ducked) + voiceover
      hftool voiceover --script timing.srt --video input.mp4 --output final.mp4 --keep-audio

      # Speak every segment again (unchanged segments are reused by default)
      hftool voiceover --script timing.srt --output narration.wav --regenerate
    """
    from hftool.tasks.voiceover import VoiceoverTask
    from hftool.cli.commands.setup import ensure_pytorch_ready

    if not ensure_pytorch_ready():
        sys.exit(1)

    # Validate mode selection
    modes_selected = sum([mode_auto, mode_revoice, script is not None])
    if modes_selected == 0:
        click.echo(click.style(
            "Error: Specify one of --auto, --revoice, or --script",
            fg="red",
        ), err=True)
        sys.exit(1)
    if modes_selected > 1:
        click.echo(click.style(
            "Error: Only one of --auto, --revoice, or --script can be used at a time",
            fg="red",
        ), err=True)
        sys.exit(1)

    if (mode_auto or mode_revoice) and not video:
        click.echo(click.style(
            "Error: --auto and --revoice require --video",
            fg="red",
        ), err=True)
        sys.exit(1)

    task = VoiceoverTask(
        device=device,
        dtype=dtype,
        tts_model=tts_model,
        voice=voice,
        voice_ref=voice_ref,
        exaggeration=exaggeration,
        segments_dir=segments_dir,
        regenerate=regenerate,
        vlm_model=vlm_model,
        narration_style=style,
        scene_threshold=scene_threshold,
        no_edit=no_edit,
        save_script=save_script,
    )
    task.scene_grouping = not no_scene_grouping

    try:
        if mode_auto:
            task.run_auto(
                video_path=video,
                output_path=output,
                keep_audio=keep_audio,
                fit_narration=fit_narration,
            )
        elif mode_revoice:
            task.run_revoice(
                video_path=video,
                output_path=output,
                keep_audio=keep_audio,
                fit_narration=fit_narration,
            )
        else:
            task.run(
                script_path=script,
                output_path=output,
                video_path=video,
                keep_audio=keep_audio,
                normalize_script=normalize_script,
                fit_narration=fit_narration,
            )
    except Exception as e:
        click.echo(click.style(f"Error: {e}", fg="red"), err=True)
        suggestion = getattr(e, "suggestion", None)
        if suggestion:
            click.echo(f"Suggestion: {suggestion}", err=True)
        sys.exit(1)
    finally:
        task.cleanup()
