# Voiceover Pipeline

> [Back to docs index](README.md)

Turn a timed script into narration: speech per segment, loudness-normalized merge, and optionally muxing onto a
video. hftool can also write the script from a video.

| Mode | Flag | Input |
|------|------|-------|
| Script | `--script` | SRT or JSON file |
| Auto | `--auto` | A video |
| Re-voice | `--revoice` | A narrated video |

The [TUI](tui.md#voiceover) and `hftool docker run` need no extra install. For a native install:

```bash
pip install "hftool[with_voiceover,with_tts_kokoro]"    # script mode
pip install "hftool[with_auto_voiceover]"               # auto mode
pip install "hftool[with_stt]"                          # re-voice
```

Install `with_tts_phonon` or `with_tts_chatterbox` for those voices. ffmpeg must be installed.

## From a script

SRT:

```srt
1
00:00:02,000 --> 00:00:10,000
Welcome to the demo. This walkthrough shows how the dashboard works.

2
00:00:13,000 --> 00:00:25,000
The left sidebar holds the main navigation.
```

JSON:

```json
{
  "metadata": {"title": "Dashboard Demo", "style": "tutorial"},
  "segments": [
    {"id": 1, "start": "00:00:02.000", "end": "00:00:10.000", "text": "Welcome to the demo."}
  ]
}
```

```bash
# Audio only
hftool voiceover --script timing.srt --output narration.wav

# Onto a video, replacing its audio
hftool voiceover --script timing.srt --video input.mp4 --output final.mp4

# Keep the original audio, ducked, under the voiceover
hftool voiceover --script timing.srt --video input.mp4 --output final.mp4 --keep-audio
```

Every run generates all segments again. They are saved as `seg_NNN.wav` in `voiceover_segments` next to the output
(`--segments-dir` changes it).

## Voices

`--tts-model` takes `kokoro` (default), `phonon` or `chatterbox`. See [text-to-speech.md](text-to-speech.md).

```bash
hftool voiceover --script timing.srt --output narration.wav --voice am_michael
hftool voiceover --script timing.srt --output narration.wav --tts-model phonon --voice Everly
hftool voiceover --script timing.srt --output narration.wav \
    --tts-model chatterbox --voice-ref my-voice.wav --exaggeration 0.7
```

Defaults are `af_heart` for Kokoro and `Hadley` for Phonon.

## Options

| Option | Use |
|--------|-----|
| `--fit-narration` | Stop segments overlapping, and hold the last video frame so the final line is not cut off |
| `--normalize-script` | With `--script`: strip caption markup (numbering, bullets, markdown, spaced dashes) |
| `--no-edit` | Skip the script review |
| `--save-script PATH` | Save the generated script |

All flags: [cli-reference.md](cli-reference.md) or `hftool voiceover --help`.

## Auto mode

1. Detect scenes and extract keyframes.
2. A vision-language model describes each frame.
3. Related scenes are grouped (`--no-scene-grouping` keeps the raw cuts).
4. The model writes a timed script.
5. You review it.
6. Speech is generated and merged onto the video.

```bash
hftool voiceover --auto --video demo.mp4 --output final.mp4
hftool voiceover --auto --video demo.mp4 --output final.mp4 --style presentation --no-edit
```

On a native install without PySceneDetect, scenes are cut every 5 seconds. `--scene-threshold` (default 3.0)
tunes detection.

| Style | Narration |
|-------|-----------|
| `tutorial` (default) | Second person, step by step |
| `presentation` | Formal, measured |
| `demo` | Casual, feature-focused, energetic |
| `casual` | First person, conversational |
| `formal` | Third person, documentation style |

### Reviewing the script

Natively, the script opens in your `$EDITOR`. The [TUI](tui.md#voiceover) has an inline editor. In a container,
hftool writes the script (to `--save-script` or `generated_script.json`) and waits: edit the file on your host,
then press Enter.

```bash
hftool docker run -- voiceover --auto --video /workspace/demo.mp4 \
    --save-script /workspace/script.json --output /workspace/final.mp4
```

With `--no-edit` it does not wait. To redo the audio after editing the saved script:

```bash
hftool docker run -- voiceover --script /workspace/script.json \
    --video /workspace/demo.mp4 --output /workspace/final.mp4
```

### Vision-language models

`--vlm-model` takes a local model or `provider/model`.

| Value | Runs |
|-------|------|
| `qwen3-vl-8b` (default), `qwen3-vl-4b`, `qwen3-vl-2b`, `internvl3.5-8b` | Locally |
| `openai/<model>` | OpenAI, needs `OPENAI_API_KEY` |
| `google/<model>` | Google Gemini, needs `GOOGLE_API_KEY` |

```bash
hftool voiceover --auto --video demo.mp4 --output final.mp4 --vlm-model openai/gpt-4o-mini
```

**Cloud models send your video frames to that provider.** The SDK is installed on first use, and the API key is
passed into the container. If a Gemini model is unavailable, another Gemini model may be used.
`HFTOOL_CLOUD_VLM_TIMEOUT_MS` sets the request timeout (default 120000).

Model sizes: [vision-language.md](vision-language.md).

## Re-voice

The audio is extracted, transcribed with Whisper, offered for review and spoken again at the same timestamps.

```bash
hftool voiceover --revoice --video tutorial.mp4 --output revoiced.mp4
hftool voiceover --revoice --video tutorial.mp4 --output revoiced.mp4 \
    --tts-model chatterbox --voice-ref my-voice.wav
```
