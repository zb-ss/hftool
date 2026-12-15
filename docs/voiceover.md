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

Segments are saved as `seg_NNN.wav` in `voiceover_segments` next to the output (`--segments-dir` changes it). A later
run [reuses the ones that did not change](#reusing-segments).

## Voices

`--tts-model` takes a text-to-speech model from the catalog; `kokoro` (default), `phonon` and `chatterbox` are the
usual choices (see [text-to-speech.md](text-to-speech.md)). The model is checked before any work starts. An unknown
name stops the run with the list of supported models, and Ming TTS (`ming-tts-0.5b`) is rejected because it runs
only in its isolated environment.

```bash
hftool voiceover --script timing.srt --output narration.wav --voice am_michael
hftool voiceover --script timing.srt --output narration.wav --tts-model phonon --voice Everly
hftool voiceover --script timing.srt --output narration.wav \
    --tts-model chatterbox --voice-ref my-voice.wav --exaggeration 0.7
```

Defaults are `af_heart` for Kokoro and `Hadley` for Phonon.

### Per-segment voice and emotion

A JSON script can set `voice` and `emotion` on a segment. SRT has no such fields.

```json
{"id": 2, "start": "00:00:13.000", "end": "00:00:25.000", "text": "And here is the result!",
 "voice": "am_michael", "emotion": "excited"}
```

`voice` replaces `--voice` (for Chatterbox: `--voice-ref`) for that segment. The voices of the segments that will be
generated are checked before any audio is generated. A voice the model cannot load, or a missing or unreadable
reference file, stops the run and names the segment. For Kokoro and Phonon a script voice must be a plain name
(letters, digits, `_` and `-`; Kokoro also accepts `,` to blend voices), never a path or file name.

| Model | Segment `voice` | Segment `emotion` |
|-------|-----------------|-------------------|
| `kokoro` | Voice name, e.g. `am_michael` | Ignored, with one warning |
| `phonon` | Voice name, e.g. `Everly` | Ignored, with one warning |
| `chatterbox` | Path to a reference recording to clone | Sets `exaggeration` |
| `bark`, `bark-small`, `mms-tts-eng` | Not supported (error) | Ignored, with one warning |

Chatterbox has one expressiveness setting, so `emotion` sets how strongly a line is delivered, not which emotion.
It takes a number from 0.0 to 1.0, or a name: `flat` 0.0, `calm` 0.25, `neutral` 0.4, `expressive` 0.6,
`excited` 0.8, `dramatic` 1.0. Segments without `emotion` use `--exaggeration`. Any other value is ignored with a
warning and the segment uses `--exaggeration`.

A relative reference path is resolved from the directory hftool runs in. Inside a container, use a path under the
mounted workspace. Each reference recording is processed once per run, however many segments use it, and a recording
that cannot be read stops the run before any audio is generated.

In the TUI these fields apply in From Script mode and in the script editor of Auto and Re-voice mode.

## Reusing segments

A run generates only the segments that changed. Each `seg_NNN.wav` has a `seg_NNN.json` beside it that records what
the audio was made from: the text sent to the model, the TTS model and its catalog revision, and the voice and
emotion settings in effect for that segment. A reference recording or voice file is identified by its content, so
replacing the file counts as a change.

A segment is generated again when any of these differ, when either file is missing or unreadable, or when the WAV is
not the file hftool wrote. Changing only a segment's timing reuses its audio.

Reuse follows the audio inputs, not the segment number. Inserting, deleting or renumbering lines reuses the audio
already in the folder: a line that moves to another number gets its WAV copied to the new `seg_NNN.wav`, and only new
or edited lines are generated. Segment ids must be unique, because each id names one file; a script that uses an id
twice is rejected before anything runs.

The log shows `reused` (with `audio from seg_NNN.wav` when it moved to another number) or `generated` for each
segment, and a total such as `Reused 12 of 14 segments`. When every segment is reused, the TTS model is not loaded.
A run that stops part-way keeps the segments it finished.

Reuse trusts the records in the segments folder. If the folder came from someone else (a shared or downloaded
project), delete it or run once with `--regenerate`.

`--regenerate` generates every segment again. Use it after upgrading a TTS package, after downloading a newer copy of
a model that has no pinned revision, or for a new take of the same lines (Chatterbox output varies between runs).

```bash
hftool voiceover --script timing.srt --output narration.wav --regenerate
```

Files of segments that are no longer in the script stay in the folder and are never merged. Deleting the folder
removes them.

## Options

| Option | Use |
|--------|-----|
| `--regenerate` | Generate every segment again instead of [reusing unchanged ones](#reusing-segments) |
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
