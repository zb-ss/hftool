# Speech-to-Text (ASR)

> [Back to docs index](README.md)

Transcribe audio with Whisper. The output is plain text, JSON or SRT subtitles.

```bash
hftool -t asr -i recording.wav -o transcript.txt
hftool -t asr -m whisper-small -i podcast.mp3 -o transcript.txt
```

Accepted formats: WAV, MP3, FLAC, OGG, M4A, WebM.

In the [TUI](tui.md), open the speech-to-text task and pick the audio file.

## Output formats

The transcript format follows the output file extension: `.srt` writes SRT subtitles, `.json` writes JSON, and any
other extension writes plain text.

```bash
hftool -t asr -i speech.wav -o speech.srt
hftool -t asr -i speech.wav -o speech.json
```

To choose the format yourself, pass `--format` after `--`. It wins over the extension, and the file name is not
changed:

```bash
hftool -t asr -i speech.wav -o subtitles.txt -- --format srt
```

| Format | Content |
|--------|---------|
| `text` (default) | The transcript as plain text |
| `json` | The model result: `text`, plus `chunks` with timestamps when you add `--return_timestamps true` |
| `srt` | Numbered subtitle cues with start and end times |

SRT output asks the model for timestamps by itself. Add `-- --return_timestamps word` for one cue per word. Any other
`--format` value stops the run with an error before transcription starts; a model that is not downloaded yet is still
fetched first.

## Models

| Short name | Download |
|------------|----------|
| `whisper-large-v3` (default) | 3.1 GB |
| `whisper-large-v3-turbo` | 1.6 GB |
| `whisper-medium` | 1.5 GB |
| `whisper-small` | 0.5 GB |
| `whisper-base` | 0.15 GB |

To replace the narration of a video, see [re-voice](voiceover.md#re-voice).
