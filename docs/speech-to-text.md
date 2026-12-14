# Speech-to-Text (ASR)

> [Back to docs index](README.md)

Transcribe audio with Whisper. The output is plain text.

```bash
hftool -t asr -i recording.wav -o transcript.txt
hftool -t asr -m whisper-small -i podcast.mp3 -o transcript.txt
```

Accepted formats: WAV, MP3, FLAC, OGG, M4A, WebM.

In the [TUI](tui.md), open the speech-to-text task and pick the audio file.

## Models

| Short name | Download |
|------------|----------|
| `whisper-large-v3` (default) | 3.1 GB |
| `whisper-large-v3-turbo` | 1.6 GB |
| `whisper-medium` | 1.5 GB |
| `whisper-small` | 0.5 GB |
| `whisper-base` | 0.15 GB |

To replace the narration of a video, see [re-voice](voiceover.md#re-voice).
