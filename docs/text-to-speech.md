# Text-to-Speech

> [Back to docs index](README.md)

In the [TUI](tui.md), choose Text-to-Speech, pick a model and type the text.

```bash
# Quick TTS with Kokoro (default — fast, lightweight, CPU-capable)
hftool -t tts -i "Hello, this is a test of the text to speech system." -o hello.wav

# Model options such as the voice go after a trailing "--"
hftool -t tts -m kokoro -i "A different voice." -o voice.wav -- --voice am_michael

# Phonon (small, fast on CPU, large voice catalog)
hftool -t tts -m phonon -i "Welcome to the product tour." -o tour.wav -- --voice Hadley

# Chatterbox TTS (higher quality, voice cloning, emotion control)
hftool -t tts -m chatterbox -i "Welcome to hftool." -o welcome.wav

# Chatterbox with voice cloning from a reference recording
hftool -t tts -m chatterbox -i "This sounds like you." -o cloned.wav \
       -- --voice_ref my-voice-sample.wav

# Bark (multi-language, sound effects)
hftool -t tts -m suno/bark -i "Bark handles sound effects." -o bark.wav

# Output as MP3 (requires ffmpeg)
hftool -t tts -i "This will be saved as MP3." -o output.mp3
```

**Supported models:**

| Model | Size | Speed | Voice Cloning | License | Best For |
|-------|------|-------|---------------|---------|----------|
| `kokoro` (default) | 0.33 GB | Very fast, runs on CPU | No | Apache 2.0 | Quick TTS, lightweight |
| `phonon` | 0.21 GB | About 1 s per sentence on CPU | No | Apache 2.0 | Narration with a consistent catalog voice |
| `ming-tts-0.5b` (experimental) | 3 GB | GPU (4.5 / 6 GB VRAM) | With a reference recording | MIT | Voice design and cloning |
| `chatterbox` | 3 GB | Fast on GPU | Yes (zero-shot) | MIT | Professional voiceovers, cloning |
| `bark-small` | 1.5 GB | Moderate | No | — | Sound effects, multi-language |
| `bark` | 4.2 GB | Slower | No | — | Full Bark quality |
| `mms-tts-eng` | 0.14 GB | Fast | No | — | Ultra-lightweight English |

Kokoro and Chatterbox load from the hftool models folder like every other catalog model. Each is downloaded once
(`hftool download -t text-to-speech -m kokoro`), and nothing is fetched into the Hugging Face cache.

Kokoro voices are the `voices/*.pt` files of that folder. `--voice` takes one name (`am_michael`), several names
joined with commas to blend them (`af_bella,af_nicole`), or the path of a voice file ending in `.pt`. An unknown
name stops the run and lists the voices in the folder.

Outside the Docker images, Kokoro's text processing installs the spaCy model `en_core_web_sm` on first use, which
needs network once. The Docker images include it.

The AMD ROCm Docker image includes the Chatterbox package, so in Docker only the model itself is downloaded.

Set options after `--`: Kokoro takes `--voice` and `--speed`; Chatterbox takes
`--voice_ref`, `--exaggeration`, `--cfg_weight` and `--temperature`.

#### Ming TTS (experimental)

Ming runs in its own [isolated environment](models.md#isolated-environments),
built on first use. The voiceover pipeline rejects it: `--tts-model ming-tts-0.5b` stops with an error before any
work starts.

```bash
hftool -t tts -m ming-tts-0.5b -i "Welcome to the tour." -o ming.wav -- --voice US_Emma
```

| Option | Use |
|--------|-----|
| `--ming_task` | `IP` (default, built-in voice), `VOICE_DESIGN`, `FREEFORM` or `TTS` (cloning) |
| `--voice` | Built-in voice for `IP` (default `US_Emma`) |
| `--style` | Voice description for `VOICE_DESIGN` |
| `--instruction` | Instruction for `FREEFORM` |
| `--prompt_wav_path`, `--prompt_text` | Reference recording and its text for `TTS` |
| `--language_id` | Default `English` |

#### Phonon voices and repeatable output

Phonon reads voices from the `gradium/phonon-voices` catalog (downloaded on first use).
The default is `Hadley`; calm narration voices include `Hadley`, `Everly` and `Preston`.

```bash
# A fixed seed with one CPU thread repeats a line exactly on every run
# (files may differ by one 16-bit rounding step, about -115 dB, which is inaudible)
hftool -t tts -m phonon -i "Line one of the script." -o line1.wav \
       -- --voice Preston --seed 1895 --threads 1

# The voiceover pipeline takes the same voice names
hftool voiceover --script narration.srt --output voiceover.wav --tts-model phonon --voice Everly
```

Write product names the way they should sound when the model mispronounces them
(for example `pip x` instead of `pipx`).

#### Voice Cloning with Chatterbox

Chatterbox can clone any voice from a short reference recording (5-30 seconds of clear speech):

```bash
# Record a voice sample (or use any WAV/MP3 with clear speech)
# Then use --voice-ref to clone that voice:

# Via the voiceover pipeline (recommended for multi-segment projects)
hftool voiceover --script narration.srt --output voiceover.wav \
       --tts-model chatterbox --voice-ref my-voice.wav

# Via direct TTS (single text input)
hftool -t tts -m chatterbox -i "Your text here" -o output.wav \
       -- --voice_ref my-voice.wav

# Control emotion intensity (0.0 = flat, 1.0 = very expressive)
hftool -t tts -m chatterbox -i "Exciting news!" -o excited.wav \
       -- --voice_ref my-voice.wav --exaggeration 0.7
```

JSON voiceover scripts can set a reference recording and an emotion per segment; see
[voiceover.md](voiceover.md#per-segment-voice-and-emotion).

**Tips for good voice cloning:**
- Use a clean recording with minimal background noise
- 5-30 seconds of natural speech works best
- Avoid music or other speakers in the reference
- WAV format at 24kHz+ recommended (MP3 also works)
