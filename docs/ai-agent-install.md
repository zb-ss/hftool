# Install with an AI agent

> [Back to docs index](README.md)

Coding agents (Claude Code, Codex, Cursor, Gemini CLI, OpenCode and others)
can install and set up hftool for you. Copy the prompt below into your agent,
in a terminal on the machine where hftool should run.

The prompt makes the agent inspect your machine, pick the right install path
for your GPU and ask before anything that needs `sudo` or downloads more than
1 GB.

## The prompt

```text
Install and set up hftool on this computer. hftool is a terminal UI and CLI
for running Hugging Face models locally: images, video, speech and
transcription. Source and docs: https://github.com/zb-ss/hftool

Rules
- Ask me before anything that needs sudo, installs system packages, changes
  group membership or touches GPU drivers. Never install, remove or change
  GPU drivers.
- Ask me before any download larger than 1 GB and tell me its size first.
  The ROCm Docker image is about 13 GB; models are 0.2 to 50 GB each.
- Never print, log or commit access tokens or API keys.
- If a step fails twice, stop and show me the error. Do not edit hftool's
  code or force-reinstall system packages to get past it.

1. Inspect the machine and tell me what you find:
   - OS, version and CPU architecture.
   - GPUs: on Linux `lspci | grep -iE 'vga|3d|display'`, on macOS
     `system_profiler SPDisplaysDataType`.
   - Whether `docker info` works without sudo.
   - `python3 --version` (3.10 or newer), and whether pipx and ffmpeg are
     installed.
   - Free disk space in my home directory.
   On Windows, stop here and tell me: these steps cover Linux and macOS.

2. Pick one install path, tell me which one and why, then follow it.

   A. Linux with an AMD GPU (recommended): Docker.
      hftool runs models in its published ROCm image, so the host needs no
      PyTorch or ROCm. Docker must work without sudo; if it doesn't, tell
      me what is missing and wait.
        pipx install hftool
        hftool docker status     # GPU, image name, whether it is present
        hftool docker pull       # about 13 GB: ask me first
        hftool docker status     # should now report the image as available

   B. Linux with an NVIDIA GPU: native install (CUDA PyTorch from PyPI).
        pipx install --python python3.12 "hftool[all,with_tts_kokoro]"
        hftool doctor            # PyTorch and the GPU should be found
      ffmpeg must be installed on the host.

   C. macOS on Apple Silicon: native install (Metal).
        brew install ffmpeg pipx  # ask me first
        pipx install --python python3.12 "hftool[all,with_tts_kokoro]"
        hftool doctor

   D. No usable GPU: native CPU install (slow; small models only).
        pipx install --python python3.12 "hftool[all,with_tts_kokoro]"
        pipx runpip hftool uninstall -y torch torchvision torchaudio
        pipx runpip hftool install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        hftool doctor
      ffmpeg must be installed on the host.

   Paths B to D: hftool is tested with Python 3.10 to 3.12. If python3.12
   is missing, use 3.10 or 3.11 instead.

3. Check the setup with a dry run (no download, no model load):
     Path A:      hftool docker run -- -t tts -m kokoro -i "Hello from hftool" -o hello.wav --dry-run
     Paths B-D:   hftool -t tts -m kokoro -i "Hello from hftool" -o hello.wav --dry-run

4. Offer me one small real run and wait for my yes. It downloads the Kokoro
   text-to-speech model, about 300 MB. HFTOOL_AUTO_DOWNLOAD=1 answers hftool's
   own download question, which you cannot answer without a terminal:
     Path A:      HFTOOL_AUTO_DOWNLOAD=1 hftool docker run -- -t tts -m kokoro -i "Hello from hftool" -o hello.wav
     Paths B-D:   HFTOOL_AUTO_DOWNLOAD=1 hftool -t tts -m kokoro -i "Hello from hftool" -o hello.wav
   Then confirm that hello.wav exists and is not empty.

5. Report back:
   - The path you used, what you installed and where.
   - How I start hftool: `hftool tui` on path A, `hftool tui --native` on
     paths B to D, plus one CLI example for my setup.
   - Anything left for me to do, for example a Hugging Face token for gated
     models (see docs/models.md in the repository).
```

## What the agent does

| Step | What happens | Asks you first |
|------|--------------|----------------|
| 1 | Reads the OS, GPUs, Docker, Python, pipx, ffmpeg and free disk space | No |
| 2 | Installs hftool with pipx; on AMD Linux it pulls the 13 GB Docker image | Yes, for `sudo`, system packages and the image |
| 3 | Runs a dry run: shows the model, download size and GPU without downloading | No |
| 4 | Generates `hello.wav` with Kokoro (about 300 MB download) | Yes |
| 5 | Summarises what was installed and how to start hftool | No |

## Notes

- **AMD GPUs** use Docker because the published image carries a tested
  ROCm and PyTorch stack, isolated from your graphics drivers. For a native
  ROCm install instead, see [GPU Setup](gpu-setup.md).
- **NVIDIA GPUs and CPU-only machines** have no published image; the
  native install is the simple path. To run them in Docker anyway, build the
  image from a source checkout; see [Docker Guide](docker.md).
- **Models download on first use.** hftool asks before a download and stops
  with an error when there is no terminal to ask in. The prompt therefore makes
  the agent ask you first and then set `HFTOOL_AUTO_DOWNLOAD=1` for that one run.
