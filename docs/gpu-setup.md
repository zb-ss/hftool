# GPU Setup

> [Back to docs index](README.md)

Native driver and PyTorch setup for the plain CLI (`hftool -t ...`) and `hftool tui --native`. If you only use
`hftool tui` or `hftool docker run`, you need the GPU driver and Docker, not PyTorch. See the
[Docker guide](docker.md).

Install hftool first ([Installation](installation.md)). Then check your system:

```bash
hftool doctor    # Python, PyTorch, GPU, ffmpeg and configuration
hftool setup     # wizard that installs a PyTorch build for your hardware
```

With a pipx install, replace `pip` in the commands below with `pipx runpip hftool`.

## AMD ROCm

You need the `amdgpu` kernel driver and ROCm libraries. Replace any other PyTorch build with the ROCm one:

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm10.0
```

### Architecture override

Some cards need `HSA_OVERRIDE_GFX_VERSION`. Try without it first.

| Cards | Architecture | Value if needed |
|-------|--------------|-----------------|
| RX 7900 / 7800 / 7700 / 7600 | gfx1100 to gfx1102 | `11.0.0` to `11.0.2` |
| RX 6000 series | gfx1030 to gfx1032 | `10.3.0` |

### ROCm libraries from Ollama

If you have [Ollama](https://ollama.com), you can use its bundled ROCm libraries. Add this to `~/.hftool/.env`:

```bash
HFTOOL_ROCM_PATH=/usr/local/lib/ollama/rocm
```

Check where your Ollama keeps them. hftool adds the directory to `LD_LIBRARY_PATH`.

## NVIDIA CUDA

Install the NVIDIA driver, then PyTorch:

```bash
pip install torch torchvision torchaudio
```

For a specific CUDA version, use the selector on [pytorch.org](https://pytorch.org/get-started/locally/).

## Apple Silicon (MPS)

```bash
pip install torch torchvision torchaudio
```

hftool uses MPS automatically, with `float16`. Start the TUI with `hftool tui --native`. If an operation is not
supported on MPS, let PyTorch run it on the CPU:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## CPU Only

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Use small models ([Hardware guide](hardware.md)) and fewer steps:

```bash
hftool -t t2i -m sdxl -i "A cat" -o cat.png -- --num_inference_steps 10
```

## Multiple GPUs

hftool chooses GPUs automatically. Override with `--gpu 1`, `--gpu 0,1` or `--gpu all`. See
[GPU placement](gpu-placement.md).

## Troubleshooting

### GPU not detected

Run `hftool doctor`, then check the driver and PyTorch:

```bash
rocminfo      # AMD
nvidia-smi    # NVIDIA
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Use the Python that hftool is installed in. If it prints `False`, you probably have the wrong PyTorch build.
Uninstall it and install the one for your GPU.

### Permission denied on `/dev/kfd`

```bash
sudo usermod -aG video,render $USER    # then log out and back in
```

### Out of memory

Use a smaller model, lower the resolution, or offload to system RAM:

```bash
hftool -t t2i -i "A cat" -o cat.png -- --width 512 --height 512
HFTOOL_CPU_OFFLOAD=1 hftool -t t2i -i "A cat" -o cat.png    # 2 = sequential: slower, less VRAM
```

### Device mismatch errors with several GPUs

```bash
hftool -t t2i -i "A cat" -o cat.png --gpu 0
```

### Noisy warnings

hftool hides most library warnings. Set `HFTOOL_DEBUG=1` to see them. Other variables, such as `MIOPEN_LOG_LEVEL`,
are in [Environment variables](environment.md).
