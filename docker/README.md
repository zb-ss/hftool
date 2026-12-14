# hftool Docker Files

The Docker guide is [docs/docker.md](../docs/docker.md).

| File | Purpose |
|------|---------|
| `Dockerfile.rocm` | AMD ROCm image |
| `Dockerfile.cuda` | NVIDIA CUDA image |
| `Dockerfile.cpu` | CPU-only image |
| `docker-compose.yml` | Compose services for locally built images |

Build from a source checkout with `hftool docker build`, and run with `hftool docker run`.

The Compose services run as root, so files they write are owned by root on the host.
Prefer `hftool docker run`, which runs as your user.
