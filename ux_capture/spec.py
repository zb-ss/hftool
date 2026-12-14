"""AppSpec for hftool, driving the Textual TUI deterministically under textual-pilot-mcp.

No module under ``hftool/`` binds a home-derived constant at import time. ``hftool/cli/main.py``
loads the user's dotenv file from the home directory at import time (``HFToolApp`` does not
import it), and ``Config`` caches loaded paths in its process singleton. Keeping all ``hftool``
imports inside ``build_app()`` and calling ``Config.reset()`` guarantees ephemeral ``$HOME``
isolation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

try:
    from textual_pilot_mcp import AppSpec, MonkeyPatch
except ImportError:  # keep the module importable (and its fakes testable) without the harness
    from dataclasses import dataclass, field

    @dataclass
    class MonkeyPatch:  # type: ignore[no-redef]
        target: str
        attr: str
        replacement: Any

    @dataclass
    class AppSpec:  # type: ignore[no-redef]
        factory: Any
        size: tuple = (80, 24)
        home_dir: str = "ephemeral"
        pre_launch_env: dict = field(default_factory=dict)
        monkey_patches: list = field(default_factory=list)
        rerender_action: Optional[str] = None
        output_dir: Optional[Path] = None
        title_template: str = "{scene}"
        quiescence_groups: tuple = ()

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_DOWNLOADED_REPOS = frozenset({
    "Tongyi-MAI/Z-Image-Turbo",
    "openai/whisper-large-v3",
})


def _fake_gpus() -> list:
    from hftool.core.device import GPUInfo

    return [
        GPUInfo(
            index=0,
            name="AMD Radeon RX 7900 XTX",
            vram_gb=24.0,
            pci_bus="0000:03:00.0",
            has_display=False,
            render_device="/dev/dri/renderD129",
            is_rocm=True,
            free_vram_gb=23.4,
            physical_index=1,
        ),
        GPUInfo(
            index=1,
            name="AMD Radeon RX 7900 XTX",
            vram_gb=24.0,
            pci_bus="0000:01:00.0",
            has_display=True,
            render_device="/dev/dri/renderD128",
            is_rocm=True,
            free_vram_gb=21.1,
            physical_index=0,
        ),
    ]


def _fake_system_info(self: Any) -> str:
    return "\n".join([
        "[cyan]Device:[/]   ROCm",
        "[cyan]GPU 1:[/]   AMD Radeon RX 7900 XTX · cuda:0 · 23.4/24.0 GB free",
        "[cyan]GPU 0:[/]   AMD Radeon RX 7900 XTX · cuda:1 · 21.1/24.0 GB free · display",
        "[cyan]Auto:[/]     physical 1 → cuda:0",
        "[cyan]PyTorch:[/]  2.15.0+rocm10.2",
        "",
        "[cyan]Docker:[/]   [green]Available[/]",
        "[cyan]Image:[/]    [green]Ready[/]",
    ])


def _fake_detect_hardware() -> Any:
    return SimpleNamespace(
        docker_available=True,
        compose_available=True,
        image_available=True,
        gpu_found=True,
        gpu_name="AMD Radeon RX 7900 XTX",
        recommended_image="hftool:rocm",
        can_use_docker=True,
    )


def _fake_download_status(repo_id: str, revision: Optional[str] = None) -> str:
    return "downloaded" if repo_id in _DOWNLOADED_REPOS else "not downloaded"


def _fake_model_download_status(info: Any) -> str:
    return _fake_download_status(info.repo_id, getattr(info, "revision", None))


def _fake_disk_usage() -> dict:
    return {"total_bytes": int(36.0 * 1024 ** 3), "total_str": "36.0 GB", "models": []}


def _fake_hub_models() -> list:
    from hftool.core.hub import HubModel

    return [
        HubModel(
            repo_id="black-forest-labs/FLUX.1-schnell",
            pipeline_tag="text-to-image",
            task="text-to-image",
            license="apache-2.0",
            size_gb=23.8,
            estimated_vram_gb=28.6,
            fit="multi_gpu",
            downloads=1_250_000,
            likes=4_820,
            gated=False,
            library="diffusers",
            sha="741f7c3ce8b383c54771c7003378a50191e9efe9",
            has_safetensors=True,
        ),
        HubModel(
            repo_id="openai/whisper-large-v3-turbo",
            pipeline_tag="automatic-speech-recognition",
            task="automatic-speech-recognition",
            license="mit",
            size_gb=1.6,
            estimated_vram_gb=1.9,
            fit="single_gpu",
            downloads=3_400_000,
            likes=2_910,
            gated=False,
            library="transformers",
            sha="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
            has_safetensors=True,
        ),
    ]


def _fake_search_hub(
    query: str = "",
    task: Optional[str] = None,
    license: Optional[str] = None,  # noqa: A002
    max_size_gb: Optional[float] = None,
    fits_vram_only: bool = False,
    **kwargs: Any,
) -> list:
    items = _fake_hub_models()
    q = (query or "").strip().lower()
    if q:
        items = [m for m in items if q in m.repo_id.lower() or q in (m.task or "").lower()]
    if task:
        items = [m for m in items if m.task == task]
    if license:
        items = [m for m in items if (m.license or "").lower() == license.lower()]
    if max_size_gb is not None:
        items = [m for m in items if m.size_gb is not None and m.size_gb <= max_size_gb]
    if fits_vram_only:
        items = [m for m in items if m.fit in ("single_gpu", "multi_gpu")]
    return items


def _fake_get_hub_model(repo_id: str) -> Any:
    for item in _fake_hub_models():
        if item.repo_id == repo_id:
            return item
    return _fake_hub_models()[0]


def _fake_check_model_updates(*args: Any, **kwargs: Any) -> list:
    from hftool.core.updates import ModelUpdateStatus, STATE_CURRENT, STATE_UPDATE_AVAILABLE

    return [
        ModelUpdateStatus(
            task="text-to-image",
            key="z-image-turbo",
            repo_id="Tongyi-MAI/Z-Image-Turbo",
            installed_revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            target_revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            upstream_revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            state=STATE_CURRENT,
            pinned=True,
        ),
        ModelUpdateStatus(
            task="automatic-speech-recognition",
            key="whisper-large-v3",
            repo_id="openai/whisper-large-v3",
            installed_revision="0000000000000000000000000000000000000001",
            target_revision="0000000000000000000000000000000000000002",
            upstream_revision="0000000000000000000000000000000000000002",
            state=STATE_UPDATE_AVAILABLE,
            pinned=False,
        ),
    ]


def _fake_preview_task(request: Any) -> Any:
    from hftool.core.models import get_default_model_info, get_model_info

    info = (
        get_model_info(request.task_name, request.model)
        if request.model
        else get_default_model_info(request.task_name)
    )
    status = _fake_model_download_status(info)
    return SimpleNamespace(
        gpu_adequate=True,
        gpu_message="GPU 1 (RX 7900 XTX, 23.4 GB free) selected",
        download_status=status,
        model_name=info.name,
        total_download_gb=info.size_gb,
    )


def _fake_runner_execute(self: Any) -> Any:
    from hftool.core.executor import TaskResult

    out_path = Path(self.request.output_path or (Path.home() / "output.png"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"fake-output")
    return TaskResult(
        success=True,
        output_path=str(out_path),
        seed=self.request.seed if self.request.seed is not None else 42,
        elapsed_s=1.2,
    )


def _fake_cloud_vlm_models(provider: str) -> List[str]:
    return [f"{provider}-demo-vision-1", f"{provider}-demo-vision-2"]


def build_app():
    """Construct HFToolApp after textual-pilot-mcp isolates $HOME and applies patches."""
    from hftool.core.config import Config
    from hftool.tui.app import HFToolApp

    Config.reset()
    # Provide a deterministic empty config/models layout inside the ephemeral $HOME.
    (Path(os.environ["HOME"]) / ".hftool" / "models").mkdir(parents=True, exist_ok=True)
    return HFToolApp()


_PATCHES: list[MonkeyPatch] = [
    MonkeyPatch(
        target="hftool.tui.widgets.system_info.SystemInfo",
        attr="_build_info",
        replacement=_fake_system_info,
    ),
    MonkeyPatch(
        target="hftool.utils.docker",
        attr="detect_hardware",
        replacement=_fake_detect_hardware,
    ),
    MonkeyPatch(
        target="hftool.core.device",
        attr="get_all_gpus",
        replacement=_fake_gpus,
    ),
    MonkeyPatch(
        target="hftool.core.download",
        attr="get_download_status",
        replacement=_fake_download_status,
    ),
    MonkeyPatch(
        target="hftool.core.download",
        attr="get_model_download_status",
        replacement=_fake_model_download_status,
    ),
    MonkeyPatch(
        target="hftool.core.download",
        attr="get_models_disk_usage",
        replacement=_fake_disk_usage,
    ),
    MonkeyPatch(
        target="hftool.core.hub",
        attr="search_hub",
        replacement=_fake_search_hub,
    ),
    MonkeyPatch(
        target="hftool.core.hub",
        attr="get_hub_model",
        replacement=_fake_get_hub_model,
    ),
    MonkeyPatch(
        target="hftool.core.updates",
        attr="check_model_updates",
        replacement=_fake_check_model_updates,
    ),
    MonkeyPatch(
        target="hftool.core.executor",
        attr="preview_task",
        replacement=_fake_preview_task,
    ),
    MonkeyPatch(
        target="hftool.tui.runner.TaskRunner",
        attr="execute",
        replacement=_fake_runner_execute,
    ),
    MonkeyPatch(
        target="hftool.io.vlm_providers",
        attr="list_cloud_vlm_models",
        replacement=_fake_cloud_vlm_models,
    ),
]


spec = AppSpec(
    factory=build_app,
    size=(140, 42),
    home_dir="ephemeral",
    pre_launch_env={
        "HFTOOL_CONFIG": "",
        "HFTOOL_MODELS_DIR": "",
        "HFTOOL_DEVICE": "",
        "HFTOOL_DTYPE": "",
        "HFTOOL_AUTO_DOWNLOAD": "",
        "HFTOOL_IN_DOCKER": "",
        "HFTOOL_HOST_MODELS_DIR": "",
        "HFTOOL_DOCKER_IMAGE": "",
        "HFTOOL_LAUNCHER_FEATURES": "",
        "HF_TOKEN": "",
        "HF_HUB_OFFLINE": "1",
    },
    monkey_patches=_PATCHES,
    rerender_action="action_refresh",
    output_dir=Path(__file__).resolve().parent / "captures",
    title_template="hftool — {scene}",
    quiescence_groups=("update-check", "find-search", "find-lookup"),
)
