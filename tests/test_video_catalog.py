"""Offline checks that every video catalog entry carries the values the GPU placement planner needs."""

import pytest

from hftool.core.models import get_models_for_task

VIDEO_TASKS = ["text-to-video", "image-to-video"]


def _video_models():
    for task in VIDEO_TASKS:
        for key, info in get_models_for_task(task).items():
            yield pytest.param(info, id=f"{task}:{key}")


@pytest.mark.parametrize("info", list(_video_models()))
def test_video_entry_has_vram_and_size(info):
    assert info.min_vram_gb is not None and info.min_vram_gb > 0
    assert info.recommended_vram_gb is not None
    assert info.recommended_vram_gb >= info.min_vram_gb
    assert info.size_gb > 0


@pytest.mark.parametrize("task", VIDEO_TASKS)
def test_video_tasks_have_models(task):
    assert get_models_for_task(task)


def test_wan_entries_sharing_a_repo_share_values():
    t2v = get_models_for_task("text-to-video")["wan2.2-5b"]
    i2v = get_models_for_task("image-to-video")["wan2.2-5b-i2v"]
    assert t2v.repo_id == i2v.repo_id
    assert (t2v.size_gb, t2v.min_vram_gb, t2v.recommended_vram_gb) == (
        i2v.size_gb,
        i2v.min_vram_gb,
        i2v.recommended_vram_gb,
    )


@pytest.mark.parametrize("info", list(_video_models()))
def test_video_entry_never_installs_diffusers_from_git(info):
    assert not any(str(dep).startswith("git+") for dep in info.pip_dependencies)


@pytest.mark.parametrize(
    "task,key", [("text-to-video", "ltx2"), ("image-to-video", "ltx2-i2v")]
)
def test_ltx2_entries_are_marked_legacy(task, key):
    info = get_models_for_task(task)[key]
    assert info.status == "legacy"
    assert "Superseded" in info.description
    assert info.pip_dependencies == ["diffusers>=0.37.0"]
