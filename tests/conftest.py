from __future__ import annotations

from pathlib import Path

import pytest

from studio.config import settings
from studio.ffmpeg_tools import make_synthetic_video


@pytest.fixture(scope="session", autouse=True)
def _test_render_profile() -> None:
    """Keep CI/Linux renders fast while exercising the same filter graph."""
    settings.longform_width = 640
    settings.longform_height = 360
    settings.shorts_width = 360
    settings.shorts_height = 640
    settings.output_fps = 24
    settings.x264_preset = "ultrafast"


@pytest.fixture(autouse=True)
def _own_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never read or fill the user's cache and presets."""
    root = tmp_path_factory.mktemp("studio")
    for name in ("cache_dir", "presets_dir"):
        (root / name).mkdir()
        monkeypatch.setattr(settings, name, root / name)


@pytest.fixture()
def tmp_media(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def synthetic_video(tmp_path: Path) -> Path:
    dest = tmp_path / "source.mp4"
    make_synthetic_video(dest, duration=3.2, width=640, height=360, fps=24, with_audio=True)
    return dest
