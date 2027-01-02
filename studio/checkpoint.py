"""Step-by-step job checkpoints so a shutdown can resume without redoing finished work."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from studio.cache import write_atomic
from studio.config import settings
from studio.ffmpeg_tools import media_duration, probe

VERSION = 1


def job_dir(job_id: str) -> Path:
    path = settings.jobs_dir / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_path(job_id: str) -> Path:
    return job_dir(job_id) / "checkpoint.json"


def load(job_id: str) -> dict[str, Any]:
    try:
        data = json.loads(checkpoint_path(job_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": VERSION, "stages": {}, "updated_at": 0.0}
    if data.get("version") != VERSION:
        return {"version": VERSION, "stages": {}, "updated_at": 0.0}
    data.setdefault("stages", {})
    return data


def save(job_id: str, data: dict[str, Any]) -> None:
    data = {**data, "version": VERSION, "updated_at": time.time()}
    write_atomic(checkpoint_path(job_id), json.dumps(data, indent=2, ensure_ascii=False))


def mark(job_id: str, stage: str, **fields: Any) -> dict[str, Any]:
    data = load(job_id)
    current = dict(data["stages"].get(stage) or {})
    current.update(fields)
    current["done"] = True
    current["at"] = time.time()
    data["stages"][stage] = current
    save(job_id, data)
    return data


def stage(job_id: str, name: str) -> dict[str, Any]:
    return dict(load(job_id).get("stages", {}).get(name) or {})


def done(job_id: str, name: str) -> bool:
    return bool(stage(job_id, name).get("done"))


def file_ready(path: Path | str | None, *, min_bytes: int = 64) -> bool:
    """A finished media file, not a leftover partial write."""
    if not path:
        return False
    target = Path(path)
    if not target.exists() or target.stat().st_size < min_bytes:
        return False
    if target.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".wav", ".m4a"}:
        try:
            if media_duration(target) <= 0:
                return False
            probe(target)
        except Exception:
            return False
    return True


def replace_ready(temp: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp.replace(dest)
    return dest


def settings_path() -> Path:
    return settings.data_dir / "studio_settings.json"


def studio_settings() -> dict[str, Any]:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.setdefault("auto_resume", True)
    return data


def save_studio_settings(**fields: Any) -> dict[str, Any]:
    data = studio_settings()
    data.update(fields)
    write_atomic(settings_path(), json.dumps(data, indent=2))
    return data
