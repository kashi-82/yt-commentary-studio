"""Reuse finished work: the same video never gets analysed twice."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from studio.config import settings
from studio.schemas import AnalysisResult

ANALYSIS_VERSION = 2  # 2: Hindi and Urdu speech is no longer taken for English.


def digest(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def source_hash(path: Path, samples: int = 32, chunk: int = 1024 * 1024) -> str:
    """Fingerprint of size plus evenly spaced samples, so an 8 GB upload takes milliseconds."""
    size = path.stat().st_size
    sha = hashlib.sha256(str(size).encode())
    with path.open("rb") as handle:
        if size <= samples * chunk:
            for block in iter(lambda: handle.read(chunk), b""):
                sha.update(block)
        else:
            for index in range(samples):
                handle.seek((size - chunk) * index // (samples - 1))
                sha.update(handle.read(chunk))
    return sha.hexdigest()[:24]


def analysis_dir(source: Path, *, remove_vocals: bool) -> Path:
    key = digest(ANALYSIS_VERSION, source_hash(source), remove_vocals, settings.whisper_model)
    return settings.cache_dir / "analysis" / key


def load_analysis(folder: Path) -> AnalysisResult | None:
    try:
        result = AnalysisResult.model_validate_json((folder / "analysis.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    needed = [result.source_wav, result.ambient_wav, *(scene.keyframe for scene in result.scenes)]
    return result if all(Path(item).exists() for item in needed if item) else None


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def replace_atomic(temp: Path, dest: Path) -> Path:
    """Treat a file as finished only after the complete write has been renamed into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp.replace(dest)
    return dest


def save_analysis(folder: Path, result: AnalysisResult) -> None:
    write_atomic(folder / "analysis.json", result.model_dump_json(indent=2))


def _vision_file(folder: Path) -> Path:
    return folder / f"vision_{digest(settings.ollama_vision_model)}.json"


def load_summaries(folder: Path, analysis: AnalysisResult) -> None:
    try:
        saved = json.loads(_vision_file(folder).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if len(saved) == len(analysis.scenes):
        for scene, text in zip(analysis.scenes, saved):
            scene.summary = str(text or "")


def save_summaries(folder: Path, analysis: AnalysisResult) -> None:
    if any(scene.summary for scene in analysis.scenes):
        write_atomic(
            _vision_file(folder), json.dumps([scene.summary for scene in analysis.scenes], ensure_ascii=False)
        )


def cache_size() -> int:
    return sum(item.stat().st_size for item in settings.cache_dir.rglob("*") if item.is_file())


def clear_cache() -> int:
    freed = cache_size()
    for child in settings.cache_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
    return freed
