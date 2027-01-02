"""Crash-safe checkpoints, pause/resume, and interrupted jobs after a restart."""

from __future__ import annotations

import json
import time
from pathlib import Path

from studio.checkpoint import file_ready, load, mark
from studio.jobs import JobStore
from studio.schemas import JobOptions, JobRecord
from studio.voiceover import record_lines
from studio.tts.router import TTSRouter
from studio.schemas import EditCue


def test_partial_media_is_not_treated_as_finished(tmp_path: Path) -> None:
    empty = tmp_path / "clip.mp4"
    empty.write_bytes(b"not a video")
    assert not file_ready(empty)
    missing = tmp_path / "gone.wav"
    assert not file_ready(missing)


def test_checkpoint_round_trip(studio_dirs: Path) -> None:
    mark("jobresume", "analysis", folder="cache")
    saved = load("jobresume")
    assert saved["stages"]["analysis"]["done"] is True
    assert saved["stages"]["analysis"]["folder"] == "cache"


def test_restart_marks_running_jobs_interrupted(studio_dirs: Path) -> None:
    source = settings_source(studio_dirs)
    job = JobRecord(
        id="cut01",
        status="running",
        stage="voice",
        source_name="a.mp4",
        source_path=str(source),
        options=JobOptions(languages=["en"]),
        created_at=time.time(),
        updated_at=time.time(),
    )
    (studio_dirs / "jobs_dir" / "cut01.json").write_text(job.model_dump_json(), encoding="utf-8")
    store = JobStore()
    loaded = store.get("cut01")
    assert loaded is not None
    assert loaded.status == "interrupted"
    assert "Resume" in loaded.message


def test_pause_and_resume_keep_the_job(studio_dirs: Path, monkeypatch) -> None:
    started = {"n": 0}

    def fake_run(job, progress):
        started["n"] += 1
        progress("voice", 0.6, "recording")
        from studio.ffmpeg_tools import raise_if_cancelled

        while True:
            raise_if_cancelled()
            time.sleep(0.02)

    monkeypatch.setattr("studio.jobs.run_job", fake_run)
    store = JobStore()
    source = settings_source(studio_dirs)
    job_id = store.create(source, "a.mp4", JobOptions(languages=["en"]), job_id="pause01").id
    _wait(store, job_id, "running")
    store.pause(job_id)
    paused = _wait(store, job_id, "paused")
    assert paused.status == "paused"
    store.resume(job_id)
    _wait(store, job_id, "running")
    store.cancel(job_id)
    _wait(store, job_id, "cancelled")
    assert started["n"] >= 2


def test_finished_voice_lines_are_reused(studio_dirs: Path, tmp_path: Path) -> None:
    cues = [
        EditCue(start=0, end=1, source_start=0, source_end=1, narration="First kept line."),
        EditCue(start=1, end=2, source_start=1, source_end=2, narration="Second kept line."),
    ]
    dest = tmp_path / "voice_raw.wav"
    router = TTSRouter()
    first = record_lines(router, cues, dest, language="en", voice_id="fallback:en", allow_fallback=True)
    assert dest.exists() and first.duration > 0
    progress = json.loads((tmp_path / "voice_progress.json").read_text(encoding="utf-8"))
    assert progress["done"] == 2
    again = [
        EditCue(start=0, end=1, source_start=0, source_end=1, narration="First kept line."),
        EditCue(start=1, end=2, source_start=1, source_end=2, narration="Second kept line."),
    ]
    logs: list[str] = []
    second = record_lines(router, again, dest, language="en", voice_id="fallback:en", allow_fallback=True, log=logs.append)
    assert second.duration == first.duration
    assert any("Reused 2 of 2" in item for item in logs)


def settings_source(studio_dirs: Path) -> Path:
    source = studio_dirs / "uploads" / "one" / "a.mp4"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"v" * 200)
    return source


def _wait(store: JobStore, job_id: str, *states: str) -> JobRecord:
    for _ in range(150):
        job = store.get(job_id)
        if job and job.status in states:
            return job
        time.sleep(0.04)
    raise AssertionError(store.get(job_id).status)
