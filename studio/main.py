"""Local FastAPI studio served at http://localhost:8000."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from studio import __version__
from studio.config import settings
from studio.hardware import system_report
from studio.jobs import store
from studio.schemas import JobOptions
from studio.voices import catalog
from studio.vram import vram_manager

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title=settings.app_name, version=__version__)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    report = system_report()
    report["version"] = __version__
    report["vram"] = vram_manager.snapshot()
    return report


@app.get("/api/catalog")
def get_catalog() -> dict:
    return catalog()


@app.get("/api/jobs")
def list_jobs() -> dict:
    return {"jobs": [job.model_dump() for job in store.list()]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job.model_dump()


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    if not store.get(job_id):
        raise HTTPException(404, "Job not found")

    async def stream():
        last = None
        while True:
            job = store.get(job_id)
            if not job:
                break
            payload = job.model_dump()
            blob = json.dumps(payload, ensure_ascii=False)
            if blob != last:
                yield f"data: {blob}\n\n"
                last = blob
            if job.status in {"completed", "failed"}:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/jobs")
async def create_job(
    video: UploadFile = File(...),
    options_json: str = Form("{}"),
    music: UploadFile | None = File(None),
) -> dict:
    safe_name = Path(video.filename or "source.mp4").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        raise HTTPException(400, "Upload a video file (mp4, mov, mkv, webm, avi).")
    try:
        raw = json.loads(options_json or "{}")
        options = JobOptions.model_validate(raw)
    except Exception as exc:
        raise HTTPException(400, f"Invalid options: {exc}") from exc

    settings.ensure_dirs()
    temp = settings.upload_dir / f"incoming_{safe_name}"
    size = 0
    with temp.open("wb") as handle:
        while True:
            chunk = await video.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > settings.max_upload_bytes:
                temp.unlink(missing_ok=True)
                raise HTTPException(400, "File is larger than the 8 GB studio limit.")
            handle.write(chunk)

    if music and music.filename:
        music_dest = settings.upload_dir / f"music_{music.filename}"
        with music_dest.open("wb") as handle:
            handle.write(await music.read())
        options.background_music = str(music_dest)

    job = store.create(temp, safe_name, options)
    final_dir = settings.upload_dir / job.id
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / safe_name
    temp.replace(final_path)
    job.source_path = str(final_path)
    # Persist the moved path.
    store._update(job.id, source_path=str(final_path))
    return store.get(job.id).model_dump()  # type: ignore[union-attr]


@app.get("/media/{job_id}/{language}/{name}")
def media(job_id: str, language: str, name: str):
    safe_name = Path(name).name
    path = settings.export_dir / job_id / language / safe_name
    if not path.exists():
        raise HTTPException(404, "Export not found")
    return FileResponse(path)
