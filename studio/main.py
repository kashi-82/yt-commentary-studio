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
from studio.schemas import JobOptions, PreviewRequest
from studio.voices import catalog, language_info, resolve_language, search_catalog, voices_payload
from studio.tts.router import TTSRouter
from studio.updater import apply_update, current_revision, update_status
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
    report["revision"] = current_revision()
    return report


@app.get("/api/catalog")
def get_catalog(
    q: str = "",
    engine: str | None = None,
    gender: str | None = None,
    pinned: bool = False,
    top: bool = False,
    refresh: bool = False,
) -> dict:
    if refresh:
        catalog(refresh=True)
    if q or engine or gender or pinned or top:
        return search_catalog(q, engine=engine, gender=gender, pinned_only=pinned, top_only=top)
    return catalog()


@app.get("/api/voices")
def get_voices(
    q: str = "",
    engine: str | None = None,
    gender: str | None = None,
    language: str | None = None,
    top: bool = False,
    refresh: bool = False,
) -> dict:
    payload = voices_payload(refresh=refresh)
    voices = payload["voices"]
    if language:
        locale = resolve_language(language)
        voices = [item for item in voices if item.get("language") == locale or item.get("locale") == locale]
    needle = (q or "").strip().lower()
    if needle:
        voices = [
            item
            for item in voices
            if needle
            in " ".join(
                str(item.get(key, ""))
                for key in ("id", "label", "display_label", "voice", "engine", "gender", "locale", "country", "language_name", "tier", "badge")
            ).lower()
        ]
    if engine:
        voices = [item for item in voices if item.get("engine") == engine]
    if gender:
        voices = [item for item in voices if str(item.get("gender", "")).lower() == gender.lower()]
    if top:
        voices = [item for item in voices if item.get("tier") in {"ultra", "recommended"}]
    payload["voices"] = voices
    payload["counts"] = {**payload["counts"], "filtered_voices": len(voices)}
    return payload


@app.post("/api/catalog/refresh")
def refresh_catalog() -> dict:
    return catalog(refresh=True)


@app.post("/api/preview")
def preview_voice(payload: PreviewRequest) -> FileResponse:
    language = payload.language or "en-US"
    voice_id = (payload.voice_id or "").strip()
    text = (payload.text or "").strip() or _preview_line(language)
    if not voice_id:
        raise HTTPException(400, "voice_id is required")
    settings.ensure_dirs()
    preview_dir = settings.data_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in voice_id)[:80]
    dest = preview_dir / f"{safe}.wav"
    try:
        TTSRouter().synthesize(
            text,
            dest,
            language=language,
            voice_id=voice_id,
            allow_fallback=False,
        )
    except Exception as exc:
        raise HTTPException(503, f"Voice preview failed: {exc}") from exc
    return FileResponse(dest, media_type="audio/wav", filename=f"{safe}.wav")


def _preview_line(language: str) -> str:
    iso = language_info(language).get("iso") or "en"
    lines = {
        "en": "This is a preview of the studio commentary voice.",
        "ur": "یہ اسٹوڈیو کمنٹری آواز کا پیش منظر ہے۔",
        "hi": "यह स्टूडियो कमेंट्री आवाज़ का पूर्वावलोकन है।",
        "ar": "هذه معاينة لصوت التعليق في الاستوديو.",
        "es": "Esta es una vista previa de la voz de comentario.",
        "fr": "Voici un aperçu de la voix de commentaire.",
        "de": "Das ist eine Vorschau der Kommentarstimme.",
        "tr": "Bu, stüdyo anlatım sesinin kısa bir önizlemesidir.",
        "ja": "これはスタジオ解説ボイスのプレビューです。",
        "zh": "这是解说旁白音色的试听。",
        "ru": "Это короткий пример голоса для комментария.",
        "ko": "스튜디오 해설 목소리 미리듣기입니다.",
        "id": "Ini pratinjau suara komentar studio.",
        "pt": "Esta é uma prévia da voz de comentário.",
        "it": "Questa è un'anteprima della voce di commento.",
    }
    return lines.get(iso, lines["en"])


@app.get("/api/system/update-status")
def system_update_status() -> dict:
    return update_status(fetch=True)


@app.post("/api/system/update")
def system_update() -> dict:
    running = [job.id for job in store.list() if job.status in {"queued", "running"}]
    if running:
        raise HTTPException(409, "A render is running. Wait for it to finish before updating.")
    result = apply_update()
    if not result["ok"]:
        raise HTTPException(500, result.get("detail") or "Update failed")
    return result


@app.post("/api/system/restart")
def system_restart() -> dict:
    running = [job.id for job in store.list() if job.status in {"queued", "running"}]
    if running:
        raise HTTPException(409, "A render is running. Wait for it to finish before restarting.")

    def _restart() -> None:
        import os
        import sys
        import time

        time.sleep(0.4)
        os.execv(sys.executable, [sys.executable, "-m", "studio"])

    import threading

    threading.Thread(target=_restart, name="ytcs-restart", daemon=True).start()
    return {"ok": True, "restarting": True}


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
