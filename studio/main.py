"""Local FastAPI studio served at http://localhost:8000."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from studio import __version__
from studio.caption_preview import caption_preview
from studio.captions import LOOKS
from studio.template_preview import template_preview
from studio.templates import CATEGORIES, TEMPLATES
from studio.config import settings
from studio.hardware import system_report
from studio.cache import cache_size, clear_cache
from studio.checkpoint import save_studio_settings, studio_settings
from studio.jobs import JobStateError, store
from studio.source_frame import preview_footage
from studio.link_import import (
    VIDEO_TYPES,
    LinkError,
    clean_link,
    installed_browsers,
    link_settings,
    maybe_update_downloader,
    save_link_settings,
    site_name,
    upgrade_downloader,
)
from studio.presets import delete_preset, list_presets, save_preset
from studio.schemas import CaptionStyle, EditTemplate, ChannelPreset, JobOptions, PreviewRequest, ScriptEdit
from studio.script_lint import lint_lines
from studio.voices import catalog, language_info, resolve_language, search_catalog, voices_payload, with_mood
from studio.tts.router import TTSRouter
from studio.updater import apply_update, current_revision, update_status
from studio.vram import vram_manager

STATIC = Path(__file__).resolve().parent / "static"

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if "pytest" not in sys.modules and os.environ.get("YTCS_SKIP_DOWNLOADER_UPDATE") != "1":
        threading.Thread(target=maybe_update_downloader, name="ytcs-ytdlp", daemon=True).start()
    yield


app = FastAPI(title=settings.app_name, version=__version__, lifespan=_lifespan)
# Read once, so an open studio keeps the page that fits its code until it restarts into an update.
PAGE_FILES = {path.relative_to(STATIC).as_posix(): path.read_bytes() for path in STATIC.rglob("*") if path.is_file()}
RUN_ID = uuid.uuid4().hex


@app.get("/static/{name:path}")
def static_file(name: str) -> Response:
    if name not in PAGE_FILES:
        raise HTTPException(404, "Not found")
    kind = {"js": "text/javascript", "svg": "image/svg+xml", "ico": "image/x-icon"}.get(name.rsplit(".", 1)[-1])
    return Response(PAGE_FILES[name], media_type=kind or mimetypes.guess_type(name)[0])


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    page = PAGE_FILES["index.html"].decode("utf-8")
    for name in ("css/studio.css", "js/studio.js"):
        # The new address stops the browser from keeping an old version after an update.
        page = page.replace(f"/static/{name}", f"/static/{name}?v={RUN_ID[:8]}")
    return HTMLResponse(page)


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


@app.get("/api/caption-styles")
def caption_styles() -> dict:
    return {"styles": [{"name": look.name, "blurb": look.blurb} for look in LOOKS.values()]}


@app.get("/api/caption-preview")
def caption_sample(
    style: CaptionStyle,
    color: Annotated[str, Query(pattern=r"^#[0-9A-Fa-f]{6}$")] = "#FFD700",
    language: str = "en-US",
    shape: Literal["shorts", "long", "card"] = "card",
) -> FileResponse:
    try:
        path = caption_preview(style, color=color, language=language, shape=shape)
    except Exception as exc:
        raise HTTPException(503, f"Caption preview failed: {exc}") from exc
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/templates")
def templates() -> dict:
    return {
        "templates": [
            {
                "name": item.name,
                "blurb": item.blurb,
                "suits": item.suits,
                "category": item.category,
                "captions": {"shorts": item.captions_shorts, "long": item.captions_long},
                "color": item.color,
            }
            for item in TEMPLATES.values()
        ],
        "categories": list(CATEGORIES),
    }


@app.get("/api/template-preview")
def template_sample(name: EditTemplate, shape: Literal["shorts", "long"] = "shorts") -> FileResponse:
    try:
        path = template_preview(name, shape=shape)
    except Exception as exc:
        raise HTTPException(503, f"Template preview failed: {exc}") from exc
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/preview")
def preview_voice(payload: PreviewRequest) -> FileResponse:
    language = payload.language or "en-US"
    voice_id = with_mood((payload.voice_id or "").strip(), payload.mood, payload.style)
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
            speed=payload.speed,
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
def system_update_status(fetch: bool = True) -> dict:
    return update_status(fetch=fetch)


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
        time.sleep(0.4)
        # os.execv does not quote paths on Windows, so it fails in a folder with spaces.
        # The app window has no terminal, so its messages keep going to the log file.
        in_app = os.environ.get("YTCS_APP_WINDOW") == "1"
        log = (settings.data_dir / "studio.log").open("a", encoding="utf-8") if in_app else None
        subprocess.Popen(
            [sys.executable, "-m", "studio"],
            cwd=settings.root,
            stdin=subprocess.DEVNULL if in_app else None,
            stdout=log,
            stderr=subprocess.STDOUT if in_app else None,
        )
        os._exit(0)

    threading.Thread(target=_restart, name="ytcs-restart", daemon=True).start()
    return {"ok": True, "restarting": True}


@app.get("/api/ping")
def ping() -> dict:
    return {"app": settings.app_name, "run": RUN_ID}


@app.post("/api/system/quit")
def system_quit() -> dict:
    """Used by the app window when it closes. A studio started in a terminal keeps running."""
    if os.environ.get("YTCS_APP_WINDOW") != "1":
        raise HTTPException(403, "This studio was not started by the app window.")
    if any(job.status in {"queued", "running"} for job in store.list()):
        raise HTTPException(409, "A render is running.")
    threading.Timer(0.4, os._exit, args=(0,)).start()
    return {"ok": True}


@app.post("/api/system/update-downloader")
def update_downloader() -> dict:
    if any(job.status in {"queued", "running"} for job in store.list()):
        raise HTTPException(409, "A render is running. Wait for it to finish first.")
    result = upgrade_downloader()
    if not result["ok"]:
        raise HTTPException(503, "The link downloader could not be updated. Check the internet connection.")
    return {"changed": result["changed"], "yt_dlp": result["yt_dlp"], "yt_dlp_ejs": result["yt_dlp_ejs"]}


@app.get("/api/system/link-settings")
def get_link_settings() -> dict:
    return {**link_settings(), "browsers": installed_browsers()}


@app.put("/api/system/link-settings")
def put_link_settings(payload: dict) -> dict:
    try:
        saved = save_link_settings(str(payload.get("cookie_browser") or "auto"))
    except LinkError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**saved, "browsers": installed_browsers()}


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
            if job.status not in {"queued", "running"}:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/jobs")
async def create_job(
    video: UploadFile | None = File(None),
    link: str = Form(""),
    options_json: str = Form("{}"),
    music: UploadFile | None = File(None),
) -> dict:
    if bool(video and video.filename) == bool(link.strip()):
        raise HTTPException(400, "Add a video file or a link.")
    if link.strip():
        try:
            link = clean_link(link)
        except LinkError as exc:
            raise HTTPException(400, str(exc)) from exc
    safe_name = site_name(link) if link else Path(video.filename).name
    if not link and Path(safe_name).suffix.lower() not in VIDEO_TYPES:
        raise HTTPException(400, "Upload a video file (mp4, mov, mkv, webm, avi).")
    try:
        raw = json.loads(options_json or "{}")
        options = JobOptions.model_validate(raw)
    except Exception as exc:
        raise HTTPException(400, f"Invalid options: {exc}") from exc

    settings.ensure_dirs()
    # The file is in place before the job is queued, so the worker never sees a half-moved upload.
    job_id = uuid.uuid4().hex[:12]
    folder = settings.upload_dir / job_id
    folder.mkdir(parents=True, exist_ok=True)
    source = None if link else folder / safe_name
    try:
        if source:
            await _receive(video, source)
        options.background_music = None
        if music and music.filename:
            music_dest = folder / f"music_{Path(music.filename).name}"
            await _receive(music, music_dest)
            options.background_music = str(music_dest)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return store.create(source, safe_name, options, job_id=job_id, source_url=link).model_dump()


async def _receive(upload: UploadFile, dest: Path) -> None:
    size = 0
    with dest.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_upload_bytes:
                raise HTTPException(400, "File is larger than the 8 GB studio limit.")
            handle.write(chunk)


@contextmanager
def _job_errors():
    try:
        yield
    except KeyError as exc:
        raise HTTPException(404, "Job not found") from exc
    except JobStateError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    with _job_errors():
        store.cancel(job_id)
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/pause")
def pause_job(job_id: str) -> dict:
    with _job_errors():
        store.pause(job_id)
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str) -> dict:
    with _job_errors():
        store.resume(job_id)
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str, new_script: bool = False) -> dict:
    with _job_errors():
        store.retry(job_id, new_script=new_script)
    return get_job(job_id)


@app.get("/api/jobs/{job_id}/detect")
def job_detect_frame(job_id: str):
    from studio.projects import work_dir

    path = work_dir(job_id) / "source_detect.jpg"
    if not path.exists():
        raise HTTPException(404, "No source-frame preview for this job yet.")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/source-frame")
async def source_frame_preview(video: UploadFile = File(...)) -> dict:
    """A debug frame of the detected footage region and overlay text, before a job starts."""
    name = Path(video.filename or "source.mp4").name
    if Path(name).suffix.lower() not in VIDEO_TYPES:
        raise HTTPException(400, "Choose a video file (mp4, mov, mkv, webm, avi).")
    folder = settings.data_dir / "previews" / f"frame_{uuid.uuid4().hex[:10]}"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / name
    try:
        await _receive(video, source)
        preview = folder / "source_detect.jpg"
        payload = preview_footage(source, preview)
        payload["preview"] = f"/api/source-frame/{folder.name}.jpg"
        return payload
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(503, f"The source frame could not be checked: {exc}") from exc


@app.get("/api/source-frame/{name}")
def source_frame_image(name: str):
    safe = Path(name).name
    folder = safe.removesuffix(".jpg")
    path = settings.data_dir / "previews" / folder / "source_detect.jpg"
    if not path.exists():
        raise HTTPException(404, "Preview not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/system/export-settings")
def get_export_settings() -> dict:
    from studio.projects import destination_root

    try:
        root = destination_root()
    except ValueError:
        root = settings.export_dir
    return {"export_root": str(root)}


@app.put("/api/system/export-settings")
def put_export_settings(payload: dict) -> dict:
    from studio.projects import remember_destination

    try:
        root = remember_destination(str(payload.get("export_root") or ""))
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"export_root": str(root)}


@app.post("/api/system/pick-folder")
def pick_export_folder() -> dict:
    from studio.projects import pick_folder, remember_destination

    chosen = pick_folder()
    if not chosen:
        return {"export_root": "", "picked": False}
    try:
        root = remember_destination(chosen)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"export_root": str(root), "picked": True}


@app.post("/api/jobs/{job_id}/open-folder")
def open_job_folder(job_id: str) -> dict:
    from studio.projects import export_root, open_folder

    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    folder = Path(job.project_dir) if job.project_dir else export_root(job_id)
    try:
        open_folder(folder)
    except OSError:
        pass
    return {"ok": True, "path": str(folder)}


@app.get("/api/jobs/{job_id}/metadata")
def job_metadata(job_id: str) -> dict:
    from studio.projects import export_root
    from studio.upload_meta import load_metadata

    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    root = Path(job.project_dir) if job.project_dir else export_root(job_id)
    found = {}
    for language in job.options.languages:
        found[language] = load_metadata(root / language) or (job.outputs.get("languages") or {}).get(language, {}).get("upload")
    return {"metadata": found, "folder": str(root)}


@app.put("/api/jobs/{job_id}/metadata/{language}")
def edit_job_metadata(job_id: str, language: str, payload: dict) -> dict:
    from studio.pipeline import load_script
    from studio.projects import export_root
    from studio.upload_meta import write_metadata

    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    package = load_script(job_id, language)
    if not package:
        raise HTTPException(404, "There is no script for this language yet.")
    root = Path(job.project_dir) if job.project_dir else export_root(job_id)
    saved = write_metadata(root / language, package, job.options.output_format, payload)
    return saved


@app.post("/api/jobs/{job_id}/metadata/{language}/regenerate")
def regenerate_job_metadata(job_id: str, language: str) -> dict:
    from studio.pipeline import load_script
    from studio.projects import export_root
    from studio.upload_meta import write_metadata

    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    package = load_script(job_id, language)
    if not package:
        raise HTTPException(404, "There is no script for this language yet.")
    root = Path(job.project_dir) if job.project_dir else export_root(job_id)
    return write_metadata(root / language, package, job.options.output_format)


@app.get("/api/system/resume-settings")
def get_resume_settings() -> dict:
    return studio_settings()


@app.put("/api/system/resume-settings")
def put_resume_settings(payload: dict) -> dict:
    auto = bool(payload.get("auto_resume", True))
    return save_studio_settings(auto_resume=auto)


@app.post("/api/jobs/{job_id}/source")
async def give_job_source(job_id: str, video: UploadFile = File(...)) -> dict:
    """A file for a job whose link could not be downloaded."""
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status in {"queued", "running"}:
        raise HTTPException(409, "Wait for this job to stop first.")
    name = Path(video.filename or "").name
    if Path(name).suffix.lower() not in VIDEO_TYPES:
        raise HTTPException(400, "Choose a video file (mp4, mov, mkv, webm, avi).")
    folder = settings.upload_dir / job_id
    folder.mkdir(parents=True, exist_ok=True)
    # Received under another name, so a broken upload never replaces a good file.
    part = folder / f"part_{uuid.uuid4().hex[:8]}"
    try:
        await _receive(video, part)
        dest = folder / name
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    with _job_errors():
        store.give_source(job_id, dest, name)
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/approve")
def approve_job(job_id: str) -> dict:
    with _job_errors():
        store.approve(job_id)
    return get_job(job_id)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    with _job_errors():
        store.delete(job_id)
    return {"ok": True}


def _script_view(package, job) -> dict:
    lines = [cue.narration for cue in package.cues]
    problems = lint_lines(lines, package.language, extra_banned=job.options.brief.banned_phrases)
    return {
        **package.model_dump(include={"language", "title", "description", "tags", "hook_options", "thumbnail_texts"}),
        "lines": [
            {
                "text": cue.narration,
                "role": cue.role,
                "source_start": cue.source_start,
                "source_end": cue.source_end,
                "problems": problems.get(index, []),
            }
            for index, cue in enumerate(package.cues)
        ],
    }


@app.get("/api/jobs/{job_id}/scripts")
def job_scripts(job_id: str) -> dict:
    with _job_errors():
        packages = store.scripts(job_id)
    job = store.get(job_id)
    return {
        "voice_speed": job.options.voice_speed,
        "scripts": {language: _script_view(package, job) for language, package in packages.items()},
    }


@app.put("/api/jobs/{job_id}/scripts/{language}")
def edit_job_script(job_id: str, language: str, edit: ScriptEdit) -> dict:
    with _job_errors():
        package = store.edit_script(job_id, language, edit)
    return _script_view(package, store.get(job_id))


@app.get("/api/presets")
def get_presets() -> dict:
    return {"presets": [preset.model_dump() for preset in list_presets()]}


@app.put("/api/presets")
def put_preset(preset: ChannelPreset) -> dict:
    return save_preset(preset).model_dump()


@app.delete("/api/presets/{name}")
def remove_preset(name: str) -> dict:
    if not delete_preset(name):
        raise HTTPException(404, "Preset not found")
    return {"ok": True}


@app.get("/api/cache")
def get_cache() -> dict:
    return {"bytes": cache_size()}


@app.delete("/api/cache")
def delete_cache() -> dict:
    if any(job.status == "running" for job in store.list()):
        raise HTTPException(409, "A render is running. Wait for it to finish before clearing the cache.")
    return {"freed": clear_cache()}


@app.get("/media/{job_id}/{language}/{name}")
def media(job_id: str, language: str, name: str):
    safe_name = Path(name).name
    from studio.projects import export_root

    path = export_root(job_id) / language / safe_name
    if not path.exists():
        path = settings.export_dir / job_id / language / safe_name
    if not path.exists():
        raise HTTPException(404, "Export not found")
    return FileResponse(path)
