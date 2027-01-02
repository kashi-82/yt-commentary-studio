"""In-process job queue with disk persistence and live progress."""

from __future__ import annotations

import shutil
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from studio.cache import write_atomic
from studio.checkpoint import studio_settings
from studio.config import settings
from studio.commentary import retime_package
from studio.ffmpeg_tools import JobCancelled, clear_cancel, pause_requested, request_cancel, request_pause
from studio.link_import import SiteBusy
from studio.pipeline import ReviewNeeded, load_script, run_job, save_script, script_path
from studio.schemas import JobOptions, JobRecord, ScriptEdit, ScriptPackage

ACTIVE = {"queued", "running"}
RESUMABLE = {"failed", "cancelled", "interrupted", "paused"}
# Minutes to wait each time a site limits this connection. Longer every time, then the studio stops asking.
RETRY_GAPS = (10, 30, 60, 120, 240)


class JobStateError(RuntimeError):
    """The action does not fit the job's current state."""


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._queue: list[str] = []
        self._running: str | None = None
        self._worker = threading.Thread(target=self._loop, name="ytcs-worker", daemon=True)
        self._stop = threading.Event()
        self._load_existing()
        self._worker.start()
        self._auto_resume()

    def create(
        self,
        source_path: Path | None,
        source_name: str,
        options: JobOptions,
        *,
        job_id: str | None = None,
        source_url: str = "",
    ) -> JobRecord:
        job_id = job_id or uuid.uuid4().hex[:12]
        now = time.time()
        from studio.projects import assign_project

        project = assign_project(job_id, source_name, now, options.export_folder)
        job = JobRecord(
            id=job_id,
            source_name=source_name,
            source_path=str(source_path or ""),
            source_url=source_url,
            options=options,
            created_at=now,
            updated_at=now,
            logs=["Job queued"],
            project_dir=str(project),
        )
        with self._lock:
            self._jobs[job_id] = job
            self._queue.append(job_id)
            self._persist(job)
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def list(self) -> list[JobRecord]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.model_copy(deep=True) for j in jobs]

    def cancel(self, job_id: str) -> None:
        with self._lock:
            job = self._need(job_id)
            if job_id in self._queue:
                self._queue.remove(job_id)
                self._update(job_id, status="cancelled", stage="cancelled", message="Cancelled", log="Cancelled")
            elif self._running == job_id:
                request_cancel()
                self._update(job_id, message="Cancelling", log="Cancelling")
            elif job.status in {"review", "waiting"}:
                self._update(job_id, status="cancelled", stage="cancelled", message="Cancelled", log="Cancelled")
            else:
                raise JobStateError("This job is not running.")

    def pause(self, job_id: str) -> None:
        """Stop the job and keep every finished step, so Resume can continue later."""
        with self._lock:
            job = self._need(job_id)
            if job_id in self._queue:
                self._queue.remove(job_id)
                self._update(job_id, status="paused", stage="paused", message="Paused", log="Paused")
            elif self._running == job_id:
                request_pause()
                self._update(job_id, message="Pausing", log="Pausing")
            else:
                raise JobStateError("This job is not running.")

    def resume(self, job_id: str) -> None:
        """Continue a paused, interrupted, cancelled or failed job from its last finished step."""
        self.retry(job_id)

    def retry(self, job_id: str, *, new_script: bool = False) -> None:
        """Queue the job again. Finished steps are reused unless a new script is requested."""
        with self._lock:
            job = self._idle(job_id)
            if not job.source_url and not Path(job.source_path).exists():
                raise JobStateError("The source video of this job is no longer on disk.")
            fields = {}
            if new_script:
                for language in job.options.languages:
                    script_path(job_id, language).unlink(missing_ok=True)
                # Gives the new script another story shape than the old one.
                from studio.projects import work_dir

                (work_dir(job_id, job.project_dir) / "variety.json").unlink(missing_ok=True)
                fields["approved"] = False
            self._enqueue(job_id, "Queued again", tries=0, **fields)

    def give_source(self, job_id: str, path: Path, name: str) -> None:
        """Continue a job whose link did not work with a file from the user."""
        with self._lock:
            self._idle(job_id)
            self._enqueue(job_id, "Continuing with your file", source_path=str(path), source_name=name, tries=0)

    def approve(self, job_id: str) -> None:
        with self._lock:
            if self._need(job_id).status != "review":
                raise JobStateError("This job is not waiting for a script review.")
            self._enqueue(job_id, "Script approved", approved=True)

    def scripts(self, job_id: str) -> dict[str, ScriptPackage]:
        with self._lock:
            languages = list(self._need(job_id).options.languages)
        found = {language: load_script(job_id, language) for language in languages}
        return {language: package for language, package in found.items() if package}

    def edit_script(self, job_id: str, language: str, edit: ScriptEdit) -> ScriptPackage:
        with self._lock:
            job = self._idle(job_id)
            package = load_script(job_id, language) if language in job.options.languages else None
            if not package:
                raise JobStateError("There is no script for this language yet.")
            if len(edit.lines) != len(package.cues):
                raise JobStateError("The script changed since you opened it. Reload it and try again.")
            if not any(line.strip() for line in edit.lines):
                raise JobStateError("The script needs at least one line.")
            for cue, line in zip(package.cues, edit.lines):
                cue.narration = " ".join(line.split())
            for field in ("title", "description", "tags", "thumbnail_texts"):
                value = getattr(edit, field)
                if value is not None:
                    setattr(package, field, value)
            package = retime_package(package)
            save_script(job_id, package, key="edited")
            if edit.voice_speed is not None:
                options = job.options.model_copy(update={"voice_speed": edit.voice_speed})
                self._update(job_id, options=options)
            return package

    def delete(self, job_id: str) -> None:
        """Forget the job and its working files. Exported videos stay where they are."""
        with self._lock:
            job = self._idle(job_id)
            self._jobs.pop(job_id)
            (settings.jobs_dir / f"{job_id}.json").unlink(missing_ok=True)
        shutil.rmtree(settings.jobs_dir / job_id, ignore_errors=True)
        if job.project_dir:
            shutil.rmtree(Path(job.project_dir) / "work", ignore_errors=True)
        upload = settings.upload_dir / job_id
        if job.source_url or upload.resolve() == Path(job.source_path).resolve().parent:
            shutil.rmtree(upload, ignore_errors=True)

    def _need(self, job_id: str) -> JobRecord:
        job = self._jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        return job

    def _idle(self, job_id: str) -> JobRecord:
        job = self._need(job_id)
        if job.status in ACTIVE or self._running == job_id:
            raise JobStateError("Wait for this job to stop first.")
        return job

    def _enqueue(self, job_id: str, note: str, **fields) -> None:
        self._update(
            job_id, retry_at=0.0, status="queued", stage="queued", progress=0.0, message="Waiting to start", error=None, log=note, **fields
        )
        self._queue.append(job_id)

    def _loop(self) -> None:
        while not self._stop.is_set():
            job_id = None
            with self._lock:
                now = time.time()
                for job in self._jobs.values():
                    if job.status == "waiting" and job.retry_at <= now:
                        self._enqueue(job.id, "Trying the link again")
                if self._queue:
                    job_id = self._queue.pop(0)
                    clear_cancel()
                    self._running = job_id
            if not job_id:
                time.sleep(0.2)
                continue
            try:
                self._run(job_id)
            finally:
                with self._lock:
                    self._running = None
                    clear_cancel()

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job:
            return
        self._update(job_id, status="running", stage="starting", progress=0.02, message="Starting pipeline")

        def progress(stage: str, amount: float, message: str) -> None:
            self._update(
                job_id,
                stage=stage,
                progress=amount,
                message=message,
                log=message,
                timings=dict(live.timings),
                warnings=list(live.warnings),
                source_name=live.source_name,
                project_dir=live.project_dir,
                source_path=live.source_path,
            )

        live = self.get(job_id)
        if not live:
            return
        try:
            outputs = run_job(live, progress)
            self._update(
                job_id,
                status="completed",
                stage="done",
                progress=1.0,
                message="Export complete",
                outputs=outputs,
                error=None,
                timings=live.timings,
                warnings=live.warnings,
            )
        except ReviewNeeded:
            self._update(
                job_id,
                status="review",
                stage="review",
                progress=0.5,
                message="The script is ready for your review",
                log="The script is ready for your review",
                timings=live.timings,
                warnings=live.warnings,
            )
        except JobCancelled:
            if pause_requested():
                self._update(job_id, status="paused", stage="paused", message="Paused. Resume continues from the last finished step.", log="Paused")
            else:
                self._update(job_id, status="cancelled", stage="cancelled", message="Cancelled", log="Cancelled")
        except SiteBusy as exc:
            tries = live.tries
            if tries >= len(RETRY_GAPS):
                note = f"{exc} The studio tried {tries + 1} times and stopped."
                self._update(job_id, status="failed", stage="failed", message=note, error=note, log=note)
                return
            at = time.time() + RETRY_GAPS[tries] * 60
            note = f"{str(exc).split('. ')[0]}. The studio tries again by itself at {time.strftime('%H:%M', time.localtime(at))}."
            self._update(job_id, status="waiting", stage="waiting", message=note, error=None, log=note, retry_at=at, tries=tries + 1)
        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                stage="failed",
                message=str(exc),
                error=str(exc),
                log=traceback.format_exc()[-2000:],
            )

    def _update(self, job_id: str, **fields) -> None:
        log = fields.pop("log", None)
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = time.time()
            if log:
                job.logs.append(str(log))
                job.logs = job.logs[-300:]
            self._persist(job)

    def _persist(self, job: JobRecord) -> None:
        path = settings.jobs_dir / f"{job.id}.json"
        write_atomic(path, job.model_dump_json(indent=2))

    def _load_existing(self) -> None:
        for path in settings.jobs_dir.glob("*.json"):
            try:
                job = JobRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if job.status in ACTIVE:
                job.status = "interrupted"
                job.error = None
                job.message = "Stopped when the studio closed. Resume continues from the last finished step."
                job.logs.append(job.message)
            self._jobs[job.id] = job
            if job.status == "interrupted":
                self._persist(job)

    def _auto_resume(self) -> None:
        if "pytest" in sys.modules or not studio_settings().get("auto_resume", True):
            return
        with self._lock:
            waiting = [job.id for job in sorted(self._jobs.values(), key=lambda item: item.created_at) if job.status == "interrupted"]
            for job_id in waiting:
                job = self._jobs[job_id]
                if job.source_url or (job.source_path and Path(job.source_path).exists()):
                    self._enqueue(job_id, "Resumed after the studio started again")


store = JobStore()
