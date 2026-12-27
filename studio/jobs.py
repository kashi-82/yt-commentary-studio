"""In-process job queue with disk persistence and live progress."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from pathlib import Path

from studio.config import settings
from studio.pipeline import run_job
from studio.schemas import JobOptions, JobRecord


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._queue: list[str] = []
        self._worker = threading.Thread(target=self._loop, name="ytcs-worker", daemon=True)
        self._stop = threading.Event()
        self._load_existing()
        self._worker.start()

    def create(self, source_path: Path, source_name: str, options: JobOptions) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        job = JobRecord(
            id=job_id,
            source_name=source_name,
            source_path=str(source_path),
            options=options,
            created_at=now,
            updated_at=now,
            logs=["Job queued"],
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

    def _loop(self) -> None:
        while not self._stop.is_set():
            job_id = None
            with self._lock:
                if self._queue:
                    job_id = self._queue.pop(0)
            if not job_id:
                time.sleep(0.2)
                continue
            self._run(job_id)

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job:
            return
        self._update(job_id, status="running", stage="starting", progress=0.02, message="Starting pipeline")

        def progress(stage: str, amount: float, message: str) -> None:
            self._update(job_id, stage=stage, progress=amount, message=message, log=message)

        try:
            live = self.get(job_id)
            assert live is not None
            outputs = run_job(live, progress)
            self._update(
                job_id,
                status="completed",
                stage="done",
                progress=1.0,
                message="Export complete",
                outputs=outputs,
            )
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
        path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

    def _load_existing(self) -> None:
        for path in settings.jobs_dir.glob("*.json"):
            try:
                job = JobRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if job.status in {"queued", "running"}:
                job.status = "failed"
                job.error = "Studio restarted before this job finished"
                job.message = job.error
            self._jobs[job.id] = job


store = JobStore()
