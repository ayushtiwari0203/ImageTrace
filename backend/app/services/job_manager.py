"""Thread-pool background job manager for non-blocking GPU/CPU analysis."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

from backend.app.schemas.api import JobStatusResponse
from imagetrace.engines.pipeline import ModuleName, UnifiedAnalysisEngine


class LocalJobManager:
    """In-process background job manager with single-GPU-worker serialization."""

    def __init__(self, engine: UnifiedAnalysisEngine, max_workers: int = 1) -> None:
        self.engine = engine
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="imagetrace-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, JobStatusResponse] = {}
        self._cancelled: set[str] = set()

    def submit_analysis(self, image_id: str, modules: list[ModuleName], top_k: int = 5) -> JobStatusResponse:
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        job = JobStatusResponse(
            job_id=job_id,
            image_id=image_id,
            status="queued",
            requested_modules=list(modules),
            module_statuses={m: "pending" for m in modules},
            created_at_utc=now,
            updated_at_utc=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_job, job_id, image_id, modules, top_k)
        return job

    def _run_job(self, job_id: str, image_id: str, modules: list[ModuleName], top_k: int) -> None:
        with self._lock:
            if job_id in self._cancelled:
                return
            current = self._jobs[job_id]
            self._jobs[job_id] = current.model_copy(
                update={"status": "running", "updated_at_utc": datetime.now(timezone.utc).isoformat()}
            )

        def _on_mod(mod: str, st: str) -> None:
            with self._lock:
                cur = self._jobs[job_id]
                ms = dict(cur.module_statuses)
                ms[mod] = st
                self._jobs[job_id] = cur.model_copy(
                    update={"module_statuses": ms, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
                )

        try:
            result = self.engine.run_analysis(
                image_id=image_id,
                modules=modules,
                top_k=top_k,
                on_module_update=_on_mod,
            )
            with self._lock:
                cur = self._jobs[job_id]
                final_status = "cancelled" if job_id in self._cancelled else result.overall_status
                self._jobs[job_id] = cur.model_copy(
                    update={
                        "status": final_status,
                        "analysis_id": result.analysis_id,
                        "module_statuses": {k: v.status for k, v in result.modules.items()},
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
        except Exception as exc:
            with self._lock:
                cur = self._jobs[job_id]
                self._jobs[job_id] = cur.model_copy(
                    update={
                        "status": "failed",
                        "error": str(exc),
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )

    def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> Optional[JobStatusResponse]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in {"queued", "running"}:
                self._cancelled.add(job_id)
                updated = job.model_copy(
                    update={"status": "cancelled", "updated_at_utc": datetime.now(timezone.utc).isoformat()}
                )
                self._jobs[job_id] = updated
                return updated
            return job
