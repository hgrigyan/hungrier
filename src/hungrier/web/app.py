from __future__ import annotations

import secrets
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from hungrier.config import AppConfig
from hungrier.models import JobStatus
from hungrier.runtime.power import is_on_ac_power
from hungrier.scoring.llm_judge import OllamaJudge
from hungrier.storage.db import JobRepository

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class StatusUpdateRequest(BaseModel):
    status: JobStatus
    feedback_note: str | None = None


def create_app(
    repo: JobRepository,
    config: AppConfig,
    require_token: bool = False,
    scan_callback: Callable[[], Any] | None = None,
) -> FastAPI:
    app = FastAPI(title="hungrier")
    scan_lock = threading.Lock()
    scan_state = {"running": False, "last_error": None}

    def _verify_auth(
        x_dashboard_token: str | None = Header(default=None),
    ) -> None:
        if not require_token:
            return
        expected = config.secrets.dashboard_token.strip()
        if not expected or not x_dashboard_token:
            raise HTTPException(status_code=401, detail="Missing or invalid dashboard token.")
        if not secrets.compare_digest(x_dashboard_token, expected):
            raise HTTPException(status_code=401, detail="Missing or invalid dashboard token.")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/jobs", dependencies=[Depends(_verify_auth)])
    def list_jobs(
        tier: str | None = Query(default=None),
        status: str | None = Query(default=None),
        source: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        jobs = repo.query_jobs(tier=tier, status=status, source=source, search=search, limit=limit)
        return [job.model_dump() for job in jobs]

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(_verify_auth)])
    def get_job(job_id: int) -> dict[str, Any]:
        job = repo.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/status", dependencies=[Depends(_verify_auth)])
    def update_status(job_id: int, body: StatusUpdateRequest) -> dict[str, Any]:
        job = repo.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        repo.update_user_status(job_id, body.status, feedback_note=body.feedback_note)
        updated = repo.get_job(job_id)
        assert updated is not None
        return updated.model_dump()

    @app.get("/api/health", dependencies=[Depends(_verify_auth)])
    def health() -> dict[str, Any]:
        judge = OllamaJudge(config.profile, config.settings.scoring)
        return {
            "last_run_at": repo.get_state("last_run_at"),
            "last_linkedin_ok_at": repo.get_state("last_linkedin_ok_at"),
            "last_digest_date": repo.get_state("last_digest_date"),
            "pending_scoring": repo.count_pending_scoring(),
            "on_ac_power": is_on_ac_power(),
            "ollama_online": judge.health_check(),
            "scan_running": scan_state["running"],
            "last_scan_error": scan_state["last_error"],
        }

    @app.post("/api/scan", dependencies=[Depends(_verify_auth)])
    def trigger_scan() -> dict[str, Any]:
        if scan_callback is None:
            return {"started": False, "reason": "Scan callback not configured."}
        if not scan_lock.acquire(blocking=False):
            return {"started": False, "reason": "Scan already running."}

        def _worker() -> None:
            scan_state["running"] = True
            scan_state["last_error"] = None
            try:
                scan_callback()
            except Exception as exc:
                scan_state["last_error"] = str(exc)
            finally:
                scan_state["running"] = False
                scan_lock.release()

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    return app
