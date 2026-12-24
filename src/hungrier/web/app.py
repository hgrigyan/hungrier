from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from hungrier.config import AppConfig
from hungrier.models import JobStatus
from hungrier.runtime.ollama import OllamaGateway, OllamaUnavailableError
from hungrier.runtime.power import is_on_ac_power
from hungrier.storage.db import JobRepository

logger = logging.getLogger(__name__)
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})


class StatusUpdateRequest(BaseModel):
    status: JobStatus
    feedback_note: str | None = None


def _extract_hostname(host_header: str) -> str:
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


def create_app(
    repo: JobRepository,
    config: AppConfig,
    scan_callback: Callable[[], Any] | None = None,
    tailor_callback: Callable[[int, bool], Any] | None = None,
    ollama_gateway: OllamaGateway | None = None,
) -> FastAPI:
    app = FastAPI(title="hungrier")
    index_html = STATIC_INDEX.read_text(encoding="utf-8")
    gateway = ollama_gateway or OllamaGateway(
        host=config.settings.scoring.ollama_host,
        timeout_seconds=config.settings.scoring.ollama_timeout_seconds,
    )
    state_lock = threading.Lock()
    tailor_lock = threading.Lock()
    scan_state: dict[str, Any] = {"running": False, "last_error": None}

    def _verify_local_host(request: Request) -> None:
        host = _extract_hostname(request.headers.get("host", ""))
        if host and host not in _LOCAL_HOSTS:
            raise HTTPException(status_code=403, detail="Disallowed Host header.")

    def _verify_mutation_csrf(
        x_requested_with: str | None = Header(default=None),
    ) -> None:
        if x_requested_with != "hungrier":
            raise HTTPException(status_code=403, detail="Missing X-Requested-With header.")

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(_verify_local_host)])
    def index() -> HTMLResponse:
        return HTMLResponse(index_html)

    @app.get("/api/jobs", dependencies=[Depends(_verify_local_host)])
    def list_jobs(
        tier: str | None = Query(default=None),
        status: str | None = Query(default=None),
        source: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        jobs = repo.query_jobs(tier=tier, status=status, source=source, search=search, limit=limit)
        return [job.model_dump(exclude={"description", "raw_metadata"}) for job in jobs]

    def _resolve_active_pdf_path(record: dict[str, Any] | None) -> Path | None:
        if record is None or record.get("status") != "generated" or not record.get("pdf_path"):
            return None
        pdf_path = Path(str(record["pdf_path"])).resolve()
        resumes_root = config.resolved_resumes_dir().resolve()
        if (
            not pdf_path.is_relative_to(resumes_root)
            or pdf_path.suffix.lower() != ".pdf"
            or not pdf_path.is_file()
        ):
            return None
        return pdf_path

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(_verify_local_host)])
    def get_job(job_id: int) -> dict[str, Any]:
        job = repo.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        payload = job.model_dump()
        latest = repo.get_latest_tailored_resume(job_id)
        if (
            latest is not None
            and latest.get("status") == "generated"
            and _resolve_active_pdf_path(latest) is None
        ):
            latest["status"] = "expired"
            latest["pdf_path"] = None
        payload["latest_tailor"] = latest
        return payload

    @app.post(
        "/api/jobs/{job_id}/tailor",
        dependencies=[Depends(_verify_local_host), Depends(_verify_mutation_csrf)],
    )
    def tailor_job(job_id: int, force: bool = Query(default=False)) -> dict[str, Any]:
        if tailor_callback is None:
            raise HTTPException(status_code=503, detail="CV tailoring is not configured.")
        if repo.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if not tailor_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Another CV tailor run is in progress.")
        try:
            result = tailor_callback(job_id, force)
        except OllamaUnavailableError:
            raise HTTPException(
                status_code=503,
                detail="Ollama is offline on your laptop. Start Ollama and retry.",
            ) from None
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("Dashboard CV tailoring failed")
            raise HTTPException(
                status_code=500,
                detail=f"Tailoring failed ({type(exc).__name__}). Check logs.",
            ) from None
        finally:
            tailor_lock.release()
        payload = result.model_dump(mode="json")
        if result.status == "generated" and result.pdf_path is not None:
            payload["pdf_url"] = f"/api/jobs/{job_id}/tailor/pdf"
        return payload

    @app.get("/api/jobs/{job_id}/tailor/pdf", dependencies=[Depends(_verify_local_host)])
    def download_tailored_pdf(job_id: int) -> FileResponse:
        pdf_path = _resolve_active_pdf_path(repo.get_latest_tailored_resume(job_id))
        if pdf_path is None:
            raise HTTPException(status_code=404, detail="Tailored PDF not found or expired.")
        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=pdf_path.name,
        )

    @app.post(
        "/api/jobs/{job_id}/status",
        dependencies=[Depends(_verify_local_host), Depends(_verify_mutation_csrf)],
    )
    def update_status(job_id: int, body: StatusUpdateRequest) -> dict[str, Any]:
        updated = repo.update_user_status(job_id, body.status, feedback_note=body.feedback_note)
        if updated is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return updated.model_dump()

    @app.get("/api/health", dependencies=[Depends(_verify_local_host)])
    def health() -> dict[str, Any]:
        with state_lock:
            running = bool(scan_state["running"])
            last_error = scan_state["last_error"]
        return {
            "last_run_at": repo.get_state("last_run_at"),
            "last_linkedin_ok_at": repo.get_state("last_linkedin_ok_at"),
            "last_digest_date": repo.get_state("last_digest_date"),
            "pending_scoring": repo.count_pending_scoring(),
            "on_ac_power": is_on_ac_power(),
            "ollama_online": gateway.health_check(),
            "scan_running": running,
            "last_scan_error": last_error,
        }

    @app.post(
        "/api/scan",
        dependencies=[Depends(_verify_local_host), Depends(_verify_mutation_csrf)],
    )
    def trigger_scan() -> dict[str, Any]:
        if scan_callback is None:
            return {"started": False, "reason": "Scan callback not configured."}
        with state_lock:
            if scan_state["running"]:
                return {"started": False, "reason": "Scan already running."}
            scan_state["running"] = True
            scan_state["last_error"] = None

        def _worker() -> None:
            try:
                scan_callback()
            except Exception as exc:
                logger.exception("Background scan failed")
                with state_lock:
                    scan_state["last_error"] = f"Scan failed ({type(exc).__name__}). Check logs."
            finally:
                with state_lock:
                    scan_state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    return app
