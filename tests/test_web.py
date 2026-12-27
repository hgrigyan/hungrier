from pathlib import Path

from fastapi.testclient import TestClient

from hungrier.config import load_config
from hungrier.models import JobEvaluation, JobTier, LLMJobAssessment, RawJob
from hungrier.storage.db import JobRepository
from hungrier.web.app import create_app


def _seed(repo: JobRepository) -> int:
    job_id, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-web-1",
            url="https://example.com/1",
            apply_url="https://example.com/1/apply",
            title="ML Engineering Intern",
            company="Wise",
            location="Budapest, Hungary",
            description="Python and PyTorch ML internship in Budapest.",
        )
    )
    repo.save_evaluation(
        job_id,
        JobEvaluation(
            score=92,
            tier=JobTier.STRONG_FIT,
            assessment=LLMJobAssessment(
                why_it_fits=["Direct PyTorch and Python match"],
                red_flags=[],
                role_category="ml_ai",
                blocked_language_required="none",
                seniority_fit="intern_entry",
                is_actual_programming=True,
                work_auth_eligibility="eligible",
                work_auth_note="Budapest eligible.",
                skills_overlap=5,
                seniority_fit_score=5,
                role_alignment=5,
                practical_fit=4,
            ),
        ),
    )
    return job_id


def _test_config(tmp_path: Path):
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(
        config_dir=repo_config,
        profile_path=repo_config / "profile.example.yaml",
    )
    cfg.settings.db_path = tmp_path / "web.db"
    return cfg


def test_dashboard_lists_jobs_and_updates_status(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    job_id = _seed(repo)

    client = TestClient(create_app(repo=repo, config=cfg))
    page = client.get("/")
    assert page.status_code == 200
    assert "\u2014" not in page.text
    assert "&quot;" in page.text
    assert "safeUrl(" in page.text
    assert "Set Token" not in page.text
    assert "data-job-id=" in page.text
    assert 'classList.toggle("selected"' in page.text
    assert "body.detail" in page.text
    assert "last_scan_error" in page.text
    assert "Tailoring CV (30-90s)..." in page.text
    select_job_block = page.text.split("async function selectJob(id)")[1].split(
        "async function tailorJob"
    )[0]
    assert "loadJobs()" not in select_job_block

    listed = client.get("/api/jobs", params={"tier": "strong_fit"})
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 1
    assert items[0]["title"] == "ML Engineering Intern"
    assert "description" not in items[0]

    detail = client.get(f"/api/jobs/{job_id}")
    assert detail.status_code == 200
    assert detail.json()["score"] == 92
    assert "PyTorch" in detail.json()["description"]
    assert client.get("/api/jobs/99999").status_code == 404

    no_csrf = client.post(
        f"/api/jobs/{job_id}/status",
        json={"status": "applied", "feedback_note": "Submitted on Greenhouse"},
    )
    assert no_csrf.status_code == 403

    updated = client.post(
        f"/api/jobs/{job_id}/status",
        headers={"X-Requested-With": "hungrier"},
        json={"status": "applied", "feedback_note": "Submitted on Greenhouse"},
    )
    assert updated.status_code == 200
    saved = repo.get_job(job_id)
    assert saved is not None
    assert saved.user_status.value == "applied"
    assert saved.feedback_note == "Submitted on Greenhouse"

    cleared = client.post(
        f"/api/jobs/{job_id}/status",
        headers={"X-Requested-With": "hungrier"},
        json={"status": "saved", "feedback_note": ""},
    )
    assert cleared.status_code == 200
    assert repo.get_job(job_id).feedback_note == ""

    bad_host = client.get("/api/jobs", headers={"Host": "evil.attacker.test"})
    assert bad_host.status_code == 403

    health = client.get("/api/health")
    assert health.status_code == 200
    assert "pending_scoring" in health.json()


def test_dashboard_scan_sanitizes_errors_and_blocks_concurrent_runs(tmp_path: Path) -> None:
    import threading

    cfg = _test_config(tmp_path)
    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    started = threading.Event()
    release = threading.Event()

    def _slow_failing_scan() -> None:
        started.set()
        release.wait(timeout=2.0)
        raise RuntimeError("https://api.telegram.org/bot999:SECRET/sendMessage failed")

    client = TestClient(create_app(repo=repo, config=cfg, scan_callback=_slow_failing_scan))
    first = client.post("/api/scan", headers={"X-Requested-With": "hungrier"})
    assert first.status_code == 200
    assert first.json()["started"] is True
    assert started.wait(timeout=2.0)

    second = client.post("/api/scan", headers={"X-Requested-With": "hungrier"})
    assert second.status_code == 200
    assert second.json()["started"] is False

    release.set()
    for _ in range(40):
        health = client.get("/api/health").json()
        if not health["scan_running"]:
            break
    assert health["last_scan_error"] is not None
    assert "SECRET" not in health["last_scan_error"]


def test_dashboard_tailor_endpoint_and_safe_pdf_download(tmp_path: Path) -> None:
    from hungrier.tailor.service import TailorResult

    cfg = _test_config(tmp_path)
    cfg.settings.resumes_dir = tmp_path / "resumes"
    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    job_id = _seed(repo)

    out_pdf = cfg.resolved_resumes_dir() / f"{job_id}_Wise" / "CV_Test.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.write_bytes(b"%PDF-1.4 sample")

    def _fake_tailor(jid: int, force: bool) -> TailorResult:
        repo.save_tailored_resume(
            job_id=jid,
            model_used="qwen3:8b",
            status="generated",
            base_score=65,
            tailored_score=84,
            base_kw_matched=4,
            tailored_kw_matched=6,
            total_jd_keywords=7,
            base_semantic=0.54,
            tailored_semantic=0.59,
            page_count=1,
            docx_path=None,
            pdf_path=str(out_pdf),
            changes=["Emphasized PyTorch"],
            inferred_suggestions=[],
        )
        return TailorResult(
            job_id=jid,
            job_title="ML Engineering Intern",
            company="Wise",
            model_used="qwen3:8b",
            status="generated",
            base_score=65,
            tailored_score=84,
            base_kw_matched=4,
            tailored_kw_matched=6,
            total_jd_keywords=7,
            base_semantic=0.54,
            tailored_semantic=0.59,
            page_count=1,
            pdf_path=out_pdf,
            changes=["Emphasized PyTorch"],
        )

    client = TestClient(create_app(repo=repo, config=cfg, tailor_callback=_fake_tailor))

    no_csrf = client.post(f"/api/jobs/{job_id}/tailor")
    assert no_csrf.status_code == 403

    res = client.post(
        f"/api/jobs/{job_id}/tailor",
        headers={"X-Requested-With": "hungrier"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "generated"
    assert res.json()["tailored_score"] == 84

    pdf_resp = client.get(f"/api/jobs/{job_id}/tailor/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-1.4")

    non_pdf = cfg.resolved_resumes_dir() / f"{job_id}_Wise" / "notes.txt"
    non_pdf.write_text("not a pdf", encoding="utf-8")
    repo.save_tailored_resume(
        job_id=job_id,
        model_used="qwen3:8b",
        status="generated",
        base_score=65,
        tailored_score=84,
        base_kw_matched=4,
        tailored_kw_matched=6,
        total_jd_keywords=7,
        base_semantic=0.54,
        tailored_semantic=0.59,
        page_count=1,
        docx_path=None,
        pdf_path=str(non_pdf),
        changes=[],
        inferred_suggestions=[],
    )
    assert client.get(f"/api/jobs/{job_id}/tailor/pdf").status_code == 404
    assert client.get(f"/api/jobs/{job_id}").json()["latest_tailor"]["status"] == "expired"

    outside_file = tmp_path / "secret.pdf"
    outside_file.write_bytes(b"SECRET")
    repo.save_tailored_resume(
        job_id=job_id,
        model_used="qwen3:8b",
        status="generated",
        base_score=65,
        tailored_score=84,
        base_kw_matched=4,
        tailored_kw_matched=6,
        total_jd_keywords=7,
        base_semantic=0.54,
        tailored_semantic=0.59,
        page_count=1,
        docx_path=None,
        pdf_path=str(outside_file),
        changes=[],
        inferred_suggestions=[],
    )
    assert client.get(f"/api/jobs/{job_id}/tailor/pdf").status_code == 404

    from hungrier.runtime.ollama import OllamaUnavailableError

    def _offline_tailor(jid: int, force: bool):
        raise OllamaUnavailableError("Ollama is offline on your laptop. Start Ollama and retry.")

    offline_client = TestClient(create_app(repo=repo, config=cfg, tailor_callback=_offline_tailor))
    resp_503 = offline_client.post(
        f"/api/jobs/{job_id}/tailor",
        headers={"X-Requested-With": "hungrier"},
    )
    assert resp_503.status_code == 503
    assert "Ollama is offline" in resp_503.json()["detail"]
