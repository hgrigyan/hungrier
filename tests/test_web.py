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
