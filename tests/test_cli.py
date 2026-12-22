from pathlib import Path
from types import SimpleNamespace

from hungrier.cli import _deliver_evening_digest, run_cycle
from hungrier.config import load_config
from hungrier.models import JobEvaluation, JobTier, LLMJobAssessment, RawJob, RunSummary
from hungrier.storage.db import JobRepository


def _isolated_config(tmp_path: Path):
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(
        config_dir=repo_config,
        profile_path=repo_config / "profile.example.yaml",
    )
    cfg.settings.db_path = tmp_path / "cli.db"
    cfg.settings.reports_dir = tmp_path / "reports"
    cfg.secrets.telegram_bot_token = ""
    cfg.secrets.telegram_chat_id = ""
    return cfg


def test_deliver_evening_digest_marks_digested_strong_fits_notified(tmp_path: Path) -> None:
    cfg = _isolated_config(tmp_path)
    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="g1",
            url="https://example.com/1",
            apply_url="https://example.com/1",
            title="ML Intern",
            company="Wise",
            location="Budapest, Hungary",
            description="Python and PyTorch ML internship.",
        )
    )
    repo.save_evaluation(
        jid,
        JobEvaluation(
            score=85,
            tier=JobTier.STRONG_FIT,
            assessment=LLMJobAssessment(
                why_it_fits=["Python fit"],
                red_flags=[],
                role_category="ml_ai",
                blocked_language_required="none",
                seniority_fit="intern_entry",
                is_actual_programming=True,
                work_auth_eligibility="eligible",
                work_auth_note="Budapest eligible",
                skills_overlap=5,
                seniority_fit_score=4,
                role_alignment=5,
                practical_fit=4,
            ),
        ),
    )

    sent_payloads: list[dict] = []

    class _FakeNotifier:
        def send_evening_digest(self, **kwargs) -> None:
            sent_payloads.append(kwargs)

    report_path, visible_count, sent = _deliver_evening_digest(
        cfg,
        repo,
        "2026-12-22",
        _FakeNotifier(),
    )
    assert sent is True
    assert visible_count == 1
    assert report_path.exists()
    assert len(sent_payloads) == 1
    assert repo.list_unnotified_strong_fits() == []
    assert repo.get_state("last_digest_date") == "2026-12-22"


def test_run_cycle_orchestrates_collect_score_and_dry_run(tmp_path: Path, monkeypatch) -> None:
    cfg = _isolated_config(tmp_path)
    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()

    monkeypatch.setattr("hungrier.cli.collect_jobs", lambda **kwargs: (3, 2))
    monkeypatch.setattr(
        "hungrier.cli.ScoringPipeline",
        lambda **kwargs: SimpleNamespace(
            run=lambda **kw: RunSummary(stage0_passed=2, stage2_scored=1, strong_fits=1)
        ),
    )

    summary = run_cycle(cfg, repo, dry_run=True)
    assert summary.collected_total == 3
    assert summary.collected_new == 2
    assert summary.strong_fits == 1
    assert summary.instant_sent == 0
    assert repo.get_state("last_run_at") is not None
