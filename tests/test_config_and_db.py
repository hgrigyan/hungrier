from pathlib import Path

import pytest

from hungrier.config import load_config
from hungrier.models import (
    EmbeddingResult,
    JobEvaluation,
    JobStatus,
    JobTier,
    LLMJobAssessment,
    RawJob,
    Stage0Result,
)
from hungrier.storage.db import JobRepository


def test_load_config_reads_example_profile_and_defaults(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    config = load_config(
        config_dir=repo_config,
        profile_path=repo_config / "profile.example.yaml",
    )

    assert config.settings.scoring.strong_fit_min == 65
    assert config.settings.scoring.worth_a_shot_min == 45
    assert config.settings.scoring.borderline_min == 30
    assert config.settings.scoring.ollama_model == "gemma4:e4b"
    assert config.settings.tailor.ollama_model == "qwen3.5:9b"
    assert "gemma4:e4b" in config.settings.tailor.alternate_models
    assert config.settings.scoring.ollama_think is False
    assert config.settings.scoring.embedding_model == "BAAI/bge-m3"
    weights = config.settings.scoring.rubric_weights
    total_weight = (
        weights.skills_overlap
        + weights.seniority_fit_score
        + weights.role_alignment
        + weights.practical_fit
    )
    assert total_weight == pytest.approx(1.0)
    assert config.profile.identity.name == "Jane Doe"
    assert len(config.sources.ats_boards) >= 5


def test_load_config_raises_helpful_error_when_profile_missing(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    missing_profile = tmp_path / "missing_profile.yaml"

    with pytest.raises(FileNotFoundError, match="profile.example.yaml"):
        load_config(config_dir=repo_config, profile_path=missing_profile)


def test_repository_upsert_lifecycle_and_state(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "test.db")
    repo.init_schema()

    raw = RawJob(
        source="greenhouse",
        external_id="gh-101",
        url="https://boards.greenhouse.io/wise/jobs/101",
        apply_url="https://boards.greenhouse.io/wise/jobs/101#app",
        title="ML Engineering Intern",
        company="Wise",
        location="Budapest, Hungary",
        workplace_type="hybrid",
        description="Build Python and PyTorch models for financial anomaly detection.",
    )
    job_id, is_new = repo.upsert_job(raw)
    assert is_new is True
    assert job_id > 0

    same_id, is_new_again = repo.upsert_job(raw)
    assert same_id == job_id
    assert is_new_again is False

    pending_s0 = repo.list_pending_stage0()
    assert [j.id for j in pending_s0] == [job_id]

    repo.save_stage0(job_id, Stage0Result(passed=True))
    assert [j.id for j in repo.list_pending_scoring()] == [job_id]

    repo.save_embedding(
        job_id,
        EmbeddingResult(max_pos_sim=0.71, max_neg_sim=0.31, margin=0.40, passed=True),
    )

    assessment = LLMJobAssessment(
        why_it_fits=["Python and PyTorch stack matches CV", "Explicitly open to BSc interns"],
        red_flags=[],
        role_category="ml_ai",
        blocked_language_required="none",
        seniority_fit="intern_entry",
        is_actual_programming=True,
        work_auth_eligibility="eligible",
        work_auth_note="Budapest hybrid internship, student permit eligible.",
        skills_overlap=5,
        seniority_fit_score=5,
        role_alignment=5,
        practical_fit=5,
    )
    repo.save_evaluation(
        job_id,
        JobEvaluation(
            score=100,
            tier=JobTier.STRONG_FIT,
            assessment=assessment,
        ),
    )

    assert repo.list_pending_scoring() == []
    unnotified = repo.list_unnotified_strong_fits()
    assert [j.id for j in unnotified] == [job_id]
    assert unnotified[0].score == 100
    assert unnotified[0].tier == JobTier.STRONG_FIT

    repo.mark_instant_notified([job_id])
    assert repo.list_unnotified_strong_fits() == []

    repo.update_user_status(job_id, JobStatus.APPLIED, feedback_note="Applied via Greenhouse")
    fetched = repo.get_job(job_id)
    assert fetched is not None
    assert fetched.user_status == JobStatus.APPLIED
    assert fetched.feedback_note == "Applied via Greenhouse"

    repo.update_user_status(job_id, JobStatus.SAVED, feedback_note="")
    cleared = repo.get_job(job_id)
    assert cleared is not None
    assert cleared.feedback_note == ""
    assert repo.count_total_jobs() == 1

    assert repo.get_state("last_digest_date") is None
    repo.set_state("last_digest_date", "2026-12-22")
    assert repo.get_state("last_digest_date") == "2026-12-22"


def test_upsert_recovers_description_too_short_and_prevents_empty_url_or_location_collisions(
    tmp_path: Path,
) -> None:
    repo = JobRepository(tmp_path / "edge.db")
    repo.init_schema()

    empty_jd_id, _ = repo.upsert_job(
        RawJob(
            source="linkedin",
            external_id="li-empty",
            url="https://linkedin.com/jobs/1",
            apply_url="https://linkedin.com/jobs/1",
            title="Junior Software R&D Engineer",
            company="TechnoLynx",
            location="Budapest, Hungary",
            description="",
        )
    )
    repo.save_stage0(empty_jd_id, Stage0Result(passed=False, reason="description_too_short"))
    assert repo.list_pending_stage0() == []

    recovered_id, is_new = repo.upsert_job(
        RawJob(
            source="linkedin",
            external_id="li-empty",
            url="https://linkedin.com/jobs/1",
            apply_url="https://linkedin.com/jobs/1",
            title="Junior Software R&D Engineer",
            company="TechnoLynx",
            location="Budapest, Hungary",
            description="Full description now fetched: Python, C++, Linux, and algorithms.",
        )
    )
    assert recovered_id == empty_jd_id
    assert is_new is False
    assert [j.id for j in repo.list_pending_stage0()] == [empty_jd_id]

    id_bp, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-bp",
            url="",
            apply_url="https://boards.greenhouse.io/wise/1",
            title="ML Intern",
            company="Wise",
            location="Budapest, Hungary",
            raw_metadata={"board_slug": "wise"},
        )
    )
    id_remote, is_new_remote = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-rem",
            url="",
            apply_url="https://boards.greenhouse.io/wise/2",
            title="ML Intern",
            company="Wise",
            location="Remote - EMEA",
            workplace_type="remote",
            raw_metadata={"board_slug": "wise"},
        )
    )
    assert is_new_remote is True
    assert id_bp != id_remote
    loaded = repo.get_job(id_bp)
    assert loaded is not None
    assert loaded.raw_metadata == {"board_slug": "wise"}


def test_parse_failure_counter_stops_infinite_retry_loop(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "retry.db")
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-bad",
            url="https://example.com/bad",
            apply_url="https://example.com/bad",
            title="ML Intern",
            company="Wise",
            location="Budapest, Hungary",
            description="Valid description long enough to pass Stage 0 checks cleanly.",
        )
    )
    repo.save_stage0(jid, Stage0Result(passed=True))
    repo.save_embedding(
        jid, EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.2, margin=0.5, passed=True)
    )
    assert [j.id for j in repo.list_pending_scoring(max_parse_failures=2)] == [jid]
    assert repo.increment_parse_failure(jid) == 1
    assert [j.id for j in repo.list_pending_scoring(max_parse_failures=2)] == [jid]
    assert repo.increment_parse_failure(jid) == 2
    assert repo.list_pending_scoring(max_parse_failures=2) == []


def test_rubric_weights_rejects_invalid_sum() -> None:
    from hungrier.config import RubricWeights

    with pytest.raises(ValueError, match="sum to 1.0"):
        RubricWeights(
            skills_overlap=0.5,
            seniority_fit_score=0.5,
            role_alignment=0.2,
            practical_fit=0.1,
        )


def test_repository_batch_writes_url_index_tier_filter_and_normcase_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sqlite3

    repo = JobRepository(tmp_path / "batch.db")
    repo.init_schema()

    with sqlite3.connect(repo.db_path) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
    assert "idx_jobs_url" in indexes

    raw_batch = [
        RawJob(
            source="greenhouse",
            external_id=f"b-{i}",
            url=f"https://example.com/b-{i}",
            apply_url=f"https://example.com/b-{i}",
            title=f"Intern {i}",
            company="Wise",
            location="Budapest",
            description="Long enough description for batch stage 0 testing in Budapest.",
        )
        for i in range(3)
    ]
    results = repo.upsert_jobs(raw_batch)
    assert len(results) == 3
    assert all(is_new for _, is_new in results)
    assert repo.count_pending_stage0() == 3

    job_ids = [jid for jid, _ in results]
    repo.save_stage0_batch([(jid, Stage0Result(passed=True)) for jid in job_ids])
    assert repo.count_pending_stage0() == 0

    repo.save_embeddings_batch(
        [
            (jid, EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.2, margin=0.5, passed=True))
            for jid in job_ids
        ]
    )
    assert len(repo.list_pending_scoring()) == 3

    assessment = LLMJobAssessment(
        why_it_fits=["Python fit"],
        red_flags=[],
        role_category="ml_ai",
        blocked_language_required="none",
        seniority_fit="intern_entry",
        is_actual_programming=True,
        work_auth_eligibility="eligible",
        work_auth_note="ok",
        skills_overlap=4,
        seniority_fit_score=4,
        role_alignment=4,
        practical_fit=4,
    )
    repo.save_evaluation(
        job_ids[0], JobEvaluation(score=80, tier=JobTier.STRONG_FIT, assessment=assessment)
    )
    repo.save_evaluation(
        job_ids[1], JobEvaluation(score=55, tier=JobTier.WORTH_A_SHOT, assessment=assessment)
    )
    repo.save_evaluation(
        job_ids[2], JobEvaluation(score=35, tier=JobTier.BORDERLINE, assessment=assessment)
    )

    top_tiers = repo.query_jobs(
        tiers=[JobTier.STRONG_FIT.value, JobTier.WORTH_A_SHOT.value],
        status=JobStatus.NEW.value,
    )
    assert [j.id for j in top_tiers] == [job_ids[0], job_ids[1]]
    assert repo.query_jobs(tiers=[]) == []

    pdf_file = tmp_path / "Resumes" / "CV_Test.pdf"
    pdf_file.parent.mkdir(parents=True, exist_ok=True)
    pdf_file.write_bytes(b"%PDF-1.4")
    repo.save_tailored_resume(
        job_id=job_ids[0],
        model_used="qwen3.5:9b",
        status="generated",
        base_score=60,
        tailored_score=80,
        base_kw_matched=3,
        tailored_kw_matched=5,
        total_jd_keywords=6,
        base_semantic=0.5,
        tailored_semantic=0.6,
        page_count=1,
        docx_path=None,
        pdf_path=str(pdf_file).upper(),
        changes=[],
        inferred_suggestions=[],
    )
    monkeypatch.setattr(os.path, "normcase", str.lower)
    assert repo.mark_expired_resumes([Path(str(pdf_file).lower())]) == 1
    assert repo.get_latest_tailored_resume(job_ids[0])["status"] == "expired"
