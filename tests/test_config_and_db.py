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
    assert config.settings.scoring.ollama_model == "qwen3:8b"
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

    assert repo.get_state("last_digest_date") is None
    repo.set_state("last_digest_date", "2026-12-22")
    assert repo.get_state("last_digest_date") == "2026-12-22"
