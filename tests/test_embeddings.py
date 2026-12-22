from collections.abc import Sequence

import numpy as np
import pytest

from hungrier.config import (
    AnchorsConfig,
    IdentityConfig,
    PreferencesConfig,
    ProfileConfig,
    ScoringSettings,
)
from hungrier.models import JobRecord
from hungrier.scoring.embeddings import (
    EmbeddingScorer,
    compute_anchor_scores,
    passes_embedding_gate,
)


class _FakeEncoder:
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            if "pytorch" in lowered or "python" in lowered:
                rows.append([3.0, 4.0, 0.0])
            elif "excel" in lowered or "sales" in lowered:
                rows.append([0.0, 0.0, 5.0])
            else:
                rows.append([1.0, 1.0, 1.0])
        return np.asarray(rows, dtype=np.float32)


def _profile() -> ProfileConfig:
    return ProfileConfig(
        identity=IdentityConfig(
            name="Test",
            location="Budapest",
            work_authorization="Student permit",
            summary="CS student",
        ),
        preferences=PreferencesConfig(),
        anchors=AnchorsConfig(
            positive=["Python and PyTorch ML internship"],
            negative=["Sales and Excel admin role"],
        ),
    )


def _job(job_id: int, title: str, description: str) -> JobRecord:
    return JobRecord(
        id=job_id,
        source="greenhouse",
        external_id=str(job_id),
        dedup_key=f"co::{title.lower()}",
        url=f"https://example.com/{job_id}",
        apply_url=f"https://example.com/{job_id}",
        title=title,
        company="Co",
        location="Budapest",
        description=description,
        first_seen_at="2026-12-22T09:00:00+00:00",
    )


def test_compute_anchor_scores_normalizes_and_computes_margin() -> None:
    job_vec = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    pos_vecs = np.array([[6.0, 8.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    neg_vecs = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)

    max_pos, max_neg, margin = compute_anchor_scores(job_vec, pos_vecs, neg_vecs)
    assert max_pos == pytest.approx(1.0, abs=1e-5)
    assert max_neg == pytest.approx(0.0, abs=1e-5)
    assert margin == pytest.approx(1.0, abs=1e-5)


def test_passes_embedding_gate_checks_both_floor_and_margin() -> None:
    assert passes_embedding_gate(0.55, 0.12, min_pos_sim=0.42, min_margin=0.03) is True
    assert passes_embedding_gate(0.35, 0.20, min_pos_sim=0.42, min_margin=0.03) is False
    assert passes_embedding_gate(0.60, 0.01, min_pos_sim=0.42, min_margin=0.03) is False


def test_embedding_scorer_passes_ml_and_drops_sales_excel() -> None:
    settings = ScoringSettings(embedding_min_pos_sim=0.42, embedding_min_margin=0.03)
    scorer = EmbeddingScorer(_profile(), settings, encoder=_FakeEncoder())
    jobs = [
        _job(1, "ML Intern", "Build models with Python and PyTorch."),
        _job(2, "Sales Coordinator", "Manage client spreadsheets in Excel."),
    ]
    results = dict(scorer.score_jobs(jobs))
    assert results[1].passed is True
    assert results[1].max_pos_sim == pytest.approx(1.0, abs=1e-5)
    assert results[2].passed is False
    assert results[2].margin < 0.0

    scorer.release_memory()


def test_build_job_embedding_text_keeps_head_and_tail_for_long_jds() -> None:
    from hungrier.scoring.embeddings import build_job_embedding_text

    head = "INTRO_HEADER " + ("boiler " * 400)
    tail = "REQUIREMENTS_SECTION Python PyTorch SQL Docker"
    long_job = _job(10, "ML Intern", f"{head}\n{tail}")
    text = build_job_embedding_text(long_job, max_chars=1000)

    assert "INTRO_HEADER" in text
    assert "REQUIREMENTS_SECTION" in text
    assert "PyTorch" in text
    assert len(text) <= 1120
