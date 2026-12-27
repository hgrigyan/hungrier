from pathlib import Path

import numpy as np

from hungrier.config import TailorSettings
from hungrier.models import JobRecord
from hungrier.tailor.ats_score import (
    HybridATSScorer,
    extract_jd_keywords,
    find_mentioned_tech_terms,
)
from hungrier.tailor.bank import load_resume_bank


class _FakeEmbedder:
    def __init__(self, cosine_value: float = 0.55) -> None:
        self.cosine_value = cosine_value
        self.calls = 0

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        self.calls += 1
        c = float(np.clip(self.cosine_value, -1.0, 1.0))
        s = float(np.sqrt(max(0.0, 1.0 - c * c)))
        return np.array([[1.0, 0.0], [c, s]], dtype=np.float32)


def _sample_job(description: str) -> JobRecord:
    return JobRecord(
        id=42,
        source="greenhouse",
        external_id="gh-42",
        dedup_key="wise-swe",
        url="https://example.com/42",
        apply_url="https://example.com/42",
        title="Backend Software Engineering Intern",
        company="Wise",
        location="Budapest, Hungary",
        description=description,
        first_seen_at="2026-12-23T00:00:00+00:00",
    )


def test_extract_jd_keywords_canonicalizes_aliases_and_respects_boundaries() -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")

    jd = (
        "We build backend APIs in JavaScript and Python using Postgres, Docker, "
        "K8s, and JUnit 5 for automated testing."
    )
    terms = extract_jd_keywords(jd, bank)
    assert "JavaScript" in terms
    assert "Java" not in terms
    assert "Python" in terms
    assert "PostgreSQL" in terms
    assert "Docker" in terms
    assert "Kubernetes" in terms
    assert "JUnit 5" in terms

    mentioned = find_mentioned_tech_terms("Deployed containers to Kubernetes with Java.", bank)
    assert "Kubernetes" in mentioned
    assert "Java" in mentioned
    assert "JavaScript" not in mentioned

    seasonal = extract_jd_keywords(
        "Spring 2027 internship to spark curiosity in Python systems.",
        bank,
    )
    assert "Spring Boot" not in seasonal
    assert "PySpark" not in seasonal
    assert "Python" in seasonal


def test_hybrid_score_partitions_bank_vs_missing_and_calibrates_semantic_band() -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")
    settings = TailorSettings(
        keyword_weight=0.65,
        semantic_weight=0.35,
        semantic_floor=0.45,
        semantic_ceil=0.65,
    )
    scorer = HybridATSScorer(bank=bank, settings=settings, model=_FakeEmbedder(cosine_value=0.55))

    job = _sample_job("Required skills: Python, Docker, JUnit 5, Kubernetes.")
    cv_text = "Experienced with Python and Docker pipelines."
    result = scorer.score_cv_against_job(cv_text, job)

    assert set(result.matched_in_cv) == {"Python", "Docker"}
    assert result.missing_but_in_bank == ["JUnit 5"]
    assert result.missing_from_bank == ["Kubernetes"]
    assert result.keyword_coverage == 0.5
    assert abs(result.semantic_raw - 0.55) < 1e-4
    assert abs(result.semantic_norm - 0.50) < 1e-4
    assert result.score == 50

    small_jd = _sample_job("Required skills: Python, Java, C++, Kubernetes.")
    before_small = scorer.score_cv_against_job("Python and Java developer.", small_jd)
    after_small = scorer.score_cv_against_job("Python, Java, and C++ developer.", small_jd)
    assert after_small.score - before_small.score <= 12


def test_hybrid_score_handles_zero_jd_keywords_without_division_error() -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")
    scorer = HybridATSScorer(
        bank=bank,
        settings=TailorSettings(),
        model=_FakeEmbedder(cosine_value=0.65),
    )

    job = _sample_job("Join our collaborative product team and solve tough user problems.")
    result = scorer.score_cv_against_job("Computer science student building systems.", job)

    assert result.matched_in_cv == []
    assert result.missing_but_in_bank == []
    assert result.missing_from_bank == []
    assert result.keyword_coverage == 1.0
    assert result.score == 100


def test_base_cv_cache_invalidates_on_sha256_change(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank_copy = tmp_path / "bank.yaml"
    bank_copy.write_text(
        (repo_config / "resume_bank.example.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    template_path = repo_config / "resume_template.example.docx"
    cache_path = tmp_path / ".base_cache.json"

    bank = load_resume_bank(bank_copy)
    scorer = HybridATSScorer(bank=bank, settings=TailorSettings(), model=_FakeEmbedder())

    text1 = scorer.get_or_build_base_cv_text(template_path, bank_copy, cache_path)
    assert cache_path.exists()
    assert "Anomaly Detection Pipeline" in text1

    text2 = scorer.get_or_build_base_cv_text(template_path, bank_copy, cache_path)
    assert text2 == text1

    updated_yaml = bank_copy.read_text(encoding="utf-8").replace(
        "Anomaly Detection Pipeline",
        "Streaming Fraud Engine",
    )
    bank_copy.write_text(updated_yaml, encoding="utf-8")
    bank2 = load_resume_bank(bank_copy)
    scorer2 = HybridATSScorer(bank=bank2, settings=TailorSettings(), model=_FakeEmbedder())
    text3 = scorer2.get_or_build_base_cv_text(template_path, bank_copy, cache_path)
    assert "Streaming Fraud Engine" in text3
    assert "Anomaly Detection Pipeline" not in text3


def test_c_false_positives_and_spark_pyspark_canonicalization() -> None:
    from hungrier.tailor.ats_score import canonicalize_skill

    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")

    false_positive_jd = (
        "Well-funded Series C startup partnering with C-suite and C-level executives. "
        "Copyright (c) 2026. Pick Option C or build iOS apps in Objective-C."
    )
    assert "C" not in extract_jd_keywords(false_positive_jd, bank)

    for valid_text in (
        "Required skills: Python, C, Java.",
        "Low-level systems programming in C/C++.",
        "Languages (C, C++) and Rust.",
        "Core stack (Python, C).",
    ):
        assert "C" in find_mentioned_tech_terms(valid_text, bank), valid_text

    assert canonicalize_skill("Spark (PySpark)", bank) == "PySpark"
    assert canonicalize_skill("PySpark", bank) == "PySpark"
    assert "PySpark" in find_mentioned_tech_terms("ETL with Spark (PySpark) clusters.", bank)


def test_owned_model_caches_jd_embedding_and_clears_on_release() -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")

    encode_calls: list[tuple[list[str], bool | None]] = []

    class _OwnedFakeModel:
        def encode(
            self,
            texts: list[str],
            normalize_embeddings: bool = True,
            show_progress_bar: bool | None = None,
        ) -> np.ndarray:
            encode_calls.append((list(texts), show_progress_bar))
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    scorer = HybridATSScorer(bank=bank, settings=TailorSettings())
    scorer._model = _OwnedFakeModel()

    job = _sample_job("Python and Docker backend systems.")
    scorer.score_cv_against_job("CV version 1 with Python", job)
    scorer.score_cv_against_job("CV version 2 with Python and Docker", job)

    assert len(encode_calls) == 3
    assert all(flag is False for _, flag in encode_calls)
    assert len(scorer._jd_vec_cache) == 1

    scorer.release_memory()
    assert scorer._jd_vec_cache == {}
    assert scorer._model is None
