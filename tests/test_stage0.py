from hungrier.config import PreferencesConfig
from hungrier.models import JobRecord
from hungrier.scoring.stage0 import evaluate_stage0


def _prefs() -> PreferencesConfig:
    return PreferencesConfig(
        rejected_title_keywords=["senior", "staff", "principal", "lead", "director", "manager"],
        entry_title_overrides=["intern", "internship", "junior", "trainee", "gyakornok"],
        blacklisted_companies=["SpamCorp"],
    )


def _job(
    title: str = "ML Engineering Intern",
    company: str = "Wise",
    description: str = "Build Python and PyTorch models on streaming event data in Budapest.",
) -> JobRecord:
    return JobRecord(
        id=1,
        source="greenhouse",
        external_id="1",
        dedup_key="wise::ml intern",
        url="https://example.com/1",
        apply_url="https://example.com/1",
        title=title,
        company=company,
        location="Budapest, Hungary",
        description=description,
        first_seen_at="2026-12-22T09:00:00+00:00",
    )


def test_stage0_rejects_senior_titles() -> None:
    result = evaluate_stage0(_job(title="Senior Machine Learning Engineer"), _prefs())
    assert result.passed is False
    assert result.reason == "rejected_title_keyword:senior"


def test_stage0_keeps_entry_override_even_with_senior_word() -> None:
    result = evaluate_stage0(_job(title="Junior Team Lead Intern"), _prefs())
    assert result.passed is True


def test_stage0_rejects_blacklisted_company() -> None:
    result = evaluate_stage0(_job(company="SpamCorp Ltd."), _prefs())
    assert result.passed is False
    assert result.reason is not None
    assert "blacklisted_company" in result.reason


def test_stage0_ignores_empty_keywords_in_config() -> None:
    prefs = PreferencesConfig(
        rejected_title_keywords=["", "   ", "senior"],
        entry_title_overrides=["", "intern"],
        blacklisted_companies=["", "  "],
    )
    assert evaluate_stage0(_job(title="Backend Developer"), prefs).passed is True


def test_stage0_rejects_empty_or_tiny_description() -> None:
    result = evaluate_stage0(_job(description="Short."), _prefs())
    assert result.passed is False
    assert result.reason == "description_too_short"


def test_stage0_passes_valid_intern_job() -> None:
    result = evaluate_stage0(_job(), _prefs())
    assert result.passed is True
    assert result.reason is None
