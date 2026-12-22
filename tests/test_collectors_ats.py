from pathlib import Path

import httpx
import pytest
import respx

from hungrier.collectors.ats import (
    AshbyCollector,
    GreenhouseCollector,
    LeverCollector,
    fetch_all_ats_boards,
)
from hungrier.collectors.base import html_to_clean_text, is_location_in_scope
from hungrier.config import PreferencesConfig, SourceBoardConfig
from hungrier.models import (
    JobEvaluation,
    JobTier,
    LLMJobAssessment,
    RawJob,
)
from hungrier.storage.db import JobRepository


def _sample_preferences() -> PreferencesConfig:
    return PreferencesConfig(
        accepted_onsite_cities=["Budapest"],
        accepted_remote_countries=["Hungary", "Armenia"],
        accept_broad_remote_regions=["Europe", "EMEA", "Worldwide"],
    )


def test_html_to_clean_text_strips_tags_and_preserves_bullets() -> None:
    raw_html = (
        "<div><h2>Requirements</h2><ul><li>Python &amp; PyTorch</li>"
        "<li>SQL &amp; Docker</li></ul><p>Apply now!</p></div>"
    )
    cleaned = html_to_clean_text(raw_html)
    assert "Requirements" in cleaned
    assert "- Python & PyTorch" in cleaned
    assert "- SQL & Docker" in cleaned
    assert "Apply now!" in cleaned
    assert "<" not in cleaned


@pytest.mark.parametrize(
    ("location", "workplace_type", "expected"),
    [
        ("Budapest, Hungary", "onsite", True),
        ("Budapest", None, True),
        ("Remote - Hungary", "remote", True),
        ("Hungary (Remote)", None, True),
        ("Debrecen, Hungary", "onsite", False),
        ("Szeged, Hungary", None, False),
        ("Yerevan, Armenia", "onsite", False),
        ("Yerevan, Armenia", "hybrid", False),
        ("Yerevan, Armenia", None, False),
        ("Yerevan, Armenia (Remote)", None, True),
        ("Armenia", "remote", True),
        ("Remote - EMEA", "remote", True),
        ("Europe (Remote)", None, True),
        ("San Francisco, CA (Remote US)", "remote", False),
        ("Budapest, Hungary; New York, United States", "hybrid", True),
        ("Remote - US Only (not Budapest)", "remote", False),
        ("Budapest, Hungary (Remote US)", "remote", False),
        ("London, United Kingdom", "onsite", False),
        ("Remote - US Only", "remote", False),
    ],
)
def test_location_pre_filter_armenia_and_hungary(
    location: str,
    workplace_type: str | None,
    expected: bool,
) -> None:
    allowed, _reason = is_location_in_scope(
        location=location,
        workplace_type=workplace_type,
        preferences=_sample_preferences(),
    )
    assert allowed is expected


@respx.mock
async def test_greenhouse_lever_ashby_collectors_parse_and_filter() -> None:
    respx.get("https://boards-api.greenhouse.io/v1/boards/wise/jobs?content=true").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 42,
                        "title": "ML Intern",
                        "absolute_url": "https://boards.greenhouse.io/wise/jobs/42",
                        "location": {"name": "Budapest, Hungary"},
                        "content": "<p>Work with Python and Kafka.</p>",
                        "updated_at": "2026-12-22T08:00:00Z",
                    },
                    {
                        "id": 43,
                        "title": "US Operations Analyst",
                        "absolute_url": "https://boards.greenhouse.io/wise/jobs/43",
                        "location": {"name": "Austin, TX"},
                        "content": "<p>US only role.</p>",
                    },
                ]
            },
        )
    )
    respx.get("https://api.lever.co/v0/postings/superannotate?mode=json").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "lv-1",
                    "text": "Junior AI Engineer",
                    "hostedUrl": "https://jobs.lever.co/superannotate/lv-1",
                    "applyUrl": "https://jobs.lever.co/superannotate/lv-1/apply",
                    "workplaceType": "remote",
                    "categories": {"location": "Yerevan, Armenia"},
                    "descriptionPlain": "PyTorch and data pipelines.",
                    "createdAt": 1766390400000,
                },
                {
                    "id": "lv-2",
                    "text": "Office Coordinator",
                    "hostedUrl": "https://jobs.lever.co/superannotate/lv-2",
                    "workplaceType": "onsite",
                    "categories": {"location": "Yerevan, Armenia"},
                    "descriptionPlain": "On-site Yerevan role.",
                },
            ],
        )
    )
    respx.get("https://api.ashbyhq.com/posting-api/job-board/seon").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": "ash-9",
                        "title": "Data Engineering Intern",
                        "jobUrl": "https://jobs.ashbyhq.com/seon/ash-9",
                        "applyUrl": "https://jobs.ashbyhq.com/seon/ash-9/application",
                        "location": "Budapest",
                        "workplaceType": "Hybrid",
                        "descriptionHtml": "<p>PostgreSQL and Docker.</p>",
                        "publishedAt": "2026-12-22T09:00:00Z",
                    }
                ]
            },
        )
    )

    prefs = _sample_preferences()
    boards = [
        SourceBoardConfig(provider="greenhouse", slug="wise", company="Wise"),
        SourceBoardConfig(provider="lever", slug="superannotate", company="SuperAnnotate"),
        SourceBoardConfig(provider="ashby", slug="seon", company="SEON"),
    ]
    async with httpx.AsyncClient() as client:
        gh_jobs = await GreenhouseCollector(boards[0], prefs, client).fetch()
        lv_jobs = await LeverCollector(boards[1], prefs, client).fetch()
        ash_jobs = await AshbyCollector(boards[2], prefs, client).fetch()
        all_jobs = await fetch_all_ats_boards(boards, prefs, client)

    assert len(gh_jobs) == 1
    assert gh_jobs[0].title == "ML Intern"
    assert "Python and Kafka" in gh_jobs[0].description

    assert len(lv_jobs) == 1
    assert lv_jobs[0].external_id == "lv-1"
    assert lv_jobs[0].apply_url.endswith("/apply")

    assert len(ash_jobs) == 1
    assert ash_jobs[0].company == "SEON"
    assert len(all_jobs) == 3


@respx.mock
async def test_fetch_all_ats_boards_isolates_single_board_failure() -> None:
    respx.get("https://boards-api.greenhouse.io/v1/boards/broken/jobs?content=true").mock(
        return_value=httpx.Response(500)
    )
    respx.get("https://api.ashbyhq.com/posting-api/job-board/seon").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": "ash-1",
                        "title": "Backend Intern",
                        "jobUrl": "https://jobs.ashbyhq.com/seon/ash-1",
                        "location": "Budapest",
                        "descriptionPlain": "Python backend.",
                    }
                ]
            },
        )
    )
    boards = [
        SourceBoardConfig(provider="greenhouse", slug="broken", company="BrokenCo"),
        SourceBoardConfig(provider="ashby", slug="seon", company="SEON"),
    ]
    async with httpx.AsyncClient() as client:
        jobs = await fetch_all_ats_boards(boards, _sample_preferences(), client)
    assert len(jobs) == 1
    assert jobs[0].company == "SEON"


def test_cross_source_dedup_upgrades_linkedin_to_direct_ats_without_rescoring(
    tmp_path: Path,
) -> None:
    repo = JobRepository(tmp_path / "dedup.db")
    repo.init_schema()

    linkedin_job = RawJob(
        source="linkedin",
        external_id="li-999",
        url="https://www.linkedin.com/jobs/view/999",
        apply_url="https://www.linkedin.com/jobs/view/999",
        title="ML Engineering Intern",
        company="Wise",
        location="Budapest, Hungary",
        description="Short snippet.",
    )
    job_id, is_new = repo.upsert_job(linkedin_job)
    assert is_new is True

    assessment = LLMJobAssessment(
        why_it_fits=["Strong PyTorch fit"],
        red_flags=[],
        role_category="ml_ai",
        blocked_language_required="none",
        seniority_fit="intern_entry",
        is_actual_programming=True,
        work_auth_eligibility="eligible",
        work_auth_note="Budapest eligible",
        skills_overlap=5,
        seniority_fit_score=5,
        role_alignment=5,
        practical_fit=5,
    )
    repo.save_evaluation(
        job_id, JobEvaluation(score=100, tier=JobTier.STRONG_FIT, assessment=assessment)
    )
    repo.mark_instant_notified([job_id])

    gh_job = RawJob(
        source="greenhouse",
        external_id="gh-555",
        url="https://boards.greenhouse.io/wise/jobs/555",
        apply_url="https://boards.greenhouse.io/wise/jobs/555#app",
        title="ML Engineering Intern!",
        company="Wise",
        location="Budapest, Hungary",
        description="Much longer full description with PyTorch, Kafka, Docker, and SQL.",
    )
    merged_id, is_new_after = repo.upsert_job(gh_job)
    assert merged_id == job_id
    assert is_new_after is False

    record = repo.get_job(job_id)
    assert record is not None
    assert record.source == "greenhouse"
    assert record.external_id == "gh-555"
    assert record.apply_url == "https://boards.greenhouse.io/wise/jobs/555#app"
    assert "Kafka" in record.description
    assert record.score == 100
    assert record.notified_instant_at is not None
    assert repo.list_unnotified_strong_fits() == []


def test_cross_source_upgrade_avoids_unique_constraint_crash_and_preserves_metadata(
    tmp_path: Path,
) -> None:
    repo = JobRepository(tmp_path / "upgrade_conflict.db")
    repo.init_schema()

    li_id, _ = repo.upsert_job(
        RawJob(
            source="linkedin",
            external_id="li-10",
            url="https://linkedin.com/jobs/10",
            apply_url="https://linkedin.com/jobs/10",
            title="ML Intern",
            company="Wise",
            location="Budapest, Hungary",
            description="Short snippet.",
        )
    )
    gh_id, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-10",
            url="https://boards.greenhouse.io/wise/jobs/10",
            apply_url="https://boards.greenhouse.io/wise/jobs/10",
            title="ML Intern (Risk Team)",
            company="Wise",
            location="Budapest, Hungary",
            raw_metadata={"board_slug": "wise"},
        )
    )
    assert li_id != gh_id

    merged_id, is_new = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-10",
            url="https://linkedin.com/jobs/10",
            apply_url="https://boards.greenhouse.io/wise/jobs/10#app",
            title="ML Intern",
            company="Wise",
            location="Budapest, Hungary",
            raw_metadata={"board_slug": "wise"},
        )
    )
    assert is_new is False
    assert merged_id in {li_id, gh_id}


def test_source_board_slug_rejects_path_traversal() -> None:
    with pytest.raises(ValueError):
        SourceBoardConfig(provider="greenhouse", slug="../evil?x=1", company="Evil")


@respx.mock
async def test_ats_collectors_handle_lever_eu_lists_and_malformed_items() -> None:
    respx.get("https://api.eu.lever.co/v0/postings/euco?mode=json").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "eu-1",
                    "text": "ML Intern",
                    "hostedUrl": "https://jobs.eu.lever.co/euco/eu-1",
                    "categories": {"location": "Budapest, Hungary"},
                    "descriptionPlain": "Intro.",
                    "lists": [{"text": "Requirements", "content": "<li>Python</li>"}],
                },
                {"broken_item_missing_id": True},
            ],
        )
    )
    respx.get("https://boards-api.greenhouse.io/v1/boards/nulljobs/jobs?content=true").mock(
        return_value=httpx.Response(200, json={"jobs": None})
    )
    boards = [
        SourceBoardConfig(provider="lever_eu", slug="euco", company="EuCo"),
        SourceBoardConfig(provider="greenhouse", slug="nulljobs", company="NullCo"),
    ]
    async with httpx.AsyncClient() as client:
        jobs = await fetch_all_ats_boards(boards, _sample_preferences(), client)

    assert len(jobs) == 1
    assert jobs[0].source == "lever_eu"
    assert "Requirements" in jobs[0].description
    assert "- Python" in jobs[0].description
