from hungrier.models import JobRecord, JobStatus
from hungrier.scoring.feedback import format_feedback_block, select_relevant_feedback


def _job(
    job_id: int,
    title: str,
    company: str,
    description: str,
    status: JobStatus,
    note: str = "",
) -> JobRecord:
    return JobRecord(
        id=job_id,
        source="linkedin",
        external_id=str(job_id),
        dedup_key=f"{company.lower()}::{title.lower()}::budapest",
        url=f"https://example.com/{job_id}",
        apply_url=f"https://example.com/{job_id}",
        title=title,
        company=company,
        location="Budapest, Hungary",
        description=description,
        first_seen_at="2026-12-22T10:00:00+00:00",
        user_status=status,
        feedback_note=note,
    )


def test_select_relevant_feedback_caps_count_and_prioritizes_similar_jobs() -> None:
    target = _job(
        99,
        "IT Support & Business Reporting Intern",
        "HydroCo",
        "Mix of IT helpdesk, Excel reporting, and business support tasks.",
        JobStatus.NEW,
    )
    pool = [
        _job(
            1,
            "IT Intern",
            "Norsk Hydro",
            "IT helpdesk and business support reporting tasks.",
            JobStatus.BAD_MATCH,
            "Not Coding",
        ),
        _job(
            2,
            "Senior Kernel Architect",
            "ChipCo",
            "Linux kernel drivers and hardware design.",
            JobStatus.BAD_MATCH,
            "Too Senior",
        ),
        _job(
            3,
            "Sales Operations Intern",
            "SalesCo",
            "CRM pipeline management and cold outreach.",
            JobStatus.BAD_MATCH,
            "Not Coding",
        ),
        _job(
            4,
            "Marketing Analyst",
            "AdCo",
            "Social media campaigns and brand metrics.",
            JobStatus.BAD_MATCH,
            "Bad Fit",
        ),
        _job(
            5,
            "ML Engineering Intern",
            "Wise",
            "Python PyTorch streaming Kafka models.",
            JobStatus.APPLIED,
        ),
        _job(
            6,
            "Backend Intern",
            "SEON",
            "Python SQL API development.",
            JobStatus.APPLIED,
        ),
        _job(
            7,
            "Data Engineering Intern",
            "DataCo",
            "Spark ETL pipelines and PostgreSQL.",
            JobStatus.APPLIED,
        ),
    ]

    selected = select_relevant_feedback(target, pool, max_denied=2, max_applied=2)
    denied = [j for j in selected if j.user_status == JobStatus.BAD_MATCH]
    applied = [j for j in selected if j.user_status == JobStatus.APPLIED]
    assert len(denied) == 2
    assert len(applied) == 2
    assert denied[0].id == 1

    block = format_feedback_block(selected)
    assert "DENIED (Not Coding)" in block
    assert "Norsk Hydro" in block
    assert "APPLIED:" in block


def test_feedback_selector_matches_wrapper_and_excludes_target_id() -> None:
    from hungrier.scoring.feedback import FeedbackSelector

    pool = [
        _job(1, "IT Intern", "Hydro", "IT helpdesk support", JobStatus.BAD_MATCH, "Not Coding"),
        _job(2, "ML Intern", "Wise", "Python PyTorch Kafka", JobStatus.APPLIED),
        _job(3, "Data Intern", "SEON", "SQL Spark pipelines", JobStatus.APPLIED),
    ]
    selector = FeedbackSelector(pool)
    target = pool[1]
    assert [j.id for j in selector.select(target)] == [
        j.id for j in select_relevant_feedback(target, pool)
    ]
    assert all(j.id != target.id for j in selector.select(target))
