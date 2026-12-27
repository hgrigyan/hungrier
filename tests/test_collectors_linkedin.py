from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from hungrier.collectors.linkedin import LinkedInCollector, compute_catchup_hours
from hungrier.config import LinkedInQueryConfig, LinkedInSourceConfig, PreferencesConfig
from hungrier.storage.db import JobRepository


def _prefs() -> PreferencesConfig:
    return PreferencesConfig(
        accepted_onsite_cities=["Budapest"],
        accepted_remote_countries=["Hungary", "Armenia"],
        accept_broad_remote_regions=["Europe", "EMEA", "Worldwide"],
    )


def test_compute_catchup_hours_clamps_correctly() -> None:
    now = datetime(2026, 12, 22, 21, 0, tzinfo=UTC)
    assert compute_catchup_hours(None, now=now) == 48
    assert compute_catchup_hours((now - timedelta(minutes=30)).isoformat(), now=now) == 3
    assert compute_catchup_hours((now - timedelta(hours=24)).isoformat(), now=now) == 26
    assert compute_catchup_hours((now - timedelta(days=5)).isoformat(), now=now) == 72


def test_linkedin_collector_handles_partial_429_and_never_passes_easy_apply(
    tmp_path: Path,
) -> None:
    repo = JobRepository(tmp_path / "li.db")
    repo.init_schema()
    captured_kwargs: list[dict] = []

    def fake_scrape(**kwargs):
        captured_kwargs.append(kwargs)
        if kwargs["location"] == "Armenia":
            raise RuntimeError("HTTP 429 Too Many Requests")
        return pd.DataFrame(
            [
                {
                    "id": "li-1",
                    "job_url": "https://www.linkedin.com/jobs/view/1",
                    "job_url_direct": "https://boards.greenhouse.io/wise/jobs/1",
                    "title": "ML Intern",
                    "company": "Wise",
                    "location": "Budapest, Hungary",
                    "is_remote": False,
                    "description": "Python and PyTorch ML internship.",
                    "date_posted": "2026-12-22",
                }
            ]
        )

    source_cfg = LinkedInSourceConfig(
        min_delay_seconds=0.0,
        max_delay_seconds=0.0,
        queries=[
            LinkedInQueryConfig(
                search_term="ml intern",
                location="Budapest, Hungary",
                results_wanted=10,
                require_remote=False,
            ),
            LinkedInQueryConfig(
                search_term="python intern",
                location="Armenia",
                results_wanted=10,
                require_remote=True,
            ),
        ],
    )
    collector = LinkedInCollector(
        config=source_cfg,
        preferences=_prefs(),
        repo=repo,
        scrape_fn=fake_scrape,
        sleep_fn=lambda _: None,
    )
    jobs, any_succeeded = collector.collect()

    assert any_succeeded is True
    assert len(jobs) == 1
    assert jobs[0].apply_url == "https://boards.greenhouse.io/wise/jobs/1"
    for call in captured_kwargs:
        assert "easy_apply" not in call
        assert "is_remote" not in call
        assert call["hours_old"] == 48
        assert call["linkedin_fetch_description"] is True


def test_linkedin_collector_rejects_yerevan_onsite_even_on_remote_query(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "li_armenia.db")
    repo.init_schema()

    def fake_scrape(**kwargs):
        return pd.DataFrame(
            [
                {
                    "id": "am-1",
                    "job_url": "https://www.linkedin.com/jobs/view/10",
                    "title": "Python Intern",
                    "company": "ArmTech",
                    "location": "Yerevan, Armenia",
                    "is_remote": False,
                    "description": "On-site office internship.",
                },
                {
                    "id": "am-2",
                    "job_url": "https://www.linkedin.com/jobs/view/11",
                    "title": "Remote Python Intern",
                    "company": "ArmTech",
                    "location": "Yerevan, Armenia",
                    "is_remote": True,
                    "description": "Fully remote internship.",
                },
            ]
        )

    source_cfg = LinkedInSourceConfig(
        min_delay_seconds=0.0,
        max_delay_seconds=0.0,
        queries=[
            LinkedInQueryConfig(
                search_term="remote python intern",
                location="Armenia",
                results_wanted=5,
                require_remote=True,
            )
        ],
    )
    collector = LinkedInCollector(
        config=source_cfg,
        preferences=_prefs(),
        repo=repo,
        scrape_fn=fake_scrape,
        sleep_fn=lambda _: None,
    )
    jobs, _ = collector.collect()
    assert [j.external_id for j in jobs] == ["am-2"]


def test_linkedin_collector_treats_nan_is_remote_as_false(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "li_nan.db")
    repo.init_schema()

    def fake_scrape(**kwargs):
        return pd.DataFrame(
            [
                {
                    "id": "am-nan",
                    "job_url": "https://www.linkedin.com/jobs/view/12",
                    "title": "Python Intern",
                    "company": "ArmTech",
                    "location": "Yerevan, Armenia",
                    "is_remote": float("nan"),
                    "description": "On-site Yerevan internship with missing is_remote flag.",
                },
                {
                    "id": "hu-na",
                    "job_url": "https://www.linkedin.com/jobs/view/13",
                    "title": "Backend Intern",
                    "company": "DebrecenCo",
                    "location": "Debrecen, Hungary",
                    "is_remote": pd.NA,
                    "description": "On-site Debrecen role.",
                },
            ]
        )

    source_cfg = LinkedInSourceConfig(
        min_delay_seconds=0.0,
        max_delay_seconds=0.0,
        queries=[
            LinkedInQueryConfig(
                search_term="python intern",
                location="Armenia",
                results_wanted=5,
                require_remote=False,
            )
        ],
    )
    collector = LinkedInCollector(
        config=source_cfg,
        preferences=_prefs(),
        repo=repo,
        scrape_fn=fake_scrape,
        sleep_fn=lambda _: None,
    )
    jobs, _ = collector.collect()
    assert jobs == []


def test_linkedin_collector_ignores_remote_sensing_and_not_remote_titles(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "li_titles.db")
    repo.init_schema()

    def fake_scrape(**kwargs):
        return pd.DataFrame(
            [
                {
                    "id": "rs-1",
                    "job_url": "https://www.linkedin.com/jobs/view/20",
                    "title": "Remote Sensing ML Intern",
                    "company": "GeoTech",
                    "location": "Yerevan, Armenia",
                    "is_remote": False,
                    "description": "Satellite image processing on-site in Yerevan.",
                },
                {
                    "id": "nr-2",
                    "job_url": "https://www.linkedin.com/jobs/view/21",
                    "title": "Python Intern (Not Remote)",
                    "company": "OfficeTech",
                    "location": "Yerevan, Armenia",
                    "is_remote": False,
                    "description": "On-site office role.",
                },
                {
                    "id": "req-3",
                    "job_url": "https://www.linkedin.com/jobs/view/22",
                    "title": "Budapest On-Site Intern",
                    "company": "BpTech",
                    "location": "Budapest, Hungary",
                    "is_remote": False,
                    "description": "On-site Budapest role on a require_remote query.",
                },
            ]
        )

    source_cfg = LinkedInSourceConfig(
        min_delay_seconds=0.0,
        max_delay_seconds=0.0,
        queries=[
            LinkedInQueryConfig(
                search_term="remote python intern",
                location="Armenia",
                results_wanted=5,
                require_remote=True,
            )
        ],
    )
    collector = LinkedInCollector(
        config=source_cfg,
        preferences=_prefs(),
        repo=repo,
        scrape_fn=fake_scrape,
        sleep_fn=lambda _: None,
    )
    jobs, _ = collector.collect()
    assert jobs == []


def test_linkedin_collector_all_429_does_not_advance_last_ok_timestamp(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "li_fail.db")
    repo.init_schema()
    old_ts = "2026-12-21T10:00:00+00:00"
    repo.set_state("last_linkedin_ok_at", old_ts)

    def always_429(**kwargs):
        raise RuntimeError("429 Too Many Requests")

    source_cfg = LinkedInSourceConfig(
        min_delay_seconds=0.0,
        max_delay_seconds=0.0,
        queries=[
            LinkedInQueryConfig(
                search_term="ml intern",
                location="Budapest, Hungary",
                results_wanted=5,
                require_remote=False,
            )
        ],
    )
    collector = LinkedInCollector(
        config=source_cfg,
        preferences=_prefs(),
        repo=repo,
        scrape_fn=always_429,
        sleep_fn=lambda _: None,
    )
    jobs, any_succeeded = collector.collect()

    assert jobs == []
    assert any_succeeded is False
    assert repo.get_state("last_linkedin_ok_at") == old_ts


def test_linkedin_collector_backs_off_and_aborts_after_two_consecutive_429s(
    tmp_path: Path,
) -> None:
    repo = JobRepository(tmp_path / "li_429_abort.db")
    repo.init_schema()
    called_terms: list[str] = []
    sleeps: list[float] = []

    def always_429(**kwargs):
        called_terms.append(kwargs["search_term"])
        raise RuntimeError("HTTP 429 Too Many Requests")

    source_cfg = LinkedInSourceConfig(
        min_delay_seconds=0.0,
        max_delay_seconds=0.0,
        queries=[
            LinkedInQueryConfig(search_term="q1", location="Budapest", results_wanted=5),
            LinkedInQueryConfig(search_term="q2", location="Budapest", results_wanted=5),
            LinkedInQueryConfig(search_term="q3", location="Budapest", results_wanted=5),
        ],
    )
    collector = LinkedInCollector(
        config=source_cfg,
        preferences=_prefs(),
        repo=repo,
        scrape_fn=always_429,
        sleep_fn=sleeps.append,
    )
    jobs, any_succeeded = collector.collect()
    assert jobs == []
    assert any_succeeded is False
    assert called_terms == ["q1", "q2"]
    assert sleeps and sleeps[0] >= 5.0
