import json

import httpx
import respx

from hungrier.collectors.staff_am import (
    StaffAmCollector,
    parse_detail_page,
    parse_listing_links,
)
from hungrier.config import PreferencesConfig, StaffAmConfig


def _prefs() -> PreferencesConfig:
    return PreferencesConfig(
        target_roles=["ML Intern", "SWE Intern"],
        accepted_onsite_cities=["Budapest"],
        accepted_remote_countries=["Hungary", "Armenia"],
        accept_broad_remote_regions=["Europe", "EMEA", "Worldwide"],
    )


def test_parse_listing_links_dedups_locale_and_strips_query() -> None:
    html = """
    <html><body>
      <a href="/jobs/software-development/python-dev-101?premium_tool=cv">Card 1</a>
      <a href="/en/jobs/software-development/python-dev-101">Card 1 EN</a>
      <a href="/en/jobs/banking/teller-22">Non-IT</a>
      <a href="/en/training-packages">Not a job</a>
    </body></html>
    """
    links = parse_listing_links(html)
    assert links == [
        (
            "software-development/python-dev-101",
            "software-development",
            "https://staff.am/en/jobs/software-development/python-dev-101",
        ),
        (
            "banking/teller-22",
            "banking",
            "https://staff.am/en/jobs/banking/teller-22",
        ),
    ]
    assert parse_detail_page("") is None
    assert parse_detail_page("<html><body>no title</body></html>") is None


@respx.mock
async def test_staff_am_filters_categories_skips_known_and_extracts_sections(monkeypatch) -> None:
    import hungrier.collectors.staff_am as staff_mod

    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(staff_mod.asyncio, "sleep", _fake_sleep)

    page1_html = """
    <html><body>
      <a href="/en/jobs/banking/accountant-10">Accountant</a>
      <a href="/en/jobs/software-development/known-dev-20">Known Dev</a>
      <a href="/jobs/other-it/junior-ml-engineer-30?src=list">Junior ML</a>
      <a href="/en/jobs/other-it/junior-ml-engineer-30">Junior ML Dup</a>
    </body></html>
    """
    page2_html = """
    <html><body>
      <a href="/en/jobs/banking/accountant-10">Accountant Again</a>
    </body></html>
    """

    ld_payload = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Junior ML Engineer",
        "employmentType": "Full time",
        "hiringOrganization": {"@type": "Organization", "name": " YerevanAI "},
        "jobLocation": {
            "@type": "Place",
            "address": {"addressLocality": "Yerevan", "addressCountry": "AM"},
        },
        "description": "<p>Short intro.</p>",
    }
    detail_html = f"""
    <html>
      <head><script type="application/ld+json">{json.dumps(ld_payload)}</script></head>
      <body>
        <h1>Junior ML Engineer</h1>
        <section class="jv-sec">
          <h2 class="jv-h">Job responsibilities<span>:</span></h2>
          <div class="jv-html"><ul><li>Train PyTorch models</li></ul></div>
        </section>
        <section class="jv-sec">
          <h2 class="jv-h">Required qualifications<span>:</span></h2>
          <div class="jv-html"><ul><li>Python and SQL</li></ul></div>
        </section>
      </body>
    </html>
    """

    page1_calls = 0

    def _page1_side_effect(request: httpx.Request) -> httpx.Response:
        nonlocal page1_calls
        page1_calls += 1
        if page1_calls == 1:
            return httpx.Response(429, headers={"Retry-After": "12"})
        return httpx.Response(200, text=page1_html)

    detail_calls: list[str] = []

    def _detail_side_effect(request: httpx.Request) -> httpx.Response:
        detail_calls.append(str(request.url))
        return httpx.Response(200, text=detail_html)

    respx.get("https://staff.am/en/jobs?is_remote=1&page=1").mock(side_effect=_page1_side_effect)
    respx.get("https://staff.am/en/jobs?is_remote=1&page=2").mock(
        return_value=httpx.Response(200, text=page2_html)
    )
    respx.get("https://staff.am/en/jobs/other-it/junior-ml-engineer-30").mock(
        side_effect=_detail_side_effect
    )

    cfg = StaffAmConfig(
        enabled=True,
        remote_only=True,
        max_pages=3,
        allowed_categories=["software-development", "other-it"],
    )
    async with httpx.AsyncClient() as client:
        collector = StaffAmCollector(
            config=cfg,
            preferences=_prefs(),
            client=client,
            known_external_ids={"software-development/known-dev-20"},
        )
        jobs = await collector.fetch()

    assert sleeps == [5.0]
    assert len(detail_calls) == 1
    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "staff_am"
    assert job.external_id == "other-it/junior-ml-engineer-30"
    assert job.company == "YerevanAI"
    assert job.location == "Yerevan, Armenia, Remote"
    assert job.workplace_type == "remote"
    assert "Train PyTorch models" in job.description
    assert "Python and SQL" in job.description
