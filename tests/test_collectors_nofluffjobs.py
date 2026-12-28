import json

import httpx
import respx

from hungrier.collectors.nofluffjobs import (
    NoFluffJobsCollector,
    parse_detail_payload,
    parse_listing_postings,
)
from hungrier.config import NoFluffJobsConfig, PreferencesConfig


def _prefs() -> PreferencesConfig:
    return PreferencesConfig(
        target_roles=["ML Intern", "SWE Intern"],
        accepted_onsite_cities=["Budapest"],
        accepted_remote_countries=["Hungary", "Armenia"],
        accept_broad_remote_regions=["Europe", "EMEA", "Worldwide"],
    )


def _wrap_state(payload: dict) -> str:
    return f'<html><body><script id="serverApp-state">{json.dumps(payload)}</script></body></html>'


def test_parse_listing_and_detail_handle_malformed_html() -> None:
    assert parse_listing_postings("") == []
    assert parse_listing_postings("<html><body>no state</body></html>") == []
    assert parse_listing_postings('<script id="serverApp-state">{bad json</script>') == []
    assert parse_detail_payload('<script id="serverApp-state">{bad</script>') is None


@respx.mock
async def test_nofluffjobs_filters_seniority_location_known_ids_and_parses_detail(
    monkeypatch,
) -> None:
    import hungrier.collectors.nofluffjobs as nfj_mod

    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(nfj_mod.asyncio, "sleep", _fake_sleep)

    listing_html = _wrap_state(
        {
            "hash-1": {
                "b": {
                    "postings": [
                        {
                            "id": "known-job",
                            "name": "KnownCo",
                            "title": "Junior Python Dev",
                            "url": "known-python-dev",
                            "category": "backend",
                            "seniority": ["Junior"],
                            "fullyRemote": False,
                            "location": {
                                "type": "hybrid",
                                "places": [
                                    {"city": "Budapest", "country": {"name": "Hungary"}},
                                ],
                            },
                        },
                        {
                            "id": "senior-job",
                            "name": "SeniorCo",
                            "title": "Senior Backend Engineer",
                            "url": "senior-backend",
                            "category": "backend",
                            "seniority": ["Senior", "Expert"],
                            "fullyRemote": False,
                            "location": {
                                "type": "hybrid",
                                "places": [
                                    {"city": "Budapest", "country": {"name": "Hungary"}},
                                ],
                            },
                        },
                        {
                            "id": "outside-job",
                            "name": "WarsawCo",
                            "title": "Junior Python Dev",
                            "url": "warsaw-python-dev",
                            "category": "backend",
                            "seniority": ["Junior"],
                            "fullyRemote": False,
                            "location": {
                                "type": "onsite",
                                "places": [
                                    {"city": "Warsaw", "country": {"name": "Poland"}},
                                ],
                            },
                        },
                        {
                            "id": "fresh-job",
                            "name": "Startup Kft.",
                            "title": "Junior ML & Python Engineer",
                            "url": "junior-ml-python-startup",
                            "category": "backend",
                            "seniority": ["Junior"],
                            "fullyRemote": False,
                            "posted": 1766800000000,
                            "location": {
                                "type": "hybrid",
                                "places": [
                                    {"city": "Budapest", "country": {"name": "Hungary"}},
                                ],
                            },
                        },
                    ]
                }
            }
        }
    )

    detail_html = _wrap_state(
        {
            "hash-detail": {
                "b": {
                    "title": "Junior ML & Python Engineer",
                    "company": {"name": "Startup Kft."},
                    "posted": 1766800000000,
                    "requirements": {
                        "musts": [{"value": "Python"}, {"value": "PyTorch"}],
                        "nices": [{"value": "Docker"}],
                        "languages": [{"type": "MUST", "code": "en", "level": "B2"}],
                        "description": "<ul><li>Build ML pipelines</li></ul>",
                    },
                    "details": {
                        "description": "<p>Work with a small Budapest AI team.</p>",
                    },
                }
            }
        }
    )

    list_calls = 0

    def _listing_side_effect(request: httpx.Request) -> httpx.Response:
        nonlocal list_calls
        list_calls += 1
        if list_calls == 1:
            return httpx.Response(429, headers={"Retry-After": "20"})
        return httpx.Response(200, text=listing_html)

    detail_calls: list[str] = []

    def _detail_side_effect(request: httpx.Request) -> httpx.Response:
        detail_calls.append(str(request.url))
        return httpx.Response(200, text=detail_html)

    respx.get("https://nofluffjobs.com/hu/budapest/backend").mock(side_effect=_listing_side_effect)
    respx.get("https://nofluffjobs.com/hu/job/junior-ml-python-startup").mock(
        side_effect=_detail_side_effect
    )

    cfg = NoFluffJobsConfig(
        enabled=True,
        region_prefix="hu",
        locations=["budapest"],
        categories=["backend"],
        allowed_seniorities=["trainee", "junior", "mid"],
    )
    async with httpx.AsyncClient() as client:
        collector = NoFluffJobsCollector(
            config=cfg,
            preferences=_prefs(),
            client=client,
            known_external_ids={"known-job"},
        )
        jobs = await collector.fetch()

    assert sleeps == [5.0]
    assert len(detail_calls) == 1
    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "nofluffjobs"
    assert job.external_id == "fresh-job"
    assert job.company == "Startup Kft."
    assert job.location == "Budapest, Hungary"
    assert job.workplace_type == "hybrid"
    assert "Must-have skills: Python, PyTorch" in job.description
    assert "Nice-to-have skills: Docker" in job.description
    assert "Languages: en B2 (MUST)" in job.description
    assert "Build ML pipelines" in job.description
    assert "Budapest AI team" in job.description
