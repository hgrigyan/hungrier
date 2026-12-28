from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

import httpx
from bs4 import BeautifulSoup

from hungrier.collectors.base import html_to_clean_text, is_location_in_scope
from hungrier.config import NoFluffJobsConfig, PreferencesConfig
from hungrier.http_retry import RETRYABLE_STATUS_CODES, retry_delay_for
from hungrier.models import RawJob

logger = logging.getLogger(__name__)
_NFJ_USER_AGENT = "hungrier/0.1 (local job collector)"
_MAX_RETRY_AFTER_SECONDS = 5.0


def _parse_epoch_ms(value: int | float | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC)
    except (ValueError, OSError):
        return None


def _extract_server_app_state(raw_html: str) -> dict[str, Any]:
    if not raw_html:
        return {}
    soup = BeautifulSoup(raw_html, "html.parser")
    script = soup.find("script", id="serverApp-state") or soup.find("script", id="ng-state")
    if script is None or not script.string:
        return {}
    try:
        parsed = json.loads(script.string)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_listing_postings(raw_html: str) -> list[dict[str, Any]]:
    state = _extract_server_app_state(raw_html)
    for value in state.values():
        if not isinstance(value, dict):
            continue
        body = value.get("b", value)
        if isinstance(body, dict) and isinstance(body.get("postings"), list):
            return [item for item in body["postings"] if isinstance(item, dict)]
    return []


def parse_detail_payload(raw_html: str) -> dict[str, Any] | None:
    state = _extract_server_app_state(raw_html)
    for value in state.values():
        if not isinstance(value, dict):
            continue
        body = value.get("b", value)
        if isinstance(body, dict) and "requirements" in body and "details" in body:
            return body
    return None


def _matches_allowed_seniority(posting: dict[str, Any], allowed: set[str]) -> bool:
    if not allowed:
        return True
    raw_levels = posting.get("seniority")
    if not isinstance(raw_levels, list) or not raw_levels:
        return True
    normalized = {str(level).strip().lower() for level in raw_levels if str(level).strip()}
    if not normalized:
        return True
    return bool(normalized & allowed)


def _format_nfj_location(posting: dict[str, Any]) -> tuple[str, str | None]:
    loc_obj = posting.get("location")
    loc_dict = loc_obj if isinstance(loc_obj, dict) else {}
    fully_remote = bool(posting.get("fullyRemote") or loc_dict.get("fullyRemote"))
    loc_type = str(loc_dict.get("type") or "").strip().lower()

    if fully_remote or loc_type == "remote":
        workplace_type: str | None = "remote"
    elif loc_type == "hybrid":
        workplace_type = "hybrid"
    elif loc_type == "onsite":
        workplace_type = "onsite"
    else:
        workplace_type = None

    places = loc_dict.get("places")
    segments: list[str] = []
    if isinstance(places, list):
        for place in places:
            if not isinstance(place, dict):
                continue
            city = str(place.get("city") or "").strip()
            country_obj = place.get("country")
            country = (
                str(country_obj.get("name") or "").strip() if isinstance(country_obj, dict) else ""
            )
            parts = [p for p in (city, country) if p]
            if parts:
                seg = ", ".join(parts)
                if seg not in segments:
                    segments.append(seg)

    location = "; ".join(segments)
    if workplace_type == "remote" and "remote" not in location.lower():
        location = f"{location}; Remote" if location else "Remote, Hungary"
    return location, workplace_type


def _build_nfj_description(detail: dict[str, Any]) -> str:
    blocks: list[str] = []
    reqs = detail.get("requirements") if isinstance(detail.get("requirements"), dict) else {}
    details = detail.get("details") if isinstance(detail.get("details"), dict) else {}

    musts = [
        str(item.get("value") or "").strip()
        for item in (reqs.get("musts") or [])
        if isinstance(item, dict) and str(item.get("value") or "").strip()
    ]
    if musts:
        blocks.append("Must-have skills: " + ", ".join(musts))

    nices = [
        str(item.get("value") or "").strip()
        for item in (reqs.get("nices") or [])
        if isinstance(item, dict) and str(item.get("value") or "").strip()
    ]
    if nices:
        blocks.append("Nice-to-have skills: " + ", ".join(nices))

    langs = []
    for item in reqs.get("languages") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip().lower()
        req_type = str(item.get("type") or "").strip().upper()
        level = str(item.get("level") or "").strip()
        if code:
            tag = " ".join(p for p in (code, level, f"({req_type})" if req_type else "") if p)
            langs.append(tag)
    if langs:
        blocks.append("Languages: " + ", ".join(langs))

    req_desc = html_to_clean_text(str(reqs.get("description") or ""))
    if req_desc:
        blocks.append(req_desc)

    det_desc = html_to_clean_text(str(details.get("description") or ""))
    if det_desc:
        blocks.append(det_desc)

    return "\n\n".join(blocks).strip()


class NoFluffJobsCollector:
    def __init__(
        self,
        config: NoFluffJobsConfig,
        preferences: PreferencesConfig,
        client: httpx.AsyncClient | None = None,
        known_external_ids: set[str] | None = None,
    ) -> None:
        self.config = config
        self.preferences = preferences
        self._client = client
        self.known_external_ids = known_external_ids or set()

    async def _get_text(self, client: httpx.AsyncClient, url: str) -> str:
        for attempt in range(2):
            try:
                response = await client.get(url)
            except httpx.TransportError:
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise
            if response.status_code in RETRYABLE_STATUS_CODES and attempt == 0:
                await asyncio.sleep(
                    retry_delay_for(response, default=1.0, cap=_MAX_RETRY_AFTER_SECONDS)
                )
                continue
            response.raise_for_status()
            return response.text
        return ""

    async def _fetch_with_client(self, client: httpx.AsyncClient) -> list[RawJob]:
        if not self.config.enabled or not self.config.locations or not self.config.categories:
            return []

        region = self.config.region_prefix.strip("/")
        allowed_seniorities = {
            level.strip().lower() for level in self.config.allowed_seniorities if level.strip()
        }
        listing_urls = [
            f"https://nofluffjobs.com/{region}/{loc.strip('/')}/{cat.strip('/')}"
            for loc in self.config.locations
            for cat in self.config.categories
        ]

        list_sem = asyncio.Semaphore(4)

        async def _fetch_listing(url: str) -> list[dict[str, Any]]:
            async with list_sem:
                try:
                    raw_html = await self._get_text(client, url)
                    return parse_listing_postings(raw_html)
                except Exception as exc:
                    logger.warning("NoFluffJobs listing %s failed: %s", url, exc)
                    return []

        batches = await asyncio.gather(*(_fetch_listing(u) for u in listing_urls))

        candidates: dict[str, tuple[dict[str, Any], str, str | None, str]] = {}
        for batch in batches:
            for posting in batch:
                slug = str(posting.get("url") or "").strip()
                ext_id = str(posting.get("id") or slug).strip()
                if not ext_id or not slug:
                    continue
                if ext_id in self.known_external_ids or ext_id in candidates:
                    continue
                if not _matches_allowed_seniority(posting, allowed_seniorities):
                    continue
                location, workplace_type = _format_nfj_location(posting)
                allowed, _ = is_location_in_scope(location, workplace_type, self.preferences)
                if not allowed:
                    continue
                candidates[ext_id] = (posting, location, workplace_type, slug)

        if not candidates:
            return []

        detail_sem = asyncio.Semaphore(max(1, self.config.max_detail_concurrency))

        async def _fetch_detail(
            ext_id: str,
            item: tuple[dict[str, Any], str, str | None, str],
        ) -> RawJob | None:
            posting, location, workplace_type, slug = item
            job_url = f"https://nofluffjobs.com/{region}/job/{slug}"
            async with detail_sem:
                try:
                    detail_html = await self._get_text(client, job_url)
                except Exception as exc:
                    logger.warning("NoFluffJobs detail %s failed: %s", job_url, exc)
                    return None
            detail = parse_detail_payload(detail_html)
            if detail is None:
                return None

            company_obj = detail.get("company")
            company = (
                str(company_obj.get("name") or "").strip()
                if isinstance(company_obj, dict)
                else str(posting.get("name") or "").strip()
            )
            title = str(detail.get("title") or posting.get("title") or "").strip()
            if not title:
                return None
            posted_ms = detail.get("posted") or posting.get("posted")
            return RawJob(
                source="nofluffjobs",
                external_id=ext_id,
                url=job_url,
                apply_url=job_url,
                title=title,
                company=company or "Unknown",
                location=location,
                workplace_type=workplace_type,
                description=_build_nfj_description(detail),
                posted_at=_parse_epoch_ms(posted_ms),
                raw_metadata={
                    "category": posting.get("category"),
                    "seniority": posting.get("seniority") or [],
                },
            )

        jobs = await asyncio.gather(*(_fetch_detail(eid, item) for eid, item in candidates.items()))
        return [job for job in jobs if job is not None]

    async def fetch(self) -> list[RawJob]:
        if self._client is not None:
            return await self._fetch_with_client(self._client)
        async with httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=True,
            headers={"User-Agent": _NFJ_USER_AGENT},
        ) as owned_client:
            return await self._fetch_with_client(owned_client)
