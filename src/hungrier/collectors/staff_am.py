from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Any

import httpx
from bs4 import BeautifulSoup

from hungrier.collectors.base import html_to_clean_text, is_location_in_scope
from hungrier.config import PreferencesConfig, StaffAmConfig
from hungrier.http_retry import RETRYABLE_STATUS_CODES, retry_delay_for
from hungrier.models import RawJob

logger = logging.getLogger(__name__)
_STAFF_USER_AGENT = "hungrier/0.1 (local job collector)"
_MAX_RETRY_AFTER_SECONDS = 5.0
_JOB_HREF_RE = re.compile(
    r"^(?:https?://(?:www\.)?staff\.am)?(?:/en)?/jobs/([a-z0-9-]+)/([a-z0-9-]+-\d+)$"
)


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_listing_links(raw_html: str) -> list[tuple[str, str, str]]:
    if not raw_html:
        return []
    soup = BeautifulSoup(raw_html, "html.parser")
    seen: set[str] = set()
    results: list[tuple[str, str, str]] = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).split("?", 1)[0].split("#", 1)[0].strip()
        match = _JOB_HREF_RE.match(href)
        if not match:
            continue
        category, slug = match.group(1).lower(), match.group(2)
        ext_id = f"{category}/{slug}"
        if ext_id in seen:
            continue
        seen.add(ext_id)
        results.append((ext_id, category, f"https://staff.am/en/jobs/{category}/{slug}"))
    return results


def _extract_job_posting_ld(soup: BeautifulSoup) -> dict[str, Any]:
    for script in soup.find_all("script", type="application/ld+json"):
        if not script.string:
            continue
        try:
            parsed = json.loads(script.string)
        except json.JSONDecodeError:
            continue
        items = parsed if isinstance(parsed, list) else [parsed]
        for obj in items:
            if isinstance(obj, dict) and obj.get("@type") == "JobPosting":
                return obj
    return {}


def _extract_section_blocks(soup: BeautifulSoup) -> list[str]:
    blocks: list[str] = []
    for section in soup.select("section.jv-sec"):
        heading_el = section.select_one("h2.jv-h")
        body_el = section.select_one("div.jv-html")
        if body_el is None:
            continue
        body_text = html_to_clean_text(str(body_el))
        if not body_text:
            continue
        heading = ""
        if heading_el is not None:
            heading = heading_el.get_text(" ", strip=True).rstrip(":").strip()
        blocks.append(f"{heading}\n{body_text}" if heading else body_text)
    return blocks


def _format_staff_location(ld: dict[str, Any], remote_only: bool) -> tuple[str, str | None]:
    loc_type = str(ld.get("jobLocationType") or "").strip().upper()
    is_remote = remote_only or loc_type == "TELECOMMUTE"
    workplace_type: str | None = "remote" if is_remote else None

    city = ""
    country = "Armenia"
    job_loc = ld.get("jobLocation")
    if isinstance(job_loc, list) and job_loc:
        job_loc = job_loc[0]
    if isinstance(job_loc, dict):
        addr = job_loc.get("address")
        if isinstance(addr, dict):
            city = str(addr.get("addressLocality") or "").strip()
            raw_country = str(addr.get("addressCountry") or "").strip()
            if raw_country and raw_country.upper() != "AM":
                country = raw_country

    parts = [p for p in (city, country) if p]
    if is_remote:
        parts.append("Remote")
    return ", ".join(parts), workplace_type


def parse_detail_page(raw_html: str, remote_only: bool = True) -> dict[str, Any] | None:
    if not raw_html:
        return None
    soup = BeautifulSoup(raw_html, "html.parser")
    ld = _extract_job_posting_ld(soup)

    title = str(ld.get("title") or "").strip()
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 is not None else ""
    if not title:
        return None

    org = ld.get("hiringOrganization")
    company = str(org.get("name") or "").strip() if isinstance(org, dict) else ""
    company = company or "Unknown"

    blocks = _extract_section_blocks(soup)
    if not blocks and ld.get("description"):
        ld_text = html_to_clean_text(str(ld.get("description") or ""))
        if ld_text:
            blocks.append(ld_text)

    location, workplace_type = _format_staff_location(ld, remote_only=remote_only)
    return {
        "title": title,
        "company": company,
        "location": location,
        "workplace_type": workplace_type,
        "description": "\n\n".join(blocks).strip(),
        "posted_at": _parse_iso_datetime(str(ld.get("datePosted") or "")),
        "employment_type": str(ld.get("employmentType") or "").strip() or None,
    }


class StaffAmCollector:
    def __init__(
        self,
        config: StaffAmConfig,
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
        if not self.config.enabled:
            return []

        allowed_cats = {
            cat.strip().lower() for cat in self.config.allowed_categories if cat.strip()
        }
        candidates: dict[str, tuple[str, str]] = {}
        seen_on_pages: set[str] = set()

        for page in range(1, max(1, self.config.max_pages) + 1):
            remote_param = "is_remote=1&" if self.config.remote_only else ""
            url = f"https://staff.am/en/jobs?{remote_param}page={page}"
            try:
                listing_html = await self._get_text(client, url)
            except Exception as exc:
                logger.warning("staff.am listing page %s failed: %s", page, exc)
                break

            links = parse_listing_links(listing_html)
            if not links:
                break
            new_on_page = 0
            for ext_id, category, job_url in links:
                if ext_id not in seen_on_pages:
                    seen_on_pages.add(ext_id)
                    new_on_page += 1
                if ext_id in self.known_external_ids or ext_id in candidates:
                    continue
                if allowed_cats and category not in allowed_cats:
                    continue
                candidates[ext_id] = (category, job_url)
            if new_on_page == 0:
                break

        if not candidates:
            return []

        detail_sem = asyncio.Semaphore(max(1, self.config.max_detail_concurrency))

        async def _fetch_detail(ext_id: str, item: tuple[str, str]) -> RawJob | None:
            category, job_url = item
            async with detail_sem:
                try:
                    detail_html = await self._get_text(client, job_url)
                except Exception as exc:
                    logger.warning("staff.am detail %s failed: %s", job_url, exc)
                    return None
            parsed = parse_detail_page(detail_html, remote_only=self.config.remote_only)
            if parsed is None:
                return None
            allowed, _ = is_location_in_scope(
                parsed["location"],
                parsed["workplace_type"],
                self.preferences,
            )
            if not allowed:
                return None
            return RawJob(
                source="staff_am",
                external_id=ext_id,
                url=job_url,
                apply_url=job_url,
                title=parsed["title"],
                company=parsed["company"],
                location=parsed["location"],
                workplace_type=parsed["workplace_type"],
                description=parsed["description"],
                posted_at=parsed["posted_at"],
                raw_metadata={
                    "category": category,
                    "employment_type": parsed["employment_type"],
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
            headers={"User-Agent": _STAFF_USER_AGENT},
        ) as owned_client:
            return await self._fetch_with_client(owned_client)
