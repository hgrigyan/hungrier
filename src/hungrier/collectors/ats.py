from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from hungrier.collectors.base import JobSource, html_to_clean_text, is_location_in_scope
from hungrier.config import PreferencesConfig, SourceBoardConfig
from hungrier.http_retry import RETRYABLE_STATUS_CODES, retry_delay_for
from hungrier.models import RawJob

logger = logging.getLogger(__name__)
MAX_CONCURRENT_BOARDS = 8
MAX_ATS_RETRY_AFTER_SECONDS = 5.0
_ATS_USER_AGENT = "hungrier/0.1 (local job collector)"


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_epoch_ms(value: int | float | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC)
    except (ValueError, OSError):
        return None


class _BaseATSCollector:
    def __init__(
        self,
        board: SourceBoardConfig,
        preferences: PreferencesConfig,
        client: httpx.AsyncClient,
        known_external_ids: set[str] | None = None,
    ) -> None:
        self.board = board
        self.preferences = preferences
        self.client = client
        self.known_external_ids = known_external_ids or set()

    async def _get_json(self, url: str, params: dict[str, str] | None = None) -> Any:
        for attempt in range(2):
            try:
                response = await self.client.get(url, params=params)
            except httpx.TransportError:
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise
            if response.status_code in RETRYABLE_STATUS_CODES and attempt == 0:
                await asyncio.sleep(
                    retry_delay_for(response, default=1.0, cap=MAX_ATS_RETRY_AFTER_SECONDS)
                )
                continue
            response.raise_for_status()
            return response.json()
        return {}

    def _is_in_scope(self, location: str, workplace_type: str | None) -> bool:
        allowed, _ = is_location_in_scope(location, workplace_type, self.preferences)
        return allowed


class GreenhouseCollector(_BaseATSCollector):
    async def fetch(self) -> list[RawJob]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{self.board.slug}/jobs"
        payload = await self._get_json(url, params={"content": "true"})
        items = payload.get("jobs") if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        results: list[RawJob] = []
        for item in items:
            if not isinstance(item, dict) or item.get("id") is None:
                continue
            loc_obj = item.get("location")
            location = str(loc_obj.get("name") if isinstance(loc_obj, dict) else loc_obj or "")
            workplace_type = "remote" if "remote" in location.lower() else None
            if not self._is_in_scope(location, workplace_type):
                continue
            job_url = str(item.get("absolute_url") or "")
            results.append(
                RawJob(
                    source="greenhouse",
                    external_id=str(item["id"]),
                    url=job_url,
                    apply_url=job_url,
                    title=str(item.get("title") or ""),
                    company=self.board.company,
                    location=location,
                    workplace_type=workplace_type,
                    description=html_to_clean_text(str(item.get("content") or "")),
                    posted_at=_parse_iso_datetime(item.get("updated_at")),
                    raw_metadata={"board_slug": self.board.slug},
                )
            )
        return results


class LeverCollector(_BaseATSCollector):
    async def fetch(self) -> list[RawJob]:
        host = "api.eu.lever.co" if self.board.provider == "lever_eu" else "api.lever.co"
        url = f"https://{host}/v0/postings/{self.board.slug}"
        items = await self._get_json(url, params={"mode": "json"})
        if not isinstance(items, list):
            return []

        results: list[RawJob] = []
        for item in items:
            if not isinstance(item, dict) or item.get("id") is None:
                continue
            categories = item.get("categories")
            location = str(categories.get("location") or "") if isinstance(categories, dict) else ""
            workplace = item.get("workplaceType")
            workplace_type = workplace.lower() if isinstance(workplace, str) else None
            if not self._is_in_scope(location, workplace_type):
                continue
            hosted_url = str(item.get("hostedUrl") or "")
            apply_url = str(item.get("applyUrl") or hosted_url)
            description = str(
                item.get("descriptionPlain")
                or html_to_clean_text(str(item.get("description") or ""))
            )
            extra_lists = item.get("lists")
            if isinstance(extra_lists, list) and extra_lists:
                sections = [
                    f"{sec.get('text', '')}\n{html_to_clean_text(str(sec.get('content', '')))}"
                    for sec in extra_lists
                    if isinstance(sec, dict)
                ]
                description = "\n\n".join([description, *sections]).strip()

            results.append(
                RawJob(
                    source=self.board.provider,
                    external_id=str(item["id"]),
                    url=hosted_url,
                    apply_url=apply_url,
                    title=str(item.get("text") or ""),
                    company=self.board.company,
                    location=location,
                    workplace_type=workplace_type,
                    description=description,
                    posted_at=_parse_epoch_ms(item.get("createdAt")),
                    raw_metadata={"board_slug": self.board.slug},
                )
            )
        return results


class AshbyCollector(_BaseATSCollector):
    async def fetch(self) -> list[RawJob]:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{self.board.slug}"
        payload = await self._get_json(url)
        items = payload.get("jobs") if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        results: list[RawJob] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            job_url = str(item.get("jobUrl") or "")
            ext_id = item.get("id") or job_url
            if not ext_id:
                continue
            location = str(item.get("location") or "")
            workplace = item.get("workplaceType")
            is_remote_flag = bool(item.get("isRemote"))
            resolved_wp = (
                "remote"
                if is_remote_flag
                else (workplace.lower() if isinstance(workplace, str) else None)
            )
            if not self._is_in_scope(location, resolved_wp):
                continue
            apply_url = str(item.get("applyUrl") or job_url)
            description = str(
                item.get("descriptionPlain")
                or html_to_clean_text(str(item.get("descriptionHtml") or ""))
            )

            results.append(
                RawJob(
                    source="ashby",
                    external_id=str(ext_id),
                    url=job_url,
                    apply_url=apply_url,
                    title=str(item.get("title") or ""),
                    company=self.board.company,
                    location=location,
                    workplace_type=resolved_wp,
                    description=description,
                    posted_at=_parse_iso_datetime(item.get("publishedAt")),
                    raw_metadata={"board_slug": self.board.slug},
                )
            )
        return results


def _format_smartrecruiters_location(loc_obj: Any) -> tuple[str, str | None]:
    if not isinstance(loc_obj, dict):
        return "", None
    is_remote = bool(loc_obj.get("remote"))
    is_hybrid = bool(loc_obj.get("hybrid"))
    workplace_type = "remote" if is_remote else ("hybrid" if is_hybrid else None)

    full_loc = str(loc_obj.get("fullLocation") or "").strip()
    if full_loc:
        parts = [part.strip() for part in full_loc.split(",") if part.strip()]
        location = ", ".join(parts)
    else:
        parts = [
            str(loc_obj.get(key) or "").strip()
            for key in ("city", "region", "country")
            if str(loc_obj.get(key) or "").strip()
        ]
        location = ", ".join(parts)
    if is_remote and "remote" not in location.lower():
        location = f"{location}, Remote" if location else "Remote"
    return location, workplace_type


def _extract_smartrecruiters_description(detail: dict[str, Any]) -> str:
    job_ad = detail.get("jobAd")
    sections = job_ad.get("sections") if isinstance(job_ad, dict) else None
    if not isinstance(sections, dict):
        return ""
    blocks: list[str] = []
    for key in ("jobDescription", "qualifications", "additionalInformation", "companyDescription"):
        sec = sections.get(key)
        if not isinstance(sec, dict):
            continue
        title = str(sec.get("title") or "").strip()
        body = html_to_clean_text(str(sec.get("text") or ""))
        if body:
            blocks.append(f"{title}\n{body}" if title else body)
    return "\n\n".join(blocks).strip()


class SmartRecruitersCollector(_BaseATSCollector):
    _PAGE_SIZE = 100
    _MAX_OFFSET = 1000
    _MAX_DETAIL_CONCURRENCY = 6

    async def fetch(self) -> list[RawJob]:
        base_url = f"https://api.smartrecruiters.com/v1/companies/{self.board.slug}/postings"
        candidates: list[tuple[str, str, str, str | None, datetime | None]] = []
        offset = 0

        while offset < self._MAX_OFFSET:
            params: dict[str, str] = {"limit": str(self._PAGE_SIZE), "offset": str(offset)}
            if self.board.country:
                params["country"] = self.board.country
            payload = await self._get_json(base_url, params=params)
            items = payload.get("content") if isinstance(payload, dict) else None
            if not isinstance(items, list) or not items:
                break

            for item in items:
                if not isinstance(item, dict) or item.get("id") is None:
                    continue
                ext_id = str(item["id"])
                if ext_id in self.known_external_ids:
                    continue
                location, workplace_type = _format_smartrecruiters_location(item.get("location"))
                if not self._is_in_scope(location, workplace_type):
                    continue
                candidates.append(
                    (
                        ext_id,
                        str(item.get("name") or ""),
                        location,
                        workplace_type,
                        _parse_iso_datetime(item.get("releasedDate")),
                    )
                )

            offset += len(items)
            total_found = payload.get("totalFound") if isinstance(payload, dict) else None
            if len(items) < self._PAGE_SIZE or (
                isinstance(total_found, int) and offset >= total_found
            ):
                break

        if not candidates:
            return []

        detail_sem = asyncio.Semaphore(self._MAX_DETAIL_CONCURRENCY)

        async def _fetch_detail(
            candidate: tuple[str, str, str, str | None, datetime | None],
        ) -> RawJob | None:
            ext_id, title, location, workplace_type, posted_at = candidate
            detail_url = f"{base_url}/{ext_id}"
            async with detail_sem:
                try:
                    detail = await self._get_json(detail_url)
                except Exception as exc:
                    logger.warning(
                        "SmartRecruiters detail %s/%s failed: %s",
                        self.board.slug,
                        ext_id,
                        exc,
                    )
                    return None
            if not isinstance(detail, dict):
                return None
            fallback_url = f"https://jobs.smartrecruiters.com/{self.board.slug}/{ext_id}"
            posting_url = str(detail.get("postingUrl") or fallback_url)
            apply_url = str(detail.get("applyUrl") or posting_url)
            return RawJob(
                source="smartrecruiters",
                external_id=ext_id,
                url=posting_url,
                apply_url=apply_url,
                title=str(detail.get("name") or title),
                company=self.board.company,
                location=location,
                workplace_type=workplace_type,
                description=_extract_smartrecruiters_description(detail),
                posted_at=posted_at or _parse_iso_datetime(detail.get("releasedDate")),
                raw_metadata={"board_slug": self.board.slug, "country": self.board.country},
            )

        fetched = await asyncio.gather(*(_fetch_detail(c) for c in candidates))
        return [job for job in fetched if job is not None]


_ATS_COLLECTORS: dict[str, type[_BaseATSCollector]] = {
    "greenhouse": GreenhouseCollector,
    "lever": LeverCollector,
    "lever_eu": LeverCollector,
    "ashby": AshbyCollector,
    "smartrecruiters": SmartRecruitersCollector,
}


def build_ats_collector(
    board: SourceBoardConfig,
    preferences: PreferencesConfig,
    client: httpx.AsyncClient,
    known_external_ids: set[str] | None = None,
) -> JobSource:
    collector_cls = _ATS_COLLECTORS.get(board.provider)
    if collector_cls is None:
        raise ValueError(f"Unsupported ATS provider: {board.provider}")
    return collector_cls(board, preferences, client, known_external_ids=known_external_ids)


async def fetch_all_ats_boards(
    boards: list[SourceBoardConfig],
    preferences: PreferencesConfig,
    client: httpx.AsyncClient | None = None,
    known_external_ids_by_source: dict[str, set[str]] | None = None,
) -> list[RawJob]:
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BOARDS)
    known_map = known_external_ids_by_source or {}

    async def _fetch_one(
        board: SourceBoardConfig,
        active_client: httpx.AsyncClient,
    ) -> list[RawJob]:
        collector = build_ats_collector(
            board,
            preferences,
            active_client,
            known_external_ids=known_map.get(board.provider),
        )
        async with semaphore:
            try:
                return await collector.fetch()
            except Exception as exc:
                logger.warning("ATS board %s:%s failed: %s", board.provider, board.slug, exc)
                return []

    if client is not None:
        batches = await asyncio.gather(*(_fetch_one(b, client) for b in boards))
    else:
        async with httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=False,
            headers={"User-Agent": _ATS_USER_AGENT},
        ) as owned_client:
            batches = await asyncio.gather(*(_fetch_one(b, owned_client) for b in boards))

    return [job for batch in batches for job in batch]
