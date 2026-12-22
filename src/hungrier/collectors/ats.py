from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from hungrier.collectors.base import JobSource, html_to_clean_text, is_location_in_scope
from hungrier.config import PreferencesConfig, SourceBoardConfig
from hungrier.models import RawJob

logger = logging.getLogger(__name__)
MAX_CONCURRENT_BOARDS = 8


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
    ) -> None:
        self.board = board
        self.preferences = preferences
        self.client = client

    async def _get_json(self, url: str, params: dict[str, str] | None = None) -> Any:
        for attempt in range(2):
            response = await self.client.get(url, params=params)
            if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                await asyncio.sleep(1.0)
                continue
            response.raise_for_status()
            return response.json()
        return {}

    def _keep_if_in_scope(self, job: RawJob) -> RawJob | None:
        allowed, _ = is_location_in_scope(job.location, job.workplace_type, self.preferences)
        return job if allowed else None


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
            location = loc_obj.get("name") if isinstance(loc_obj, dict) else str(loc_obj or "")
            job_url = str(item.get("absolute_url") or "")
            job = RawJob(
                source="greenhouse",
                external_id=str(item["id"]),
                url=job_url,
                apply_url=job_url,
                title=str(item.get("title") or ""),
                company=self.board.company,
                location=location or "",
                workplace_type="remote" if "remote" in (location or "").lower() else None,
                description=html_to_clean_text(str(item.get("content") or "")),
                posted_at=_parse_iso_datetime(item.get("updated_at")),
                raw_metadata={"board_slug": self.board.slug},
            )
            kept = self._keep_if_in_scope(job)
            if kept is not None:
                results.append(kept)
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
            location = categories.get("location") if isinstance(categories, dict) else ""
            workplace = item.get("workplaceType")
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

            job = RawJob(
                source=self.board.provider,
                external_id=str(item["id"]),
                url=hosted_url,
                apply_url=apply_url,
                title=str(item.get("text") or ""),
                company=self.board.company,
                location=str(location or ""),
                workplace_type=workplace.lower() if isinstance(workplace, str) else None,
                description=description,
                posted_at=_parse_epoch_ms(item.get("createdAt")),
                raw_metadata={"board_slug": self.board.slug},
            )
            kept = self._keep_if_in_scope(job)
            if kept is not None:
                results.append(kept)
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
            apply_url = str(item.get("applyUrl") or job_url)
            description = str(
                item.get("descriptionPlain")
                or html_to_clean_text(str(item.get("descriptionHtml") or ""))
            )

            job = RawJob(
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
            kept = self._keep_if_in_scope(job)
            if kept is not None:
                results.append(kept)
        return results


_ATS_COLLECTORS: dict[str, type[_BaseATSCollector]] = {
    "greenhouse": GreenhouseCollector,
    "lever": LeverCollector,
    "lever_eu": LeverCollector,
    "ashby": AshbyCollector,
}


def build_ats_collector(
    board: SourceBoardConfig,
    preferences: PreferencesConfig,
    client: httpx.AsyncClient,
) -> JobSource:
    collector_cls = _ATS_COLLECTORS.get(board.provider)
    if collector_cls is None:
        raise ValueError(f"Unsupported ATS provider: {board.provider}")
    return collector_cls(board, preferences, client)


async def fetch_all_ats_boards(
    boards: list[SourceBoardConfig],
    preferences: PreferencesConfig,
    client: httpx.AsyncClient | None = None,
) -> list[RawJob]:
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BOARDS)

    async def _fetch_one(
        board: SourceBoardConfig,
        active_client: httpx.AsyncClient,
    ) -> list[RawJob]:
        collector = build_ats_collector(board, preferences, active_client)
        async with semaphore:
            try:
                return await collector.fetch()
            except Exception as exc:
                logger.warning("ATS board %s:%s failed: %s", board.provider, board.slug, exc)
                return []

    if client is not None:
        batches = await asyncio.gather(*(_fetch_one(b, client) for b in boards))
    else:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as owned_client:
            batches = await asyncio.gather(*(_fetch_one(b, owned_client) for b in boards))

    return [job for batch in batches for job in batch]
