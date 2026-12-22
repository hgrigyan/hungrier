from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from hungrier.collectors.base import html_to_clean_text, is_location_in_scope
from hungrier.config import PreferencesConfig, SourceBoardConfig
from hungrier.models import RawJob

logger = logging.getLogger(__name__)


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

    def _keep_if_in_scope(self, job: RawJob) -> RawJob | None:
        allowed, _ = is_location_in_scope(job.location, job.workplace_type, self.preferences)
        return job if allowed else None


class GreenhouseCollector(_BaseATSCollector):
    async def fetch(self) -> list[RawJob]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{self.board.slug}/jobs"
        response = await self.client.get(url, params={"content": "true"})
        response.raise_for_status()
        payload: dict[str, Any] = response.json()

        results: list[RawJob] = []
        for item in payload.get("jobs", []):
            location = (item.get("location") or {}).get("name") or ""
            job_url = item.get("absolute_url") or ""
            job = RawJob(
                source="greenhouse",
                external_id=str(item["id"]),
                url=job_url,
                apply_url=job_url,
                title=item.get("title") or "",
                company=self.board.company,
                location=location,
                workplace_type="remote" if "remote" in location.lower() else None,
                description=html_to_clean_text(item.get("content") or ""),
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
        response = await self.client.get(url, params={"mode": "json"})
        response.raise_for_status()
        items: list[dict[str, Any]] = response.json()

        results: list[RawJob] = []
        for item in items:
            categories = item.get("categories") or {}
            location = categories.get("location") or ""
            workplace = item.get("workplaceType")
            hosted_url = item.get("hostedUrl") or ""
            apply_url = item.get("applyUrl") or hosted_url
            description = item.get("descriptionPlain") or html_to_clean_text(
                item.get("description") or ""
            )
            extra_lists = item.get("lists") or []
            if extra_lists:
                sections = [
                    f"{sec.get('text', '')}\n{html_to_clean_text(sec.get('content', ''))}"
                    for sec in extra_lists
                ]
                description = "\n\n".join([description, *sections]).strip()

            job = RawJob(
                source=self.board.provider,
                external_id=str(item["id"]),
                url=hosted_url,
                apply_url=apply_url,
                title=item.get("text") or "",
                company=self.board.company,
                location=location,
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
        response = await self.client.get(url)
        response.raise_for_status()
        payload: dict[str, Any] = response.json()

        results: list[RawJob] = []
        for item in payload.get("jobs", []):
            location = item.get("location") or ""
            workplace = item.get("workplaceType")
            is_remote_flag = bool(item.get("isRemote"))
            resolved_wp = (
                "remote"
                if is_remote_flag
                else (workplace.lower() if isinstance(workplace, str) else None)
            )
            job_url = item.get("jobUrl") or ""
            apply_url = item.get("applyUrl") or job_url
            description = item.get("descriptionPlain") or html_to_clean_text(
                item.get("descriptionHtml") or ""
            )

            job = RawJob(
                source="ashby",
                external_id=str(item.get("id") or job_url),
                url=job_url,
                apply_url=apply_url,
                title=item.get("title") or "",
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


def build_ats_collector(
    board: SourceBoardConfig,
    preferences: PreferencesConfig,
    client: httpx.AsyncClient,
) -> _BaseATSCollector:
    if board.provider == "greenhouse":
        return GreenhouseCollector(board, preferences, client)
    if board.provider in {"lever", "lever_eu"}:
        return LeverCollector(board, preferences, client)
    if board.provider == "ashby":
        return AshbyCollector(board, preferences, client)
    raise ValueError(f"Unsupported ATS provider: {board.provider}")


async def fetch_all_ats_boards(
    boards: list[SourceBoardConfig],
    preferences: PreferencesConfig,
    client: httpx.AsyncClient | None = None,
) -> list[RawJob]:
    async def _fetch_one(
        board: SourceBoardConfig,
        active_client: httpx.AsyncClient,
    ) -> list[RawJob]:
        collector = build_ats_collector(board, preferences, active_client)
        try:
            return await collector.fetch()
        except Exception as exc:
            logger.warning("ATS board %s:%s failed: %s", board.provider, board.slug, exc)
            return []

    if client is not None:
        batches = await asyncio.gather(*(_fetch_one(b, client) for b in boards))
    else:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as owned_client:
            batches = await asyncio.gather(*(_fetch_one(b, owned_client) for b in boards))

    return [job for batch in batches for job in batch]
