from __future__ import annotations

import logging
import math
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from hungrier.collectors.base import contains_word_token, is_location_in_scope
from hungrier.config import LinkedInSourceConfig, PreferencesConfig
from hungrier.models import RawJob
from hungrier.storage.db import JobRepository

logger = logging.getLogger(__name__)
_NON_REMOTE_PHRASES = re.compile(r"\b(not\s+remote|non[-\s]?remote|remote\s+sensing)\b", re.I)


def _is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "429" in text or "too many requests" in text


def _title_indicates_remote(title: str) -> bool:
    if _NON_REMOTE_PHRASES.search(title):
        return False
    return contains_word_token(title, "remote")


def compute_catchup_hours(
    last_ok_iso: str | None,
    now: datetime | None = None,
    default_hours: int = 48,
    max_hours: int = 72,
    overlap_hours: int = 2,
) -> int:
    if not last_ok_iso:
        return default_hours
    current = now or datetime.now(UTC)
    try:
        previous = datetime.fromisoformat(last_ok_iso.replace("Z", "+00:00"))
    except ValueError:
        return default_hours
    if previous.tzinfo is None:
        previous = previous.replace(tzinfo=UTC)
    elapsed_hours = max(0.0, (current - previous).total_seconds() / 3600.0)
    computed = math.ceil(elapsed_hours) + overlap_hours
    return max(overlap_hours, min(computed, max_hours))


def _clean_bool(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _clean_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _parse_posted_at(value: Any) -> datetime | None:
    text = _clean_str(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def _default_jobspy_scrape(**kwargs: Any) -> pd.DataFrame:
    from jobspy import scrape_jobs

    return scrape_jobs(**kwargs)


class LinkedInCollector:
    def __init__(
        self,
        config: LinkedInSourceConfig,
        preferences: PreferencesConfig,
        repo: JobRepository,
        default_hours: int = 48,
        max_hours: int = 72,
        overlap_hours: int = 2,
        scrape_fn: Callable[..., pd.DataFrame] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config
        self.preferences = preferences
        self.repo = repo
        self.default_hours = default_hours
        self.max_hours = max_hours
        self.overlap_hours = overlap_hours
        self.scrape_fn = scrape_fn or _default_jobspy_scrape
        self.sleep_fn = sleep_fn or time.sleep

    def collect(self, limit_override: int | None = None) -> tuple[list[RawJob], bool]:
        last_ok = self.repo.get_state("last_linkedin_ok_at")
        hours_old = compute_catchup_hours(
            last_ok,
            default_hours=self.default_hours,
            max_hours=self.max_hours,
            overlap_hours=self.overlap_hours,
        )

        collected: list[RawJob] = []
        any_succeeded = False
        consecutive_429 = 0

        for index, query in enumerate(self.config.queries):
            if index > 0 and self.config.max_delay_seconds > 0:
                delay = random.uniform(self.config.min_delay_seconds, self.config.max_delay_seconds)
                self.sleep_fn(delay)

            kwargs: dict[str, Any] = {
                "site_name": ["linkedin"],
                "search_term": query.search_term,
                "location": query.location,
                "results_wanted": limit_override or query.results_wanted,
                "hours_old": hours_old,
                "linkedin_fetch_description": True,
            }
            try:
                frame = self.scrape_fn(**kwargs)
            except Exception as exc:
                logger.warning(
                    "LinkedIn query failed (%s / %s): %s",
                    query.search_term,
                    query.location,
                    exc,
                )
                if _is_rate_limit_error(exc):
                    consecutive_429 += 1
                    if consecutive_429 >= 2:
                        logger.warning(
                            "Aborting remaining LinkedIn queries after %s consecutive 429 errors.",
                            consecutive_429,
                        )
                        break
                    if index + 1 < len(self.config.queries):
                        self.sleep_fn(max(5.0, self.config.max_delay_seconds * 2.0))
                else:
                    consecutive_429 = 0
                continue

            consecutive_429 = 0
            any_succeeded = True
            if frame is None or frame.empty:
                continue

            for record in frame.to_dict(orient="records"):
                job_url = _clean_str(record.get("job_url"))
                direct_url = _clean_str(record.get("job_url_direct")) or job_url
                title = _clean_str(record.get("title"))
                company = _clean_str(record.get("company"))
                if not title or not job_url:
                    continue

                location = _clean_str(record.get("location"))
                description = _clean_str(record.get("description"))
                record_is_remote = _clean_bool(record.get("is_remote")) or (
                    contains_word_token(location, "remote") or _title_indicates_remote(title)
                )
                if query.require_remote and not record_is_remote:
                    continue
                workplace_type = "remote" if record_is_remote else None
                effective_location = location or (query.location if record_is_remote else "")
                allowed, _ = is_location_in_scope(
                    effective_location, workplace_type, self.preferences
                )
                if not allowed:
                    continue

                external_id = _clean_str(record.get("id")) or job_url
                collected.append(
                    RawJob(
                        source="linkedin",
                        external_id=external_id,
                        url=job_url,
                        apply_url=direct_url,
                        title=title,
                        company=company or "Unknown",
                        location=effective_location,
                        workplace_type=workplace_type,
                        description=description,
                        posted_at=_parse_posted_at(record.get("date_posted")),
                        raw_metadata={"query": query.search_term},
                    )
                )

        if any_succeeded:
            self.repo.set_state("last_linkedin_ok_at", datetime.now(UTC).isoformat())

        return collected, any_succeeded
