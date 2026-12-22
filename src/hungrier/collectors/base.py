from __future__ import annotations

import html
import re
from typing import Protocol

from bs4 import BeautifulSoup

from hungrier.config import PreferencesConfig
from hungrier.models import RawJob

_US_ONLY_PATTERNS = (
    r"\bremote\s*[-–/(]*\s*us\b",
    r"\bus\s+only\b",
    r"\bu\.s\.\s+only\b",
    r"\bunited states\b",
    r"\busa\b",
)


class JobSource(Protocol):
    async def fetch(self) -> list[RawJob]: ...


def html_to_clean_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    soup = BeautifulSoup(unescaped, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for li in soup.find_all("li"):
        text = li.get_text(" ", strip=True)
        if text:
            li.replace_with(f"\n- {text}\n")
    text = soup.get_text("\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def contains_word_token(haystack: str, needle: str) -> bool:
    cleaned = needle.strip().lower()
    if not cleaned:
        return False
    return bool(re.search(rf"\b{re.escape(cleaned)}\b", haystack.lower()))


def find_matching_keyword(text: str, keywords: list[str]) -> str | None:
    for keyword in keywords:
        if contains_word_token(text, keyword):
            return keyword
    return None


def _is_segment_in_scope(
    segment: str,
    workplace_type: str | None,
    preferences: PreferencesConfig,
) -> tuple[bool, str]:
    loc_lower = segment.lower().strip()
    wp_lower = (workplace_type or "").lower().strip()

    for pattern in _US_ONLY_PATTERNS:
        if re.search(pattern, loc_lower):
            return False, "us_only"

    for city in preferences.accepted_onsite_cities:
        if contains_word_token(loc_lower, city):
            return True, f"accepted_city:{city.strip().lower()}"

    is_remote = wp_lower == "remote" or contains_word_token(loc_lower, "remote")
    if not is_remote:
        return False, "non_remote_outside_accepted_cities"

    for country in preferences.accepted_remote_countries:
        if contains_word_token(loc_lower, country):
            return True, f"accepted_remote_country:{country.strip().lower()}"

    for region in preferences.accept_broad_remote_regions:
        if contains_word_token(loc_lower, region):
            return True, f"accepted_remote_region:{region.strip().lower()}"

    if loc_lower in {"remote", "anywhere", "global", ""}:
        return True, "global_remote"

    return False, "remote_outside_accepted_regions"


def is_location_in_scope(
    location: str,
    workplace_type: str | None,
    preferences: PreferencesConfig,
) -> tuple[bool, str]:
    segments = [part.strip() for part in re.split(r"[;|]", location or "") if part.strip()]
    if not segments:
        return _is_segment_in_scope("", workplace_type, preferences)

    last_reason = "outside_scope"
    for segment in segments:
        allowed, reason = _is_segment_in_scope(segment, workplace_type, preferences)
        if allowed:
            return True, reason
        last_reason = reason
    return False, last_reason
