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


def _contains_token(haystack: str, needle: str) -> bool:
    return bool(re.search(rf"\b{re.escape(needle.lower())}\b", haystack))


def is_location_in_scope(
    location: str,
    workplace_type: str | None,
    preferences: PreferencesConfig,
) -> tuple[bool, str]:
    loc_lower = (location or "").lower().strip()
    wp_lower = (workplace_type or "").lower().strip()

    for city in preferences.accepted_onsite_cities:
        if _contains_token(loc_lower, city):
            return True, f"accepted_city:{city.lower()}"

    for pattern in _US_ONLY_PATTERNS:
        if re.search(pattern, loc_lower):
            return False, "us_only"

    is_remote = wp_lower == "remote" or "remote" in loc_lower
    if not is_remote:
        return False, "non_remote_outside_accepted_cities"

    for country in preferences.accepted_remote_countries:
        if _contains_token(loc_lower, country):
            return True, f"accepted_remote_country:{country.lower()}"

    for region in preferences.accept_broad_remote_regions:
        if _contains_token(loc_lower, region):
            return True, f"accepted_remote_region:{region.lower()}"

    if loc_lower in {"remote", "anywhere", "global", ""}:
        return True, "global_remote"

    return False, "remote_outside_accepted_regions"
