from __future__ import annotations

import re

from hungrier.config import PreferencesConfig
from hungrier.models import JobRecord, Stage0Result

MIN_DESCRIPTION_CHARS = 40


def _matches_any_keyword(text: str, keywords: list[str]) -> str | None:
    lowered = text.lower()
    for keyword in keywords:
        pattern = rf"\b{re.escape(keyword.lower())}\b"
        if re.search(pattern, lowered):
            return keyword
    return None


def evaluate_stage0(job: JobRecord, preferences: PreferencesConfig) -> Stage0Result:
    company_lower = job.company.lower().strip()
    blacklisted = {name.lower().strip() for name in preferences.blacklisted_companies}
    if company_lower in blacklisted:
        return Stage0Result(passed=False, reason=f"blacklisted_company:{job.company}")

    if len(job.description.strip()) < MIN_DESCRIPTION_CHARS:
        return Stage0Result(passed=False, reason="description_too_short")

    has_entry_override = _matches_any_keyword(job.title, preferences.entry_title_overrides)
    if not has_entry_override:
        blocked_keyword = _matches_any_keyword(job.title, preferences.rejected_title_keywords)
        if blocked_keyword is not None:
            return Stage0Result(passed=False, reason=f"rejected_title_keyword:{blocked_keyword}")

    return Stage0Result(passed=True)
