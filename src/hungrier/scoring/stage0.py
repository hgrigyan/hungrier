from __future__ import annotations

from hungrier.collectors.base import find_matching_keyword
from hungrier.config import PreferencesConfig
from hungrier.models import JobRecord, Stage0Result

MIN_DESCRIPTION_CHARS = 40


def evaluate_stage0(job: JobRecord, preferences: PreferencesConfig) -> Stage0Result:
    blocked_company = find_matching_keyword(job.company, preferences.blacklisted_companies)
    if blocked_company is not None:
        return Stage0Result(passed=False, reason=f"blacklisted_company:{blocked_company}")

    if len(job.description.strip()) < MIN_DESCRIPTION_CHARS:
        return Stage0Result(passed=False, reason="description_too_short")

    has_entry_override = find_matching_keyword(job.title, preferences.entry_title_overrides)
    if has_entry_override is None:
        blocked_keyword = find_matching_keyword(job.title, preferences.rejected_title_keywords)
        if blocked_keyword is not None:
            return Stage0Result(passed=False, reason=f"rejected_title_keyword:{blocked_keyword}")

    return Stage0Result(passed=True)
