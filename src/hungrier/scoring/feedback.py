from __future__ import annotations

import re

from hungrier.models import JobRecord, JobStatus

_TOKEN_RE = re.compile(r"[a-z0-9+#\u0400-\u04ff\u0530-\u058f]{2,}")

_STOPWORDS = frozenset(
    {
        "and",
        "the",
        "for",
        "with",
        "you",
        "our",
        "your",
        "will",
        "are",
        "that",
        "this",
        "from",
        "have",
        "work",
        "team",
        "role",
        "job",
        "position",
        "experience",
    }
)


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _job_tokens(job: JobRecord) -> set[str]:
    return _tokenize(f"{job.title} {job.company} {job.description[:1200]}")


def _relevance_score_tokens(
    target_tokens: set[str],
    cand_tokens: set[str],
    recency_rank: int,
) -> float:
    if not target_tokens or not cand_tokens:
        overlap = 0.0
    else:
        shared = len(target_tokens & cand_tokens)
        overlap = shared / max(1, min(len(target_tokens), len(cand_tokens)))
    return overlap + (0.01 / (recency_rank + 1))


class FeedbackSelector:
    def __init__(self, feedback_pool: list[JobRecord]) -> None:
        self._denied: list[tuple[JobRecord, set[str]]] = [
            (job, _job_tokens(job))
            for job in feedback_pool
            if job.user_status == JobStatus.BAD_MATCH
        ]
        self._applied: list[tuple[JobRecord, set[str]]] = [
            (job, _job_tokens(job)) for job in feedback_pool if job.user_status == JobStatus.APPLIED
        ]

    @staticmethod
    def _rank(
        target_tokens: set[str],
        entries: list[tuple[JobRecord, set[str]]],
        exclude_id: int,
        limit: int,
    ) -> list[JobRecord]:
        filtered = [(job, tokens) for job, tokens in entries if job.id != exclude_id]
        ranked = sorted(
            enumerate(filtered),
            key=lambda pair: _relevance_score_tokens(target_tokens, pair[1][1], pair[0]),
            reverse=True,
        )
        return [job for _, (job, _) in ranked[:limit]]

    def select(
        self,
        target: JobRecord,
        max_denied: int = 3,
        max_applied: int = 2,
    ) -> list[JobRecord]:
        if not self._denied and not self._applied:
            return []
        target_tokens = _job_tokens(target)
        ranked_denied = self._rank(target_tokens, self._denied, target.id, max_denied)
        ranked_applied = self._rank(target_tokens, self._applied, target.id, max_applied)
        return [*ranked_denied, *ranked_applied]


def select_relevant_feedback(
    target: JobRecord,
    feedback_pool: list[JobRecord],
    max_denied: int = 3,
    max_applied: int = 2,
) -> list[JobRecord]:
    if not feedback_pool:
        return []
    return FeedbackSelector(feedback_pool).select(
        target,
        max_denied=max_denied,
        max_applied=max_applied,
    )


def format_feedback_block(examples: list[JobRecord]) -> str:
    if not examples:
        return ""
    lines: list[str] = []
    for item in examples:
        if item.user_status == JobStatus.BAD_MATCH:
            reason = (item.feedback_note or "Bad fit").strip()
            lines.append(f'- DENIED ({reason}): "{item.title}" at {item.company} ({item.location})')
        elif item.user_status == JobStatus.APPLIED:
            lines.append(f'- APPLIED: "{item.title}" at {item.company} ({item.location})')
    return "\n".join(lines)
