from __future__ import annotations

import re

from hungrier.models import JobRecord, JobStatus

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
    tokens = re.findall(r"[a-z0-9+#\u0400-\u04ff\u0530-\u058f]{2,}", text.lower())
    return {tok for tok in tokens if tok not in _STOPWORDS}


def _relevance_score(target_tokens: set[str], candidate: JobRecord, recency_rank: int) -> float:
    cand_tokens = _tokenize(f"{candidate.title} {candidate.company} {candidate.description[:1200]}")
    if not target_tokens or not cand_tokens:
        overlap = 0.0
    else:
        shared = len(target_tokens & cand_tokens)
        overlap = shared / max(1, min(len(target_tokens), len(cand_tokens)))
    return overlap + (0.01 / (recency_rank + 1))


def select_relevant_feedback(
    target: JobRecord,
    feedback_pool: list[JobRecord],
    max_denied: int = 3,
    max_applied: int = 2,
) -> list[JobRecord]:
    if not feedback_pool:
        return []
    target_tokens = _tokenize(f"{target.title} {target.company} {target.description[:1200]}")

    denied = [
        j for j in feedback_pool if j.user_status == JobStatus.BAD_MATCH and j.id != target.id
    ]
    applied = [j for j in feedback_pool if j.user_status == JobStatus.APPLIED and j.id != target.id]

    ranked_denied = [
        job
        for _, job in sorted(
            enumerate(denied),
            key=lambda pair: _relevance_score(target_tokens, pair[1], pair[0]),
            reverse=True,
        )[:max_denied]
    ]
    ranked_applied = [
        job
        for _, job in sorted(
            enumerate(applied),
            key=lambda pair: _relevance_score(target_tokens, pair[1], pair[0]),
            reverse=True,
        )[:max_applied]
    ]
    return [*ranked_denied, *ranked_applied]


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
