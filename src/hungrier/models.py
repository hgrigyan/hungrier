from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator


def safe_http_url(url: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return cleaned
    return "#"


class JobTier(StrEnum):
    STRONG_FIT = "strong_fit"
    WORTH_A_SHOT = "worth_a_shot"
    BORDERLINE = "borderline"
    REJECT = "reject"


class JobStatus(StrEnum):
    NEW = "new"
    SAVED = "saved"
    APPLIED = "applied"
    SKIPPED = "skipped"
    BAD_MATCH = "bad_match"


DIRECT_ATS_SOURCES = frozenset({"greenhouse", "lever", "lever_eu", "ashby", "smartrecruiters"})
MIN_DESCRIPTION_CHARS = 40


class RawJob(BaseModel):
    source: str
    external_id: str
    url: str
    apply_url: str
    title: str
    company: str
    location: str = ""
    workplace_type: str | None = None
    description: str = ""
    posted_at: datetime | None = None
    dedup_key: str = ""
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class Stage0Result(BaseModel):
    passed: bool
    reason: str | None = None


class EmbeddingResult(BaseModel):
    max_pos_sim: float
    max_neg_sim: float
    margin: float
    passed: bool


class LLMJobAssessment(BaseModel):
    missing_required_skills: list[str] = Field(default_factory=list)
    why_it_fits: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    role_category: Literal["ml_ai", "data", "swe", "devops", "other"]
    blocked_language_required: Literal["none", "nice_to_have", "mandatory"]
    is_actual_programming: bool
    seniority_evidence: str = ""
    seniority_fit: Literal["intern_entry", "stretch_junior", "too_senior"]
    work_auth_note: str
    work_auth_eligibility: Literal["eligible", "ambiguous", "ineligible"]
    skills_overlap: int = Field(ge=0, le=5)
    seniority_fit_score: int = Field(ge=0, le=5)
    role_alignment: int = Field(ge=0, le=5)
    practical_fit: int = Field(ge=0, le=5)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_language_field(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "blocked_language_required" not in data
            and "hungarian_required" in data
        ):
            copied = dict(data)
            copied["blocked_language_required"] = copied.pop("hungarian_required")
            return copied
        return data


class JobEvaluation(BaseModel):
    score: int = Field(ge=0, le=100)
    tier: JobTier
    assessment: LLMJobAssessment
    guardrail_override: str | None = None


class JobRecord(BaseModel):
    id: int
    source: str
    external_id: str
    dedup_key: str
    url: str
    apply_url: str
    title: str
    company: str
    location: str
    workplace_type: str | None = None
    description: str
    posted_at: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    first_seen_at: str
    stage0_passed: bool | None = None
    stage0_reason: str | None = None
    embedding_pos_sim: float | None = None
    embedding_neg_sim: float | None = None
    embedding_margin: float | None = None
    embedding_passed: bool | None = None
    parse_fail_count: int = 0
    score: int | None = None
    tier: JobTier | None = None
    guardrail_override: str | None = None
    assessment: LLMJobAssessment | None = None
    scored_at: str | None = None
    notified_instant_at: str | None = None
    user_status: JobStatus = JobStatus.NEW
    feedback_note: str | None = None


class RunSummary(BaseModel):
    collected_total: int = 0
    collected_new: int = 0
    stage0_passed: int = 0
    stage0_rejected: int = 0
    stage1_passed: int = 0
    stage1_rejected: int = 0
    stage2_scored: int = 0
    strong_fits: int = 0
    worth_a_shot: int = 0
    borderline: int = 0
    rejected: int = 0
    deferred_on_battery: bool = False
    ollama_unavailable: bool = False
    paused: bool = False
    instant_sent: int = 0
    digest_sent: bool = False
