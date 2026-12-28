from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class IdentityConfig(BaseModel):
    name: str
    location: str
    work_authorization: str
    graduation: str = ""
    summary: str


class EducationEntry(BaseModel):
    institution: str
    degree: str
    period: str = ""
    gpa: str = ""
    highlights: list[str] = Field(default_factory=list)


class ExperienceEntry(BaseModel):
    role: str
    organization: str
    period: str = ""
    bullets: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    name: str
    tech: list[str] = Field(default_factory=list)
    summary: str


class LanguageEntry(BaseModel):
    name: str
    level: str


class PreferencesConfig(BaseModel):
    target_roles: list[str] = Field(default_factory=list)
    accepted_jd_languages: list[str] = Field(default_factory=lambda: ["en"])
    blocked_mandatory_languages: list[str] = Field(default_factory=list)
    accepted_onsite_cities: list[str] = Field(default_factory=list)
    accepted_remote_countries: list[str] = Field(default_factory=list)
    accept_broad_remote_regions: list[str] = Field(default_factory=list)
    rejected_title_keywords: list[str] = Field(default_factory=list)
    entry_title_overrides: list[str] = Field(default_factory=list)
    blacklisted_companies: list[str] = Field(default_factory=list)
    hard_dealbreakers: list[str] = Field(default_factory=list)
    notes: str = ""


class AnchorsConfig(BaseModel):
    positive: list[str]
    negative: list[str]


class ProfileConfig(BaseModel):
    identity: IdentityConfig
    education: list[EducationEntry] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    languages: list[LanguageEntry] = Field(default_factory=list)
    preferences: PreferencesConfig
    anchors: AnchorsConfig

    def all_skills(self) -> list[str]:
        return [skill for group in self.skills.values() for skill in group]


class LinkedInQueryConfig(BaseModel):
    search_term: str
    location: str
    results_wanted: int = 25
    require_remote: bool = False


class LinkedInSourceConfig(BaseModel):
    min_delay_seconds: float = 2.0
    max_delay_seconds: float = 5.0
    queries: list[LinkedInQueryConfig] = Field(default_factory=list)


class SourceBoardConfig(BaseModel):
    provider: Literal["greenhouse", "lever", "lever_eu", "ashby", "smartrecruiters"]
    slug: str
    company: str
    region_hint: str = "remote"
    country: str | None = None

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _SLUG_RE.match(cleaned) or ".." in cleaned:
            raise ValueError(f"Invalid ATS board slug: {value!r}")
        return cleaned

    @field_validator("country")
    @classmethod
    def validate_country(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if len(cleaned) != 2 or not cleaned.isalpha():
            raise ValueError(f"Invalid 2-letter ISO country code: {value!r}")
        return cleaned


class NoFluffJobsConfig(BaseModel):
    enabled: bool = False
    region_prefix: str = "hu"
    locations: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    allowed_seniorities: list[str] = Field(default_factory=lambda: ["trainee", "junior", "mid"])
    max_detail_concurrency: int = 4


class StaffAmConfig(BaseModel):
    enabled: bool = False
    remote_only: bool = True
    allowed_categories: list[str] = Field(default_factory=list)
    max_pages: int = 3
    max_detail_concurrency: int = 4


class SourcesConfig(BaseModel):
    linkedin: LinkedInSourceConfig = Field(default_factory=LinkedInSourceConfig)
    ats_boards: list[SourceBoardConfig] = Field(default_factory=list)
    nofluffjobs: NoFluffJobsConfig = Field(default_factory=NoFluffJobsConfig)
    staff_am: StaffAmConfig = Field(default_factory=StaffAmConfig)


class RubricWeights(BaseModel):
    skills_overlap: float = 0.35
    seniority_fit_score: float = 0.30
    role_alignment: float = 0.20
    practical_fit: float = 0.15

    @model_validator(mode="after")
    def validate_sum(self) -> RubricWeights:
        total = (
            self.skills_overlap
            + self.seniority_fit_score
            + self.role_alignment
            + self.practical_fit
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"rubric_weights must sum to 1.0, got {total}")
        return self


class ScheduleSettings(BaseModel):
    digest_hour: int = 20
    linkedin_default_hours: int = 48
    linkedin_max_hours: int = 72
    linkedin_overlap_hours: int = 2


class ScoringSettings(BaseModel):
    strong_fit_min: int = 65
    worth_a_shot_min: int = 45
    borderline_min: int = 30
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_min_pos_sim: float = 0.42
    embedding_min_margin: float = 0.03
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e4b"
    ollama_think: bool = False
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 4096
    ollama_num_predict: int = 600
    ollama_timeout_seconds: int = 90
    max_jd_chars: int = 6000
    rubric_weights: RubricWeights = Field(default_factory=RubricWeights)


class NotificationSettings(BaseModel):
    instant_flood_threshold: int = 5


class DashboardSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class TailorSettings(BaseModel):
    bank_path: Path = Path("config/resume_bank.yaml")
    template_path: Path = Path("config/resume_template.docx")
    ollama_model: str = "qwen3.5:9b"
    alternate_models: list[str] = Field(default_factory=lambda: ["gemma4:e4b"])
    ollama_think: bool = False
    ollama_temperature: float = 0.15
    ollama_num_ctx: int = 6144
    ollama_num_predict: int = 2048
    ollama_timeout_seconds: int = 120
    keyword_weight: float = 0.65
    semantic_weight: float = 0.35
    semantic_floor: float = 0.45
    semantic_ceil: float = 0.65
    skip_threshold: int = 80
    retention_days: int = 2

    @model_validator(mode="after")
    def validate_weights(self) -> TailorSettings:
        if abs((self.keyword_weight + self.semantic_weight) - 1.0) > 1e-6:
            raise ValueError("tailor keyword_weight + semantic_weight must sum to 1.0")
        if self.semantic_ceil <= self.semantic_floor:
            raise ValueError("tailor semantic_ceil must be greater than semantic_floor")
        return self


class SettingsConfig(BaseModel):
    db_path: Path = Path("data/hungrier.db")
    reports_dir: Path = Path("data/reports")
    resumes_dir: Path = Path("data/resumes")
    schedule: ScheduleSettings = Field(default_factory=ScheduleSettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)
    notifications: NotificationSettings = Field(default_factory=NotificationSettings)
    dashboard: DashboardSettings = Field(default_factory=DashboardSettings)
    tailor: TailorSettings = Field(default_factory=TailorSettings)


class SecretsConfig(BaseModel):
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""


class AppConfig(BaseModel):
    root_dir: Path
    profile: ProfileConfig
    sources: SourcesConfig
    settings: SettingsConfig
    secrets: SecretsConfig

    def _resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else self.root_dir / path

    def resolved_db_path(self) -> Path:
        return self._resolve_path(self.settings.db_path)

    def resolved_reports_dir(self) -> Path:
        return self._resolve_path(self.settings.reports_dir)

    def resolved_resumes_dir(self) -> Path:
        return self._resolve_path(self.settings.resumes_dir)

    def resolved_resume_bank_path(self) -> Path:
        return self._resolve_path(self.settings.tailor.bank_path)

    def resolved_resume_template_path(self) -> Path:
        return self._resolve_path(self.settings.tailor.template_path)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def load_config(
    config_dir: Path | None = None,
    profile_path: Path | None = None,
    env_file: Path | None = None,
) -> AppConfig:
    resolved_config_dir = (config_dir or Path("config")).resolve()
    root_dir = resolved_config_dir.parent

    resolved_env = env_file or (root_dir / ".env")
    if resolved_env.exists():
        load_dotenv(resolved_env, override=False)

    resolved_profile = profile_path or (resolved_config_dir / "profile.yaml")
    if not resolved_profile.exists():
        raise FileNotFoundError(
            f"Profile file not found at {resolved_profile}. "
            "Copy config/profile.example.yaml to config/profile.yaml and fill in your details."
        )

    local_sources = resolved_config_dir / "sources.local.yaml"
    sources_path = local_sources if local_sources.exists() else resolved_config_dir / "sources.yaml"

    profile = ProfileConfig.model_validate(_load_yaml(resolved_profile))
    sources = SourcesConfig.model_validate(_load_yaml(sources_path))
    settings = SettingsConfig.model_validate(_load_yaml(resolved_config_dir / "settings.yaml"))
    secrets = SecretsConfig(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
    )

    return AppConfig(
        root_dir=root_dir,
        profile=profile,
        sources=sources,
        settings=settings,
        secrets=secrets,
    )
