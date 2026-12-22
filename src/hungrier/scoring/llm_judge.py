from __future__ import annotations

from typing import Any

import httpx
from ollama import Client as OllamaClient
from pydantic import ValidationError

from hungrier.config import ProfileConfig, RubricWeights, ScoringSettings
from hungrier.models import JobEvaluation, JobRecord, JobTier, LLMJobAssessment


class OllamaUnavailableError(RuntimeError):
    pass


class OllamaParseError(RuntimeError):
    pass


_LANGUAGE_NAMES = {
    "en": "English",
    "hu": "Hungarian",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "nl": "Dutch",
    "pl": "Polish",
    "it": "Italian",
    "ru": "Russian",
    "hy": "Armenian",
}


def _format_language_names(codes_or_names: list[str]) -> list[str]:
    result: list[str] = []
    for entry in codes_or_names:
        cleaned = entry.strip()
        if not cleaned:
            continue
        mapped = _LANGUAGE_NAMES.get(cleaned.lower(), cleaned)
        if mapped not in result:
            result.append(mapped)
    return result


def compute_rubric_score(assessment: LLMJobAssessment, weights: RubricWeights) -> int:
    weighted = sum(
        getattr(assessment, field) * weight for field, weight in weights.model_dump().items()
    )
    return max(0, min(100, int(round(weighted * 20))))


def assign_tier_with_guardrails(
    assessment: LLMJobAssessment,
    score: int,
    settings: ScoringSettings,
) -> tuple[JobTier, str | None]:
    if assessment.blocked_language_required == "mandatory":
        return JobTier.REJECT, "Hard dealbreaker: Blocked mandatory language required"
    if not assessment.is_actual_programming:
        return JobTier.REJECT, "Hard dealbreaker: Not an actual programming job"
    if assessment.seniority_fit == "too_senior":
        return JobTier.REJECT, "Hard dealbreaker: Too senior for profile"
    if assessment.work_auth_eligibility == "ineligible":
        return JobTier.REJECT, "Hard dealbreaker: Work authorization ineligible"

    if assessment.work_auth_eligibility == "ambiguous" and score >= settings.worth_a_shot_min:
        return (
            JobTier.BORDERLINE,
            "Guardrail override: Ambiguous work authorization but score above threshold",
        )

    if score >= settings.strong_fit_min:
        return JobTier.STRONG_FIT, None
    if score >= settings.worth_a_shot_min:
        return JobTier.WORTH_A_SHOT, None
    if score >= settings.borderline_min:
        return JobTier.BORDERLINE, None

    return JobTier.REJECT, None


def build_judge_messages(
    job: JobRecord,
    profile: ProfileConfig,
    max_jd_chars: int = 6000,
) -> list[dict[str, str]]:
    skills_text = ", ".join(profile.all_skills()) or "Not specified"
    languages_text = ", ".join(f"{lang.name}: {lang.level}" for lang in profile.languages)
    target_roles = ", ".join(profile.preferences.target_roles)
    dealbreakers = "\n".join(f"- {item}" for item in profile.preferences.hard_dealbreakers)
    onsite_cities = ", ".join(profile.preferences.accepted_onsite_cities)
    remote_countries = ", ".join(profile.preferences.accepted_remote_countries)
    blocked_langs = _format_language_names(profile.preferences.blocked_mandatory_languages)
    if blocked_langs:
        blocked_text = ", ".join(blocked_langs)
        blocked_lang_rule = (
            f"2. blocked_language_required (blocked languages: {blocked_text}): 'mandatory' if "
            f"fluent/native {blocked_text} is required for the job; 'nice_to_have' if optional or "
            f"a bonus; 'none' otherwise.\n"
        )
    else:
        blocked_lang_rule = (
            "2. blocked_language_required: no blocked languages configured, always return 'none'.\n"
        )

    system_prompt = (
        "You are a strict, realistic technical recruiting evaluator scoring job fit for a "
        "candidate. Job descriptions may be in any language; always write your JSON values in "
        "English.\n\n"
        f"CANDIDATE PROFILE:\n"
        f"- Summary: {profile.identity.summary}\n"
        f"- Location: {profile.identity.location}\n"
        f"- Graduation: {profile.identity.graduation}\n"
        f"- Work Authorization: {profile.identity.work_authorization}\n"
        f"- Skills: {skills_text}\n"
        f"- Languages: {languages_text}\n"
        f"- Target Roles: {target_roles}\n"
        f"- Accepted On-site/Hybrid Cities: {onsite_cities}\n"
        f"- Accepted Remote Countries: {remote_countries}\n"
        f"- Notes: {profile.preferences.notes}\n\n"
        f"HARD DEALBREAKERS:\n{dealbreakers}\n\n"
        "FIELD RULES:\n"
        "1. Write 1-3 concrete, JD-grounded bullets in why_it_fits and list any concerns in "
        "red_flags (such as 40h/week schedule, 1-2 yrs preferred, or language caveats) BEFORE "
        "assigning scores.\n"
        f"{blocked_lang_rule}"
        "3. is_actual_programming: true only if the role involves software engineering, ML/AI, "
        "data engineering/science coding, DevOps/infra scripting, or test automation; false for "
        "Excel-only, MS Office, manual support, HR, recruiting, sales, or marketing.\n"
        "4. seniority_fit: 'intern_entry' for intern/student/trainee/new-grad/0-1 yr roles; "
        "'stretch_junior' for junior roles asking 1-2 yrs; 'too_senior' for 3+ mandatory years, "
        "senior, staff, lead, architect, or manager roles.\n"
        "5. work_auth_eligibility: 'eligible' if the job is in an accepted city (any workplace "
        "type) OR remote (including 'Remote', 'Удаленно', 'Հեռավար', or workplace_type='remote') "
        "in an accepted remote country; 'ambiguous' if broad remote (e.g. EMEA/Europe) with "
        "unclear EU-citizenship or contractor/tax requirements; 'ineligible' if US-only, "
        "requires citizenship the candidate lacks, or requires on-site work outside accepted "
        "cities.\n\n"
        "RUBRIC SUB-SCORES (integers 0 to 5):\n"
        "- skills_overlap: 5=direct core stack match, 3=adjacent transferable tech, "
        "1=weak, 0=none.\n"
        "- seniority_fit_score: 5=explicit intern/trainee/new-grad, 4=entry 0-1yr, "
        "3=junior 1-2yr stretch, 1=mid-level stretch, 0=senior 3+ yrs.\n"
        "- role_alignment: 5=ML/AI/Data/Backend engineering, 4=SWE/DevOps/Cloud/SDET, "
        "2=light scripting tech role, 0=non-coding/Excel/HR/sales.\n"
        "- practical_fit: 5=clean city or remote country + language match, "
        "3=minor friction (e.g. optional local language or 40h/wk), 1=ambiguous remote, 0=blocked."
    )

    truncated_jd = job.description.strip()[:max_jd_chars]
    user_prompt = (
        f"Title: {job.title}\n"
        f"Company: {job.company}\n"
        f"Location: {job.location}\n"
        f"Workplace Type: {job.workplace_type or 'unspecified'}\n\n"
        f"Job Description:\n{truncated_jd}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class OllamaJudge:
    def __init__(
        self,
        profile: ProfileConfig,
        settings: ScoringSettings,
        client: Any | None = None,
    ) -> None:
        self.profile = profile
        self.settings = settings
        self._client = client or OllamaClient(
            host=settings.ollama_host,
            timeout=settings.ollama_timeout_seconds,
        )

    def health_check(self) -> bool:
        try:
            response = httpx.get(f"{self.settings.ollama_host.rstrip('/')}/api/tags", timeout=3.0)
            return response.status_code == 200
        except Exception:
            return False

    def evaluate(self, job: JobRecord) -> JobEvaluation:
        messages = build_judge_messages(job, self.profile, max_jd_chars=self.settings.max_jd_chars)
        try:
            response = self._client.chat(
                model=self.settings.ollama_model,
                messages=messages,
                format=LLMJobAssessment.model_json_schema(),
                think=self.settings.ollama_think,
                options={
                    "temperature": self.settings.ollama_temperature,
                    "num_ctx": self.settings.ollama_num_ctx,
                    "num_predict": self.settings.ollama_num_predict,
                },
            )
            content = (
                response.message.content
                if hasattr(response, "message")
                else response["message"]["content"]
            )
        except Exception as exc:
            raise OllamaUnavailableError(f"Ollama evaluation failed: {exc}") from exc

        try:
            assessment = LLMJobAssessment.model_validate_json(content)
        except ValidationError as exc:
            raise OllamaParseError(f"Malformed Ollama JSON for job {job.id}: {exc}") from exc
        score = compute_rubric_score(assessment, self.settings.rubric_weights)
        tier, override_reason = assign_tier_with_guardrails(assessment, score, self.settings)
        return JobEvaluation(
            score=score,
            tier=tier,
            assessment=assessment,
            guardrail_override=override_reason,
        )
