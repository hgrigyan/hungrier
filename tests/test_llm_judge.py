from types import SimpleNamespace

import pytest

from hungrier.config import (
    AnchorsConfig,
    IdentityConfig,
    LanguageEntry,
    PreferencesConfig,
    ProfileConfig,
    RubricWeights,
    ScoringSettings,
)
from hungrier.models import JobRecord, JobTier, LLMJobAssessment
from hungrier.scoring.llm_judge import (
    OllamaJudge,
    OllamaUnavailableError,
    assign_tier_with_guardrails,
    build_judge_messages,
    compute_rubric_score,
)


def _assessment(**overrides) -> LLMJobAssessment:
    base = {
        "why_it_fits": ["Strong Python and PyTorch overlap"],
        "red_flags": [],
        "role_category": "ml_ai",
        "blocked_language_required": "none",
        "seniority_fit": "intern_entry",
        "is_actual_programming": True,
        "work_auth_eligibility": "eligible",
        "work_auth_note": "Budapest hybrid student internship.",
        "skills_overlap": 5,
        "seniority_fit_score": 5,
        "role_alignment": 5,
        "practical_fit": 5,
    }
    base.update(overrides)
    return LLMJobAssessment(**base)


def _profile() -> ProfileConfig:
    return ProfileConfig(
        identity=IdentityConfig(
            name="Alex",
            location="Budapest, Hungary",
            work_authorization="Student residence permit.",
            graduation="2027-07",
            summary="Final-year BSc CS student focused on ML and data systems.",
        ),
        skills={"programming": ["Python", "SQL"], "ml_data": ["PyTorch", "XGBoost"]},
        languages=[
            LanguageEntry(name="English", level="C1"),
            LanguageEntry(name="Russian", level="C1"),
            LanguageEntry(name="Armenian", level="Native"),
            LanguageEntry(name="Hungarian", level="A2"),
        ],
        preferences=PreferencesConfig(
            accepted_jd_languages=["en", "ru", "hy"],
            blocked_mandatory_languages=["hu"],
            hard_dealbreakers=["Mandatory fluent Hungarian", "Non-coding Excel roles"],
        ),
        anchors=AnchorsConfig(positive=["ML intern"], negative=["Excel clerk"]),
    )


def _job() -> JobRecord:
    return JobRecord(
        id=1,
        source="greenhouse",
        external_id="gh-1",
        dedup_key="wise::ml intern",
        url="https://example.com/1",
        apply_url="https://example.com/1",
        title="ML Engineering Intern",
        company="Wise",
        location="Budapest, Hungary",
        workplace_type="hybrid",
        description="Build Python and PyTorch ML models in Budapest.",
        first_seen_at="2026-12-22T09:00:00+00:00",
    )


def test_compute_rubric_score_exact_weighted_math() -> None:
    weights = RubricWeights()
    assert compute_rubric_score(_assessment(), weights) == 100
    assert (
        compute_rubric_score(
            _assessment(
                skills_overlap=4,
                seniority_fit_score=4,
                role_alignment=4,
                practical_fit=4,
            ),
            weights,
        )
        == 80
    )
    assert (
        compute_rubric_score(
            _assessment(
                skills_overlap=3,
                seniority_fit_score=3,
                role_alignment=4,
                practical_fit=3,
            ),
            weights,
        )
        == 64
    )
    assert (
        compute_rubric_score(
            _assessment(
                skills_overlap=4,
                seniority_fit_score=3,
                role_alignment=4,
                practical_fit=3,
            ),
            weights,
        )
        == 71
    )
    assert (
        compute_rubric_score(
            _assessment(
                skills_overlap=0,
                seniority_fit_score=0,
                role_alignment=0,
                practical_fit=0,
            ),
            weights,
        )
        == 0
    )


@pytest.mark.parametrize(
    ("overrides", "score", "expected_tier", "expect_override"),
    [
        (
            {"blocked_language_required": "mandatory"},
            97,
            JobTier.REJECT,
            True,
        ),
        ({"is_actual_programming": False}, 90, JobTier.REJECT, True),
        ({"seniority_fit": "too_senior"}, 85, JobTier.REJECT, True),
        ({"work_auth_eligibility": "ineligible"}, 85, JobTier.REJECT, True),
        ({"work_auth_eligibility": "ambiguous"}, 80, JobTier.BORDERLINE, True),
        ({"work_auth_eligibility": "ambiguous"}, 55, JobTier.BORDERLINE, True),
        ({"work_auth_eligibility": "eligible"}, 65, JobTier.STRONG_FIT, False),
        ({"work_auth_eligibility": "eligible"}, 64, JobTier.WORTH_A_SHOT, False),
        ({"work_auth_eligibility": "eligible"}, 45, JobTier.WORTH_A_SHOT, False),
        ({"work_auth_eligibility": "eligible"}, 44, JobTier.BORDERLINE, False),
        ({"work_auth_eligibility": "eligible"}, 30, JobTier.BORDERLINE, False),
        ({"work_auth_eligibility": "eligible"}, 29, JobTier.REJECT, False),
    ],
)
def test_guardrails_and_tier_thresholds(
    overrides: dict,
    score: int,
    expected_tier: JobTier,
    expect_override: bool,
) -> None:
    settings = ScoringSettings()
    tier, reason = assign_tier_with_guardrails(_assessment(**overrides), score, settings)
    assert tier == expected_tier
    assert (reason is not None) is expect_override


def test_build_judge_messages_contains_profile_rubric_and_truncated_jd() -> None:
    long_job = _job().model_copy(update={"description": "A" * 9000})
    messages = build_judge_messages(long_job, _profile(), max_jd_chars=500)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "PyTorch" in messages[0]["content"]
    assert "Hungarian" in messages[0]["content"]
    assert "Wise" in messages[1]["content"]
    assert len(messages[1]["content"]) < 1200


def test_build_judge_messages_uses_configured_blocked_languages_for_forks() -> None:
    german_profile = _profile().model_copy(
        update={
            "languages": [LanguageEntry(name="English", level="C1")],
            "preferences": PreferencesConfig(
                accepted_jd_languages=["en"],
                blocked_mandatory_languages=["de", "French"],
            ),
        }
    )
    messages = build_judge_messages(_job(), german_profile)
    system = messages[0]["content"]
    assert "blocked languages: German, French" in system
    assert "Hungarian" not in system


def test_assessment_accepts_legacy_hungarian_required_json() -> None:
    legacy_json = (
        '{"why_it_fits":["Fit"],"red_flags":[],"role_category":"ml_ai",'
        '"hungarian_required":"mandatory","seniority_fit":"intern_entry",'
        '"is_actual_programming":true,"work_auth_eligibility":"eligible",'
        '"work_auth_note":"ok","skills_overlap":4,"seniority_fit_score":4,'
        '"role_alignment":4,"practical_fit":4}'
    )
    parsed = LLMJobAssessment.model_validate_json(legacy_json)
    assert parsed.blocked_language_required == "mandatory"


def test_ollama_judge_calls_structured_chat_and_raises_on_connection_error() -> None:
    captured: dict = {}
    sample = _assessment(
        skills_overlap=4,
        seniority_fit_score=4,
        role_alignment=4,
        practical_fit=4,
    )

    class _FakeOllama:
        def chat(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(message=SimpleNamespace(content=sample.model_dump_json()))

    judge = OllamaJudge(_profile(), ScoringSettings(), client=_FakeOllama())
    evaluation = judge.evaluate(_job())

    assert evaluation.score == 80
    assert evaluation.tier == JobTier.STRONG_FIT
    assert captured["model"] == "qwen3:8b"
    assert captured["think"] is False
    assert captured["format"] == LLMJobAssessment.model_json_schema()
    assert captured["options"]["temperature"] == pytest.approx(0.1)

    class _BrokenOllama:
        def chat(self, **kwargs):
            raise ConnectionError("Ollama daemon offline")

    broken_judge = OllamaJudge(_profile(), ScoringSettings(), client=_BrokenOllama())
    with pytest.raises(OllamaUnavailableError):
        broken_judge.evaluate(_job())
