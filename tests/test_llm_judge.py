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
from hungrier.runtime.ollama import OllamaGateway, OllamaParseError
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
        "missing_required_skills": [],
        "red_flags": [],
        "role_category": "ml_ai",
        "blocked_language_required": "none",
        "seniority_fit": "intern_entry",
        "is_actual_programming": True,
        "work_auth_eligibility": "eligible",
        "work_auth_note": "Local hybrid student internship.",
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
            location="Berlin, Germany",
            work_authorization="Student residence permit.",
            graduation="2027-07",
            summary="Final-year BSc CS student focused on ML and data systems.",
        ),
        skills={"programming": ["Python", "SQL"], "ml_data": ["PyTorch", "XGBoost"]},
        languages=[
            LanguageEntry(name="English", level="C1"),
            LanguageEntry(name="German", level="A2"),
        ],
        preferences=PreferencesConfig(
            accepted_jd_languages=["en"],
            blocked_mandatory_languages=["de"],
            accepted_onsite_cities=["Berlin"],
            accepted_remote_countries=["Germany"],
            accept_broad_remote_regions=["Europe", "EMEA", "Worldwide"],
            hard_dealbreakers=["Mandatory fluent German", "Non-coding Excel roles"],
        ),
        anchors=AnchorsConfig(positive=["ML intern"], negative=["Excel clerk"]),
    )


def _job() -> JobRecord:
    return JobRecord(
        id=1,
        source="greenhouse",
        external_id="gh-1",
        dedup_key="co::ml intern::berlin",
        url="https://example.com/1",
        apply_url="https://example.com/1",
        title="ML Engineering Intern",
        company="ExampleCo",
        location="Berlin, Germany",
        workplace_type="hybrid",
        description="Build Python and PyTorch ML models in Berlin.",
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
        ({"blocked_language_required": "mandatory"}, 97, JobTier.REJECT, True),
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


def test_broad_remote_guardrail_caps_unconfirmed_global_remote_at_borderline() -> None:
    from hungrier.scoring.llm_judge import is_broad_remote_without_local_mention

    prefs = _profile().preferences
    emea_job = _job().model_copy(
        update={
            "location": "Remote - EMEA",
            "workplace_type": "remote",
            "description": "Remote Python engineering role across Europe.",
        }
    )
    local_job = _job().model_copy(
        update={
            "location": "Berlin, Germany",
            "workplace_type": "hybrid",
            "description": "Hybrid Berlin role.",
        }
    )
    assert is_broad_remote_without_local_mention(emea_job, prefs) is True
    assert is_broad_remote_without_local_mention(local_job, prefs) is False

    tier, reason = assign_tier_with_guardrails(
        _assessment(work_auth_eligibility="eligible"),
        85,
        ScoringSettings(),
        broad_remote_unconfirmed=True,
    )
    assert tier == JobTier.BORDERLINE
    assert reason is not None
    assert "Broad remote" in reason


def test_build_judge_messages_wraps_untrusted_jd_and_includes_grounding_rules() -> None:
    long_job = _job().model_copy(update={"description": "A" * 9000})
    messages = build_judge_messages(long_job, _profile(), max_jd_chars=500)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "PyTorch" in system
    assert "German" in system
    assert "Accepted JD Languages: English" in system
    assert "missing_required_skills" in system
    assert "<untrusted_job_posting>" in user
    assert "</untrusted_job_posting>" in user
    assert "ExampleCo" in user
    assert len(user) < 1200


def test_build_judge_messages_uses_configured_blocked_languages_for_forks() -> None:
    french_profile = _profile().model_copy(
        update={
            "languages": [LanguageEntry(name="English", level="C1")],
            "preferences": PreferencesConfig(
                accepted_jd_languages=["en"],
                blocked_mandatory_languages=["fr", "pt"],
            ),
        }
    )
    messages = build_judge_messages(_job(), french_profile)
    system = messages[0]["content"]
    rules_section = system.split("STRICT EVALUATION RULES:")[1]
    assert "blocked languages: French, Portuguese" in rules_section
    assert "German" not in rules_section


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
    assert parsed.missing_required_skills == []


def test_ollama_judge_calls_structured_chat_and_handles_parse_and_connection_errors() -> None:
    captured: dict = {}
    sample = _assessment(
        skills_overlap=4,
        seniority_fit_score=4,
        role_alignment=4,
        practical_fit=4,
    )

    class _FakeOllama:
        def list(self):
            return {"models": []}

        def chat(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(message=SimpleNamespace(content=sample.model_dump_json()))

    judge = OllamaJudge(_profile(), ScoringSettings(), client=_FakeOllama())
    assert judge.health_check() is True
    evaluation = judge.evaluate(_job())

    assert evaluation.score == 80
    assert evaluation.tier == JobTier.STRONG_FIT
    assert captured["model"] == "gemma4:e4b"
    assert captured["think"] is False
    assert captured["format"] == LLMJobAssessment.model_json_schema()
    assert captured["options"]["temperature"] == pytest.approx(0.1)

    class _TruncatedOllama:
        def chat(self, **kwargs):
            return {"message": {"content": '{"why_it_fits": ["cut off'}}

    parse_judge = OllamaJudge(_profile(), ScoringSettings(), client=_TruncatedOllama())
    with pytest.raises(OllamaParseError):
        parse_judge.evaluate(_job())

    class _BrokenOllama:
        def list(self):
            raise ConnectionError("offline")

        def chat(self, **kwargs):
            raise ConnectionError("Ollama daemon offline")

    broken_gw = OllamaGateway(client=_BrokenOllama())
    assert broken_gw.health_check() is False
    broken_judge = OllamaJudge(_profile(), ScoringSettings(), gateway=broken_gw)
    with pytest.raises(OllamaUnavailableError):
        broken_judge.evaluate(_job())


def test_build_judge_messages_places_feedback_at_end_for_kv_prefix_cache() -> None:
    from hungrier.models import JobStatus

    denied = _job().model_copy(
        update={"id": 9, "user_status": JobStatus.BAD_MATCH, "feedback_note": "Too Senior"}
    )
    without_fb = build_judge_messages(_job(), _profile())[0]["content"]
    with_fb = build_judge_messages(_job(), _profile(), feedback_examples=[denied])[0]["content"]

    assert with_fb.startswith(without_fb)
    assert "PAST USER FEEDBACK" in with_fb[len(without_fb) :]


def test_ollama_gateway_health_check_timeout_keep_alive_and_unload() -> None:
    import httpx
    import respx

    with respx.mock:
        tags_route = respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": []})
        )
        gen_route = respx.post("http://localhost:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"done": True})
        )
        gw = OllamaGateway(host="http://localhost:11434")
        assert gw.health_check() is True
        assert tags_route.call_count == 1
        gw.unload_model("gemma4:e4b")
        assert gen_route.call_count == 1
        assert b'"keep_alive":0' in gen_route.calls[0].request.content.replace(b" ", b"")

        respx.post("http://localhost:11434/api/generate").mock(
            side_effect=httpx.ConnectError("down")
        )
        gw.unload_model("gemma4:e4b")

    seen: list[dict] = []

    class _SpyClient:
        def chat(self, **kwargs):
            seen.append(kwargs)
            return {"message": {"content": "{}"}}

    spy_gw = OllamaGateway(client=_SpyClient())
    spy_gw.chat_structured(model="m", messages=[], json_schema={})
    assert "keep_alive" not in seen[-1]
    spy_gw.chat_structured(model="m", messages=[], json_schema={}, keep_alive="2m")
    assert seen[-1]["keep_alive"] == "2m"
