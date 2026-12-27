from pathlib import Path

import numpy as np

from hungrier.config import load_config
from hungrier.models import JobRecord, RawJob
from hungrier.storage.db import JobRepository
from hungrier.tailor.ats_score import ATSAlignmentScore, HybridATSScorer
from hungrier.tailor.bank import load_resume_bank
from hungrier.tailor.llm_tailor import (
    InferredSkillSuggestion,
    TailoredProjectPlan,
    TailorPlan,
    build_tailor_json_schema,
    build_tailor_messages,
    validate_and_sanitize_plan,
)
from hungrier.tailor.service import ResumeTailorService


class _ConstantEmbedder:
    def __init__(self, base_cos: float = 0.50, tailored_cos: float = 0.62) -> None:
        self.base_cos = base_cos
        self.tailored_cos = tailored_cos
        self.calls = 0

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        self.calls += 1
        c = self.base_cos if self.calls == 1 else self.tailored_cos
        s = float(np.sqrt(max(0.0, 1.0 - c * c)))
        return np.array([[1.0, 0.0], [c, s]], dtype=np.float32)


def _example_bank():
    repo_config = Path(__file__).resolve().parents[1] / "config"
    return load_resume_bank(repo_config / "resume_bank.example.yaml")


def test_validator_strips_hallucinated_skills_and_detects_prose_violations() -> None:
    bank = _example_bank()
    locked_text = "Example University | Overall GPA: 4.50/5.00\nBuilt a TypeScript prototype."

    plan = TailorPlan(
        target_angle="Java Backend",
        summary=(
            "CS student (GPA 4.50/5.00) with Java, TypeScript, Kubernetes, and 99% uptime "
            "\u2014 ready for backend work."
        ),
        coursework_order=["Databases", "Quantum Computing", "Concurrent Programming"],
        selected_projects=[
            TailoredProjectPlan(
                project_id="java_sim_game",
                bullets=[
                    "Built Java engine with JUnit 5 and Terraform serving 999 users in 12ms.",
                ],
            ),
            TailoredProjectPlan(
                project_id="nonexistent_project",
                bullets=["Invented bullet"],
            ),
        ],
        skill_rows={
            "Programming & Databases": ["Java", "Python", "Docker", "Rust"],
            "data_science_ai": ["PyTorch", "TensorFlow", "pytest"],
            "Systems, Streaming & Tools": ["Docker", "JUnit 5", "Kubernetes"],
        },
        changes_summary=["Swapped in Java simulator \u2014 added JUnit 5"],
        suggested_inferred_skills=[
            InferredSkillSuggestion(skill="Python", rationale="Already in bank"),
            InferredSkillSuggestion(skill="TypeScript", rationale="Already in locked CV"),
            InferredSkillSuggestion(skill="Maven", rationale="Common Java build tool"),
        ],
    )

    clean, report = validate_and_sanitize_plan(plan, bank, locked_text, fallback_on_violation=False)
    assert "\u2014" not in clean.summary
    assert "\u2014" not in clean.changes_summary[0]
    assert "Rust" not in clean.skill_rows["programming_databases"]
    assert "Docker" not in clean.skill_rows["programming_databases"]
    assert "TensorFlow" not in clean.skill_rows["data_science_ai"]
    assert "pytest" not in clean.skill_rows["data_science_ai"]
    assert "Kubernetes" not in clean.skill_rows["systems_streaming_tools"]
    assert "JUnit 5" in clean.skill_rows["systems_streaming_tools"]
    assert "Quantum Computing" not in clean.coursework_order
    assert len(clean.selected_projects) == 4
    assert any(p.project_id == "streaming_anomaly" for p in clean.selected_projects)
    assert any("Kubernetes" in v for v in report.prose_violations)
    assert any("99%" in v for v in report.prose_violations)
    assert any("Terraform" in v for v in report.prose_violations)
    assert any("999" in v for v in report.prose_violations)
    assert any("12ms" in v for v in report.prose_violations)
    assert [s.skill for s in clean.suggested_inferred_skills] == ["Maven"]

    fallback_plan, _ = validate_and_sanitize_plan(
        plan,
        bank,
        locked_text,
        fallback_on_violation=True,
    )
    assert fallback_plan.summary == bank.default_summary
    java_proj = next(p for p in fallback_plan.selected_projects if p.project_id == "java_sim_game")
    assert java_proj.bullets == bank.project_map()["java_sim_game"].base_bullets


def test_service_skips_when_base_already_strong_unless_forced(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    cfg.settings.db_path = tmp_path / "hungrier.db"
    cfg.settings.resumes_dir = tmp_path / "resumes"
    cfg.settings.tailor.bank_path = repo_config / "resume_bank.example.yaml"
    cfg.settings.tailor.template_path = repo_config / "resume_template.example.docx"
    cfg.settings.tailor.skip_threshold = 80

    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-strong",
            url="https://example.com/s",
            apply_url="https://example.com/s",
            title="PyTorch ML Intern",
            company="Wise",
            location="Budapest",
            description="Python, PyTorch, Docker, Apache Kafka.",
        )
    )

    llm_calls = 0

    class _SpyTailor:
        def generate_plan(
            self,
            job: JobRecord,
            bank,
            ats_before: ATSAlignmentScore,
            locked_text: str,
            retry_feedback: str = "",
        ) -> TailorPlan:
            nonlocal llm_calls
            llm_calls += 1
            return TailorPlan(
                target_angle="ML Intern",
                summary=bank.default_summary,
                coursework_order=bank.default_coursework(),
                selected_projects=[
                    TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets))
                    for p in bank.default_projects()
                ],
                skill_rows=bank.default_skill_rows(),
                changes_summary=["Highlighted ML stack"],
                suggested_inferred_skills=[],
            )

    scorer = HybridATSScorer(
        bank=_example_bank(),
        settings=cfg.settings.tailor,
        model=_ConstantEmbedder(base_cos=0.65, tailored_cos=0.65),
    )

    def _fake_pdf(docx_path: Path, pdf_path: Path, timeout_seconds: int = 30) -> Path:
        pdf_path.write_bytes(b"%PDF-1.4")
        return pdf_path

    service = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=scorer,
        tailor=_SpyTailor(),
        pdf_converter=_fake_pdf,
        page_counter=lambda _p: 1,
    )

    skipped = service.tailor_for_job(jid, force=False)
    assert skipped.status == "skipped_already_strong"
    assert llm_calls == 0

    forced = service.tailor_for_job(jid, force=True)
    assert forced.status == "generated"
    assert llm_calls == 1
    assert forced.pdf_path is not None and forced.pdf_path.exists()


def test_service_retries_once_on_two_page_overflow_and_persists_record(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    cfg.settings.db_path = tmp_path / "hungrier.db"
    cfg.settings.resumes_dir = tmp_path / "resumes"
    cfg.settings.tailor.bank_path = repo_config / "resume_bank.example.yaml"
    cfg.settings.tailor.template_path = repo_config / "resume_template.example.docx"

    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-java",
            url="https://example.com/j",
            apply_url="https://example.com/j",
            title="Java Backend Intern",
            company="Wise",
            location="Budapest",
            description="Java, JUnit 5, GitLab CI/CD, PostgreSQL, Docker.",
        )
    )

    feedbacks: list[str] = []

    class _RetryingTailor:
        def generate_plan(
            self,
            job: JobRecord,
            bank,
            ats_before: ATSAlignmentScore,
            locked_text: str,
            retry_feedback: str = "",
        ) -> TailorPlan:
            feedbacks.append(retry_feedback)
            return TailorPlan(
                target_angle="Java Backend",
                summary=(
                    "CS student focused on Java, PostgreSQL, Docker, JUnit 5, and GitLab CI/CD."
                ),
                coursework_order=["Databases", "Concurrent Programming", "Operating Systems"],
                selected_projects=[
                    TailoredProjectPlan(
                        project_id="streaming_anomaly",
                        bullets=list(bank.project_map()["streaming_anomaly"].base_bullets[:1]),
                    ),
                    TailoredProjectPlan(
                        project_id="java_sim_game",
                        bullets=[
                            "Built a Java simulation engine with automated GitLab CI/CD "
                            "builds and JUnit 5 tests."
                        ],
                    ),
                    TailoredProjectPlan(
                        project_id="telemetry_analytics",
                        bullets=list(bank.project_map()["telemetry_analytics"].base_bullets),
                    ),
                    TailoredProjectPlan(
                        project_id="recommender_vae",
                        bullets=list(bank.project_map()["recommender_vae"].base_bullets[:1]),
                    ),
                ],
                skill_rows={
                    "programming_databases": ["Java", "Python", "PostgreSQL", "SQL"],
                    "data_science_ai": ["PyTorch", "Pandas", "NumPy"],
                    "systems_streaming_tools": [
                        "Docker",
                        "GitLab CI/CD",
                        "JUnit 5",
                        "Git",
                        "Linux",
                    ],
                },
                changes_summary=["Swapped in Transit Network Simulator", "Added JUnit 5 from bank"],
                suggested_inferred_skills=[],
            )

    page_checks = 0

    def _page_counter(_pdf: Path) -> int:
        nonlocal page_checks
        page_checks += 1
        return 2 if page_checks == 1 else 1

    def _fake_pdf(docx_path: Path, pdf_path: Path, timeout_seconds: int = 30) -> Path:
        pdf_path.write_bytes(b"%PDF-1.4")
        return pdf_path

    scorer = HybridATSScorer(
        bank=_example_bank(),
        settings=cfg.settings.tailor,
        model=_ConstantEmbedder(base_cos=0.50, tailored_cos=0.61),
    )
    service = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=scorer,
        tailor=_RetryingTailor(),
        pdf_converter=_fake_pdf,
        page_counter=_page_counter,
    )

    steps: list[str] = []
    result = service.tailor_for_job(jid, on_progress=steps.append)
    assert result.status == "generated"
    assert any("[1/4]" in s for s in steps)
    assert any("[2/4]" in s for s in steps)
    assert any("[3/4]" in s for s in steps)
    assert any("[4/4]" in s for s in steps)
    assert result.page_count == 1
    assert result.attempts == 2
    assert result.fallback_used is False
    assert result.prose_violations == []
    assert len(feedbacks) == 2
    assert "2 page" in feedbacks[1].lower()
    assert result.tailored_score > result.base_score

    latest = repo.get_latest_tailored_resume(jid)
    assert latest is not None
    assert latest["status"] == "generated"
    assert latest["tailored_score"] == result.tailored_score

    repo.record_telegram_message(777, jid)
    assert repo.get_job_id_for_telegram_message(777) == jid
    expired = repo.mark_expired_resumes([result.pdf_path])
    assert expired == 1
    assert repo.get_latest_tailored_resume(jid)["status"] == "expired"


def test_service_rejects_regression_when_tailored_scores_lower_than_base(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    cfg.settings.db_path = tmp_path / "hungrier.db"
    cfg.settings.resumes_dir = tmp_path / "resumes"
    cfg.settings.tailor.bank_path = repo_config / "resume_bank.example.yaml"
    cfg.settings.tailor.template_path = repo_config / "resume_template.example.docx"

    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-reg",
            url="https://example.com/r",
            apply_url="https://example.com/r",
            title="Python ML Intern",
            company="Wise",
            location="Budapest",
            description="Python, PyTorch, Docker, JUnit 5.",
        )
    )

    class _RegressingTailor:
        def generate_plan(self, job, bank, ats_before, locked_text, retry_feedback=""):
            return TailorPlan(
                target_angle="ML",
                summary=bank.default_summary,
                coursework_order=bank.default_coursework(),
                selected_projects=[
                    TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets))
                    for p in bank.default_projects()
                ],
                skill_rows=bank.default_skill_rows(),
                changes_summary=["Minor edit"],
                suggested_inferred_skills=[],
            )

    def _fake_pdf(docx_path: Path, pdf_path: Path, timeout_seconds: int = 30) -> Path:
        pdf_path.write_bytes(b"%PDF-1.4")
        return pdf_path

    scorer = HybridATSScorer(
        bank=_example_bank(),
        settings=cfg.settings.tailor,
        model=_ConstantEmbedder(base_cos=0.60, tailored_cos=0.45),
    )
    service = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=scorer,
        tailor=_RegressingTailor(),
        pdf_converter=_fake_pdf,
        page_counter=lambda _p: 1,
    )
    result = service.tailor_for_job(jid, force=False)
    assert result.status == "skipped_no_improvement"
    assert result.pdf_path is None


def test_service_releases_embedder_reloads_edited_bank_and_handles_offline_ollama(
    tmp_path: Path,
) -> None:
    from hungrier.runtime.ollama import OllamaUnavailableError

    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank_file = tmp_path / "bank.yaml"
    bank_file.write_text(
        (repo_config / "resume_bank.example.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    cfg.settings.db_path = tmp_path / "hungrier.db"
    cfg.settings.resumes_dir = tmp_path / "resumes"
    cfg.settings.tailor.bank_path = bank_file
    cfg.settings.tailor.template_path = repo_config / "resume_template.example.docx"
    cfg.settings.tailor.skip_threshold = 99

    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-live",
            url="https://example.com/live",
            apply_url="https://example.com/live",
            title="Python Backend Intern",
            company="Wise",
            location="Budapest",
            description="Python, FastAPI, Docker.",
        )
    )

    class _OfflineTailor:
        def health_check(self) -> bool:
            return False

    offline_svc = ResumeTailorService(config=cfg, repo=repo, tailor=_OfflineTailor())
    try:
        offline_svc.tailor_for_job(jid)
        raise AssertionError("Expected OllamaUnavailableError")
    except OllamaUnavailableError as exc:
        assert "Ollama is offline" in str(exc)

    released = 0
    seen_summaries: list[str] = []

    class _SpyScorer(HybridATSScorer):
        def release_memory(self) -> None:
            nonlocal released
            released += 1
            super().release_memory()

    class _OkTailor:
        def health_check(self) -> bool:
            return True

        def generate_plan(self, job, bank, ats_before, locked_text, retry_feedback=""):
            seen_summaries.append(bank.default_summary)
            return TailorPlan(
                target_angle="Backend",
                summary=bank.default_summary,
                coursework_order=bank.default_coursework(),
                selected_projects=[
                    TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets))
                    for p in bank.default_projects()
                ],
                skill_rows=bank.default_skill_rows(),
                changes_summary=["Matched backend stack"],
                suggested_inferred_skills=[],
            )

    def _fake_pdf(docx_path: Path, pdf_path: Path, timeout_seconds: int = 30) -> Path:
        pdf_path.write_bytes(b"%PDF-1.4")
        return pdf_path

    spy_scorer = _SpyScorer(
        bank=load_resume_bank(bank_file),
        settings=cfg.settings.tailor,
        model=_ConstantEmbedder(base_cos=0.50, tailored_cos=0.60),
    )
    svc = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=spy_scorer,
        tailor=_OkTailor(),
        pdf_converter=_fake_pdf,
        page_counter=lambda _p: 1,
    )
    svc.tailor_for_job(jid, force=True)
    assert released == 1

    bank_file.write_text(
        bank_file.read_text(encoding="utf-8").replace(
            "Final-year Computer Science student",
            "Updated Backend CS student",
        ),
        encoding="utf-8",
    )
    svc.tailor_for_job(jid, force=True)
    assert released == 2
    assert "Updated Backend CS student" in seen_summaries[-1]
    cache_text = (cfg.resolved_resumes_dir() / ".base_cache.json").read_text(encoding="utf-8")
    assert "Updated Backend CS student" in cache_text

    orig_pdf = svc.get_or_build_original_pdf()
    assert orig_pdf.exists()
    assert orig_pdf.suffix == ".pdf"
    assert svc.get_or_build_original_pdf() == orig_pdf


def test_coursework_cap_enforced_at_230_chars_and_trim_loop_exits_early(tmp_path: Path) -> None:
    from hungrier.tailor.bank import CourseworkItem

    bank = _example_bank().model_copy(
        update={
            "default_coursework_count": 12,
            "coursework": [
                CourseworkItem(name=f"Advanced Distributed Systems Course {i}", tags=["systems"])
                for i in range(1, 12)
            ],
        }
    )
    long_plan = TailorPlan(
        target_angle="Systems",
        summary="Short summary.",
        coursework_order=[c.name for c in bank.coursework],
        selected_projects=[
            TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets[:1]))
            for p in bank.default_projects()
        ],
        skill_rows=bank.default_skill_rows(),
        changes_summary=[],
        suggested_inferred_skills=[],
    )
    clean, _ = validate_and_sanitize_plan(long_plan, bank, locked_text="")
    rendered_line = ", ".join(clean.coursework_order) + "."
    assert len(rendered_line) <= 230
    assert len(clean.coursework_order) >= 1

    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    cfg.settings.db_path = tmp_path / "trim.db"
    cfg.settings.resumes_dir = tmp_path / "resumes"
    cfg.settings.tailor.bank_path = repo_config / "resume_bank.example.yaml"
    cfg.settings.tailor.template_path = repo_config / "resume_template.example.docx"

    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-trim",
            url="https://example.com/t",
            apply_url="https://example.com/t",
            title="Systems Intern",
            company="Wise",
            location="Budapest",
            description="Python, Docker, JUnit 5.",
        )
    )

    class _MinimalTailor:
        def health_check(self) -> bool:
            return True

        def generate_plan(self, job, bank, ats_before, locked_text, retry_feedback=""):
            return TailorPlan(
                target_angle="Systems",
                summary="Short student summary.",
                coursework_order=[c.name for c in bank.coursework[:3]],
                selected_projects=[
                    TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets[:1]))
                    for p in bank.default_projects()
                ],
                skill_rows=bank.default_skill_rows(),
                changes_summary=[],
                suggested_inferred_skills=[],
            )

    pdf_calls = 0

    def _counting_pdf(docx_path: Path, pdf_path: Path, timeout_seconds: int = 30) -> Path:
        nonlocal pdf_calls
        pdf_calls += 1
        pdf_path.write_bytes(b"%PDF-1.4")
        return pdf_path

    scorer = HybridATSScorer(
        bank=_example_bank(),
        settings=cfg.settings.tailor,
        model=_ConstantEmbedder(base_cos=0.50, tailored_cos=0.60),
    )
    svc = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=scorer,
        tailor=_MinimalTailor(),
        pdf_converter=_counting_pdf,
        page_counter=lambda _p: 2,
    )
    res = svc.tailor_for_job(jid, force=True)
    assert res.status == "failed_page_overflow"
    assert pdf_calls == 2


def test_tailor_prompt_is_unbiased_and_schema_orders_projects_before_summary() -> None:
    bank = _example_bank()
    schema = build_tailor_json_schema()
    schema_keys = list(schema["properties"].keys())
    assert schema_keys.index("project_selection_rationale") < schema_keys.index("selected_projects")
    assert schema_keys.index("selected_projects") < schema_keys.index("summary")
    for required_field in (
        "project_selection_rationale",
        "selected_projects",
        "coursework_order",
        "skill_rows",
        "changes_summary",
    ):
        assert required_field in schema["required"]
    assert schema["properties"]["coursework_order"]["minItems"] == 1
    assert schema["properties"]["changes_summary"]["minItems"] == 1

    job = JobRecord(
        id=1,
        dedup_key="greenhouse:gh-1",
        source="greenhouse",
        external_id="gh-1",
        url="https://example.com/1",
        apply_url="https://example.com/1",
        title="Junior ML Engineer",
        company="Acme",
        location="Budapest",
        description="Python, PyTorch, Docker.",
        first_seen_at="2026-12-24T00:00:00Z",
    )
    ats = ATSAlignmentScore(
        score=70,
        keyword_coverage=0.8,
        semantic_raw=0.58,
        semantic_norm=0.65,
        matched_in_cv=["Python", "PyTorch"],
        missing_but_in_bank=[],
        missing_from_bank=[],
        total_jd_keywords=2,
    )
    messages = build_tailor_messages(job, bank, ats, locked_text="Education")
    system_msg = messages[0]["content"]
    user_msg = messages[1]["content"]
    assert "Transit Simulator" not in system_msg
    assert "financial data processing" not in system_msg
    assert "quantitative systems" not in system_msg
    assert '"in_base_cv": false' in user_msg
    assert "Reserve projects available to swap in" in user_msg
    assert "java_sim_game" in user_msg


def test_validator_humanizes_project_ids_and_flags_header_like_summary() -> None:
    bank = _example_bank()
    plan = TailorPlan(
        target_angle="SWE",
        summary="Alex Example | https://github.com/alex | SWE Intern | Acme | Budapest",
        coursework_order=bank.default_coursework(),
        selected_projects=[
            TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets[:1]))
            for p in bank.default_projects()
        ],
        skill_rows=bank.default_skill_rows(),
        changes_summary=["Swapped 'image_captioner' for 'java_sim_game' to match Java backend"],
        suggested_inferred_skills=[],
    )
    clean, report = validate_and_sanitize_plan(plan, bank, locked_text="")
    assert any("header" in v.lower() for v in report.prose_violations)
    assert "java_sim_game" not in clean.changes_summary[0]
    assert "Transit Network Simulator" in clean.changes_summary[0]

    fallback_plan, fallback_report = validate_and_sanitize_plan(
        plan, bank, locked_text="", fallback_on_violation=True
    )
    assert fallback_report.fallback_used is True
    assert fallback_plan.summary == bank.default_summary


def test_metric_extraction_allows_comma_numbers_and_period_years() -> None:
    bank = _example_bank()
    bank.projects[0].period = "2025/2026"
    bank.projects[0].extra_facts.append("Processed 5,000 events per second in staging.")

    plan = TailorPlan(
        target_angle="Data Systems",
        summary="Built streaming pipeline in 2025 handling 5000 events per second.",
        coursework_order=bank.default_coursework(),
        selected_projects=[
            TailoredProjectPlan(
                project_id=bank.projects[0].id,
                bullets=["Engineered 2026 streaming pipeline processing 5000 events per second."],
            ),
            *[
                TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets[:1]))
                for p in bank.default_projects()[1:]
            ],
        ],
        skill_rows=bank.default_skill_rows(),
        changes_summary=["Highlighted throughput"],
        suggested_inferred_skills=[],
    )
    _, report = validate_and_sanitize_plan(plan, bank, locked_text="")
    assert report.prose_violations == []


def test_ollama_resume_tailor_passes_keep_alive_2m() -> None:
    from hungrier.config import TailorSettings
    from hungrier.tailor.llm_tailor import OllamaResumeTailor

    bank = _example_bank()
    captured: dict = {}
    sample_plan = TailorPlan(
        target_angle="ML",
        project_selection_rationale="Keep defaults.",
        summary=bank.default_summary,
        coursework_order=bank.default_coursework(),
        selected_projects=[
            TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets[:1]))
            for p in bank.default_projects()
        ],
        skill_rows=bank.default_skill_rows(),
        changes_summary=["Adjusted summary"],
        suggested_inferred_skills=[],
    )

    class _SpyGateway:
        def health_check(self) -> bool:
            return True

        def chat_structured(self, **kwargs) -> str:
            captured.update(kwargs)
            return sample_plan.model_dump_json()

    tailor = OllamaResumeTailor(settings=TailorSettings(), gateway=_SpyGateway())
    job = JobRecord(
        id=1,
        dedup_key="k",
        source="greenhouse",
        external_id="1",
        url="https://example.com/1",
        apply_url="https://example.com/1",
        title="ML Intern",
        company="Wise",
        location="Budapest",
        description="Python and PyTorch.",
        first_seen_at="2026-12-24T00:00:00Z",
    )
    ats = ATSAlignmentScore(
        score=70,
        keyword_coverage=0.8,
        semantic_raw=0.58,
        semantic_norm=0.65,
        matched_in_cv=["Python"],
    )
    tailor.generate_plan(job, bank, ats, locked_text="")
    assert captured["keep_alive"] == "2m"


def test_service_retries_parse_error_regression_and_defers_scoring_in_trim_loop(
    tmp_path: Path,
) -> None:
    from hungrier.runtime.ollama import OllamaParseError

    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    cfg.settings.db_path = tmp_path / "retry_cases.db"
    cfg.settings.resumes_dir = tmp_path / "resumes"
    cfg.settings.tailor.bank_path = repo_config / "resume_bank.example.yaml"
    cfg.settings.tailor.template_path = repo_config / "resume_template.example.docx"
    cfg.settings.tailor.skip_threshold = 99

    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-parse",
            url="https://example.com/p",
            apply_url="https://example.com/p",
            title="ML Intern",
            company="Wise",
            location="Budapest",
            description="Python, PyTorch, Docker.",
        )
    )

    def _valid_plan(bank) -> TailorPlan:
        return TailorPlan(
            target_angle="ML",
            summary=bank.default_summary,
            coursework_order=bank.default_coursework(),
            selected_projects=[
                TailoredProjectPlan(project_id=p.id, bullets=list(p.base_bullets))
                for p in bank.default_projects()
            ],
            skill_rows=bank.default_skill_rows(),
            changes_summary=["Matched ML stack"],
            suggested_inferred_skills=[],
        )

    def _fake_pdf(docx_path: Path, pdf_path: Path, timeout_seconds: int = 30) -> Path:
        pdf_path.write_bytes(b"%PDF-1.4")
        return pdf_path

    # 1) OllamaParseError on attempt 0 retries on attempt 1
    parse_feedbacks: list[str] = []

    class _ParseOnceTailor:
        def generate_plan(self, job, bank, ats_before, locked_text, retry_feedback=""):
            parse_feedbacks.append(retry_feedback)
            if len(parse_feedbacks) == 1:
                raise OllamaParseError("truncated json")
            return _valid_plan(bank)

    svc1 = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=HybridATSScorer(
            bank=_example_bank(),
            settings=cfg.settings.tailor,
            model=_ConstantEmbedder(base_cos=0.50, tailored_cos=0.60),
        ),
        tailor=_ParseOnceTailor(),
        pdf_converter=_fake_pdf,
        page_counter=lambda _p: 1,
    )
    res1 = svc1.tailor_for_job(jid, force=False)
    assert res1.status == "generated"
    assert res1.attempts == 2
    assert "valid" in parse_feedbacks[1].lower() and "json" in parse_feedbacks[1].lower()

    # 2) Slight regression on attempt 0 retries and succeeds when attempt 1 improves
    reg_feedbacks: list[str] = []

    class _RecoveringEmbedder:
        def __init__(self) -> None:
            self.seq = [0.58, 0.50, 0.63]
            self.idx = 0

        def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
            c = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            s = float(np.sqrt(max(0.0, 1.0 - c * c)))
            return np.array([[1.0, 0.0], [c, s]], dtype=np.float32)

    class _OkTailor:
        def generate_plan(self, job, bank, ats_before, locked_text, retry_feedback=""):
            reg_feedbacks.append(retry_feedback)
            return _valid_plan(bank)

    svc2 = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=HybridATSScorer(
            bank=_example_bank(),
            settings=cfg.settings.tailor,
            model=_RecoveringEmbedder(),
        ),
        tailor=_OkTailor(),
        pdf_converter=_fake_pdf,
        page_counter=lambda _p: 1,
    )
    res2 = svc2.tailor_for_job(jid, force=False)
    assert res2.status == "generated"
    assert res2.attempts == 2
    assert "regressed" in reg_feedbacks[1].lower()

    # 3) Trim loop scores only ONCE after multi-step trimming finishes
    score_calls = 0

    class _CountingScorer(HybridATSScorer):
        def score_cv_against_job(self, cv_text: str, job: JobRecord) -> ATSAlignmentScore:
            nonlocal score_calls
            score_calls += 1
            return super().score_cv_against_job(cv_text, job)

    page_seq = [2, 2, 2, 1]
    page_idx = 0

    def _trim_pages(_pdf: Path) -> int:
        nonlocal page_idx
        val = page_seq[min(page_idx, len(page_seq) - 1)]
        page_idx += 1
        return val

    svc3 = ResumeTailorService(
        config=cfg,
        repo=repo,
        scorer=_CountingScorer(
            bank=_example_bank(),
            settings=cfg.settings.tailor,
            model=_ConstantEmbedder(base_cos=0.50, tailored_cos=0.60),
        ),
        tailor=_OkTailor(),
        pdf_converter=_fake_pdf,
        page_counter=_trim_pages,
    )
    res3 = svc3.tailor_for_job(jid, force=True)
    assert res3.status == "generated"
    assert res3.page_count == 1
    # 1 base + 2 LLM attempts + 1 single post-trim score (NOT 2 intermediate trim scores)
    assert score_calls == 4
