from datetime import datetime
from pathlib import Path

from hungrier.config import (
    AnchorsConfig,
    IdentityConfig,
    PreferencesConfig,
    ProfileConfig,
    ScoringSettings,
)
from hungrier.models import (
    EmbeddingResult,
    JobEvaluation,
    JobRecord,
    JobTier,
    LLMJobAssessment,
    RawJob,
)
from hungrier.runtime.scheduler import (
    build_bot_task_xml,
    build_task_scheduler_xml,
    should_send_evening_digest,
    write_hidden_bot_script,
)
from hungrier.scoring.llm_judge import OllamaUnavailableError
from hungrier.scoring.pipeline import ScoringPipeline
from hungrier.storage.db import JobRepository


def _profile() -> ProfileConfig:
    return ProfileConfig(
        identity=IdentityConfig(
            name="Test",
            location="Budapest, Hungary",
            work_authorization="Student permit",
            summary="CS student",
        ),
        preferences=PreferencesConfig(
            rejected_title_keywords=["senior", "director"],
            entry_title_overrides=["intern", "junior"],
        ),
        anchors=AnchorsConfig(positive=["ML intern"], negative=["Sales"]),
    )


def _seed_job(repo: JobRepository, external_id: str, title: str) -> int:
    job_id, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id=external_id,
            url=f"https://example.com/{external_id}",
            apply_url=f"https://example.com/{external_id}",
            title=title,
            company="Wise",
            location="Budapest, Hungary",
            description="Build Python and PyTorch ML services on streaming Kafka data in Budapest.",
        )
    )
    return job_id


def _strong_eval() -> JobEvaluation:
    return JobEvaluation(
        score=88,
        tier=JobTier.STRONG_FIT,
        assessment=LLMJobAssessment(
            why_it_fits=["Python and PyTorch stack fits"],
            red_flags=[],
            role_category="ml_ai",
            blocked_language_required="none",
            seniority_fit="intern_entry",
            is_actual_programming=True,
            work_auth_eligibility="eligible",
            work_auth_note="Budapest eligible",
            skills_overlap=5,
            seniority_fit_score=5,
            role_alignment=4,
            practical_fit=4,
        ),
    )


def test_pipeline_on_battery_runs_stage0_only_and_queues_backlog(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "battery.db")
    repo.init_schema()
    intern_id = _seed_job(repo, "j1", "ML Engineering Intern")
    senior_id = _seed_job(repo, "j2", "Senior ML Director")

    calls: list[str] = []

    class _SpyEmbedder:
        def score_jobs(self, jobs: list[JobRecord]):
            calls.append("embed")
            return []

        def release_memory(self) -> None:
            calls.append("release")

    class _SpyJudge:
        def evaluate(self, job: JobRecord) -> JobEvaluation:
            calls.append("judge")
            return _strong_eval()

    pipeline = ScoringPipeline(
        repo=repo,
        profile=_profile(),
        settings=ScoringSettings(),
        embedder=_SpyEmbedder(),
        judge=_SpyJudge(),
        power_fn=lambda: False,
    )
    summary = pipeline.run()

    assert summary.stage0_passed == 1
    assert summary.stage0_rejected == 1
    assert summary.deferred_on_battery is True
    assert calls == []
    assert [j.id for j in repo.list_pending_scoring()] == [intern_id]
    assert repo.get_job(senior_id).stage0_passed is False


def test_pipeline_on_ac_power_releases_embedder_before_llm_and_scores(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "ac.db")
    repo.init_schema()
    intern_id = _seed_job(repo, "j1", "ML Engineering Intern")

    order: list[str] = []

    class _SpyEmbedder:
        def score_jobs(self, jobs: list[JobRecord]):
            order.append("embed")
            return [
                (
                    j.id,
                    EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.3, margin=0.4, passed=True),
                )
                for j in jobs
            ]

        def release_memory(self) -> None:
            order.append("release")

    class _SpyJudge:
        def evaluate(self, job: JobRecord) -> JobEvaluation:
            order.append("judge")
            return _strong_eval()

    pipeline = ScoringPipeline(
        repo=repo,
        profile=_profile(),
        settings=ScoringSettings(),
        embedder=_SpyEmbedder(),
        judge=_SpyJudge(),
        power_fn=lambda: True,
    )
    summary = pipeline.run()

    assert order == ["embed", "release", "judge"]
    assert summary.stage2_scored == 1
    assert summary.strong_fits == 1
    saved = repo.get_job(intern_id)
    assert saved is not None
    assert saved.tier == JobTier.STRONG_FIT
    assert saved.score == 88


def test_pipeline_leaves_jobs_pending_when_ollama_unavailable(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "offline.db")
    repo.init_schema()
    intern_id = _seed_job(repo, "j1", "ML Engineering Intern")

    class _PassEmbedder:
        def score_jobs(self, jobs: list[JobRecord]):
            return [
                (
                    j.id,
                    EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.3, margin=0.4, passed=True),
                )
                for j in jobs
            ]

        def release_memory(self) -> None:
            pass

    class _OfflineJudge:
        def evaluate(self, job: JobRecord) -> JobEvaluation:
            raise OllamaUnavailableError("Ollama offline")

    pipeline = ScoringPipeline(
        repo=repo,
        profile=_profile(),
        settings=ScoringSettings(),
        embedder=_PassEmbedder(),
        judge=_OfflineJudge(),
        power_fn=lambda: True,
    )
    summary = pipeline.run()

    assert summary.ollama_unavailable is True
    assert summary.stage2_scored == 0
    assert [j.id for j in repo.list_pending_scoring()] == [intern_id]
    assert repo.get_job(intern_id).tier is None


def test_pipeline_skips_malformed_llm_response_and_continues_batch(tmp_path: Path) -> None:
    from hungrier.scoring.llm_judge import OllamaParseError

    repo = JobRepository(tmp_path / "malformed.db")
    repo.init_schema()
    bad_id = _seed_job(repo, "bad-1", "ML Intern Broken")
    good_id = _seed_job(repo, "good-2", "ML Intern Good")

    class _PassEmbedder:
        def score_jobs(self, jobs: list[JobRecord]):
            return [
                (
                    j.id,
                    EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.3, margin=0.4, passed=True),
                )
                for j in jobs
            ]

        def release_memory(self) -> None:
            pass

    class _FlakyJudge:
        def evaluate(self, job: JobRecord) -> JobEvaluation:
            if job.id == bad_id:
                raise OllamaParseError("Truncated JSON")
            return _strong_eval()

    pipeline = ScoringPipeline(
        repo=repo,
        profile=_profile(),
        settings=ScoringSettings(),
        embedder=_PassEmbedder(),
        judge=_FlakyJudge(),
        power_fn=lambda: True,
    )
    summary = pipeline.run()

    assert summary.ollama_unavailable is False
    assert summary.stage2_scored == 1
    assert summary.strong_fits == 1
    assert repo.get_job(bad_id).tier is None
    assert repo.get_job(bad_id).parse_fail_count == 1
    assert repo.get_job(good_id).tier == JobTier.STRONG_FIT


def test_force_llm_overrides_battery_check(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "force.db")
    repo.init_schema()
    _seed_job(repo, "j1", "ML Engineering Intern")

    class _PassEmbedder:
        def score_jobs(self, jobs: list[JobRecord]):
            return [
                (
                    j.id,
                    EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.3, margin=0.4, passed=True),
                )
                for j in jobs
            ]

        def release_memory(self) -> None:
            pass

    class _OkJudge:
        def evaluate(self, job: JobRecord) -> JobEvaluation:
            return _strong_eval()

    pipeline = ScoringPipeline(
        repo=repo,
        profile=_profile(),
        settings=ScoringSettings(),
        embedder=_PassEmbedder(),
        judge=_OkJudge(),
        power_fn=lambda: False,
    )
    summary = pipeline.run(force_llm=True)
    assert summary.deferred_on_battery is False
    assert summary.stage2_scored == 1


def test_should_send_evening_digest_catches_up_after_digest_hour() -> None:
    assert should_send_evening_digest(datetime(2026, 12, 22, 19, 59), 20, "2026-12-21") is False
    assert should_send_evening_digest(datetime(2026, 12, 22, 21, 5), 20, "2026-12-21") is True
    assert should_send_evening_digest(datetime(2026, 12, 22, 22, 0), 20, "2026-12-22") is False
    assert should_send_evening_digest(datetime(2026, 12, 22, 20, 0), 20, None) is True


def test_build_task_scheduler_xml_enables_catchup_and_battery_scraping(tmp_path: Path) -> None:
    xml = build_task_scheduler_xml(
        runner_script=tmp_path / "run_hidden.vbs",
        project_dir=tmp_path,
    )
    assert "<StartWhenAvailable>true</StartWhenAvailable>" in xml
    assert "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>" in xml
    assert "<Interval>PT1H</Interval>" in xml


def test_build_bot_task_xml_uses_logon_trigger_and_no_timeout(tmp_path: Path) -> None:
    vbs_path = write_hidden_bot_script(tmp_path, "uv")
    assert ", 0, True" in vbs_path.read_text(encoding="utf-8")
    xml = build_bot_task_xml(
        runner_script=vbs_path,
        project_dir=tmp_path,
        user_id="HOST\\tester",
    )
    assert "<LogonTrigger>" in xml
    assert "<UserId>HOST\\tester</UserId>" in xml
    assert "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in xml
    assert "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>" in xml


def test_pipeline_unloads_ollama_model_only_when_stage2_scored_jobs(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "unload.db")
    repo.init_schema()
    _seed_job(repo, "j1", "ML Engineering Intern")

    unloaded: list[str] = []

    class _PassEmbedder:
        def score_jobs(self, jobs: list[JobRecord]):
            return [
                (
                    j.id,
                    EmbeddingResult(max_pos_sim=0.7, max_neg_sim=0.3, margin=0.4, passed=True),
                )
                for j in jobs
            ]

        def release_memory(self) -> None:
            pass

    class _FakeGateway:
        def unload_model(self, model: str) -> None:
            unloaded.append(model)

    class _OkJudge:
        gateway = _FakeGateway()

        def evaluate(self, job: JobRecord) -> JobEvaluation:
            return _strong_eval()

    settings = ScoringSettings(ollama_model="gemma4:e4b")
    pipeline = ScoringPipeline(
        repo=repo,
        profile=_profile(),
        settings=settings,
        embedder=_PassEmbedder(),
        judge=_OkJudge(),
        power_fn=lambda: True,
    )
    summary = pipeline.run()
    assert summary.stage2_scored == 1
    assert unloaded == ["gemma4:e4b"]

    unloaded.clear()
    summary2 = pipeline.run()
    assert summary2.stage2_scored == 0
    assert unloaded == []
