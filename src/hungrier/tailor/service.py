from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hungrier.config import AppConfig
from hungrier.runtime.ollama import OllamaParseError, OllamaUnavailableError
from hungrier.storage.db import JobRepository
from hungrier.tailor.ats_score import ATSAlignmentScore, HybridATSScorer, _file_sha256
from hungrier.tailor.bank import ResumeBank, load_resume_bank
from hungrier.tailor.llm_tailor import (
    InferredSkillSuggestion,
    OllamaResumeTailor,
    TailorPlan,
    validate_and_sanitize_plan,
)
from hungrier.tailor.renderer import (
    cleanup_expired_resumes,
    convert_docx_to_pdf,
    count_pdf_pages,
    extract_docx_text,
    extract_locked_template_text,
    render_docx,
    sanitize_filename_part,
)

logger = logging.getLogger(__name__)


class TailorResult(BaseModel):
    job_id: int
    job_title: str
    company: str
    model_used: str
    status: Literal[
        "generated",
        "skipped_already_strong",
        "skipped_no_improvement",
        "failed_page_overflow",
    ]
    base_score: int
    tailored_score: int
    base_kw_matched: int
    tailored_kw_matched: int
    total_jd_keywords: int
    base_semantic: float
    tailored_semantic: float
    page_count: int = 0
    docx_path: Path | None = None
    pdf_path: Path | None = None
    changes: list[str] = Field(default_factory=list)
    inferred_suggestions: list[InferredSkillSuggestion] = Field(default_factory=list)
    dropped_skills: list[str] = Field(default_factory=list)
    attempts: int = 1
    prose_violations: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    note: str = ""


def _trim_plan_for_one_page(plan: TailorPlan, bank: ResumeBank) -> TailorPlan:
    trimmed = plan.model_copy(deep=True)
    for project in reversed(trimmed.selected_projects):
        if len(project.bullets) > 1:
            project.bullets.pop()
            return trimmed
    if len(trimmed.coursework_order) > 4:
        trimmed.coursework_order = trimmed.coursework_order[:-2]
        return trimmed
    if len(trimmed.summary) > 220:
        clipped = trimmed.summary[:215].rsplit(" ", 1)[0].rstrip(",;:-")
        trimmed.summary = f"{clipped}."
    return trimmed


class ResumeTailorService:
    def __init__(
        self,
        config: AppConfig,
        repo: JobRepository,
        bank: ResumeBank | None = None,
        scorer: HybridATSScorer | None = None,
        tailor: OllamaResumeTailor | None = None,
        pdf_converter: Callable[[Path, Path, int], Path] = convert_docx_to_pdf,
        page_counter: Callable[[Path], int] = count_pdf_pages,
    ) -> None:
        self.config = config
        self.repo = repo
        self._bank = bank
        self._scorer = scorer
        self._tailor = tailor
        self._pdf_converter = pdf_converter
        self._page_counter = page_counter

    def _get_bank(self) -> ResumeBank:
        if self._bank is not None:
            return self._bank
        return load_resume_bank(self.config.resolved_resume_bank_path())

    def _get_scorer(self, bank: ResumeBank) -> HybridATSScorer:
        if self._scorer is not None:
            self._scorer.bank = bank
            return self._scorer
        return HybridATSScorer(
            bank=bank,
            settings=self.config.settings.tailor,
            embedding_model=self.config.settings.scoring.embedding_model,
            embedding_device=self.config.settings.scoring.embedding_device,
        )

    def _get_tailor(self) -> OllamaResumeTailor:
        if self._tailor is None:
            self._tailor = OllamaResumeTailor(
                settings=self.config.settings.tailor,
                ollama_host=self.config.settings.scoring.ollama_host,
            )
        return self._tailor

    def cleanup_expired(self) -> int:
        deleted = cleanup_expired_resumes(
            self.config.resolved_resumes_dir(),
            retention_days=self.config.settings.tailor.retention_days,
        )
        return self.repo.mark_expired_resumes(deleted)

    def get_or_build_original_pdf(self) -> Path:
        bank_path = self.config.resolved_resume_bank_path()
        template_path = self.config.resolved_resume_template_path()
        bank = self._get_bank()

        base_dir = self.config.resolved_resumes_dir() / ".base_cv"
        name_slug = sanitize_filename_part(self.config.profile.identity.name, 24)
        docx_path = base_dir / f"CV_{name_slug}.docx"
        pdf_path = base_dir / f"CV_{name_slug}.pdf"
        meta_path = base_dir / "meta.json"

        cache_key = f"{_file_sha256(template_path)}:{_file_sha256(bank_path)}"
        if meta_path.exists() and pdf_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("key") == cache_key:
                    return pdf_path
            except (OSError, json.JSONDecodeError):
                pass

        base_dir.mkdir(parents=True, exist_ok=True)
        render_docx(template_path, bank.build_render_context(), docx_path)
        self._pdf_converter(docx_path, pdf_path, 30)
        meta_path.write_text(json.dumps({"key": cache_key}), encoding="utf-8")
        return pdf_path

    def _build_output_paths(self, job_id: int, company: str, title: str) -> tuple[Path, Path]:
        resumes_dir = self.config.resolved_resumes_dir()
        folder = resumes_dir / f"{job_id}_{sanitize_filename_part(company, 20)}"
        name_slug = sanitize_filename_part(self.config.profile.identity.name, 24)
        company_slug = sanitize_filename_part(company, 20)
        role_slug = sanitize_filename_part(title, 24)
        stem = f"CV_{name_slug}_{company_slug}_{role_slug}"
        return folder / f"{stem}.docx", folder / f"{stem}.pdf"

    def _render_pdf(
        self,
        plan: TailorPlan,
        bank: ResumeBank,
        template_path: Path,
        docx_path: Path,
        pdf_path: Path,
    ) -> tuple[str, int]:
        projects_by_id = bank.project_map()
        selected_pairs = [
            (projects_by_id[item.project_id], item.bullets) for item in plan.selected_projects
        ]
        context = bank.build_render_context(
            summary=plan.summary,
            coursework_names=plan.coursework_order,
            selected_projects=selected_pairs,
            skill_rows=plan.skill_rows,
        )
        render_docx(template_path, context, docx_path)
        tailored_text = extract_docx_text(docx_path)
        self._pdf_converter(docx_path, pdf_path, 30)
        pages = self._page_counter(pdf_path)
        return tailored_text, pages

    def _record_and_build_result(
        self,
        *,
        job,
        model_used: str,
        status: Literal[
            "generated",
            "skipped_already_strong",
            "skipped_no_improvement",
            "failed_page_overflow",
        ],
        ats_before: ATSAlignmentScore,
        ats_after: ATSAlignmentScore,
        page_count: int,
        docx_path: Path | None = None,
        pdf_path: Path | None = None,
        changes: list[str] | None = None,
        inferred_suggestions: list[InferredSkillSuggestion] | None = None,
        dropped_skills: list[str] | None = None,
        attempts: int = 1,
        prose_violations: list[str] | None = None,
        fallback_used: bool = False,
        note: str = "",
    ) -> TailorResult:
        change_list = list(changes or [])
        inferred_list = list(inferred_suggestions or [])
        self.repo.save_tailored_resume(
            job_id=job.id,
            model_used=model_used,
            status=status,
            base_score=ats_before.score,
            tailored_score=ats_after.score,
            base_kw_matched=len(ats_before.matched_in_cv),
            tailored_kw_matched=len(ats_after.matched_in_cv),
            total_jd_keywords=ats_before.total_jd_keywords,
            base_semantic=ats_before.semantic_raw,
            tailored_semantic=ats_after.semantic_raw,
            page_count=page_count,
            docx_path=str(docx_path) if docx_path is not None else None,
            pdf_path=str(pdf_path) if pdf_path is not None else None,
            changes=change_list,
            inferred_suggestions=[s.model_dump() for s in inferred_list],
        )
        return TailorResult(
            job_id=job.id,
            job_title=job.title,
            company=job.company,
            model_used=model_used,
            status=status,
            base_score=ats_before.score,
            tailored_score=ats_after.score,
            base_kw_matched=len(ats_before.matched_in_cv),
            tailored_kw_matched=len(ats_after.matched_in_cv),
            total_jd_keywords=ats_before.total_jd_keywords,
            base_semantic=ats_before.semantic_raw,
            tailored_semantic=ats_after.semantic_raw,
            page_count=page_count,
            docx_path=docx_path,
            pdf_path=pdf_path,
            changes=change_list,
            inferred_suggestions=inferred_list,
            dropped_skills=list(dropped_skills or []),
            attempts=attempts,
            prose_violations=list(prose_violations or []),
            fallback_used=fallback_used,
            note=note,
        )

    def tailor_for_job(
        self,
        job_id: int,
        force: bool = False,
        model_override: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> TailorResult:
        self.cleanup_expired()

        job = self.repo.get_job(job_id)
        if job is None:
            raise ValueError(f"Job #{job_id} not found in database.")

        bank_path = self.config.resolved_resume_bank_path()
        template_path = self.config.resolved_resume_template_path()
        tailor = self._get_tailor()
        if hasattr(tailor, "health_check") and not tailor.health_check():
            raise OllamaUnavailableError(
                "Ollama is offline on your laptop. Start Ollama and retry."
            )

        bank = self._get_bank()
        scorer = self._get_scorer(bank)
        model_used = model_override or self.config.settings.tailor.ollama_model

        try:
            return self._tailor_with_scorer(
                job=job,
                bank=bank,
                bank_path=bank_path,
                template_path=template_path,
                scorer=scorer,
                tailor=tailor,
                force=force,
                model_override=model_override,
                model_used=model_used,
                on_progress=on_progress,
            )
        finally:
            scorer.release_memory()

    def _tailor_with_scorer(
        self,
        *,
        job,
        bank: ResumeBank,
        bank_path: Path,
        template_path: Path,
        scorer: HybridATSScorer,
        tailor: OllamaResumeTailor,
        force: bool,
        model_override: str | None,
        model_used: str,
        on_progress: Callable[[str], None] | None = None,
    ) -> TailorResult:
        def _emit(step: str) -> None:
            if on_progress is not None:
                on_progress(step)

        _emit("[1/4] Scoring base CV against job description...")
        cache_path = self.config.resolved_resumes_dir() / ".base_cache.json"
        base_text = scorer.get_or_build_base_cv_text(template_path, bank_path, cache_path)
        ats_before = scorer.score_cv_against_job(base_text, job)

        if (
            not force
            and ats_before.score >= self.config.settings.tailor.skip_threshold
            and not ats_before.missing_but_in_bank
        ):
            return self._record_and_build_result(
                job=job,
                model_used=model_used,
                status="skipped_already_strong",
                ats_before=ats_before,
                ats_after=ats_before,
                page_count=1,
                attempts=0,
                note="Base CV is already a strong match with zero missing bank skills.",
            )

        locked_text = extract_locked_template_text(template_path)
        docx_path, pdf_path = self._build_output_paths(job.id, job.company, job.title)

        retry_feedback = ""
        final_plan: TailorPlan | None = None
        ats_after = ats_before
        tailored_text = ""
        pages = 0
        dropped_skills: list[str] = []
        attempts_used = 0
        prose_violations: list[str] = []
        fallback_used = False

        for attempt in range(2):
            attempts_used = attempt + 1
            if attempt == 0:
                _emit(f"[2/4] Generating tailored plan with {model_used}...")
            else:
                _emit(f"[2/4] Refining plan with {model_used} (retry)...")
            try:
                raw_plan = (
                    tailor.generate_plan(
                        job=job,
                        bank=bank,
                        ats_before=ats_before,
                        locked_text=locked_text,
                        retry_feedback=retry_feedback,
                        model_override=model_override,
                    )
                    if model_override
                    else tailor.generate_plan(
                        job=job,
                        bank=bank,
                        ats_before=ats_before,
                        locked_text=locked_text,
                        retry_feedback=retry_feedback,
                    )
                )
            except OllamaParseError as exc:
                if attempt == 0:
                    logger.warning(
                        "TailorPlan JSON parse failed on attempt 1 for job %s: %s",
                        job.id,
                        exc,
                    )
                    retry_feedback = (
                        "Previous output was invalid or truncated JSON. Return ONLY valid, "
                        "concise JSON strictly matching the required schema."
                    )
                    continue
                raise

            clean_plan, report = validate_and_sanitize_plan(
                raw_plan,
                bank,
                locked_text,
                fallback_on_violation=(attempt == 1),
            )
            dropped_skills = list(report.dropped_skills)
            prose_violations = list(report.prose_violations)
            fallback_used = report.fallback_used
            _emit("[3/4] Rendering .docx and exporting 1-page PDF...")
            tailored_text, pages = self._render_pdf(
                clean_plan,
                bank,
                template_path,
                docx_path,
                pdf_path,
            )
            _emit("[4/4] Verifying 1-page fit and final ATS match...")
            ats_after = scorer.score_cv_against_job(tailored_text, job)
            final_plan = clean_plan

            if attempt == 0:
                reasons: list[str] = []
                if report.has_prose_violations:
                    reasons.append("Prose violations: " + "; ".join(report.prose_violations[:4]))
                if pages > 1:
                    reasons.append(
                        f"Rendered to {pages} pages; shorten summary and keep <= 6 total bullets "
                        "to fit strictly on 1 page."
                    )
                if ats_after.missing_but_in_bank and ats_after.score <= ats_before.score:
                    reasons.append(
                        "Missed verified bank skills requested by JD: "
                        + ", ".join(ats_after.missing_but_in_bank[:6])
                    )
                if not force and ats_after.score < ats_before.score:
                    reasons.append(
                        f"Tailored ATS score ({ats_after.score}%) regressed below base CV "
                        f"({ats_before.score}%); align summary and bullets more closely with "
                        "JD terminology."
                    )
                if reasons:
                    retry_feedback = "\n".join(reasons)
                    continue
            break

        assert final_plan is not None
        trim_attempts = 0
        trimmed = False
        while pages > 1 and trim_attempts < 4:
            next_plan = _trim_plan_for_one_page(final_plan, bank)
            if next_plan == final_plan:
                break
            final_plan = next_plan
            tailored_text, pages = self._render_pdf(
                final_plan,
                bank,
                template_path,
                docx_path,
                pdf_path,
            )
            trimmed = True
            trim_attempts += 1
        if trimmed:
            ats_after = scorer.score_cv_against_job(tailored_text, job)

        if pages > 1:
            docx_path.unlink(missing_ok=True)
            pdf_path.unlink(missing_ok=True)
            return self._record_and_build_result(
                job=job,
                model_used=model_used,
                status="failed_page_overflow",
                ats_before=ats_before,
                ats_after=ats_after,
                page_count=pages,
                changes=final_plan.changes_summary,
                inferred_suggestions=final_plan.suggested_inferred_skills,
                dropped_skills=dropped_skills,
                attempts=attempts_used,
                prose_violations=prose_violations,
                fallback_used=fallback_used,
                note=f"Generated CV spilled onto {pages} pages even after trimming.",
            )

        if not force and ats_after.score < ats_before.score:
            docx_path.unlink(missing_ok=True)
            pdf_path.unlink(missing_ok=True)
            return self._record_and_build_result(
                job=job,
                model_used=model_used,
                status="skipped_no_improvement",
                ats_before=ats_before,
                ats_after=ats_after,
                page_count=pages,
                changes=final_plan.changes_summary,
                inferred_suggestions=final_plan.suggested_inferred_skills,
                dropped_skills=dropped_skills,
                attempts=attempts_used,
                prose_violations=prose_violations,
                fallback_used=fallback_used,
                note="Base CV scored higher than tailored draft; kept base CV.",
            )

        return self._record_and_build_result(
            job=job,
            model_used=model_used,
            status="generated",
            ats_before=ats_before,
            ats_after=ats_after,
            page_count=pages,
            docx_path=docx_path,
            pdf_path=pdf_path,
            changes=final_plan.changes_summary,
            inferred_suggestions=final_plan.suggested_inferred_skills,
            dropped_skills=dropped_skills,
            attempts=attempts_used,
            prose_violations=prose_violations,
            fallback_used=fallback_used,
        )
