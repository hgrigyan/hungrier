from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from hungrier.config import ProfileConfig, ScoringSettings
from hungrier.models import JobTier, RunSummary
from hungrier.runtime.power import is_on_ac_power
from hungrier.scoring.embeddings import EmbeddingScorer
from hungrier.scoring.feedback import select_relevant_feedback
from hungrier.scoring.llm_judge import OllamaJudge, OllamaParseError, OllamaUnavailableError
from hungrier.scoring.stage0 import evaluate_stage0
from hungrier.storage.db import JobRepository

logger = logging.getLogger(__name__)


class ScoringPipeline:
    def __init__(
        self,
        repo: JobRepository,
        profile: ProfileConfig,
        settings: ScoringSettings,
        embedder: Any | None = None,
        judge: Any | None = None,
        power_fn: Callable[[], bool] = is_on_ac_power,
    ) -> None:
        self.repo = repo
        self.profile = profile
        self.settings = settings
        self._embedder = embedder
        self._judge = judge
        self._power_fn = power_fn

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = EmbeddingScorer(self.profile, self.settings)
        return self._embedder

    def _get_judge(self) -> Any:
        if self._judge is None:
            self._judge = OllamaJudge(self.profile, self.settings)
        return self._judge

    def run(self, force_llm: bool = False, stage1_only: bool = False) -> RunSummary:
        summary = RunSummary()

        for job in self.repo.list_pending_stage0():
            result = evaluate_stage0(job, self.profile.preferences)
            self.repo.save_stage0(job.id, result)
            if result.passed:
                summary.stage0_passed += 1
            else:
                summary.stage0_rejected += 1

        if not force_llm and not self._power_fn():
            summary.deferred_on_battery = True
            return summary

        pending_all = self.repo.list_pending_scoring()
        llm_candidates = [job for job in pending_all if job.embedding_passed is True]
        need_embeddings = [job for job in pending_all if job.embedding_passed is None]
        if need_embeddings:
            embedder = self._get_embedder()
            scored = embedder.score_jobs(need_embeddings)
            embedder.release_memory()
            by_id = {job.id: job for job in need_embeddings}
            for job_id, emb_result in scored:
                self.repo.save_embedding(job_id, emb_result)
                if emb_result.passed:
                    summary.stage1_passed += 1
                    llm_candidates.append(by_id[job_id])
                else:
                    summary.stage1_rejected += 1

        if stage1_only or not llm_candidates:
            return summary

        judge = self._get_judge()
        feedback_pool = self.repo.list_feedback_examples()
        for job in llm_candidates:
            try:
                relevant = select_relevant_feedback(job, feedback_pool)
                if relevant:
                    evaluation = judge.evaluate(job, feedback_examples=relevant)
                else:
                    evaluation = judge.evaluate(job)
            except OllamaUnavailableError as exc:
                logger.warning("Stopping Stage 2 early: %s", exc)
                summary.ollama_unavailable = True
                break
            except OllamaParseError as exc:
                attempts = self.repo.increment_parse_failure(job.id)
                logger.warning(
                    "Skipping malformed LLM response for job %s (attempt %s): %s",
                    job.id,
                    attempts,
                    exc,
                )
                continue

            self.repo.save_evaluation(job.id, evaluation)
            summary.stage2_scored += 1
            if evaluation.tier == JobTier.STRONG_FIT:
                summary.strong_fits += 1
            elif evaluation.tier == JobTier.WORTH_A_SHOT:
                summary.worth_a_shot += 1
            elif evaluation.tier == JobTier.BORDERLINE:
                summary.borderline += 1
            else:
                summary.rejected += 1

        return summary
