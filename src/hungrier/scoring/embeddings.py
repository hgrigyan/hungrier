from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from hungrier.config import ProfileConfig, ScoringSettings
from hungrier.models import EmbeddingResult, JobRecord


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _max_cosine_sim(job_vec: np.ndarray, anchor_vecs: np.ndarray) -> float:
    job_norm = max(float(np.linalg.norm(job_vec)), 1e-12)
    anchor_norms = np.maximum(np.linalg.norm(anchor_vecs, axis=1), 1e-12)
    sims = anchor_vecs @ job_vec / (anchor_norms * job_norm)
    return float(np.max(sims))


def compute_anchor_scores(
    job_vec: np.ndarray,
    pos_vecs: np.ndarray,
    neg_vecs: np.ndarray,
) -> tuple[float, float, float]:
    max_pos = _max_cosine_sim(job_vec, pos_vecs)
    max_neg = _max_cosine_sim(job_vec, neg_vecs)
    margin = max_pos - max_neg
    return max_pos, max_neg, margin


def passes_embedding_gate(
    max_pos_sim: float,
    margin: float,
    min_pos_sim: float,
    min_margin: float,
) -> bool:
    return max_pos_sim >= min_pos_sim and margin >= min_margin


def build_job_embedding_text(job: JobRecord, max_chars: int = 4000) -> str:
    raw = job.description.strip()
    if len(raw) <= max_chars:
        body = raw
    else:
        head_len = int(max_chars * 0.375)
        tail_len = max(0, max_chars - head_len)
        body = f"{raw[:head_len]}\n...\n{raw[-tail_len:]}" if tail_len else raw[:max_chars]
    return f"{job.title} at {job.company} ({job.location})\n{body}"


class _SentenceTransformerEncoder:
    def __init__(self, model_name: str, device: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def close(self) -> None:
        del self._model


class EmbeddingScorer:
    def __init__(
        self,
        profile: ProfileConfig,
        settings: ScoringSettings,
        encoder: TextEncoder | None = None,
    ) -> None:
        self.profile = profile
        self.settings = settings
        self._encoder = encoder
        self._owns_encoder = encoder is None
        self._pos_vecs: np.ndarray | None = None
        self._neg_vecs: np.ndarray | None = None

    def _get_encoder(self) -> TextEncoder:
        if self._encoder is None:
            self._encoder = _SentenceTransformerEncoder(
                model_name=self.settings.embedding_model,
                device=self.settings.embedding_device,
            )
            self._owns_encoder = True
        return self._encoder

    def _ensure_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        if self._pos_vecs is None or self._neg_vecs is None:
            encoder = self._get_encoder()
            self._pos_vecs = np.asarray(
                encoder.encode(self.profile.anchors.positive), dtype=np.float32
            )
            self._neg_vecs = np.asarray(
                encoder.encode(self.profile.anchors.negative), dtype=np.float32
            )
        return self._pos_vecs, self._neg_vecs

    def score_jobs(self, jobs: list[JobRecord]) -> list[tuple[int, EmbeddingResult]]:
        if not jobs:
            return []
        pos_vecs, neg_vecs = self._ensure_anchors()
        encoder = self._get_encoder()
        texts = [build_job_embedding_text(job) for job in jobs]
        job_vecs = np.asarray(encoder.encode(texts), dtype=np.float32)

        results: list[tuple[int, EmbeddingResult]] = []
        for job, job_vec in zip(jobs, job_vecs, strict=True):
            max_pos, max_neg, margin = compute_anchor_scores(job_vec, pos_vecs, neg_vecs)
            passed = passes_embedding_gate(
                max_pos_sim=max_pos,
                margin=margin,
                min_pos_sim=self.settings.embedding_min_pos_sim,
                min_margin=self.settings.embedding_min_margin,
            )
            results.append(
                (
                    job.id,
                    EmbeddingResult(
                        max_pos_sim=max_pos,
                        max_neg_sim=max_neg,
                        margin=margin,
                        passed=passed,
                    ),
                )
            )
        return results

    def release_memory(self) -> None:
        if self._owns_encoder and isinstance(self._encoder, _SentenceTransformerEncoder):
            self._encoder.close()
            self._encoder = None
        self._pos_vecs = None
        self._neg_vecs = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
