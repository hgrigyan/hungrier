from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from hungrier.models import (
    DIRECT_ATS_SOURCES,
    EmbeddingResult,
    JobEvaluation,
    JobRecord,
    JobStatus,
    JobTier,
    LLMJobAssessment,
    RawJob,
    Stage0Result,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    dedup_key TEXT NOT NULL,
    url TEXT NOT NULL,
    apply_url TEXT NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    workplace_type TEXT,
    description TEXT NOT NULL DEFAULT '',
    posted_at TEXT,
    raw_metadata_json TEXT NOT NULL DEFAULT '{}',
    first_seen_at TEXT NOT NULL,
    stage0_passed INTEGER,
    stage0_reason TEXT,
    embedding_pos_sim REAL,
    embedding_neg_sim REAL,
    embedding_margin REAL,
    embedding_passed INTEGER,
    score INTEGER,
    tier TEXT,
    guardrail_override TEXT,
    assessment_json TEXT,
    scored_at TEXT,
    notified_instant_at TEXT,
    user_status TEXT NOT NULL DEFAULT 'new',
    feedback_note TEXT,
    UNIQUE(source, external_id)
);

CREATE INDEX IF NOT EXISTS idx_jobs_dedup_key ON jobs(dedup_key);
CREATE INDEX IF NOT EXISTS idx_jobs_tier ON jobs(tier);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(user_status);
CREATE INDEX IF NOT EXISTS idx_jobs_scored_at ON jobs(scored_at);

CREATE TABLE IF NOT EXISTS app_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    summary_json TEXT
);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def normalize_dedup_key(company: str, title: str) -> str:
    def clean(value: str) -> str:
        lowered = value.lower().strip()
        return re.sub(r"[^a-z0-9\u0400-\u04ff\u0530-\u058f]+", " ", lowered).strip()

    return f"{clean(company)}::{clean(title)}"


class JobRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _row_to_record(self, row: sqlite3.Row) -> JobRecord:
        assessment = (
            LLMJobAssessment.model_validate_json(row["assessment_json"])
            if row["assessment_json"]
            else None
        )
        return JobRecord(
            id=row["id"],
            source=row["source"],
            external_id=row["external_id"],
            dedup_key=row["dedup_key"],
            url=row["url"],
            apply_url=row["apply_url"],
            title=row["title"],
            company=row["company"],
            location=row["location"],
            workplace_type=row["workplace_type"],
            description=row["description"],
            posted_at=row["posted_at"],
            first_seen_at=row["first_seen_at"],
            stage0_passed=None if row["stage0_passed"] is None else bool(row["stage0_passed"]),
            stage0_reason=row["stage0_reason"],
            embedding_pos_sim=row["embedding_pos_sim"],
            embedding_neg_sim=row["embedding_neg_sim"],
            embedding_margin=row["embedding_margin"],
            embedding_passed=(
                None if row["embedding_passed"] is None else bool(row["embedding_passed"])
            ),
            score=row["score"],
            tier=JobTier(row["tier"]) if row["tier"] else None,
            guardrail_override=row["guardrail_override"],
            assessment=assessment,
            scored_at=row["scored_at"],
            notified_instant_at=row["notified_instant_at"],
            user_status=JobStatus(row["user_status"]),
            feedback_note=row["feedback_note"],
        )

    def upsert_job(self, job: RawJob) -> tuple[int, bool]:
        dedup_key = job.dedup_key or normalize_dedup_key(job.company, job.title)
        posted_iso = job.posted_at.isoformat() if job.posted_at else None

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, source, apply_url, description FROM jobs "
                "WHERE (source = ? AND external_id = ?) OR url = ? OR dedup_key = ? "
                "ORDER BY id ASC LIMIT 1",
                (job.source, job.external_id, job.url, dedup_key),
            ).fetchone()

            if existing is not None:
                job_id = int(existing["id"])
                should_upgrade_apply = (
                    job.source in DIRECT_ATS_SOURCES
                    and existing["source"] not in DIRECT_ATS_SOURCES
                )
                better_description = (
                    job.description
                    if len(job.description) > len(existing["description"])
                    else existing["description"]
                )
                if should_upgrade_apply:
                    conn.execute(
                        "UPDATE jobs SET source = ?, external_id = ?, url = ?, apply_url = ?, "
                        "description = ? WHERE id = ?",
                        (
                            job.source,
                            job.external_id,
                            job.url,
                            job.apply_url,
                            better_description,
                            job_id,
                        ),
                    )
                elif len(job.description) > len(existing["description"]):
                    conn.execute(
                        "UPDATE jobs SET description = ? WHERE id = ?",
                        (better_description, job_id),
                    )
                return job_id, False

            cursor = conn.execute(
                """
                INSERT INTO jobs (
                    source, external_id, dedup_key, url, apply_url, title, company,
                    location, workplace_type, description, posted_at, raw_metadata_json,
                    first_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.source,
                    job.external_id,
                    dedup_key,
                    job.url,
                    job.apply_url,
                    job.title,
                    job.company,
                    job.location,
                    job.workplace_type,
                    job.description,
                    posted_iso,
                    json.dumps(job.raw_metadata, default=str),
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid), True

    def get_job(self, job_id: int) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def list_pending_stage0(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE stage0_passed IS NULL ORDER BY id ASC"
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_pending_scoring(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE stage0_passed = 1
                  AND (embedding_passed IS NULL OR embedding_passed = 1)
                  AND tier IS NULL
                ORDER BY id ASC
                """
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def save_stage0(self, job_id: int, result: Stage0Result) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET stage0_passed = ?, stage0_reason = ? WHERE id = ?",
                (int(result.passed), result.reason, job_id),
            )

    def save_embedding(self, job_id: int, result: EmbeddingResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET embedding_pos_sim = ?, embedding_neg_sim = ?,
                    embedding_margin = ?, embedding_passed = ?
                WHERE id = ?
                """,
                (
                    result.max_pos_sim,
                    result.max_neg_sim,
                    result.margin,
                    int(result.passed),
                    job_id,
                ),
            )

    def save_evaluation(self, job_id: int, evaluation: JobEvaluation) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET score = ?, tier = ?, guardrail_override = ?,
                    assessment_json = ?, scored_at = ?
                WHERE id = ?
                """,
                (
                    evaluation.score,
                    evaluation.tier.value,
                    evaluation.guardrail_override,
                    evaluation.assessment.model_dump_json(),
                    _utc_now_iso(),
                    job_id,
                ),
            )

    def list_unnotified_strong_fits(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE tier = ?
                  AND notified_instant_at IS NULL
                  AND user_status NOT IN (?, ?, ?)
                ORDER BY score DESC, id DESC
                """,
                (
                    JobTier.STRONG_FIT.value,
                    JobStatus.APPLIED.value,
                    JobStatus.SKIPPED.value,
                    JobStatus.BAD_MATCH.value,
                ),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def mark_instant_notified(self, job_ids: list[int]) -> None:
        if not job_ids:
            return
        now = _utc_now_iso()
        placeholders = ",".join("?" for _ in job_ids)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE jobs SET notified_instant_at = ? WHERE id IN ({placeholders})",
                [now, *job_ids],
            )

    def list_digest_candidates(self, since_iso: str | None) -> list[JobRecord]:
        params: list[object] = [
            JobTier.STRONG_FIT.value,
            JobTier.WORTH_A_SHOT.value,
            JobStatus.APPLIED.value,
            JobStatus.SKIPPED.value,
            JobStatus.BAD_MATCH.value,
        ]
        since_clause = ""
        if since_iso:
            since_clause = "AND scored_at > ?"
            params.append(since_iso)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE tier IN (?, ?)
                  AND notified_instant_at IS NULL
                  AND user_status NOT IN (?, ?, ?)
                  {since_clause}
                ORDER BY score DESC, id DESC
                """,
                params,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_report_jobs_since(self, since_iso: str | None) -> list[JobRecord]:
        params: list[object] = [
            JobTier.STRONG_FIT.value,
            JobTier.WORTH_A_SHOT.value,
            JobTier.BORDERLINE.value,
        ]
        since_clause = ""
        if since_iso:
            since_clause = "AND scored_at > ?"
            params.append(since_iso)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE tier IN (?, ?, ?)
                  {since_clause}
                ORDER BY score DESC, id DESC
                """,
                params,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def update_user_status(
        self,
        job_id: int,
        status: JobStatus,
        feedback_note: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET user_status = ?, feedback_note = COALESCE(?, feedback_note) "
                "WHERE id = ?",
                (status.value, feedback_note, job_id),
            )

    def get_state(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def set_state(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, _utc_now_iso()),
            )

    def count_pending_scoring(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM jobs
                WHERE stage0_passed = 1
                  AND (embedding_passed IS NULL OR embedding_passed = 1)
                  AND tier IS NULL
                """
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def query_jobs(
        self,
        tier: str | None = None,
        status: str | None = None,
        source: str | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> list[JobRecord]:
        clauses: list[str] = []
        params: list[object] = []

        if tier:
            clauses.append("tier = ?")
            params.append(tier)
        if status:
            clauses.append("user_status = ?")
            params.append(status)
        if source:
            clauses.append("source = ?")
            params.append(source)
        if search:
            clauses.append(
                "(LOWER(title) LIKE ? OR LOWER(company) LIKE ? OR LOWER(location) LIKE ?)"
            )
            pattern = f"%{search.lower()}%"
            params.extend([pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                {where_sql}
                ORDER BY COALESCE(score, -1) DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]
