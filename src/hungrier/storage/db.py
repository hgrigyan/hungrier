from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hungrier.models import (
    DIRECT_ATS_SOURCES,
    MIN_DESCRIPTION_CHARS,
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
    parse_fail_count INTEGER NOT NULL DEFAULT 0,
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
CREATE INDEX IF NOT EXISTS idx_jobs_url ON jobs(url);
CREATE INDEX IF NOT EXISTS idx_jobs_tier ON jobs(tier);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(user_status);
CREATE INDEX IF NOT EXISTS idx_jobs_scored_at ON jobs(scored_at);

CREATE TABLE IF NOT EXISTS app_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tailored_resumes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    model_used TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    base_score INTEGER NOT NULL,
    tailored_score INTEGER NOT NULL,
    base_kw_matched INTEGER NOT NULL DEFAULT 0,
    tailored_kw_matched INTEGER NOT NULL DEFAULT 0,
    total_jd_keywords INTEGER NOT NULL DEFAULT 0,
    base_semantic REAL NOT NULL DEFAULT 0.0,
    tailored_semantic REAL NOT NULL DEFAULT 0.0,
    page_count INTEGER NOT NULL DEFAULT 0,
    docx_path TEXT,
    pdf_path TEXT,
    changes_json TEXT NOT NULL DEFAULT '[]',
    inferred_suggestions_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tailored_resumes_job_id ON tailored_resumes(job_id);

CREATE TABLE IF NOT EXISTS telegram_messages (
    message_id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""

_UNSET: Any = object()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = without_marks.lower().strip()
    return re.sub(r"[^a-z0-9\u0400-\u04ff\u0530-\u058f]+", " ", lowered).strip()


def _location_bucket(location: str, workplace_type: str | None) -> str:
    norm_loc = _normalize_text(location)
    if (workplace_type or "").lower() == "remote" or "remote" in norm_loc:
        return "remote"
    first_part = _normalize_text(location.split(",")[0].split(";")[0]) if location else ""
    return first_part or "unspecified"


def normalize_dedup_key(
    company: str, title: str, location: str = "", workplace_type: str | None = None
) -> str:
    return (
        f"{_normalize_text(company)}::{_normalize_text(title)}"
        f"::{_location_bucket(location, workplace_type)}"
    )


class JobRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(SCHEMA_SQL)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "parse_fail_count" not in columns:
                conn.execute(
                    "ALTER TABLE jobs ADD COLUMN parse_fail_count INTEGER NOT NULL DEFAULT 0"
                )

    def _row_to_record(self, row: sqlite3.Row) -> JobRecord:
        assessment = (
            LLMJobAssessment.model_validate_json(row["assessment_json"])
            if row["assessment_json"]
            else None
        )
        raw_meta: dict[str, Any] = {}
        if row["raw_metadata_json"]:
            try:
                parsed = json.loads(row["raw_metadata_json"])
                if isinstance(parsed, dict):
                    raw_meta = parsed
            except json.JSONDecodeError:
                raw_meta = {}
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
            raw_metadata=raw_meta,
            first_seen_at=row["first_seen_at"],
            stage0_passed=None if row["stage0_passed"] is None else bool(row["stage0_passed"]),
            stage0_reason=row["stage0_reason"],
            embedding_pos_sim=row["embedding_pos_sim"],
            embedding_neg_sim=row["embedding_neg_sim"],
            embedding_margin=row["embedding_margin"],
            embedding_passed=(
                None if row["embedding_passed"] is None else bool(row["embedding_passed"])
            ),
            parse_fail_count=int(row["parse_fail_count"] or 0),
            score=row["score"],
            tier=JobTier(row["tier"]) if row["tier"] else None,
            guardrail_override=row["guardrail_override"],
            assessment=assessment,
            scored_at=row["scored_at"],
            notified_instant_at=row["notified_instant_at"],
            user_status=JobStatus(row["user_status"]),
            feedback_note=row["feedback_note"],
        )

    def _upsert_job_conn(self, conn: sqlite3.Connection, job: RawJob) -> tuple[int, bool]:
        dedup_key = job.dedup_key or normalize_dedup_key(
            job.company,
            job.title,
            job.location,
            job.workplace_type,
        )
        posted_iso = job.posted_at.isoformat() if job.posted_at else None
        meta_json = json.dumps(job.raw_metadata, default=str)

        exact = conn.execute(
            "SELECT id, source, external_id, apply_url, description, stage0_reason, "
            "location, workplace_type, posted_at, raw_metadata_json FROM jobs "
            "WHERE source = ? AND external_id = ? LIMIT 1",
            (job.source, job.external_id),
        ).fetchone()

        existing = exact
        if existing is None and job.url.strip():
            existing = conn.execute(
                "SELECT id, source, external_id, apply_url, description, stage0_reason, "
                "location, workplace_type, posted_at, raw_metadata_json FROM jobs "
                "WHERE url = ? ORDER BY id ASC LIMIT 1",
                (job.url,),
            ).fetchone()

        if existing is None:
            existing = conn.execute(
                "SELECT id, source, external_id, apply_url, description, stage0_reason, "
                "location, workplace_type, posted_at, raw_metadata_json FROM jobs "
                "WHERE dedup_key = ? ORDER BY id ASC LIMIT 1",
                (dedup_key,),
            ).fetchone()

        if existing is not None:
            job_id = int(existing["id"])
            should_upgrade_apply = (
                job.source in DIRECT_ATS_SOURCES and existing["source"] not in DIRECT_ATS_SOURCES
            )
            better_description = (
                job.description
                if len(job.description) > len(existing["description"])
                else existing["description"]
            )
            should_reset_stage0 = (
                existing["stage0_reason"] == "description_too_short"
                and len(better_description.strip()) >= MIN_DESCRIPTION_CHARS
            )

            if should_upgrade_apply:
                conflict = conn.execute(
                    "SELECT id FROM jobs WHERE source = ? AND external_id = ? AND id != ?",
                    (job.source, job.external_id, job_id),
                ).fetchone()
                new_source = existing["source"] if conflict else job.source
                new_ext_id = existing["external_id"] if conflict else job.external_id
                conn.execute(
                    """
                    UPDATE jobs
                    SET source = ?, external_id = ?, url = ?, apply_url = ?,
                        location = COALESCE(NULLIF(?, ''), location),
                        workplace_type = COALESCE(?, workplace_type),
                        posted_at = COALESCE(?, posted_at),
                        raw_metadata_json = ?,
                        description = ?,
                        stage0_passed = CASE WHEN ? THEN NULL ELSE stage0_passed END,
                        stage0_reason = CASE WHEN ? THEN NULL ELSE stage0_reason END
                    WHERE id = ?
                    """,
                    (
                        new_source,
                        new_ext_id,
                        job.url or existing["apply_url"],
                        job.apply_url,
                        job.location,
                        job.workplace_type,
                        posted_iso,
                        meta_json if job.raw_metadata else existing["raw_metadata_json"],
                        better_description,
                        int(should_reset_stage0),
                        int(should_reset_stage0),
                        job_id,
                    ),
                )
            elif len(job.description) > len(existing["description"]) or should_reset_stage0:
                conn.execute(
                    """
                    UPDATE jobs
                    SET description = ?,
                        stage0_passed = CASE WHEN ? THEN NULL ELSE stage0_passed END,
                        stage0_reason = CASE WHEN ? THEN NULL ELSE stage0_reason END
                    WHERE id = ?
                    """,
                    (
                        better_description,
                        int(should_reset_stage0),
                        int(should_reset_stage0),
                        job_id,
                    ),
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
                meta_json,
                _utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid), True

    def upsert_job(self, job: RawJob) -> tuple[int, bool]:
        with self._connect() as conn:
            return self._upsert_job_conn(conn, job)

    def upsert_jobs(self, jobs: Sequence[RawJob]) -> list[tuple[int, bool]]:
        if not jobs:
            return []
        with self._connect() as conn:
            return [self._upsert_job_conn(conn, job) for job in jobs]

    def get_job(self, job_id: int) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def count_total_jobs(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs").fetchone()
        return int(row["cnt"]) if row else 0

    def get_status_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_status, COUNT(*) AS cnt FROM jobs GROUP BY user_status"
            ).fetchall()
        return {str(row["user_status"]): int(row["cnt"]) for row in rows}

    def list_feedback_examples(
        self,
        limit_denied: int = 30,
        limit_applied: int = 20,
    ) -> list[JobRecord]:
        with self._connect() as conn:
            denied_rows = conn.execute(
                "SELECT * FROM jobs WHERE user_status = ? ORDER BY id DESC LIMIT ?",
                (JobStatus.BAD_MATCH.value, limit_denied),
            ).fetchall()
            applied_rows = conn.execute(
                "SELECT * FROM jobs WHERE user_status = ? ORDER BY id DESC LIMIT ?",
                (JobStatus.APPLIED.value, limit_applied),
            ).fetchall()
        return [self._row_to_record(row) for row in [*denied_rows, *applied_rows]]

    def list_external_ids(self, source: str) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT external_id FROM jobs WHERE source = ?",
                (source,),
            ).fetchall()
        return {str(row["external_id"]) for row in rows}

    def list_pending_stage0(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE stage0_passed IS NULL ORDER BY id ASC"
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count_pending_stage0(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE stage0_passed IS NULL"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_pending_scoring(self, max_parse_failures: int = 2) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE stage0_passed = 1
                  AND (embedding_passed IS NULL OR embedding_passed = 1)
                  AND tier IS NULL
                  AND parse_fail_count < ?
                ORDER BY id ASC
                """,
                (max_parse_failures,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def increment_parse_failure(self, job_id: int) -> int:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET parse_fail_count = parse_fail_count + 1 WHERE id = ?",
                (job_id,),
            )
            row = conn.execute(
                "SELECT parse_fail_count FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return int(row["parse_fail_count"]) if row else 0

    def save_stage0(self, job_id: int, result: Stage0Result) -> None:
        self.save_stage0_batch([(job_id, result)])

    def save_stage0_batch(self, items: Sequence[tuple[int, Stage0Result]]) -> None:
        if not items:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE jobs SET stage0_passed = ?, stage0_reason = ? WHERE id = ?",
                [(int(result.passed), result.reason, job_id) for job_id, result in items],
            )

    def save_embedding(self, job_id: int, result: EmbeddingResult) -> None:
        self.save_embeddings_batch([(job_id, result)])

    def save_embeddings_batch(self, items: Sequence[tuple[int, EmbeddingResult]]) -> None:
        if not items:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                UPDATE jobs
                SET embedding_pos_sim = ?, embedding_neg_sim = ?,
                    embedding_margin = ?, embedding_passed = ?
                WHERE id = ?
                """,
                [
                    (
                        result.max_pos_sim,
                        result.max_neg_sim,
                        result.margin,
                        int(result.passed),
                        job_id,
                    )
                    for job_id, result in items
                ],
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
        feedback_note: str | None = _UNSET,
    ) -> JobRecord | None:
        with self._connect() as conn:
            if feedback_note is _UNSET or feedback_note is None:
                cursor = conn.execute(
                    "UPDATE jobs SET user_status = ? WHERE id = ?",
                    (status.value, job_id),
                )
            else:
                cursor = conn.execute(
                    "UPDATE jobs SET user_status = ?, feedback_note = ? WHERE id = ?",
                    (status.value, feedback_note, job_id),
                )
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_record(row) if row else None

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

    def pause_for_current_boot(self, boot_id: str) -> None:
        self.set_state("paused_boot_id", boot_id.strip())

    def resume_scanner(self) -> None:
        self.set_state("paused_boot_id", "")

    def is_scanner_paused(self, current_boot_id: str) -> bool:
        stored = (self.get_state("paused_boot_id") or "").strip()
        if not stored:
            return False
        if stored == current_boot_id.strip():
            return True
        self.set_state("paused_boot_id", "")
        return False

    def count_pending_scoring(self, max_parse_failures: int = 2) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM jobs
                WHERE stage0_passed = 1
                  AND (embedding_passed IS NULL OR embedding_passed = 1)
                  AND tier IS NULL
                  AND parse_fail_count < ?
                """,
                (max_parse_failures,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def query_jobs(
        self,
        tier: str | None = None,
        tiers: Sequence[str] | None = None,
        status: str | None = None,
        source: str | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> list[JobRecord]:
        clauses: list[str] = []
        params: list[object] = []

        if tiers is not None:
            if not tiers:
                return []
            placeholders = ",".join("?" for _ in tiers)
            clauses.append(f"tier IN ({placeholders})")
            params.extend(tiers)
        elif tier:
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

    def record_telegram_message(self, message_id: int, job_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telegram_messages (message_id, job_id, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    job_id = excluded.job_id,
                    created_at = excluded.created_at
                """,
                (message_id, job_id, _utc_now_iso()),
            )

    def get_job_id_for_telegram_message(self, message_id: int) -> int | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT job_id FROM telegram_messages WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return int(row["job_id"]) if row else None

    def save_tailored_resume(
        self,
        *,
        job_id: int,
        model_used: str,
        status: str,
        base_score: int,
        tailored_score: int,
        base_kw_matched: int,
        tailored_kw_matched: int,
        total_jd_keywords: int,
        base_semantic: float,
        tailored_semantic: float,
        page_count: int,
        docx_path: str | None,
        pdf_path: str | None,
        changes: list[str],
        inferred_suggestions: list[dict[str, str]],
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tailored_resumes (
                    job_id, model_used, status, base_score, tailored_score,
                    base_kw_matched, tailored_kw_matched, total_jd_keywords,
                    base_semantic, tailored_semantic, page_count,
                    docx_path, pdf_path, changes_json, inferred_suggestions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    model_used,
                    status,
                    base_score,
                    tailored_score,
                    base_kw_matched,
                    tailored_kw_matched,
                    total_jd_keywords,
                    base_semantic,
                    tailored_semantic,
                    page_count,
                    docx_path,
                    pdf_path,
                    json.dumps(changes, ensure_ascii=False),
                    json.dumps(inferred_suggestions, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def get_latest_tailored_resume(self, job_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tailored_resumes WHERE job_id = ? ORDER BY id DESC LIMIT 1",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "job_id": int(row["job_id"]),
            "model_used": row["model_used"],
            "status": row["status"],
            "base_score": int(row["base_score"]),
            "tailored_score": int(row["tailored_score"]),
            "base_kw_matched": int(row["base_kw_matched"]),
            "tailored_kw_matched": int(row["tailored_kw_matched"]),
            "total_jd_keywords": int(row["total_jd_keywords"]),
            "base_semantic": float(row["base_semantic"]),
            "tailored_semantic": float(row["tailored_semantic"]),
            "page_count": int(row["page_count"]),
            "docx_path": row["docx_path"],
            "pdf_path": row["pdf_path"],
            "changes": json.loads(row["changes_json"]),
            "inferred_suggestions": json.loads(row["inferred_suggestions_json"]),
            "created_at": row["created_at"],
        }

    def mark_expired_resumes(self, expired_paths: list[Path]) -> int:
        if not expired_paths:
            return 0
        normalized = {os.path.normcase(str(p.resolve())) for p in expired_paths} | {
            os.path.normcase(str(p)) for p in expired_paths
        }
        updated = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, docx_path, pdf_path FROM tailored_resumes "
                "WHERE status = 'generated' AND (pdf_path IS NOT NULL OR docx_path IS NOT NULL)"
            ).fetchall()
            for row in rows:
                pdf_str = row["pdf_path"]
                docx_str = row["docx_path"]
                pdf_hit = pdf_str and (
                    os.path.normcase(pdf_str) in normalized
                    or os.path.normcase(str(Path(pdf_str).resolve())) in normalized
                )
                docx_hit = docx_str and (
                    os.path.normcase(docx_str) in normalized
                    or os.path.normcase(str(Path(docx_str).resolve())) in normalized
                )
                if pdf_hit or docx_hit:
                    conn.execute(
                        "UPDATE tailored_resumes "
                        "SET status = 'expired', docx_path = NULL, pdf_path = NULL "
                        "WHERE id = ?",
                        (int(row["id"]),),
                    )
                    updated += 1
        return updated
