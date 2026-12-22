from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from hungrier.collectors.ats import fetch_all_ats_boards
from hungrier.collectors.linkedin import LinkedInCollector
from hungrier.config import AppConfig, load_config
from hungrier.models import JobRecord
from hungrier.scoring.embeddings import EmbeddingScorer
from hungrier.scoring.llm_judge import OllamaJudge
from hungrier.scoring.stage0 import evaluate_stage0
from hungrier.storage.db import JobRepository

app = typer.Typer(
    name="hungrier",
    help="Local job finder using semantic embeddings and local Ollama rubric scoring.",
    no_args_is_help=True,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


def collect_jobs(
    config: AppConfig,
    repo: JobRepository,
    include_linkedin: bool = True,
    include_ats: bool = True,
    linkedin_limit: int | None = None,
) -> tuple[int, int]:
    raw_jobs = []
    if include_ats and config.sources.ats_boards:
        raw_jobs.extend(
            asyncio.run(fetch_all_ats_boards(config.sources.ats_boards, config.profile.preferences))
        )
    if include_linkedin and config.sources.linkedin.queries:
        li_collector = LinkedInCollector(
            config=config.sources.linkedin,
            preferences=config.profile.preferences,
            repo=repo,
            default_hours=config.settings.schedule.linkedin_default_hours,
            max_hours=config.settings.schedule.linkedin_max_hours,
            overlap_hours=config.settings.schedule.linkedin_overlap_hours,
        )
        li_jobs, _ = li_collector.collect(limit_override=linkedin_limit)
        raw_jobs.extend(li_jobs)

    new_count = 0
    for job in raw_jobs:
        _, is_new = repo.upsert_job(job)
        if is_new:
            new_count += 1
    return len(raw_jobs), new_count


@app.callback()
def main() -> None:
    pass


@app.command()
def status(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
) -> None:
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()
    all_jobs = repo.query_jobs(limit=10000)
    pending_s0 = len(repo.list_pending_stage0())
    pending_score = repo.count_pending_scoring()
    last_li = repo.get_state("last_linkedin_ok_at") or "never"
    last_digest = repo.get_state("last_digest_date") or "never"
    console.print(
        f"Total jobs: {len(all_jobs)} | Pending Stage 0: {pending_s0} | "
        f"Pending scoring: {pending_score} | Last LinkedIn: {last_li} | Last digest: {last_digest}"
    )


@app.command()
def collect(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    skip_linkedin: Annotated[bool, typer.Option(help="Skip LinkedIn guest search.")] = False,
    skip_ats: Annotated[bool, typer.Option(help="Skip Greenhouse/Lever/Ashby boards.")] = False,
    limit: Annotated[
        int | None, typer.Option(help="Override results_wanted per LinkedIn query.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show info logs.")] = False,
) -> None:
    _configure_logging(verbose)
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    total, new_count = collect_jobs(
        config=config,
        repo=repo,
        include_linkedin=not skip_linkedin,
        include_ats=not skip_ats,
        linkedin_limit=limit,
    )

    console.print(f"Collected {total} in-scope listings ({new_count} new saved to SQLite).")
    recent = repo.query_jobs(limit=10)
    if recent:
        table = Table(title="Latest Saved Jobs (sample of 10)")
        table.add_column("ID", style="dim")
        table.add_column("Source")
        table.add_column("Company")
        table.add_column("Title")
        table.add_column("Location")
        for item in recent:
            table.add_row(str(item.id), item.source, item.company, item.title, item.location)
        console.print(table)


@app.command()
def score(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    stage1_only: Annotated[
        bool, typer.Option(help="Run Stage 0 and Stage 1 embeddings only.")
    ] = True,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show info logs.")] = False,
) -> None:
    _configure_logging(verbose)
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    pending_s0 = repo.list_pending_stage0()
    s0_passed = 0
    s0_rejected = 0
    for job in pending_s0:
        res = evaluate_stage0(job, config.profile.preferences)
        repo.save_stage0(job.id, res)
        if res.passed:
            s0_passed += 1
        else:
            s0_rejected += 1
    console.print(f"Stage 0: {s0_passed} passed, {s0_rejected} rejected.")

    candidates = [j for j in repo.list_pending_scoring() if j.embedding_passed is None]
    if not candidates:
        console.print("No pending jobs for Stage 1 embeddings.")
        return

    scorer = EmbeddingScorer(config.profile, config.settings.scoring)
    scored = scorer.score_jobs(candidates)
    scorer.release_memory()

    s1_passed = 0
    s1_rejected = 0
    for job_id, emb_result in scored:
        repo.save_embedding(job_id, emb_result)
        if emb_result.passed:
            s1_passed += 1
        else:
            s1_rejected += 1

    console.print(f"Stage 1 (BAAI/bge-m3): {s1_passed} passed, {s1_rejected} dropped.")
    table = Table(title="Stage 1 Embedding Scores")
    table.add_column("ID", style="dim")
    table.add_column("Pass")
    table.add_column("Pos")
    table.add_column("Neg")
    table.add_column("Margin")
    table.add_column("Company")
    table.add_column("Title")
    by_id = {j.id: j for j in candidates}
    for job_id, emb_result in sorted(scored, key=lambda pair: pair[1].margin, reverse=True)[:20]:
        job = by_id[job_id]
        table.add_row(
            str(job_id),
            "YES" if emb_result.passed else "NO",
            f"{emb_result.max_pos_sim:.3f}",
            f"{emb_result.max_neg_sim:.3f}",
            f"{emb_result.margin:+.3f}",
            job.company,
            job.title,
        )
    console.print(table)
    if not stage1_only:
        console.print("Stage 2 LLM judge will be wired in Milestone 3.")


@app.command()
def benchmark(
    model: Annotated[
        str | None, typer.Option(help="Override Ollama model tag (e.g. qwen3:8b or qwen2.5:7b).")
    ] = None,
    fixtures: Annotated[Path, typer.Option(help="Path to golden JDs JSON file.")] = Path(
        "tests/fixtures/golden_jds.json"
    ),
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
) -> None:
    config = load_config(config_dir=config_dir)
    scoring_cfg = config.settings.scoring.model_copy()
    if model:
        scoring_cfg.ollama_model = model

    judge = OllamaJudge(config.profile, scoring_cfg)
    if not judge.health_check():
        console.print(f"Ollama is not reachable at {scoring_cfg.ollama_host}. Start Ollama first.")
        raise typer.Exit(code=1)

    items = json.loads(fixtures.read_text(encoding="utf-8"))
    table = Table(title=f"Golden JD Benchmark ({scoring_cfg.ollama_model})")
    table.add_column("Case")
    table.add_column("Expected")
    table.add_column("Actual")
    table.add_column("Score")
    table.add_column("Time")
    table.add_column("Override")

    matched = 0
    for idx, item in enumerate(items, start=1):
        job = JobRecord(
            id=idx,
            source="benchmark",
            external_id=item["id"],
            dedup_key=item["id"],
            url="https://example.com",
            apply_url="https://example.com",
            title=item["title"],
            company=item["company"],
            location=item["location"],
            workplace_type=item.get("workplace_type"),
            description=item["description"],
            first_seen_at="2026-12-22T00:00:00+00:00",
        )
        t0 = time.perf_counter()
        result = judge.evaluate(job)
        elapsed = time.perf_counter() - t0
        ok = result.tier.value == item["expected_tier"]
        if ok:
            matched += 1
        table.add_row(
            item["id"],
            item["expected_tier"],
            result.tier.value,
            f"{result.score}%",
            f"{elapsed:.1f}s",
            result.guardrail_override or "-",
        )
    console.print(table)
    console.print(f"Accuracy: {matched}/{len(items)} exact tier matches.")
