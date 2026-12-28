from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from hungrier.collectors.ats import fetch_all_ats_boards
from hungrier.collectors.linkedin import LinkedInCollector
from hungrier.collectors.nofluffjobs import NoFluffJobsCollector
from hungrier.collectors.staff_am import StaffAmCollector
from hungrier.config import AppConfig, load_config
from hungrier.models import JobRecord, JobTier, RawJob, RunSummary
from hungrier.notify.bot import TelegramBotHandler
from hungrier.notify.report import render_mobile_report
from hungrier.notify.telegram import TelegramDeliveryError, TelegramNotifier
from hungrier.runtime.power import get_boot_id, is_on_ac_power
from hungrier.runtime.process_lock import ProcessLock, is_lock_held
from hungrier.runtime.scheduler import (
    DEFAULT_BOT_TASK_NAME,
    DEFAULT_TASK_NAME,
    install_bot_task,
    install_windows_task,
    should_send_evening_digest,
    uninstall_windows_task,
)
from hungrier.scoring.llm_judge import OllamaJudge
from hungrier.scoring.pipeline import ScoringPipeline
from hungrier.storage.db import JobRepository
from hungrier.tailor.llm_tailor import OllamaResumeTailor
from hungrier.tailor.renderer import cleanup_expired_resumes
from hungrier.tailor.service import ResumeTailorService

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


def _tier_counts(jobs: list[JobRecord]) -> dict[str, int]:
    return {
        "strong_fit": sum(1 for j in jobs if j.tier == JobTier.STRONG_FIT),
        "worth_a_shot": sum(1 for j in jobs if j.tier == JobTier.WORTH_A_SHOT),
        "borderline": sum(1 for j in jobs if j.tier == JobTier.BORDERLINE),
    }


def _build_notifier(config: AppConfig) -> TelegramNotifier | None:
    token = config.secrets.telegram_bot_token.strip()
    chat_id = config.secrets.telegram_chat_id.strip()
    if not token or not chat_id:
        return None
    return TelegramNotifier(
        bot_token=token,
        chat_id=chat_id,
        flood_threshold=config.settings.notifications.instant_flood_threshold,
    )


def _bot_lock_path(config: AppConfig) -> Path:
    return config.resolved_db_path().parent / ".bot.lock"


def _build_tailor_fn(tailor_service: ResumeTailorService):
    def _tailor(
        job_id: int,
        force: bool,
        on_progress: Callable[[str], None] | None = None,
        model_override: str | None = None,
    ):
        return tailor_service.tailor_for_job(
            job_id,
            force=force,
            model_override=model_override,
            on_progress=on_progress,
        )

    return _tailor


def collect_jobs(
    config: AppConfig,
    repo: JobRepository,
    include_linkedin: bool = True,
    include_ats: bool = True,
    include_nofluffjobs: bool = True,
    include_staff_am: bool = True,
    linkedin_limit: int | None = None,
) -> tuple[int, int]:
    raw_jobs = []
    if include_ats and config.sources.ats_boards:
        known_by_source = {
            provider: repo.list_external_ids(provider)
            for provider in {board.provider for board in config.sources.ats_boards}
            if provider == "smartrecruiters"
        }
        raw_jobs.extend(
            asyncio.run(
                fetch_all_ats_boards(
                    config.sources.ats_boards,
                    config.profile.preferences,
                    known_external_ids_by_source=known_by_source,
                )
            )
        )
    if include_nofluffjobs and config.sources.nofluffjobs.enabled:
        nfj = NoFluffJobsCollector(
            config=config.sources.nofluffjobs,
            preferences=config.profile.preferences,
            known_external_ids=repo.list_external_ids("nofluffjobs"),
        )
        raw_jobs.extend(asyncio.run(nfj.fetch()))
    if include_staff_am and config.sources.staff_am.enabled:
        staff_am = StaffAmCollector(
            config=config.sources.staff_am,
            preferences=config.profile.preferences,
            known_external_ids=repo.list_external_ids("staff_am"),
        )
        raw_jobs.extend(asyncio.run(staff_am.fetch()))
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

    results = repo.upsert_jobs(raw_jobs)
    new_count = sum(1 for _, is_new in results if is_new)
    return len(raw_jobs), new_count


def _deliver_evening_digest(
    config: AppConfig,
    repo: JobRepository,
    today_str: str,
    notifier: TelegramNotifier | None,
) -> tuple[Path, int, bool]:
    since_iso = repo.get_state("last_digest_at")
    digest_jobs = repo.list_digest_candidates(since_iso=since_iso)
    all_visible = repo.list_report_jobs_since(since_iso=since_iso)
    counts = _tier_counts(all_visible)

    reports_dir = config.resolved_reports_dir()
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"hungrier_digest_{today_str}.html"
    report_path.write_text(render_mobile_report(all_visible, today_str, counts), encoding="utf-8")

    sent = False
    if notifier is not None:
        notifier.send_evening_digest(
            digest_jobs=digest_jobs,
            all_visible_jobs=all_visible,
            report_date=today_str,
            summary_counts=counts,
            on_message_sent=repo.record_telegram_message,
        )
        digested_strong_ids = [j.id for j in digest_jobs if j.tier == JobTier.STRONG_FIT]
        if digested_strong_ids:
            repo.mark_instant_notified(digested_strong_ids)
        repo.set_state("last_digest_date", today_str)
        repo.set_state("last_digest_at", datetime.now(UTC).isoformat())
        sent = True

    return report_path, len(all_visible), sent


def run_cycle(
    config: AppConfig,
    repo: JobRepository,
    force_llm: bool = False,
    dry_run: bool = False,
    no_notify: bool = False,
    skip_linkedin: bool = False,
    skip_ats: bool = False,
    skip_nofluffjobs: bool = False,
    skip_staff_am: bool = False,
    linkedin_limit: int | None = None,
    drain_telegram: bool = True,
) -> RunSummary:
    expired_paths = cleanup_expired_resumes(
        config.resolved_resumes_dir(),
        retention_days=config.settings.tailor.retention_days,
    )
    if expired_paths:
        repo.mark_expired_resumes(expired_paths)

    notifier = None if (dry_run or no_notify) else _build_notifier(config)
    try:
        if notifier is not None and drain_telegram and not is_lock_held(_bot_lock_path(config)):
            try:
                tailor_service = ResumeTailorService(config=config, repo=repo)
                TelegramBotHandler(
                    config=config,
                    repo=repo,
                    notifier=notifier,
                    tailor_fn=_build_tailor_fn(tailor_service),
                    original_cv_fn=tailor_service.get_or_build_original_pdf,
                ).drain_pending_updates()
            except TelegramDeliveryError as exc:
                logging.getLogger(__name__).warning("Failed to drain Telegram updates: %s", exc)

        if repo.is_scanner_paused(get_boot_id()):
            logging.getLogger(__name__).info(
                "Scanner is paused for current boot (/off); skipping collect and GPU scoring."
            )
            return RunSummary(paused=True)

        total, new_count = collect_jobs(
            config=config,
            repo=repo,
            include_linkedin=not skip_linkedin,
            include_ats=not skip_ats,
            include_nofluffjobs=not skip_nofluffjobs,
            include_staff_am=not skip_staff_am,
            linkedin_limit=linkedin_limit,
        )
        pipeline = ScoringPipeline(
            repo=repo, profile=config.profile, settings=config.settings.scoring
        )
        summary = pipeline.run(force_llm=force_llm)
        summary.collected_total = total
        summary.collected_new = new_count

        now_local = datetime.now()
        today_str = now_local.strftime("%Y-%m-%d")

        strong_fits = repo.list_unnotified_strong_fits()
        if strong_fits and notifier is not None:
            summary.instant_sent = notifier.send_instant_alerts(
                strong_fits,
                report_date=today_str,
                on_sent=lambda job_id: repo.mark_instant_notified([job_id]),
                on_message_sent=repo.record_telegram_message,
            )

        last_digest_date = repo.get_state("last_digest_date")
        if (
            not summary.deferred_on_battery
            and not summary.ollama_unavailable
            and should_send_evening_digest(
                now_local,
                config.settings.schedule.digest_hour,
                last_digest_date,
            )
        ):
            _, _, summary.digest_sent = _deliver_evening_digest(config, repo, today_str, notifier)

        repo.set_state("last_run_at", datetime.now(UTC).isoformat())
        return summary
    finally:
        if notifier is not None:
            notifier.close()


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
    total_jobs = repo.count_total_jobs()
    pending_s0 = repo.count_pending_stage0()
    pending_score = repo.count_pending_scoring()
    last_li = repo.get_state("last_linkedin_ok_at") or "never"
    last_digest = repo.get_state("last_digest_date") or "never"
    power_state = "AC" if is_on_ac_power() else "Battery"
    scanner_state = "Paused (/off)" if repo.is_scanner_paused(get_boot_id()) else "Active"
    console.print(
        f"Total jobs: {total_jobs} | Pending Stage 0: {pending_s0} | "
        f"Pending scoring: {pending_score} | Scanner: {scanner_state} | Power: {power_state} | "
        f"Last LinkedIn: {last_li} | Last digest: {last_digest}"
    )


@app.command()
def collect(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    skip_linkedin: Annotated[bool, typer.Option(help="Skip LinkedIn guest search.")] = False,
    skip_ats: Annotated[bool, typer.Option(help="Skip Greenhouse/Lever/Ashby boards.")] = False,
    skip_nofluffjobs: Annotated[bool, typer.Option(help="Skip NoFluffJobs board.")] = False,
    skip_staff_am: Annotated[bool, typer.Option(help="Skip staff.am board.")] = False,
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
        include_nofluffjobs=not skip_nofluffjobs,
        include_staff_am=not skip_staff_am,
        linkedin_limit=limit,
    )
    console.print(f"Collected {total} in-scope listings ({new_count} new saved to SQLite).")


@app.command()
def score(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    stage1_only: Annotated[
        bool, typer.Option(help="Run Stage 0 and Stage 1 embeddings only.")
    ] = False,
    force_llm: Annotated[bool, typer.Option(help="Run GPU scoring even on battery.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show info logs.")] = False,
) -> None:
    _configure_logging(verbose)
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    pipeline = ScoringPipeline(repo=repo, profile=config.profile, settings=config.settings.scoring)
    summary = pipeline.run(force_llm=force_llm, stage1_only=stage1_only)
    console.print(
        f"Stage 0: +{summary.stage0_passed}/-{summary.stage0_rejected} | "
        f"Stage 1: +{summary.stage1_passed}/-{summary.stage1_rejected} | "
        f"Stage 2: {summary.stage2_scored} scored "
        f"(Strong: {summary.strong_fits}, Shot: {summary.worth_a_shot}, "
        f"Borderline: {summary.borderline}, Reject: {summary.rejected})"
    )
    if summary.deferred_on_battery:
        console.print("On battery: GPU scoring deferred until plugged into AC power.")
    if summary.ollama_unavailable:
        console.print("Ollama unreachable: remaining jobs kept pending.")

    top_scored = repo.query_jobs(limit=15)
    scored_only = [j for j in top_scored if j.score is not None]
    if scored_only:
        table = Table(title="Top Scored Jobs")
        table.add_column("ID", style="dim")
        table.add_column("Tier")
        table.add_column("Score")
        table.add_column("Company")
        table.add_column("Title")
        table.add_column("Location")
        for item in scored_only:
            table.add_row(
                str(item.id),
                item.tier.value if item.tier else "-",
                f"{item.score}%",
                item.company,
                item.title,
                item.location,
            )
        console.print(table)


@app.command()
def run(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    force_llm: Annotated[bool, typer.Option(help="Run GPU scoring even on battery.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Skip Telegram notifications.")] = False,
    no_notify: Annotated[bool, typer.Option(help="Disable Telegram notifications.")] = False,
    skip_linkedin: Annotated[bool, typer.Option(help="Skip LinkedIn guest search.")] = False,
    skip_ats: Annotated[bool, typer.Option(help="Skip ATS boards.")] = False,
    limit: Annotated[
        int | None, typer.Option(help="Override results_wanted per LinkedIn query.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show info logs.")] = False,
) -> None:
    _configure_logging(verbose)
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    summary = run_cycle(
        config=config,
        repo=repo,
        force_llm=force_llm,
        dry_run=dry_run,
        no_notify=no_notify,
        skip_linkedin=skip_linkedin,
        skip_ats=skip_ats,
        linkedin_limit=limit,
    )
    console.print(summary.model_dump())


@app.command()
def digest(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    dry_run: Annotated[bool, typer.Option(help="Generate HTML report without Telegram.")] = False,
) -> None:
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    notifier = None
    if not dry_run:
        notifier = _build_notifier(config)
        if notifier is None:
            console.print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env.")
            raise typer.Exit(code=1)

    today_str = datetime.now().strftime("%Y-%m-%d")
    try:
        report_path, visible_count, sent = _deliver_evening_digest(
            config, repo, today_str, notifier
        )
    finally:
        if notifier is not None:
            notifier.close()
    console.print(f"Saved report to {report_path} ({visible_count} visible jobs).")
    if sent:
        console.print("Evening digest sent to Telegram.")


@app.command("install-task")
def install_task(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    task_name: Annotated[str, typer.Option(help="Windows Task Scheduler name.")] = (
        DEFAULT_TASK_NAME
    ),
) -> None:
    config = load_config(config_dir=config_dir)
    output = install_windows_task(config.root_dir, task_name=task_name)
    console.print(output)


@app.command("uninstall-task")
def uninstall_task(
    task_name: Annotated[str, typer.Option(help="Windows Task Scheduler name.")] = (
        DEFAULT_TASK_NAME
    ),
) -> None:
    output = uninstall_windows_task(task_name=task_name)
    console.print(output)


@app.command()
def bot(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    once: Annotated[bool, typer.Option(help="Drain queued updates once and exit.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show info logs.")] = False,
) -> None:
    _configure_logging(verbose)
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    notifier = _build_notifier(config)
    if notifier is None:
        console.print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env.")
        raise typer.Exit(code=1)

    tailor_service = ResumeTailorService(config=config, repo=repo)
    handler = TelegramBotHandler(
        config=config,
        repo=repo,
        notifier=notifier,
        scan_fn=lambda: run_cycle(config=config, repo=repo, drain_telegram=False),
        digest_fn=lambda: _deliver_evening_digest(
            config,
            repo,
            datetime.now().strftime("%Y-%m-%d"),
            notifier,
        ),
        tailor_fn=_build_tailor_fn(tailor_service),
        original_cv_fn=tailor_service.get_or_build_original_pdf,
    )
    if once:
        try:
            count = handler.drain_pending_updates()
        finally:
            notifier.close()
        console.print(f"Processed {count} queued Telegram update(s).")
        return

    lock = ProcessLock(_bot_lock_path(config))
    if not lock.acquire():
        notifier.close()
        console.print("Another hungrier bot instance is already running.")
        raise typer.Exit(code=1)
    try:
        console.print("Starting hungrier Telegram bot poller (Ctrl+C to stop)...")
        handler.run_polling_loop()
    finally:
        lock.release()
        notifier.close()


@app.command("install-bot-task")
def install_bot_task_cmd(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    task_name: Annotated[str, typer.Option(help="Windows Task Scheduler name.")] = (
        DEFAULT_BOT_TASK_NAME
    ),
) -> None:
    config = load_config(config_dir=config_dir)
    output = install_bot_task(config.root_dir, task_name=task_name)
    console.print(output)


@app.command("uninstall-bot-task")
def uninstall_bot_task_cmd(
    task_name: Annotated[str, typer.Option(help="Windows Task Scheduler name.")] = (
        DEFAULT_BOT_TASK_NAME
    ),
) -> None:
    output = uninstall_windows_task(task_name=task_name)
    console.print(output)


@app.command()
def serve(
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    profile_path: Annotated[Path | None, typer.Option(help="Optional profile YAML path.")] = None,
    port: Annotated[int | None, typer.Option(help="Port to bind on 127.0.0.1.")] = None,
) -> None:
    import uvicorn

    from hungrier.web.app import create_app

    config = load_config(config_dir=config_dir, profile_path=profile_path)
    bind_host = "127.0.0.1"
    bind_port = port or config.settings.dashboard.port

    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()
    tailor_service = ResumeTailorService(config=config, repo=repo)
    web_app = create_app(
        repo=repo,
        config=config,
        scan_callback=lambda: run_cycle(config=config, repo=repo, drain_telegram=False),
        tailor_callback=lambda job_id, force: tailor_service.tailor_for_job(job_id, force=force),
    )
    console.print(f"Serving hungrier dashboard at http://{bind_host}:{bind_port}")
    uvicorn.run(web_app, host=bind_host, port=bind_port)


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
        if result.tier.value == item["expected_tier"]:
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


@app.command()
def tailor(
    job_id: Annotated[int, typer.Argument(help="Database ID of the job to tailor for.")],
    force: Annotated[bool, typer.Option(help="Tailor even if base CV already scores high.")] = (
        False
    ),
    model: Annotated[
        str | None, typer.Option(help="Override Ollama model tag (e.g. qwen3:8b or gemma4:e4b).")
    ] = None,
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show info logs.")] = False,
) -> None:
    _configure_logging(verbose)
    config = load_config(config_dir=config_dir)
    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    service = ResumeTailorService(config=config, repo=repo)
    result = service.tailor_for_job(job_id=job_id, force=force, model_override=model)
    console.print(
        f"[{result.status}] {result.company} - {result.job_title} "
        f"(Model: {result.model_used})\n"
        f"ATS Match: {result.base_score}% -> {result.tailored_score}% | "
        f"Keywords: {result.base_kw_matched}/{result.total_jd_keywords} -> "
        f"{result.tailored_kw_matched}/{result.total_jd_keywords} | "
        f"Semantic: {result.base_semantic:.3f} -> {result.tailored_semantic:.3f} | "
        f"Pages: {result.page_count}"
    )
    if result.pdf_path:
        console.print(f"PDF: {result.pdf_path}")
    if result.changes:
        for item in result.changes:
            console.print(f"  - {item}")
    if result.inferred_suggestions:
        names = ", ".join(f"{s.skill} ({s.rationale})" for s in result.inferred_suggestions)
        console.print(f"Verify & add to bank if true: {names}")
    if result.note:
        console.print(result.note)


def _build_isolated_benchmark_service(
    config: AppConfig,
    source_jobs: list[JobRecord],
    temp_dir: Path,
) -> tuple[ResumeTailorService, dict[int, int]]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    bench_settings = config.settings.model_copy(
        update={
            "db_path": temp_dir / "benchmark.db",
            "resumes_dir": temp_dir / "resumes",
        }
    )
    bench_config = config.model_copy(update={"settings": bench_settings})
    bench_repo = JobRepository(bench_config.resolved_db_path())
    bench_repo.init_schema()

    id_map: dict[int, int] = {}
    for job in source_jobs:
        new_id, _ = bench_repo.upsert_job(
            RawJob(
                source=job.source,
                external_id=job.external_id,
                url=job.url,
                apply_url=job.apply_url,
                title=job.title,
                company=job.company,
                location=job.location,
                workplace_type=job.workplace_type,
                description=job.description,
                dedup_key=job.dedup_key,
                raw_metadata=job.raw_metadata,
            )
        )
        id_map[job.id] = new_id
    return ResumeTailorService(config=bench_config, repo=bench_repo), id_map


@app.command("benchmark-tailor")
def benchmark_tailor(
    model: Annotated[
        str | None, typer.Option(help="Override Ollama model tag (e.g. qwen3:8b or gemma4:e4b).")
    ] = None,
    jobs: Annotated[
        str | None, typer.Option(help="Comma-separated job IDs (default: top 4 scored DB jobs).")
    ] = None,
    config_dir: Annotated[Path, typer.Option(help="Path to config directory.")] = Path("config"),
) -> None:
    config = load_config(config_dir=config_dir)
    tailor_probe = OllamaResumeTailor(
        settings=config.settings.tailor,
        ollama_host=config.settings.scoring.ollama_host,
    )
    if not tailor_probe.health_check():
        console.print(
            f"Ollama is not reachable at {config.settings.scoring.ollama_host}. Start Ollama first."
        )
        raise typer.Exit(code=1)

    repo = JobRepository(config.resolved_db_path())
    repo.init_schema()

    if jobs:
        requested_ids = [int(x.strip()) for x in jobs.split(",") if x.strip().isdigit()]
        source_jobs = [j for jid in requested_ids if (j := repo.get_job(jid)) is not None]
    else:
        source_jobs = [j for j in repo.query_jobs(limit=20) if j.score is not None][:4]

    if not source_jobs:
        console.print("No scored jobs found in database to benchmark.")
        raise typer.Exit(code=1)

    used_model = model or config.settings.tailor.ollama_model
    table = Table(title=f"Resume Tailor Benchmark ({used_model})")
    table.add_column("ID")
    table.add_column("Role")
    table.add_column("Status")
    table.add_column("ATS")
    table.add_column("Keywords")
    table.add_column("Pages")
    table.add_column("Dropped")
    table.add_column("Time")

    with tempfile.TemporaryDirectory(prefix="hungrier_bench_") as tmp_name:
        service, id_map = _build_isolated_benchmark_service(config, source_jobs, Path(tmp_name))
        for job in source_jobs:
            t0 = time.perf_counter()
            res = service.tailor_for_job(job_id=id_map[job.id], force=True, model_override=model)
            elapsed = time.perf_counter() - t0
            table.add_row(
                str(job.id),
                f"{res.company}: {res.job_title[:32]}",
                res.status,
                f"{res.base_score}% -> {res.tailored_score}%",
                f"{res.base_kw_matched} -> {res.tailored_kw_matched}/{res.total_jd_keywords}",
                str(res.page_count),
                str(len(res.dropped_skills)),
                f"{elapsed:.1f}s",
            )
    console.print(table)
