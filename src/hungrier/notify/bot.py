from __future__ import annotations

import html
import logging
import time
from collections.abc import Callable
from typing import Any

from hungrier.config import AppConfig
from hungrier.models import JobStatus, JobTier, RunSummary, safe_http_url
from hungrier.notify.telegram import (
    DENY_REASONS,
    TelegramDeliveryError,
    TelegramNotifier,
    _chunk_lines,
    _truncate,
    build_job_keyboard,
    format_job_card,
)
from hungrier.runtime.ollama import OllamaGateway
from hungrier.runtime.power import is_on_ac_power
from hungrier.storage.db import JobRepository

logger = logging.getLogger(__name__)

BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "help", "description": "Show commands and how buttons work"},
    {"command": "status", "description": "Show pipeline counts, power, and Ollama state"},
    {"command": "top", "description": "Show top 3 unreviewed matches"},
    {"command": "saved", "description": "List saved jobs"},
    {"command": "applied", "description": "List applied jobs"},
    {"command": "scan", "description": "Run a job scrape and score cycle now"},
    {"command": "digest", "description": "Send the evening digest and offline report"},
]


class TelegramBotHandler:
    def __init__(
        self,
        config: AppConfig,
        repo: JobRepository,
        notifier: TelegramNotifier,
        scan_fn: Callable[[], RunSummary] | None = None,
        digest_fn: Callable[[], None] | None = None,
        ollama_gateway: OllamaGateway | None = None,
        power_fn: Callable[[], bool] = is_on_ac_power,
    ) -> None:
        self.config = config
        self.repo = repo
        self.notifier = notifier
        self._scan_fn = scan_fn
        self._digest_fn = digest_fn
        self._ollama = ollama_gateway or OllamaGateway(
            host=config.settings.scoring.ollama_host,
            timeout_seconds=config.settings.scoring.ollama_timeout_seconds,
        )
        self._power_fn = power_fn

    def _is_authorized(self, chat_id: object) -> bool:
        expected = self.config.secrets.telegram_chat_id.strip()
        return bool(expected) and str(chat_id) == expected

    def handle_update(self, update: dict[str, Any]) -> None:
        if "callback_query" in update and isinstance(update["callback_query"], dict):
            self._handle_callback(update["callback_query"])
        elif "message" in update and isinstance(update["message"], dict):
            self._handle_message(update["message"])

    def _edit_card_safe(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: dict[str, Any] | None,
    ) -> None:
        try:
            self.notifier.edit_message(chat_id, message_id, text, reply_markup=reply_markup)
        except TelegramDeliveryError as exc:
            logger.warning("Failed to edit card message %s: %s", message_id, exc)

    def _handle_callback(self, query: dict[str, Any]) -> None:
        message = query.get("message") or {}
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        if not self._is_authorized(chat_id):
            return

        cb_id = str(query.get("id") or "")
        message_id = message.get("message_id")
        data = str(query.get("data") or "")
        parts = data.split(":")
        if len(parts) < 3 or parts[0] != "act":
            self.notifier.answer_callback(cb_id, "Unsupported action.")
            return

        action = parts[1]
        try:
            job_id = int(parts[2])
        except ValueError:
            self.notifier.answer_callback(cb_id, "Invalid job ID.")
            return

        job = self.repo.get_job(job_id)
        if job is None:
            self.notifier.answer_callback(cb_id, "Job not found.")
            return

        chat_id_str = str(chat_id)
        if action == "apply":
            updated = self.repo.update_user_status(job_id, JobStatus.APPLIED)
            if updated and isinstance(message_id, int):
                self._edit_card_safe(
                    chat_id_str,
                    message_id,
                    format_job_card(updated),
                    build_job_keyboard(updated),
                )
            self.notifier.answer_callback(cb_id, "Marked as Applied")
            return

        if action == "save":
            updated = self.repo.update_user_status(job_id, JobStatus.SAVED)
            if updated and isinstance(message_id, int):
                self._edit_card_safe(
                    chat_id_str,
                    message_id,
                    format_job_card(updated),
                    build_job_keyboard(updated),
                )
            self.notifier.answer_callback(cb_id, "Saved")
            return

        if action == "undo":
            updated = self.repo.update_user_status(job_id, JobStatus.NEW, feedback_note="")
            if updated and isinstance(message_id, int):
                self._edit_card_safe(
                    chat_id_str,
                    message_id,
                    format_job_card(updated),
                    build_job_keyboard(updated),
                )
            self.notifier.answer_callback(cb_id, "Status reset")
            return

        if action == "deny_ask":
            if isinstance(message_id, int):
                self._edit_card_safe(
                    chat_id_str,
                    message_id,
                    format_job_card(job),
                    build_job_keyboard(job, deny_prompt=True),
                )
            self.notifier.answer_callback(cb_id, "Pick a reason")
            return

        if action == "back":
            if isinstance(message_id, int):
                self._edit_card_safe(
                    chat_id_str,
                    message_id,
                    format_job_card(job),
                    build_job_keyboard(job, deny_prompt=False),
                )
            self.notifier.answer_callback(cb_id, "")
            return

        if action == "deny":
            reason_key = parts[3] if len(parts) > 3 else "bad_fit"
            reason_label = DENY_REASONS.get(reason_key, "Bad Fit")
            updated = self.repo.update_user_status(
                job_id,
                JobStatus.BAD_MATCH,
                feedback_note=reason_label,
            )
            if updated and isinstance(message_id, int):
                self._edit_card_safe(
                    chat_id_str,
                    message_id,
                    format_job_card(updated),
                    build_job_keyboard(updated),
                )
            self.notifier.answer_callback(cb_id, f"Denied ({reason_label})")
            return

        self.notifier.answer_callback(cb_id, "Unknown action.")

    def _handle_message(self, message: dict[str, Any]) -> None:
        chat = message.get("chat") or {}
        if not self._is_authorized(chat.get("id")):
            return

        text = str(message.get("text") or "").strip()
        if not text.startswith("/"):
            return

        command = text.split()[0].split("@")[0].lower()
        if command in {"/help", "/start"}:
            self._cmd_help()
        elif command == "/status":
            self._cmd_status()
        elif command == "/top":
            self._cmd_top()
        elif command == "/saved":
            self._cmd_list_status(JobStatus.SAVED, "Saved Jobs")
        elif command == "/applied":
            self._cmd_list_status(JobStatus.APPLIED, "Applied Jobs")
        elif command == "/scan":
            self._cmd_scan()
        elif command == "/digest":
            self._cmd_digest()
        else:
            self.notifier.send_text("Unknown command. Send /help to list commands.")

    def _cmd_help(self) -> None:
        lines = ["<b>hungrier Bot Commands</b>", ""]
        for item in BOT_COMMANDS:
            lines.append(f"/{item['command']} - {html.escape(item['description'])}")
        lines.extend(
            [
                "",
                "<b>Feedback learning</b>",
                "Tap Applied, Save, or Deny on any card to update your local tracker. "
                "Denied roles (with your chosen reason) and Applied roles are retrieved as "
                "bounded Top-K examples during future local Ollama scoring.",
            ]
        )
        self.notifier.send_text("\n".join(lines))

    def _cmd_status(self) -> None:
        total = self.repo.count_total_jobs()
        pending = self.repo.count_pending_scoring()
        counts = self.repo.get_status_counts()
        applied = counts.get(JobStatus.APPLIED.value, 0)
        saved = counts.get(JobStatus.SAVED.value, 0)
        denied = counts.get(JobStatus.BAD_MATCH.value, 0)
        power = "AC" if self._power_fn() else "Battery"
        ollama_state = "Online" if self._ollama.health_check() else "Offline"
        last_li = html.escape(self.repo.get_state("last_linkedin_ok_at") or "never")
        last_digest = html.escape(self.repo.get_state("last_digest_date") or "never")

        text = "\n".join(
            [
                "<b>hungrier Status</b>",
                f"Jobs: {total} total ({pending} pending score)",
                f"Tracker: {applied} applied · {saved} saved · {denied} denied",
                f"Laptop: {power} · Ollama: {ollama_state}",
                f"Last LinkedIn: {last_li}",
                f"Last digest: {last_digest}",
            ]
        )
        self.notifier.send_text(text)

    def _cmd_top(self) -> None:
        candidates = [
            job
            for job in self.repo.query_jobs(status=JobStatus.NEW.value, limit=30)
            if job.tier in {JobTier.STRONG_FIT, JobTier.WORTH_A_SHOT}
        ][:3]
        if not candidates:
            self.notifier.send_text("No unreviewed strong or worth-a-shot matches right now.")
            return
        for job in candidates:
            self.notifier.send_job_card(job)

    def _cmd_list_status(self, status: JobStatus, heading: str) -> None:
        jobs = self.repo.query_jobs(status=status.value, limit=25)
        if not jobs:
            self.notifier.send_text(f"No {heading.lower()} yet.")
            return

        lines = [f"<b>{html.escape(heading)} ({len(jobs)})</b>", ""]
        for job in jobs:
            score = job.score if job.score is not None else 0
            title = html.escape(_truncate(job.title, 100))
            company = html.escape(_truncate(job.company, 60))
            url = html.escape(safe_http_url(job.apply_url), quote=True)
            lines.append(f'• <b>{score}%</b> · <a href="{url}">{title}</a> · {company}')
        for chunk in _chunk_lines(lines):
            self.notifier.send_text(chunk)

    def _cmd_scan(self) -> None:
        if self._scan_fn is None:
            self.notifier.send_text("Manual scan is not enabled in this mode.")
            return
        self.notifier.send_text("Running scan...")
        try:
            summary = self._scan_fn()
        except Exception as exc:
            logger.warning("Manual /scan failed: %s", exc)
            self.notifier.send_text(f"Scan failed: {html.escape(_truncate(str(exc), 200))}")
            return
        self.notifier.send_text(
            f"<b>Scan complete</b>\n"
            f"New jobs: {summary.collected_new} | Scored: {summary.stage2_scored}\n"
            f"Strong fits: {summary.strong_fits} | Worth a shot: {summary.worth_a_shot} | "
            f"Alerts sent: {summary.instant_sent}"
        )

    def _cmd_digest(self) -> None:
        if self._digest_fn is None:
            self.notifier.send_text("Digest trigger is not enabled in this mode.")
            return
        try:
            self._digest_fn()
        except Exception as exc:
            logger.warning("Manual /digest failed: %s", exc)
            self.notifier.send_text(f"Digest failed: {html.escape(_truncate(str(exc), 200))}")

    def _current_offset(self) -> int | None:
        raw = self.repo.get_state("telegram_update_offset")
        if raw and raw.isdigit():
            return int(raw)
        return None

    def _process_updates(self, updates: list[dict[str, Any]]) -> int:
        processed = 0
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                self.repo.set_state("telegram_update_offset", str(update_id + 1))
            self.handle_update(update)
            processed += 1
        return processed

    def drain_pending_updates(self) -> int:
        updates = self.notifier.get_updates(offset=self._current_offset(), timeout=0)
        return self._process_updates(updates)

    def run_polling_loop(self, poll_timeout: int = 25, retry_delay: float = 5.0) -> None:
        try:
            self.notifier.set_commands(BOT_COMMANDS)
        except TelegramDeliveryError as exc:
            logger.warning("Failed to register Telegram bot commands: %s", exc)

        try:
            while True:
                try:
                    updates = self.notifier.get_updates(
                        offset=self._current_offset(),
                        timeout=poll_timeout,
                    )
                    if updates:
                        self._process_updates(updates)
                except TelegramDeliveryError as exc:
                    logger.warning("Telegram polling error: %s", exc)
                    time.sleep(retry_delay)
        except KeyboardInterrupt:
            logger.info("Telegram bot polling stopped.")
