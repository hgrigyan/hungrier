from __future__ import annotations

import html
import inspect
import logging
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hungrier.config import AppConfig
from hungrier.models import JobStatus, JobTier, RunSummary, safe_http_url
from hungrier.notify.telegram import (
    DENY_REASONS,
    TelegramDeliveryError,
    TelegramNotifier,
    _chunk_lines,
    _escape_within,
    _truncate,
    build_job_keyboard,
    format_job_card,
)
from hungrier.runtime.ollama import OllamaGateway, OllamaUnavailableError
from hungrier.runtime.power import get_boot_id, is_on_ac_power
from hungrier.storage.db import JobRepository

logger = logging.getLogger(__name__)

BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "help", "description": "Show commands and how buttons work"},
    {"command": "status", "description": "Show pipeline counts, power, and Ollama state"},
    {"command": "top", "description": "Show top 3 unreviewed matches"},
    {"command": "saved", "description": "List saved jobs"},
    {"command": "applied", "description": "List applied jobs"},
    {"command": "tailor", "description": "Reply to a job card to tailor a CV (optional: model)"},
    {"command": "original", "description": "Send your default 1-page CV PDF"},
    {"command": "scan", "description": "Run a job scrape and score cycle now"},
    {"command": "digest", "description": "Send the evening digest and offline report"},
    {"command": "off", "description": "Pause hourly scans and GPU ranking until /on or reboot"},
    {"command": "on", "description": "Resume hourly scans and GPU ranking"},
]


_MODEL_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,63}$")


def _available_tailor_models(config: AppConfig) -> list[str]:
    ordered = [
        config.settings.tailor.ollama_model,
        *config.settings.tailor.alternate_models,
        config.settings.scoring.ollama_model,
    ]
    seen: set[str] = set()
    result: list[str] = []
    for model in ordered:
        cleaned = model.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            result.append(cleaned)
    return result


def _resolve_model_override(token: str, candidates: list[str]) -> str | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    for candidate in candidates:
        if candidate.lower() == lower:
            return candidate
    prefix_matches = [c for c in candidates if c.lower().startswith(lower)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    sub_matches = [c for c in candidates if lower in c.lower()]
    if len(sub_matches) == 1:
        return sub_matches[0]
    if ":" in cleaned and _MODEL_TAG_RE.match(cleaned):
        return cleaned
    return None


def _build_tailor_alt_buttons(
    job_id: int,
    used_model: str,
    candidates: list[str],
    prefix_label: str,
) -> list[dict[str, str]]:
    buttons: list[dict[str, str]] = []
    for idx, model in enumerate(candidates):
        if model.lower() == used_model.lower():
            continue
        buttons.append(
            {
                "text": f"{prefix_label} {model}",
                "callback_data": f"act:tailor_alt:{job_id}:{idx}",
            }
        )
        if len(buttons) >= 2:
            break
    return buttons


def _extract_job_id_from_markup(reply_markup: dict[str, Any] | None) -> int | None:
    if not isinstance(reply_markup, dict):
        return None
    keyboard = reply_markup.get("inline_keyboard")
    if not isinstance(keyboard, list):
        return None
    for row in keyboard:
        if not isinstance(row, list):
            continue
        for btn in row:
            data = str(btn.get("callback_data") or "") if isinstance(btn, dict) else ""
            parts = data.split(":")
            if len(parts) >= 3 and parts[0] == "act" and parts[2].isdigit():
                return int(parts[2])
    return None


def _format_tailor_caption(result: Any, max_len: int = 950) -> str:
    company = _escape_within(result.company, 120)
    title = _escape_within(result.job_title, 160)
    lines = [
        f"📄 <b>Tailored CV · {company}</b>",
        title,
        (
            f"ATS Match: <b>{result.base_score}% -> {result.tailored_score}%</b> "
            f"(Keywords {result.base_kw_matched}/{result.total_jd_keywords} -> "
            f"{result.tailored_kw_matched}/{result.total_jd_keywords} | "
            f"Semantic {result.base_semantic:.2f} -> {result.tailored_semantic:.2f})"
        ),
        f"Model: <code>{html.escape(result.model_used)}</code>",
    ]
    base_text = "\n".join(lines)

    inferred_block = ""
    if result.inferred_suggestions:
        raw_inferred = ", ".join(
            s.skill.strip() for s in result.inferred_suggestions[:4] if s.skill
        )
        prefix = "\n\n<i>Verify &amp; add to bank if true: "
        suffix = "</i>"
        inferred_budget = max(0, min(180, max_len - len(base_text) - len(prefix) - len(suffix)))
        escaped_inferred = _escape_within(raw_inferred, inferred_budget)
        if escaped_inferred:
            inferred_block = f"{prefix}{escaped_inferred}{suffix}"

    changes_block = ""
    if result.changes:
        changes_header = "\n\n<b>Changes</b>"
        remaining = max_len - len(base_text) - len(inferred_block) - len(changes_header)
        bullet_lines: list[str] = []
        for change in result.changes[:3]:
            budget = remaining - len("\n• ")
            if budget < 20:
                break
            escaped_change = _escape_within(change, min(140, budget))
            if not escaped_change:
                break
            line = f"\n• {escaped_change}"
            bullet_lines.append(line)
            remaining -= len(line)
        if bullet_lines:
            changes_block = changes_header + "".join(bullet_lines)

    return f"{base_text}{changes_block}{inferred_block}"


class TelegramBotHandler:
    def __init__(
        self,
        config: AppConfig,
        repo: JobRepository,
        notifier: TelegramNotifier,
        scan_fn: Callable[[], RunSummary] | None = None,
        digest_fn: Callable[[], None] | None = None,
        tailor_fn: Callable[..., Any] | None = None,
        original_cv_fn: Callable[[], Path] | None = None,
        async_tailor: bool = False,
        ollama_gateway: OllamaGateway | None = None,
        power_fn: Callable[[], bool] = is_on_ac_power,
        boot_id_fn: Callable[[], str] = get_boot_id,
    ) -> None:
        self.config = config
        self.repo = repo
        self.notifier = notifier
        self._scan_fn = scan_fn
        self._digest_fn = digest_fn
        self._tailor_fn = tailor_fn
        self._original_cv_fn = original_cv_fn
        self._async_tailor = async_tailor
        self._tailor_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._ollama = ollama_gateway or OllamaGateway(
            host=config.settings.scoring.ollama_host,
            timeout_seconds=config.settings.scoring.ollama_timeout_seconds,
        )
        self._power_fn = power_fn
        self._boot_id_fn = boot_id_fn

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

        if action in {"tailor", "tailor_force"}:
            self.notifier.answer_callback(cb_id, "Tailoring CV...")
            self._run_tailor(job_id, force=(action == "tailor_force"))
            return

        if action == "tailor_alt":
            candidates = _available_tailor_models(self.config)
            idx_raw = parts[3] if len(parts) > 3 else ""
            if not idx_raw.isdigit() or int(idx_raw) >= len(candidates):
                self.notifier.answer_callback(cb_id, "Unknown model option.")
                return
            chosen_model = candidates[int(idx_raw)]
            self.notifier.answer_callback(cb_id, f"Tailoring with {chosen_model}...")
            self._run_tailor(job_id, force=True, model_override=chosen_model)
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
        elif command == "/tailor":
            self._cmd_tailor(message, text)
        elif command == "/original":
            self._cmd_original()
        elif command == "/scan":
            self._cmd_scan()
        elif command == "/digest":
            self._cmd_digest()
        elif command == "/off":
            self._cmd_off()
        elif command == "/on":
            self._cmd_on()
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
        scanner_state = (
            "Paused (until /on or reboot)"
            if self.repo.is_scanner_paused(self._boot_id_fn())
            else "Active"
        )
        last_li = html.escape(self.repo.get_state("last_linkedin_ok_at") or "never")
        last_digest = html.escape(self.repo.get_state("last_digest_date") or "never")

        models_line = (
            f"Models: score=<code>{html.escape(self.config.settings.scoring.ollama_model)}</code>"
            f" · tailor=<code>{html.escape(self.config.settings.tailor.ollama_model)}</code>"
        )
        text = "\n".join(
            [
                "<b>hungrier Status</b>",
                f"Scanner: {scanner_state}",
                f"Jobs: {total} total ({pending} pending score)",
                f"Tracker: {applied} applied · {saved} saved · {denied} denied",
                f"Laptop: {power} · Ollama: {ollama_state}",
                models_line,
                f"Last LinkedIn: {last_li}",
                f"Last digest: {last_digest}",
            ]
        )
        self.notifier.send_text(text)

    def _cmd_top(self) -> None:
        candidates = self.repo.query_jobs(
            tiers=[JobTier.STRONG_FIT.value, JobTier.WORTH_A_SHOT.value],
            status=JobStatus.NEW.value,
            limit=3,
        )
        if not candidates:
            self.notifier.send_text("No unreviewed strong or worth-a-shot matches right now.")
            return
        for job in candidates:
            msg_id = self.notifier.send_job_card(job)
            if msg_id is not None:
                self.repo.record_telegram_message(msg_id, job.id)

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

    def _cmd_tailor(self, message: dict[str, Any], text: str) -> None:
        parts = text.split()
        args = parts[1:]
        job_id: int | None = None
        if args and args[0].isdigit():
            job_id = int(args[0])
            args = args[1:]
        else:
            replied = message.get("reply_to_message")
            if isinstance(replied, dict):
                replied_id = replied.get("message_id")
                if isinstance(replied_id, int):
                    job_id = self.repo.get_job_id_for_telegram_message(replied_id)
                if job_id is None:
                    job_id = _extract_job_id_from_markup(replied.get("reply_markup"))

        if job_id is None:
            self.notifier.send_text(
                "Reply /tailor to a job card (or tap Tailor CV on any card) to build a tailored CV."
            )
            return

        force = False
        model_override: str | None = None
        candidates = _available_tailor_models(self.config)
        for token in args:
            lower = token.lower()
            if lower in {"--force", "force"}:
                force = True
                continue
            resolved = _resolve_model_override(token, candidates)
            if resolved is None:
                choices = ", ".join(f"<code>{html.escape(m)}</code>" for m in candidates)
                self.notifier.send_text(f"Unknown model {html.escape(token)}. Available: {choices}")
                return
            model_override = resolved

        self._run_tailor(job_id, force=force, model_override=model_override)

    def _delete_message_safe(self, chat_id: str, message_id: int | None) -> None:
        if message_id is None:
            return
        try:
            self.notifier.delete_message(chat_id, message_id)
        except TelegramDeliveryError as exc:
            logger.warning("Failed to delete progress message %s: %s", message_id, exc)

    def _run_tailor(
        self,
        job_id: int,
        force: bool = False,
        model_override: str | None = None,
    ) -> None:
        if self._tailor_fn is None:
            self.notifier.send_text("CV tailoring is not enabled in this mode.")
            return
        if not self._tailor_lock.acquire(blocking=False):
            self.notifier.send_text("Another CV tailoring job is running. Try again in a moment.")
            return

        chat_id_str = self.config.secrets.telegram_chat_id.strip()
        job = self.repo.get_job(job_id)
        active_model = model_override or self.config.settings.tailor.ollama_model
        company_suffix = f" for {html.escape(_truncate(job.company, 50))}" if job else ""
        header = f"⏳ <b>Tailoring CV{company_suffix} ({html.escape(active_model)})...</b>"

        def _execute() -> None:
            progress_msg_id: int | None = None
            try:
                try:
                    progress_msg_id = self.notifier.send_text(f"{header}\nUsually takes 30-90s.")
                except TelegramDeliveryError as exc:
                    logger.warning("Failed to send progress message: %s", exc)

                def _on_progress(step: str) -> None:
                    if progress_msg_id is None:
                        return
                    self._edit_card_safe(
                        chat_id_str,
                        progress_msg_id,
                        f"{header} (usually 30-90s)\n{html.escape(step)}",
                        None,
                    )

                params = inspect.signature(self._tailor_fn).parameters
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                kwargs: dict[str, Any] = {}
                if "on_progress" in params or has_var_kw:
                    kwargs["on_progress"] = _on_progress
                if model_override is not None and ("model_override" in params or has_var_kw):
                    kwargs["model_override"] = model_override
                try:
                    result = self._tailor_fn(job_id, force, **kwargs)
                except OllamaUnavailableError:
                    self._send_text_safe(
                        "Ollama is offline on your laptop. Start Ollama and retry."
                    )
                    return
                except Exception as exc:
                    logger.warning("CV tailoring failed for job %s: %s", job_id, exc)
                    self._send_text_safe(
                        f"CV tailoring failed: {html.escape(_truncate(str(exc), 200))}"
                    )
                    return

                try:
                    self._deliver_tailor_result(job_id, result)
                except TelegramDeliveryError as exc:
                    logger.warning("Failed to deliver tailored CV for job %s: %s", job_id, exc)
                    self._send_text_safe(
                        "Could not deliver the CV tailoring result. Check the dashboard or retry."
                    )
            finally:
                self._tailor_lock.release()
                self._delete_message_safe(chat_id_str, progress_msg_id)

        if self._async_tailor:
            threading.Thread(target=_execute, daemon=True).start()
            return
        _execute()

    def _send_text_safe(self, text: str) -> None:
        try:
            self.notifier.send_text(text)
        except TelegramDeliveryError as exc:
            logger.warning("Failed to send Telegram message: %s", exc)

    def _deliver_tailor_result(self, job_id: int, result: Any) -> None:
        candidates = _available_tailor_models(self.config)
        if result.status == "generated" and result.pdf_path is not None:
            alt_row = _build_tailor_alt_buttons(
                job_id,
                result.model_used,
                candidates,
                prefix_label="🔄 Retry with",
            )
            pdf_markup = {"inline_keyboard": [alt_row]} if alt_row else None
            self.notifier.send_pdf(
                result.pdf_path,
                caption=_format_tailor_caption(result),
                reply_markup=pdf_markup,
            )
        elif result.status in {"skipped_already_strong", "skipped_no_improvement"}:
            row = [
                {
                    "text": "Force Tailor Anyway",
                    "callback_data": f"act:tailor_force:{job_id}",
                },
                *_build_tailor_alt_buttons(
                    job_id,
                    result.model_used,
                    candidates,
                    prefix_label="Try",
                ),
            ]
            self.notifier.send_text(
                f"<b>Base CV kept ({result.base_score}% ATS match)</b>\n"
                f"{html.escape(result.note or 'No rewrite needed.')}",
                reply_markup={"inline_keyboard": [row]},
            )
        else:
            self.notifier.send_text(
                f"Could not generate 1-page CV: {html.escape(result.note or result.status)}"
            )

    def _cmd_original(self) -> None:
        if self._original_cv_fn is None:
            self.notifier.send_text("Default CV command is not enabled in this mode.")
            return
        try:
            pdf_path = self._original_cv_fn()
        except Exception as exc:
            logger.warning("Failed to build original CV PDF: %s", exc)
            self.notifier.send_text(
                f"Failed to load default CV: {html.escape(_truncate(str(exc), 200))}"
            )
            return
        self.notifier.send_pdf(pdf_path, caption="📄 <b>Default CV</b>")

    def _cmd_scan(self) -> None:
        if self.repo.is_scanner_paused(self._boot_id_fn()):
            self.notifier.send_text("Scanner is paused (/off). Send /on to resume first.")
            return
        scan_fn = self._scan_fn
        if scan_fn is None:
            self.notifier.send_text("Manual scan is not enabled in this mode.")
            return
        if not self._scan_lock.acquire(blocking=False):
            self.notifier.send_text("A scan is already running. Try again when it finishes.")
            return

        def _execute() -> None:
            try:
                self._send_text_safe("Running scan...")
                try:
                    summary = scan_fn()
                except Exception as exc:
                    logger.warning("Manual /scan failed: %s", exc)
                    self._send_text_safe(f"Scan failed: {html.escape(_truncate(str(exc), 200))}")
                    return
                self._send_text_safe(
                    f"<b>Scan complete</b>\n"
                    f"New jobs: {summary.collected_new} | Scored: {summary.stage2_scored}\n"
                    f"Strong fits: {summary.strong_fits} | Worth a shot: {summary.worth_a_shot} | "
                    f"Alerts sent: {summary.instant_sent}"
                )
            finally:
                self._scan_lock.release()

        if self._async_tailor:
            threading.Thread(target=_execute, daemon=True).start()
            return
        _execute()

    def _cmd_digest(self) -> None:
        if self._digest_fn is None:
            self.notifier.send_text("Digest trigger is not enabled in this mode.")
            return
        try:
            self._digest_fn()
        except Exception as exc:
            logger.warning("Manual /digest failed: %s", exc)
            self.notifier.send_text(f"Digest failed: {html.escape(_truncate(str(exc), 200))}")

    def _cmd_off(self) -> None:
        self.repo.pause_for_current_boot(self._boot_id_fn())
        for model in _available_tailor_models(self.config):
            self._ollama.unload_model(model)
        self.notifier.send_text(
            "⏸ <b>Scanner paused</b>\n"
            "Hourly scans and GPU job ranking are off until you send /on "
            "(auto-resumes on your next reboot). Unloaded Ollama models from VRAM."
        )

    def _cmd_on(self) -> None:
        self.repo.resume_scanner()
        self.notifier.send_text(
            "▶️ <b>Scanner resumed</b>\n"
            "Hourly scans and GPU job ranking are back on. Send /scan to run a cycle now."
        )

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
            try:
                self.handle_update(update)
            except Exception:
                logger.exception("Failed to handle Telegram update %s", update_id)
            processed += 1
        return processed

    def drain_pending_updates(self) -> int:
        updates = self.notifier.get_updates(offset=self._current_offset(), timeout=0)
        return self._process_updates(updates)

    def run_polling_loop(self, poll_timeout: int = 25, retry_delay: float = 5.0) -> None:
        self._async_tailor = True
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
