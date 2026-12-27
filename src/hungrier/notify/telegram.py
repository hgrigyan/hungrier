from __future__ import annotations

import html
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from hungrier.http_retry import RETRYABLE_STATUS_CODES, retry_delay_for
from hungrier.models import JobRecord, JobStatus, JobTier, safe_http_url
from hungrier.notify.report import render_mobile_report

TELEGRAM_MAX_LEN = 3900
MAX_RETRY_AFTER_SECONDS = 15.0

_CATEGORY_LABELS = {
    "ml_ai": "ML/AI",
    "data": "Data",
    "swe": "SWE",
    "devops": "DevOps",
    "other": "Tech",
}

_SOURCE_BUTTON_LABELS = {
    "greenhouse": "Apply on Greenhouse",
    "lever": "Apply on Lever",
    "lever_eu": "Apply on Lever",
    "ashby": "Apply on Ashby",
    "linkedin": "Open on LinkedIn",
}

DENY_REASONS = {
    "not_coding": "Not Coding",
    "too_senior": "Too Senior",
    "wrong_loc": "Wrong Loc",
    "bad_fit": "Bad Fit",
}


class TelegramDeliveryError(RuntimeError):
    pass


def _truncate(value: str, limit: int) -> str:
    cleaned = value.strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: max(0, limit - 3)]}..."


def _escape_within(text: str, max_escaped_len: int) -> str:
    cleaned = text.strip()
    if max_escaped_len <= 0:
        return ""
    escaped = html.escape(cleaned)
    if len(escaped) <= max_escaped_len:
        return escaped
    lo, hi = 0, len(cleaned)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = html.escape(f"{cleaned[:mid]}...")
        if len(candidate) <= max_escaped_len:
            lo = mid
        else:
            hi = mid - 1
    return html.escape(f"{cleaned[:lo]}...") if lo > 0 else ""


def _chunk_lines(lines: list[str], max_len: int = TELEGRAM_MAX_LEN) -> list[str]:
    expanded: list[str] = []
    for line in lines:
        if len(line) <= max_len:
            expanded.append(line)
        else:
            for start in range(0, len(line), max_len):
                expanded.append(line[start : start + max_len])

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in expanded:
        add_len = len(line) + (1 if current else 0)
        if current and current_len + add_len > max_len:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += add_len
    if current:
        chunks.append("\n".join(current))
    return chunks


def format_denied_card(job: JobRecord, reason: str) -> str:
    title = _escape_within(job.title, 120)
    company = _escape_within(job.company, 80)
    safe_reason = _escape_within(reason, 60)
    return f"❌ <b>DENIED ({safe_reason})</b>\n{title} · {company}"


def format_job_card(job: JobRecord) -> str:
    if job.user_status == JobStatus.BAD_MATCH:
        return format_denied_card(job, job.feedback_note or "Denied")

    title = _escape_within(job.title, 150)
    company = _escape_within(job.company, 80)
    location = _escape_within(job.location or "Unspecified", 80)
    source_label = _escape_within(job.source.replace("_", " ").title(), 40)
    score = job.score if job.score is not None else 0

    cat_label = "Tech"
    if job.assessment is not None:
        cat_label = _CATEGORY_LABELS.get(job.assessment.role_category, "Tech")

    if job.user_status == JobStatus.APPLIED:
        header = f"✅ <b>APPLIED · {score}% | {cat_label}</b>"
    elif job.user_status == JobStatus.SAVED:
        header = f"⭐ <b>SAVED · {score}% | {cat_label}</b>"
    elif job.tier == JobTier.STRONG_FIT:
        header = f"🔥 <b>{score}% | {cat_label}</b>"
    elif job.tier == JobTier.WORTH_A_SHOT:
        header = f"📌 <b>{score}% | {cat_label}</b>"
    else:
        header = f"🔎 <b>{score}% | {cat_label}</b>"

    lines = [
        header,
        f"<b>{title}</b>",
        f"{company} · {location} · {source_label}",
    ]

    if job.assessment is not None:
        if job.assessment.why_it_fits:
            bullets = "\n".join(
                f"• {_escape_within(item, 140)}" for item in job.assessment.why_it_fits[:2]
            )
            lines.append(f"\n<b>Fit</b>\n{bullets}")
        if job.assessment.missing_required_skills:
            missing = ", ".join(
                _escape_within(item, 40) for item in job.assessment.missing_required_skills[:4]
            )
            lines.append(f"\n<b>Missing:</b> {missing}")
        if job.assessment.red_flags:
            flags = "\n".join(
                f"• {_escape_within(item, 140)}" for item in job.assessment.red_flags[:2]
            )
            lines.append(f"\n<b>Watch out</b>\n{flags}")
        if job.assessment.work_auth_eligibility != "eligible" and job.assessment.work_auth_note:
            note = _escape_within(job.assessment.work_auth_note, 140)
            lines.append(f"\n<i>Work auth: {note}</i>")

    return "\n".join(lines)


format_instant_card = format_job_card


def build_job_keyboard(job: JobRecord, deny_prompt: bool = False) -> dict[str, Any]:
    apply_url = safe_http_url(job.apply_url)
    btn_label = _SOURCE_BUTTON_LABELS.get(job.source, "Open Application")
    rows: list[list[dict[str, str]]] = []
    if apply_url != "#":
        rows.append([{"text": f"{btn_label} ↗", "url": apply_url}])

    if deny_prompt:
        rows.append(
            [
                {"text": "Not Coding", "callback_data": f"act:deny:{job.id}:not_coding"},
                {"text": "Too Senior", "callback_data": f"act:deny:{job.id}:too_senior"},
            ]
        )
        rows.append(
            [
                {"text": "Wrong Loc", "callback_data": f"act:deny:{job.id}:wrong_loc"},
                {"text": "Bad Fit", "callback_data": f"act:deny:{job.id}:bad_fit"},
                {"text": "Back", "callback_data": f"act:back:{job.id}"},
            ]
        )
        return {"inline_keyboard": rows}

    if job.user_status in {JobStatus.APPLIED, JobStatus.BAD_MATCH}:
        rows.append([{"text": "Undo", "callback_data": f"act:undo:{job.id}"}])
        return {"inline_keyboard": rows}

    if job.user_status == JobStatus.SAVED:
        rows.append(
            [
                {"text": "✓ Applied", "callback_data": f"act:apply:{job.id}"},
                {"text": "📄 Tailor CV", "callback_data": f"act:tailor:{job.id}"},
                {"text": "✕ Deny", "callback_data": f"act:deny_ask:{job.id}"},
            ]
        )
        return {"inline_keyboard": rows}

    rows.append(
        [
            {"text": "✓ Applied", "callback_data": f"act:apply:{job.id}"},
            {"text": "★ Save", "callback_data": f"act:save:{job.id}"},
            {"text": "✕ Deny", "callback_data": f"act:deny_ask:{job.id}"},
        ]
    )
    rows.append([{"text": "📄 Tailor CV", "callback_data": f"act:tailor:{job.id}"}])
    return {"inline_keyboard": rows}


def _format_digest_line(job: JobRecord) -> str:
    tag = "🔥" if job.tier == JobTier.STRONG_FIT else "📌"
    score = job.score if job.score is not None else 0
    title = _escape_within(job.title, 120)
    company = _escape_within(job.company, 70)
    location = _escape_within(job.location or "Unspecified", 60)
    url = html.escape(safe_http_url(job.apply_url), quote=True)
    note = ""
    if job.assessment and job.assessment.why_it_fits:
        note = f"\n  {_escape_within(job.assessment.why_it_fits[0], 140)}"
    return f'{tag} <b>{score}%</b> · <a href="{url}">{title}</a> · {company} ({location}){note}'


class TelegramNotifier:
    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        client: httpx.Client | None = None,
        flood_threshold: int = 5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self.flood_threshold = flood_threshold
        self._sleep = sleep_fn

    def _http(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=20.0)
            return self._client

    def close(self) -> None:
        with self._client_lock:
            if self._owns_client and self._client is not None:
                self._client.close()
                self._client = None

    def _base_url(self) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}"

    def _redact(self, text: str) -> str:
        return text.replace(self.bot_token, "[REDACTED]") if self.bot_token else text

    def _sanitize_error(self, endpoint: str, exc: Exception) -> TelegramDeliveryError:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return TelegramDeliveryError(f"Telegram {endpoint} failed with HTTP {status}")
        return TelegramDeliveryError(
            f"Telegram {endpoint} request failed: {self._redact(str(exc))}"
        )

    def _send_with_retry(
        self,
        endpoint: str,
        timeout: float = 20.0,
        **kwargs,
    ) -> dict[str, Any]:
        client = self._http()
        url = f"{self._base_url()}/{endpoint}"
        resp: httpx.Response | None = None
        for attempt in range(2):
            try:
                resp = client.post(url, timeout=timeout, **kwargs)
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt == 0:
                    self._sleep(retry_delay_for(resp, default=1.0, cap=MAX_RETRY_AFTER_SECONDS))
                    continue
                resp.raise_for_status()
                break
            except httpx.HTTPError as exc:
                if attempt == 0 and isinstance(exc, httpx.TransportError):
                    self._sleep(1.0)
                    continue
                raise self._sanitize_error(endpoint, exc) from None
        if resp is None:
            return {}

        try:
            data = resp.json()
        except ValueError:
            raise TelegramDeliveryError(f"Telegram {endpoint} returned invalid JSON") from None
        if isinstance(data, dict) and data.get("ok") is False:
            description = self._redact(str(data.get("description") or "unknown error"))
            raise TelegramDeliveryError(f"Telegram {endpoint} failed: {description}")
        return data if isinstance(data, dict) else {}

    def _post_message(
        self,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return self._send_with_retry("sendMessage", json=payload)

    def _post_document(
        self,
        filename: str,
        content: bytes,
        caption: str,
        content_type: str = "text/html",
        parse_mode: str | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data: dict[str, str] = {
            "chat_id": self.chat_id,
            "caption": caption if parse_mode else _truncate(caption, 950),
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        if reply_markup is not None:
            data["reply_markup"] = json.dumps(reply_markup)
        files = {"document": (filename, content, content_type)}
        return self._send_with_retry("sendDocument", timeout=30.0, data=data, files=files)

    @staticmethod
    def _extract_message_id(resp: dict[str, Any]) -> int | None:
        result = resp.get("result")
        if isinstance(result, dict) and isinstance(result.get("message_id"), int):
            return int(result["message_id"])
        return None

    def send_text(self, text: str, reply_markup: dict[str, Any] | None = None) -> int | None:
        return self._extract_message_id(self._post_message(text, reply_markup=reply_markup))

    def send_job_card(self, job: JobRecord) -> int | None:
        return self.send_text(format_job_card(job), reply_markup=build_job_keyboard(job))

    def send_pdf(
        self,
        pdf_path: Path,
        caption: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> int | None:
        resp = self._post_document(
            filename=pdf_path.name,
            content=pdf_path.read_bytes(),
            caption=caption,
            content_type="application/pdf",
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return self._extract_message_id(resp)

    def edit_message(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        self._send_with_retry("editMessageText", json=payload)

    def delete_message(self, chat_id: str, message_id: int) -> None:
        payload: dict[str, Any] = {"chat_id": chat_id, "message_id": message_id}
        self._send_with_retry("deleteMessage", timeout=15.0, json=payload)

    def answer_callback(self, callback_query_id: str, text: str = "") -> None:
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = _truncate(text, 180)
        self._send_with_retry("answerCallbackQuery", timeout=15.0, json=payload)

    def set_commands(self, commands: list[dict[str, str]]) -> None:
        self._send_with_retry("setMyCommands", timeout=15.0, json={"commands": commands})

    def get_updates(
        self,
        offset: int | None = None,
        timeout: int = 0,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": ["message", "callback_query"],
        }
        if offset is not None:
            payload["offset"] = offset
        data = self._send_with_retry("getUpdates", timeout=timeout + 15.0, json=payload)
        result = data.get("result")
        return result if isinstance(result, list) else []

    def send_instant_alerts(
        self,
        strong_fits: list[JobRecord],
        report_date: str,
        on_sent: Callable[[int], None] | None = None,
        on_message_sent: Callable[[int, int], None] | None = None,
    ) -> int:
        if not strong_fits:
            return 0

        if len(strong_fits) > self.flood_threshold:
            header = f"🔥 <b>{len(strong_fits)} Strong Fits · {html.escape(report_date)}</b>"
            lines = [header, "", *(_format_digest_line(job) for job in strong_fits)]
            for chunk in _chunk_lines(lines):
                self._post_message(chunk)
            report_html = render_mobile_report(
                jobs=strong_fits,
                report_date=report_date,
                summary_counts={
                    "strong_fit": len(strong_fits),
                    "worth_a_shot": 0,
                    "borderline": 0,
                },
            )
            self._post_document(
                filename=f"hungrier_strong_fits_{report_date}.html",
                content=report_html.encode("utf-8"),
                caption=f"{len(strong_fits)} strong matches batched into one report.",
            )
            if on_sent is not None:
                for job in strong_fits:
                    on_sent(job.id)
            return len(strong_fits)

        sent_count = 0
        for job in strong_fits:
            msg_id = self.send_job_card(job)
            if msg_id is not None and on_message_sent is not None:
                on_message_sent(msg_id, job.id)
            sent_count += 1
            if on_sent is not None:
                on_sent(job.id)
        return sent_count

    def send_evening_digest(
        self,
        digest_jobs: list[JobRecord],
        all_visible_jobs: list[JobRecord],
        report_date: str,
        summary_counts: dict[str, int],
        on_message_sent: Callable[[int, int], None] | None = None,
    ) -> None:
        strong_n = summary_counts.get("strong_fit", 0)
        worth_n = summary_counts.get("worth_a_shot", 0)
        border_n = summary_counts.get("borderline", 0)

        header_lines = [
            f"<b>hungrier · {html.escape(report_date)}</b>",
            f"🔥 {strong_n} Strong  |  📌 {worth_n} Worth a Shot  |  🔎 {border_n} Borderline",
        ]
        if not digest_jobs:
            header_lines.append("\nNo remaining un-notified matches today.")

        if len(digest_jobs) > self.flood_threshold:
            lines = [*header_lines, "", *(_format_digest_line(job) for job in digest_jobs)]
            for chunk in _chunk_lines(lines):
                self._post_message(chunk)
        else:
            self._post_message("\n".join(header_lines))
            for job in digest_jobs:
                msg_id = self.send_job_card(job)
                if msg_id is not None and on_message_sent is not None:
                    on_message_sent(msg_id, job.id)

        if all_visible_jobs:
            report_html = render_mobile_report(
                jobs=all_visible_jobs,
                report_date=report_date,
                summary_counts=summary_counts,
            )
            self._post_document(
                filename=f"hungrier_digest_{report_date}.html",
                content=report_html.encode("utf-8"),
                caption=f"Offline report ({len(all_visible_jobs)} jobs across all tiers).",
            )
