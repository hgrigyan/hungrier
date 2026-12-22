from __future__ import annotations

import html
import time
from collections.abc import Callable

import httpx

from hungrier.models import JobRecord, JobTier, safe_http_url
from hungrier.notify.report import render_mobile_report

TELEGRAM_MAX_LEN = 3900


class TelegramDeliveryError(RuntimeError):
    pass


def _truncate(value: str, limit: int) -> str:
    cleaned = value.strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: max(0, limit - 3)]}..."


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


def format_instant_card(job: JobRecord) -> str:
    title = html.escape(_truncate(job.title, 180))
    company = html.escape(_truncate(job.company, 100))
    location = html.escape(_truncate(job.location or "Unspecified", 100))
    source = html.escape(job.source)
    url = html.escape(safe_http_url(job.apply_url), quote=True)
    score = job.score if job.score is not None else 0

    lines = [
        f"<b>STRONG FIT ({score}%) - {title}</b>",
        f"Company: {company} | {location} | {source}",
    ]
    if job.assessment is not None:
        if job.assessment.why_it_fits:
            why = "; ".join(
                html.escape(_truncate(item, 240)) for item in job.assessment.why_it_fits[:2]
            )
            lines.append(f"Why: {why}")
        if job.assessment.red_flags:
            flags = "; ".join(
                html.escape(_truncate(item, 200)) for item in job.assessment.red_flags[:2]
            )
            lines.append(f"Flags: {flags}")
        if job.assessment.work_auth_note:
            lines.append(f"Work auth: {html.escape(_truncate(job.assessment.work_auth_note, 200))}")
    lines.append(f'<a href="{url}">Open application</a>')
    return _truncate("\n".join(lines), TELEGRAM_MAX_LEN)


def _format_digest_line(job: JobRecord) -> str:
    tag = "STRONG" if job.tier == JobTier.STRONG_FIT else "SHOT"
    score = job.score if job.score is not None else 0
    title = html.escape(_truncate(job.title, 140))
    company = html.escape(_truncate(job.company, 80))
    location = html.escape(_truncate(job.location or "Unspecified", 80))
    url = html.escape(safe_http_url(job.apply_url), quote=True)
    note = ""
    if job.assessment and job.assessment.why_it_fits:
        note = f"\n  {html.escape(_truncate(job.assessment.why_it_fits[0], 220))}"
    return (
        f'[{tag} {score}%] <b>{title}</b> at {company} ({location}) <a href="{url}">Apply</a>{note}'
    )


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
        self.flood_threshold = flood_threshold
        self._sleep = sleep_fn

    def _base_url(self) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}"

    def _sanitize_error(self, endpoint: str, exc: Exception) -> TelegramDeliveryError:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return TelegramDeliveryError(f"Telegram {endpoint} failed with HTTP {status}")
        cleaned = str(exc).replace(self.bot_token, "[REDACTED]")
        return TelegramDeliveryError(f"Telegram {endpoint} request failed: {cleaned}")

    def _send_with_retry(
        self,
        client: httpx.Client,
        endpoint: str,
        **kwargs,
    ) -> None:
        url = f"{self._base_url()}/{endpoint}"
        for attempt in range(2):
            try:
                resp = client.post(url, **kwargs)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                    self._sleep(1.0)
                    continue
                resp.raise_for_status()
                return
            except httpx.HTTPError as exc:
                if attempt == 0 and isinstance(exc, httpx.TransportError):
                    self._sleep(1.0)
                    continue
                raise self._sanitize_error(endpoint, exc) from None

    def _post_message(self, client: httpx.Client, text: str) -> None:
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        self._send_with_retry(client, "sendMessage", json=payload)

    def _post_document(
        self,
        client: httpx.Client,
        filename: str,
        content: bytes,
        caption: str,
    ) -> None:
        data = {"chat_id": self.chat_id, "caption": _truncate(caption, 900)}
        files = {"document": (filename, content, "text/html")}
        self._send_with_retry(client, "sendDocument", data=data, files=files)

    def send_instant_alerts(
        self,
        strong_fits: list[JobRecord],
        report_date: str,
        on_sent: Callable[[int], None] | None = None,
    ) -> int:
        if not strong_fits:
            return 0

        def _dispatch(client: httpx.Client) -> int:
            if len(strong_fits) > self.flood_threshold:
                header = f"<b>{len(strong_fits)} strong fits found ({html.escape(report_date)})</b>"
                lines = [header, *(_format_digest_line(job) for job in strong_fits)]
                for chunk in _chunk_lines(lines):
                    self._post_message(client, chunk)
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
                    client,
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
                self._post_message(client, format_instant_card(job))
                sent_count += 1
                if on_sent is not None:
                    on_sent(job.id)
            return sent_count

        if self._client is not None:
            return _dispatch(self._client)
        with httpx.Client(timeout=25.0) as client:
            return _dispatch(client)

    def send_evening_digest(
        self,
        digest_jobs: list[JobRecord],
        all_visible_jobs: list[JobRecord],
        report_date: str,
        summary_counts: dict[str, int],
    ) -> None:
        strong_n = summary_counts.get("strong_fit", 0)
        worth_n = summary_counts.get("worth_a_shot", 0)
        border_n = summary_counts.get("borderline", 0)

        lines = [
            f"<b>hungrier daily digest ({html.escape(report_date)})</b>",
            f"Strong Fit: {strong_n} | Worth a Shot: {worth_n} | Borderline: {border_n}",
        ]
        if digest_jobs:
            lines.append("")
            lines.extend(_format_digest_line(job) for job in digest_jobs)
        else:
            lines.append("No remaining un-notified matches today.")

        def _dispatch(client: httpx.Client) -> None:
            for chunk in _chunk_lines(lines):
                self._post_message(client, chunk)

            if all_visible_jobs:
                report_html = render_mobile_report(
                    jobs=all_visible_jobs,
                    report_date=report_date,
                    summary_counts=summary_counts,
                )
                self._post_document(
                    client,
                    filename=f"hungrier_digest_{report_date}.html",
                    content=report_html.encode("utf-8"),
                    caption=f"Offline report ({len(all_visible_jobs)} jobs across all tiers).",
                )

        if self._client is not None:
            _dispatch(self._client)
            return
        with httpx.Client(timeout=30.0) as client:
            _dispatch(client)
