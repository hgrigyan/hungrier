from __future__ import annotations

import html

import httpx

from hungrier.models import JobRecord, JobTier, safe_http_url
from hungrier.notify.report import render_mobile_report

TELEGRAM_MAX_LEN = 3900


def _chunk_lines(lines: list[str], max_len: int = TELEGRAM_MAX_LEN) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        add_len = len(line) + 1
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
    title = html.escape(job.title)
    company = html.escape(job.company)
    location = html.escape(job.location or "Unspecified")
    source = html.escape(job.source)
    url = html.escape(safe_http_url(job.apply_url), quote=True)
    score = job.score if job.score is not None else 0

    lines = [
        f"<b>STRONG FIT ({score}%) - {title}</b>",
        f"Company: {company} | {location} | {source}",
    ]
    if job.assessment is not None:
        if job.assessment.why_it_fits:
            why = "; ".join(html.escape(item) for item in job.assessment.why_it_fits[:2])
            lines.append(f"Why: {why}")
        if job.assessment.red_flags:
            flags = "; ".join(html.escape(item) for item in job.assessment.red_flags[:2])
            lines.append(f"Flags: {flags}")
        if job.assessment.work_auth_note:
            lines.append(f"Work auth: {html.escape(job.assessment.work_auth_note)}")
    lines.append(f'<a href="{url}">Open application</a>')
    return "\n".join(lines)


def _format_digest_line(job: JobRecord) -> str:
    tag = "STRONG" if job.tier == JobTier.STRONG_FIT else "SHOT"
    score = job.score if job.score is not None else 0
    title = html.escape(job.title)
    company = html.escape(job.company)
    location = html.escape(job.location or "Unspecified")
    url = html.escape(safe_http_url(job.apply_url), quote=True)
    note = ""
    if job.assessment and job.assessment.why_it_fits:
        note = f"\n  {html.escape(job.assessment.why_it_fits[0])}"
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
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._client = client
        self.flood_threshold = flood_threshold

    def _base_url(self) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}"

    def _post_message(self, text: str) -> None:
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if self._client is not None:
            resp = self._client.post(f"{self._base_url()}/sendMessage", json=payload)
            resp.raise_for_status()
            return
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(f"{self._base_url()}/sendMessage", json=payload)
            resp.raise_for_status()

    def _post_document(self, filename: str, content: bytes, caption: str) -> None:
        data = {"chat_id": self.chat_id, "caption": caption}
        files = {"document": (filename, content, "text/html")}
        if self._client is not None:
            resp = self._client.post(f"{self._base_url()}/sendDocument", data=data, files=files)
            resp.raise_for_status()
            return
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{self._base_url()}/sendDocument", data=data, files=files)
            resp.raise_for_status()

    def send_instant_alerts(self, strong_fits: list[JobRecord], report_date: str) -> int:
        if not strong_fits:
            return 0
        if len(strong_fits) > self.flood_threshold:
            header = f"<b>{len(strong_fits)} strong fits found ({html.escape(report_date)})</b>"
            lines = [header, *(_format_digest_line(job) for job in strong_fits)]
            for chunk in _chunk_lines(lines):
                self._post_message(chunk)
            report_html = render_mobile_report(
                jobs=strong_fits,
                report_date=report_date,
                summary_counts={"strong_fit": len(strong_fits), "worth_a_shot": 0, "borderline": 0},
            )
            self._post_document(
                filename=f"hungrier_strong_fits_{report_date}.html",
                content=report_html.encode("utf-8"),
                caption=f"{len(strong_fits)} strong matches batched into one report.",
            )
            return len(strong_fits)

        for job in strong_fits:
            self._post_message(format_instant_card(job))
        return len(strong_fits)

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

        for chunk in _chunk_lines(lines):
            self._post_message(chunk)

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
