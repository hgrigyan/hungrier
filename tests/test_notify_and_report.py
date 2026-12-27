from pathlib import Path

import httpx
import respx

from hungrier.models import (
    JobEvaluation,
    JobRecord,
    JobStatus,
    JobTier,
    LLMJobAssessment,
    RawJob,
)
from hungrier.notify.report import render_mobile_report
from hungrier.notify.telegram import TelegramNotifier
from hungrier.storage.db import JobRepository


def _make_job(
    job_id: int,
    title: str = "ML Intern",
    company: str = "Wise",
    tier: JobTier = JobTier.STRONG_FIT,
    score: int = 85,
) -> JobRecord:
    return JobRecord(
        id=job_id,
        source="greenhouse",
        external_id=f"ext-{job_id}",
        dedup_key=f"{company.lower()}::{title.lower()}-{job_id}",
        url=f"https://example.com/jobs/{job_id}",
        apply_url=f"https://example.com/jobs/{job_id}/apply",
        title=title,
        company=company,
        location="Budapest, Hungary",
        workplace_type="hybrid",
        description="Python and PyTorch ML internship.",
        first_seen_at="2026-12-22T10:00:00+00:00",
        score=score,
        tier=tier,
        assessment=LLMJobAssessment(
            why_it_fits=["Python and PyTorch overlap"],
            red_flags=["40h/week schedule"],
            role_category="ml_ai",
            blocked_language_required="none",
            seniority_fit="intern_entry",
            is_actual_programming=True,
            work_auth_eligibility="eligible",
            work_auth_note="Budapest hybrid internship.",
            skills_overlap=5,
            seniority_fit_score=4,
            role_alignment=5,
            practical_fit=4,
        ),
    )


def test_render_mobile_report_is_self_contained_and_escapes_html() -> None:
    xss_job = _make_job(1, title="ML <script>alert(1)</script> Intern", company="Wise & Co")
    borderline = _make_job(2, title="EMEA Graduate Dev", tier=JobTier.BORDERLINE, score=72)
    html_doc = render_mobile_report(
        jobs=[xss_job, borderline],
        report_date="2026-12-22",
        summary_counts={"strong_fit": 1, "worth_a_shot": 0, "borderline": 1},
    )
    assert "<script src=" not in html_doc
    assert "<link rel=" not in html_doc
    assert "<script>alert(1)</script>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "Wise &amp; Co" in html_doc
    assert "\u2014" not in html_doc
    assert "Strong Fit" in html_doc
    assert "Borderline" in html_doc


def test_render_mobile_report_blocks_javascript_urls() -> None:
    bad_job = _make_job(1).model_copy(update={"apply_url": "javascript:alert(1)"})
    html_doc = render_mobile_report(
        jobs=[bad_job],
        report_date="2026-12-22",
        summary_counts={"strong_fit": 1, "worth_a_shot": 0, "borderline": 0},
    )
    assert "javascript:alert(1)" not in html_doc
    assert "href='#'" in html_doc


@respx.mock
def test_instant_alerts_send_cards_under_threshold_and_batch_over_threshold() -> None:
    msg_route = respx.post("https://api.telegram.org/botTEST/sendMessage").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    doc_route = respx.post("https://api.telegram.org/botTEST/sendDocument").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )

    notifier = TelegramNotifier(bot_token="TEST", chat_id="12345", flood_threshold=5)
    sent_small = notifier.send_instant_alerts(
        [_make_job(1), _make_job(2)],
        report_date="2026-12-22",
    )
    assert sent_small == 2
    assert msg_route.call_count == 2
    assert doc_route.call_count == 0
    first_payload = msg_route.calls[0].request.read().decode("utf-8")
    assert "inline_keyboard" in first_payload
    assert "act:apply:1" in first_payload
    assert "act:deny_ask:1" in first_payload
    assert "Budapest hybrid internship" not in first_payload

    msg_route.reset()
    doc_route.reset()

    many_jobs = [_make_job(i, title=f"Intern {i}") for i in range(1, 9)]
    sent_many = notifier.send_instant_alerts(many_jobs, report_date="2026-12-22")
    assert sent_many == 8
    assert msg_route.call_count == 1
    assert doc_route.call_count == 1


@respx.mock
def test_evening_digest_excludes_instant_pushed_and_applied_from_text_but_keeps_in_html(
    tmp_path: Path,
) -> None:
    repo = JobRepository(tmp_path / "digest.db")
    repo.init_schema()

    def _seed_scored(ext_id: str, title: str, tier: JobTier, score: int) -> int:
        jid, _ = repo.upsert_job(
            RawJob(
                source="greenhouse",
                external_id=ext_id,
                url=f"https://example.com/{ext_id}",
                apply_url=f"https://example.com/{ext_id}/apply",
                title=title,
                company="Wise",
                location="Budapest",
                description="Python ML internship.",
            )
        )
        repo.save_evaluation(
            jid,
            JobEvaluation(
                score=score,
                tier=tier,
                assessment=_make_job(jid, title=title, tier=tier, score=score).assessment,
            ),
        )
        return jid

    pushed_id = _seed_scored("j1", "Already Pushed Strong Fit", JobTier.STRONG_FIT, 90)
    repo.mark_instant_notified([pushed_id])

    applied_id = _seed_scored("j2", "Already Applied Role", JobTier.WORTH_A_SHOT, 60)
    repo.update_user_status(applied_id, JobStatus.APPLIED)

    _seed_scored("j3", "Worth Shot Backend Intern", JobTier.WORTH_A_SHOT, 58)
    _seed_scored("j4", "Borderline EMEA Dev", JobTier.BORDERLINE, 70)

    digest_jobs = repo.list_digest_candidates(since_iso=None)
    report_jobs = repo.list_report_jobs_since(since_iso=None)

    assert [j.title for j in digest_jobs] == ["Worth Shot Backend Intern"]
    assert len(report_jobs) == 4

    sent_texts: list[str] = []
    sent_docs: list[bytes] = []

    def _capture_msg(request: httpx.Request) -> httpx.Response:
        sent_texts.append(request.read().decode("utf-8"))
        return httpx.Response(200, json={"ok": True})

    def _capture_doc(request: httpx.Request) -> httpx.Response:
        sent_docs.append(request.read())
        return httpx.Response(200, json={"ok": True})

    respx.post("https://api.telegram.org/botTEST/sendMessage").mock(side_effect=_capture_msg)
    respx.post("https://api.telegram.org/botTEST/sendDocument").mock(side_effect=_capture_doc)

    notifier = TelegramNotifier(bot_token="TEST", chat_id="12345")
    notifier.send_evening_digest(
        digest_jobs=digest_jobs,
        all_visible_jobs=report_jobs,
        report_date="2026-12-22",
        summary_counts={"strong_fit": 1, "worth_a_shot": 2, "borderline": 1},
    )

    assert len(sent_texts) == 2
    assert "Worth Shot Backend Intern" in sent_texts[1]
    assert "act:apply:" in sent_texts[1]
    assert "Already Pushed Strong Fit" not in "".join(sent_texts)
    assert "Already Applied Role" not in "".join(sent_texts)
    assert len(sent_docs) == 1
    assert b"Already Pushed Strong Fit" in sent_docs[0]
    assert b"Borderline EMEA Dev" in sent_docs[0]


@respx.mock
def test_telegram_redacts_bot_token_on_error_and_marks_cards_incrementally() -> None:
    from hungrier.notify.telegram import TelegramDeliveryError, format_instant_card

    secret_token = "123456789:SUPER_SECRET_BOT_TOKEN_XYZ"
    call_count = 0

    def _fail_second(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            return httpx.Response(400, json={"ok": False, "description": "Bad Request"})
        return httpx.Response(200, json={"ok": True})

    respx.post(f"https://api.telegram.org/bot{secret_token}/sendMessage").mock(
        side_effect=_fail_second
    )
    notifier = TelegramNotifier(bot_token=secret_token, chat_id="12345", flood_threshold=5)
    marked: list[int] = []

    try:
        notifier.send_instant_alerts(
            [_make_job(1), _make_job(2)],
            report_date="2026-12-22",
            on_sent=marked.append,
        )
        raise AssertionError("Expected TelegramDeliveryError")
    except TelegramDeliveryError as exc:
        assert secret_token not in str(exc)

    assert marked == [1]

    huge_job = _make_job(3, title="X" * 5000)
    card = format_instant_card(huge_job)
    assert len(card) <= 3900


def test_telegram_chunk_lines_splits_oversized_single_line() -> None:
    from hungrier.notify.telegram import _chunk_lines

    chunks = _chunk_lines(["A" * 8000, "B" * 100], max_len=3900)
    assert len(chunks) >= 3
    assert all(len(chunk) <= 3900 for chunk in chunks)


@respx.mock
def test_telegram_handles_invalid_json_ok_false_and_429_retry_after() -> None:
    import pytest

    from hungrier.notify.telegram import TelegramDeliveryError

    sleeps: list[float] = []
    calls = 0

    def _rate_limited(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                json={"ok": False, "parameters": {"retry_after": 42}},
            )
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 7}})

    respx.post("https://api.telegram.org/botTEST/sendMessage").mock(side_effect=_rate_limited)
    notifier = TelegramNotifier(bot_token="TEST", chat_id="12345", sleep_fn=sleeps.append)
    try:
        msg_id = notifier.send_text("hello")
        assert msg_id == 7
        assert sleeps == [15.0]
        first_client = notifier._client
        assert first_client is not None

        respx.post("https://api.telegram.org/botTEST/sendMessage").mock(
            return_value=httpx.Response(200, content=b"not-json")
        )
        with pytest.raises(TelegramDeliveryError, match="invalid JSON"):
            notifier.send_text("bad json")
        assert notifier._client is first_client

        respx.post("https://api.telegram.org/botTEST/sendMessage").mock(
            return_value=httpx.Response(200, json={"ok": False, "description": "Bad token TEST"})
        )
        with pytest.raises(TelegramDeliveryError) as exc_info:
            notifier.send_text("ok false")
        assert "TEST" not in str(exc_info.value)
    finally:
        notifier.close()
    assert notifier._client is None


def test_format_job_card_preserves_valid_html_with_heavy_entities() -> None:
    import re

    from hungrier.notify.telegram import format_job_card

    job = _make_job(
        99,
        title="R&D " + ("&" * 100),
        company="A&B " + ("<" * 60),
    )
    card = format_job_card(job)
    assert len(card) <= 3900
    assert card.count("<b>") == card.count("</b>")
    assert re.search(r"&(?!amp;|lt;|gt;|quot;|#x27;)", card) is None
