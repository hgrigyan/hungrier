from pathlib import Path
from typing import Any

from hungrier.config import load_config
from hungrier.models import JobEvaluation, JobStatus, JobTier, LLMJobAssessment, RawJob, RunSummary
from hungrier.notify.bot import BOT_COMMANDS, TelegramBotHandler
from hungrier.storage.db import JobRepository


class _FakeNotifier:
    def __init__(self, updates: list[dict[str, Any]] | None = None) -> None:
        self.chat_id = "12345"
        self.updates = updates or []
        self.sent_texts: list[tuple[str, dict | None]] = []
        self.sent_cards: list[int] = []
        self.sent_pdfs: list[tuple[Path, str, dict | None]] = []
        self.edited: list[tuple[str, int, str, dict | None]] = []
        self.deleted: list[tuple[str, int]] = []
        self.answered: list[tuple[str, str]] = []
        self.commands_set: list[dict[str, str]] = []

    def get_updates(self, offset: int | None = None, timeout: int = 0) -> list[dict[str, Any]]:
        if offset is None:
            return list(self.updates)
        return [u for u in self.updates if u["update_id"] >= offset]

    def send_text(self, text: str, reply_markup: dict | None = None) -> int | None:
        self.sent_texts.append((text, reply_markup))
        return 100 + len(self.sent_texts)

    def send_job_card(self, job) -> int | None:
        self.sent_cards.append(job.id)
        return 200 + len(self.sent_cards)

    def send_pdf(
        self,
        pdf_path: Path,
        caption: str,
        reply_markup: dict | None = None,
    ) -> None:
        self.sent_pdfs.append((pdf_path, caption, reply_markup))

    def edit_message(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: dict | None = None,
    ) -> None:
        self.edited.append((chat_id, message_id, text, reply_markup))

    def delete_message(self, chat_id: str, message_id: int) -> None:
        self.deleted.append((chat_id, message_id))

    def answer_callback(self, callback_query_id: str, text: str = "") -> None:
        self.answered.append((callback_query_id, text))

    def set_commands(self, commands: list[dict[str, str]]) -> None:
        self.commands_set = commands


def _setup(tmp_path: Path):
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(
        config_dir=repo_config,
        profile_path=repo_config / "profile.example.yaml",
    )
    cfg.settings.db_path = tmp_path / "bot.db"
    cfg.secrets.telegram_chat_id = "12345"
    repo = JobRepository(cfg.resolved_db_path())
    repo.init_schema()
    jid, _ = repo.upsert_job(
        RawJob(
            source="greenhouse",
            external_id="gh-b1",
            url="https://boards.greenhouse.io/wise/1",
            apply_url="https://boards.greenhouse.io/wise/1",
            title="ML Engineering Intern",
            company="Wise",
            location="Budapest, Hungary",
            description="Python and PyTorch ML internship.",
        )
    )
    repo.save_evaluation(
        jid,
        JobEvaluation(
            score=85,
            tier=JobTier.STRONG_FIT,
            assessment=LLMJobAssessment(
                why_it_fits=["Python + PyTorch match"],
                red_flags=[],
                role_category="ml_ai",
                blocked_language_required="none",
                is_actual_programming=True,
                seniority_fit="intern_entry",
                work_auth_note="Budapest hybrid",
                work_auth_eligibility="eligible",
                skills_overlap=5,
                seniority_fit_score=5,
                role_alignment=5,
                practical_fit=5,
            ),
        ),
    )
    return cfg, repo, jid


def test_bot_inline_callbacks_apply_deny_undo_and_ignore_stranger(tmp_path: Path) -> None:
    cfg, repo, jid = _setup(tmp_path)
    notifier = _FakeNotifier()
    handler = TelegramBotHandler(cfg, repo, notifier)

    handler.handle_update(
        {
            "update_id": 1,
            "callback_query": {
                "id": "cb-stranger",
                "data": f"act:apply:{jid}",
                "message": {"message_id": 50, "chat": {"id": 999999}},
            },
        }
    )
    assert repo.get_job(jid).user_status == JobStatus.NEW
    assert notifier.edited == []

    handler.handle_update(
        {
            "update_id": 2,
            "callback_query": {
                "id": "cb-apply",
                "data": f"act:apply:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    assert repo.get_job(jid).user_status == JobStatus.APPLIED
    assert "APPLIED" in notifier.edited[-1][2]

    handler.handle_update(
        {
            "update_id": 3,
            "callback_query": {
                "id": "cb-undo",
                "data": f"act:undo:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    assert repo.get_job(jid).user_status == JobStatus.NEW

    handler.handle_update(
        {
            "update_id": 4,
            "callback_query": {
                "id": "cb-deny-ask",
                "data": f"act:deny_ask:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    kb = notifier.edited[-1][3]
    assert kb is not None
    assert "act:deny:" in str(kb)

    handler.handle_update(
        {
            "update_id": 5,
            "callback_query": {
                "id": "cb-deny",
                "data": f"act:deny:{jid}:not_coding",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    denied = repo.get_job(jid)
    assert denied.user_status == JobStatus.BAD_MATCH
    assert denied.feedback_note == "Not Coding"
    assert "DENIED (Not Coding)" in notifier.edited[-1][2]

    handler.handle_update(
        {
            "update_id": 6,
            "callback_query": {
                "id": "cb-undo-2",
                "data": f"act:undo:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    reset_job = repo.get_job(jid)
    assert reset_job.user_status == JobStatus.NEW
    assert reset_job.feedback_note == ""

    handler.handle_update(
        {
            "update_id": 7,
            "callback_query": {
                "id": "cb-save",
                "data": f"act:save:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    assert repo.get_job(jid).user_status == JobStatus.SAVED
    assert "SAVED" in notifier.edited[-1][2]

    handler.handle_update(
        {
            "update_id": 8,
            "callback_query": {
                "id": "cb-back",
                "data": f"act:back:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    assert "act:deny:" not in str(notifier.edited[-1][3])


def test_bot_commands_help_status_top_applied_scan_and_offset_drain(tmp_path: Path) -> None:
    cfg, repo, jid = _setup(tmp_path)
    updates = [
        {"update_id": 100, "message": {"chat": {"id": 12345}, "text": "/help@hungrier_bot"}},
        {"update_id": 101, "message": {"chat": {"id": 12345}, "text": "/status"}},
        {"update_id": 102, "message": {"chat": {"id": 12345}, "text": "/top"}},
        {"update_id": 103, "message": {"chat": {"id": 12345}, "text": "/saved"}},
        {"update_id": 104, "message": {"chat": {"id": 12345}, "text": "/applied"}},
        {"update_id": 105, "message": {"chat": {"id": 12345}, "text": "/scan"}},
        {"update_id": 106, "message": {"chat": {"id": 12345}, "text": "/digest"}},
    ]
    notifier = _FakeNotifier(updates=updates)
    scan_calls = 0
    digest_calls = 0

    def _fake_scan() -> RunSummary:
        nonlocal scan_calls
        scan_calls += 1
        return RunSummary(collected_new=2, stage2_scored=1, strong_fits=1)

    def _fake_digest() -> None:
        nonlocal digest_calls
        digest_calls += 1

    handler = TelegramBotHandler(
        cfg,
        repo,
        notifier,
        scan_fn=_fake_scan,
        digest_fn=_fake_digest,
    )
    processed = handler.drain_pending_updates()

    assert processed == 7
    assert repo.get_state("telegram_update_offset") == "107"
    assert scan_calls == 1
    assert digest_calls == 1
    assert jid in notifier.sent_cards
    all_text = "\n".join(text for text, _ in notifier.sent_texts)
    assert "/help" in all_text
    assert "/scan" in all_text
    assert "\u2014" not in all_text
    assert len(BOT_COMMANDS) >= 6
    assert handler.drain_pending_updates() == 0


def test_bot_tailor_button_reply_command_skip_force_and_auth(tmp_path: Path) -> None:
    from hungrier.tailor.llm_tailor import InferredSkillSuggestion
    from hungrier.tailor.service import TailorResult

    cfg, repo, jid = _setup(tmp_path)
    pdf_file = tmp_path / "CV_Test_Wise_ML.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    notifier = _FakeNotifier()
    calls: list[tuple[int, bool]] = []

    def _fake_tailor(job_id: int, force: bool) -> TailorResult:
        calls.append((job_id, force))
        if not force and len(calls) == 1:
            return TailorResult(
                job_id=job_id,
                job_title="ML Engineering Intern",
                company="Wise",
                model_used="qwen3:8b",
                status="skipped_already_strong",
                base_score=86,
                tailored_score=86,
                base_kw_matched=5,
                tailored_kw_matched=5,
                total_jd_keywords=5,
                base_semantic=0.61,
                tailored_semantic=0.61,
                page_count=1,
                note="Base CV is already strong.",
            )
        return TailorResult(
            job_id=job_id,
            job_title="ML Engineering Intern",
            company="Wise",
            model_used="qwen3:8b",
            status="generated",
            base_score=62,
            tailored_score=83,
            base_kw_matched=4,
            tailored_kw_matched=6,
            total_jd_keywords=7,
            base_semantic=0.54,
            tailored_semantic=0.59,
            page_count=1,
            pdf_path=pdf_file,
            changes=["Highlighted PyTorch VAE project"],
            inferred_suggestions=[
                InferredSkillSuggestion(skill="pytest", rationale="Unit-tested Python projects")
            ],
        )

    handler = TelegramBotHandler(cfg, repo, notifier, tailor_fn=_fake_tailor)

    handler.handle_update(
        {
            "update_id": 200,
            "message": {"chat": {"id": 999999}, "text": f"/tailor {jid}"},
        }
    )
    assert calls == []

    handler.handle_update(
        {
            "update_id": 201,
            "callback_query": {
                "id": "cb-tailor-skip",
                "data": f"act:tailor:{jid}",
                "message": {"message_id": 50, "chat": {"id": 12345}},
            },
        }
    )
    assert calls == [(jid, False)]
    assert "act:tailor_force:" in str(notifier.sent_texts[-1][1])

    handler.handle_update(
        {
            "update_id": 202,
            "callback_query": {
                "id": "cb-tailor-force",
                "data": f"act:tailor_force:{jid}",
                "message": {"message_id": 51, "chat": {"id": 12345}},
            },
        }
    )
    assert calls[-1] == (jid, True)
    assert len(notifier.sent_pdfs) == 1
    assert "62% -> 83%" in notifier.sent_pdfs[0][1]
    assert "pytest" in notifier.sent_pdfs[0][1]
    assert "\u2014" not in notifier.sent_pdfs[0][1]

    repo.record_telegram_message(300, jid)
    handler.handle_update(
        {
            "update_id": 203,
            "message": {
                "chat": {"id": 12345},
                "text": "/tailor",
                "reply_to_message": {"message_id": 300},
            },
        }
    )
    assert len(notifier.sent_pdfs) == 2

    handler.handle_update(
        {
            "update_id": 204,
            "message": {
                "chat": {"id": 12345},
                "text": "/tailor",
                "reply_to_message": {"message_id": 99999},
            },
        }
    )
    assert "Reply /tailor to a job card" in notifier.sent_texts[-1][0]


def test_bot_async_tailor_does_not_block_and_handles_offline_ollama(tmp_path: Path) -> None:
    import threading

    from hungrier.runtime.ollama import OllamaUnavailableError

    cfg, repo, jid = _setup(tmp_path)
    notifier = _FakeNotifier()
    started = threading.Event()
    release = threading.Event()

    def _blocking_tailor(job_id: int, force: bool):
        started.set()
        release.wait(timeout=2.0)
        raise OllamaUnavailableError("Ollama is offline on your laptop. Start Ollama and retry.")

    handler = TelegramBotHandler(
        cfg,
        repo,
        notifier,
        tailor_fn=_blocking_tailor,
        async_tailor=True,
    )
    handler.handle_update(
        {
            "update_id": 300,
            "callback_query": {
                "id": "cb-async-1",
                "data": f"act:tailor:{jid}",
                "message": {"message_id": 60, "chat": {"id": 12345}},
            },
        }
    )
    assert started.wait(timeout=2.0)

    handler.handle_update(
        {
            "update_id": 301,
            "callback_query": {
                "id": "cb-async-2",
                "data": f"act:tailor:{jid}",
                "message": {"message_id": 60, "chat": {"id": 12345}},
            },
        }
    )
    assert any("Another CV tailoring job is running" in t for t, _ in notifier.sent_texts)

    release.set()
    for _ in range(40):
        if any("Ollama is offline" in t for t, _ in notifier.sent_texts):
            break
        threading.Event().wait(0.05)
    assert any("Ollama is offline on your laptop" in t for t, _ in notifier.sent_texts)


def test_bot_tailor_shows_live_progress_and_deletes_status_message(tmp_path: Path) -> None:
    from hungrier.tailor.service import TailorResult

    cfg, repo, jid = _setup(tmp_path)
    pdf_file = tmp_path / "CV_Progress.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    notifier = _FakeNotifier()

    def _progress_tailor(job_id: int, force: bool, on_progress=None) -> TailorResult:
        if on_progress is not None:
            on_progress("[1/4] Scoring base CV...")
            on_progress("[2/4] Generating tailored plan...")
        return TailorResult(
            job_id=job_id,
            job_title="ML Engineering Intern",
            company="Wise",
            model_used="qwen3:8b",
            status="generated",
            base_score=60,
            tailored_score=80,
            base_kw_matched=3,
            tailored_kw_matched=5,
            total_jd_keywords=6,
            base_semantic=0.54,
            tailored_semantic=0.59,
            page_count=1,
            pdf_path=pdf_file,
            changes=["Updated projects"],
        )

    handler = TelegramBotHandler(cfg, repo, notifier, tailor_fn=_progress_tailor)
    handler.handle_update(
        {
            "update_id": 400,
            "message": {"chat": {"id": 12345}, "text": f"/tailor {jid}"},
        }
    )

    assert len(notifier.sent_texts) == 1
    assert "30-90s" in notifier.sent_texts[0][0]
    assert any("[1/4]" in text for _, _, text, _ in notifier.edited)
    assert any("[2/4]" in text for _, _, text, _ in notifier.edited)
    assert len(notifier.sent_pdfs) == 1
    assert notifier.deleted == [("12345", 101)]


def test_bot_original_command_sends_default_cv_pdf_and_ignores_stranger(tmp_path: Path) -> None:
    cfg, repo, _ = _setup(tmp_path)
    orig_pdf = tmp_path / "CV_Default.pdf"
    orig_pdf.write_bytes(b"%PDF-1.4 default")
    notifier = _FakeNotifier()

    handler = TelegramBotHandler(cfg, repo, notifier, original_cv_fn=lambda: orig_pdf)
    handler.handle_update(
        {
            "update_id": 500,
            "message": {"chat": {"id": 999999}, "text": "/original"},
        }
    )
    assert notifier.sent_pdfs == []

    handler.handle_update(
        {
            "update_id": 501,
            "message": {"chat": {"id": 12345}, "text": "/original"},
        }
    )
    assert len(notifier.sent_pdfs) == 1
    assert notifier.sent_pdfs[0][0] == orig_pdf
    assert any(cmd["command"] == "original" for cmd in BOT_COMMANDS)


def test_format_tailor_caption_never_slices_html_tags_with_heavy_entities() -> None:
    from hungrier.notify.bot import _format_tailor_caption
    from hungrier.tailor.llm_tailor import InferredSkillSuggestion
    from hungrier.tailor.service import TailorResult

    res = TailorResult(
        job_id=1,
        job_title="C++ & Python " + ("&" * 60),
        company="Alpha " + ("&" * 50),
        model_used="qwen3:8b",
        status="generated",
        base_score=55,
        tailored_score=78,
        base_kw_matched=3,
        tailored_kw_matched=6,
        total_jd_keywords=7,
        base_semantic=0.54,
        tailored_semantic=0.60,
        page_count=1,
        changes=["&" * 100, "&" * 100, "&" * 100],
        inferred_suggestions=[
            InferredSkillSuggestion(skill="C# & .NET", rationale="Mentioned"),
            InferredSkillSuggestion(skill="Kubernetes", rationale="Mentioned"),
        ],
    )
    caption = _format_tailor_caption(res)
    assert len(caption) <= 950
    assert caption.count("<b>") == caption.count("</b>")
    assert caption.count("<i>") == caption.count("</i>")
    import re

    assert re.search(r"&(?!amp;|lt;|gt;|quot;|#x27;)", caption) is None


def test_bot_tailor_model_switch_command_and_inline_retry_button(tmp_path: Path) -> None:
    from hungrier.tailor.service import TailorResult

    cfg, repo, jid = _setup(tmp_path)
    pdf_file = tmp_path / "CV_ModelSwitch.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    notifier = _FakeNotifier()
    recorded: list[tuple[int, bool, str | None]] = []

    def _model_tailor(
        job_id: int,
        force: bool,
        on_progress=None,
        model_override: str | None = None,
    ) -> TailorResult:
        recorded.append((job_id, force, model_override))
        used = model_override or cfg.settings.tailor.ollama_model
        return TailorResult(
            job_id=job_id,
            job_title="ML Engineering Intern",
            company="Wise",
            model_used=used,
            status="generated",
            base_score=65,
            tailored_score=78,
            base_kw_matched=3,
            tailored_kw_matched=5,
            total_jd_keywords=6,
            base_semantic=0.55,
            tailored_semantic=0.61,
            page_count=1,
            pdf_path=pdf_file,
            changes=["Reordered coursework"],
        )

    handler = TelegramBotHandler(cfg, repo, notifier, tailor_fn=_model_tailor)

    handler.handle_update(
        {
            "update_id": 600,
            "message": {"chat": {"id": 12345}, "text": f"/tailor {jid} bogusmodel"},
        }
    )
    assert recorded == []
    assert "Unknown model" in notifier.sent_texts[-1][0]

    repo.record_telegram_message(700, jid)
    handler.handle_update(
        {
            "update_id": 601,
            "message": {
                "chat": {"id": 12345},
                "text": "/tailor gemma --force",
                "reply_to_message": {"message_id": 700},
            },
        }
    )
    assert recorded[-1] == (jid, True, "gemma4:e4b")
    assert "gemma4:e4b" in notifier.sent_pdfs[-1][1]
    pdf_kb = notifier.sent_pdfs[-1][2]
    assert pdf_kb is not None
    assert "act:tailor_alt:" in str(pdf_kb)
    assert "qwen3.5:9b" in str(pdf_kb)

    handler.handle_update(
        {
            "update_id": 602,
            "callback_query": {
                "id": "cb-alt-model",
                "data": f"act:tailor_alt:{jid}:0",
                "message": {"message_id": 701, "chat": {"id": 12345}},
            },
        }
    )
    assert recorded[-1] == (jid, True, "qwen3.5:9b")
    assert "qwen3.5:9b" in notifier.sent_pdfs[-1][1]


def test_bot_process_updates_isolates_exceptions_and_keeps_offset(tmp_path: Path) -> None:
    cfg, repo, _ = _setup(tmp_path)
    updates = [
        {"update_id": 800, "message": {"chat": {"id": 12345}, "text": "/scan"}},
        {"update_id": 801, "message": {"chat": {"id": 12345}, "text": "/help"}},
    ]
    notifier = _FakeNotifier(updates=updates)

    def _crashing_scan():
        raise RuntimeError("boom")

    handler = TelegramBotHandler(cfg, repo, notifier, scan_fn=_crashing_scan)

    orig_handle = handler.handle_update

    def _boom_on_first(update):
        if update["update_id"] == 800:
            raise ValueError("corrupted update")
        orig_handle(update)

    handler.handle_update = _boom_on_first  # type: ignore[method-assign]
    processed = handler.drain_pending_updates()

    assert processed == 2
    assert repo.get_state("telegram_update_offset") == "802"
    assert any("/help" in text for text, _ in notifier.sent_texts)


def test_bot_tailor_delivery_error_sends_fallback_and_deletes_progress(tmp_path: Path) -> None:
    from hungrier.notify.telegram import TelegramDeliveryError
    from hungrier.tailor.service import TailorResult

    cfg, repo, jid = _setup(tmp_path)
    pdf_file = tmp_path / "CV_Fail.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    class _FailingPdfNotifier(_FakeNotifier):
        def send_pdf(self, pdf_path: Path, caption: str, reply_markup: dict | None = None) -> None:
            raise TelegramDeliveryError("Telegram sendDocument failed with HTTP 400")

    notifier = _FailingPdfNotifier()

    def _ok_tailor(job_id: int, force: bool) -> TailorResult:
        return TailorResult(
            job_id=job_id,
            job_title="ML Engineering Intern",
            company="Wise",
            model_used="qwen3:8b",
            status="generated",
            base_score=60,
            tailored_score=80,
            base_kw_matched=3,
            tailored_kw_matched=5,
            total_jd_keywords=6,
            base_semantic=0.55,
            tailored_semantic=0.60,
            page_count=1,
            pdf_path=pdf_file,
        )

    handler = TelegramBotHandler(cfg, repo, notifier, tailor_fn=_ok_tailor)
    handler.handle_update(
        {
            "update_id": 810,
            "message": {"chat": {"id": 12345}, "text": f"/tailor {jid}"},
        }
    )
    assert any("Could not deliver" in text for text, _ in notifier.sent_texts)
    assert notifier.deleted == [("12345", 101)]
    assert handler._tailor_lock.locked() is False


def test_bot_top_uses_sql_tier_filter_beyond_30_borderline_jobs(tmp_path: Path) -> None:
    cfg, repo, strong_id = _setup(tmp_path)
    assessment = repo.get_job(strong_id).assessment
    assert assessment is not None
    repo.save_evaluation(
        strong_id,
        JobEvaluation(score=50, tier=JobTier.WORTH_A_SHOT, assessment=assessment),
    )
    for i in range(35):
        bid, _ = repo.upsert_job(
            RawJob(
                source="greenhouse",
                external_id=f"border-{i}",
                url=f"https://example.com/border-{i}",
                apply_url=f"https://example.com/border-{i}",
                title=f"Borderline Role {i}",
                company="OtherCo",
                location="Remote - EMEA",
                description="Borderline role description.",
            )
        )
        repo.save_evaluation(
            bid,
            JobEvaluation(score=75, tier=JobTier.BORDERLINE, assessment=assessment),
        )

    notifier = _FakeNotifier()
    handler = TelegramBotHandler(cfg, repo, notifier)
    handler.handle_update({"update_id": 820, "message": {"chat": {"id": 12345}, "text": "/top"}})
    assert notifier.sent_cards == [strong_id]


def test_bot_async_scan_guards_against_concurrent_runs(tmp_path: Path) -> None:
    import threading

    cfg, repo, _ = _setup(tmp_path)
    notifier = _FakeNotifier()
    started = threading.Event()
    release = threading.Event()

    def _slow_scan() -> RunSummary:
        started.set()
        release.wait(timeout=2.0)
        return RunSummary(collected_new=1, stage2_scored=1, strong_fits=1)

    handler = TelegramBotHandler(cfg, repo, notifier, scan_fn=_slow_scan, async_tailor=True)
    handler.handle_update({"update_id": 830, "message": {"chat": {"id": 12345}, "text": "/scan"}})
    assert started.wait(timeout=2.0)

    handler.handle_update({"update_id": 831, "message": {"chat": {"id": 12345}, "text": "/scan"}})
    assert any("already running" in text for text, _ in notifier.sent_texts)

    release.set()
    for _ in range(40):
        if any("Scan complete" in text for text, _ in notifier.sent_texts):
            break
        threading.Event().wait(0.05)
    assert any("Scan complete" in text for text, _ in notifier.sent_texts)


def test_bot_off_on_unloads_vram_blocks_scan_and_auto_resumes_after_reboot(tmp_path: Path) -> None:
    cfg, repo, _ = _setup(tmp_path)
    notifier = _FakeNotifier()
    current_boot = ["win-boot-359"]
    unloaded: list[str] = []
    scan_calls = 0

    class _SpyOllama:
        def health_check(self) -> bool:
            return True

        def unload_model(self, model: str) -> None:
            unloaded.append(model)

    def _spy_scan() -> RunSummary:
        nonlocal scan_calls
        scan_calls += 1
        return RunSummary(collected_new=1, stage2_scored=1, strong_fits=1)

    handler = TelegramBotHandler(
        cfg,
        repo,
        notifier,
        scan_fn=_spy_scan,
        ollama_gateway=_SpyOllama(),
        boot_id_fn=lambda: current_boot[0],
    )

    handler.handle_update({"update_id": 900, "message": {"chat": {"id": 999999}, "text": "/off"}})
    assert repo.is_scanner_paused("win-boot-359") is False

    handler.handle_update({"update_id": 901, "message": {"chat": {"id": 12345}, "text": "/off"}})
    assert repo.is_scanner_paused("win-boot-359") is True
    assert "gemma4:e4b" in unloaded
    assert "qwen3.5:9b" in unloaded
    assert "Scanner paused" in notifier.sent_texts[-1][0]

    handler.handle_update({"update_id": 902, "message": {"chat": {"id": 12345}, "text": "/status"}})
    assert "Scanner: Paused" in notifier.sent_texts[-1][0]

    handler.handle_update({"update_id": 903, "message": {"chat": {"id": 12345}, "text": "/scan"}})
    assert scan_calls == 0
    assert "Scanner is paused" in notifier.sent_texts[-1][0]

    current_boot[0] = "win-boot-360"
    handler.handle_update({"update_id": 904, "message": {"chat": {"id": 12345}, "text": "/status"}})
    assert "Scanner: Active" in notifier.sent_texts[-1][0]
    assert repo.get_state("paused_boot_id") == ""

    handler.handle_update({"update_id": 905, "message": {"chat": {"id": 12345}, "text": "/scan"}})
    assert scan_calls == 1

    handler.handle_update({"update_id": 906, "message": {"chat": {"id": 12345}, "text": "/off"}})
    assert repo.is_scanner_paused("win-boot-360") is True
    handler.handle_update({"update_id": 907, "message": {"chat": {"id": 12345}, "text": "/on"}})
    assert repo.is_scanner_paused("win-boot-360") is False
    assert "Scanner resumed" in notifier.sent_texts[-1][0]
    assert any(cmd["command"] == "off" for cmd in BOT_COMMANDS)
    assert any(cmd["command"] == "on" for cmd in BOT_COMMANDS)
