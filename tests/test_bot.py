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
        self.edited: list[tuple[str, int, str, dict | None]] = []
        self.answered: list[tuple[str, str]] = []
        self.commands_set: list[dict[str, str]] = []

    def get_updates(self, offset: int | None = None, timeout: int = 0) -> list[dict[str, Any]]:
        if offset is None:
            return list(self.updates)
        return [u for u in self.updates if u["update_id"] >= offset]

    def send_text(self, text: str, reply_markup: dict | None = None) -> None:
        self.sent_texts.append((text, reply_markup))

    def send_job_card(self, job) -> None:
        self.sent_cards.append(job.id)

    def edit_message(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: dict | None = None,
    ) -> None:
        self.edited.append((chat_id, message_id, text, reply_markup))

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
