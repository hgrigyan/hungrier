# What Hayk decided

AI coding assistants wrote most of the boilerplate and implementation code in this repository. Hayk Grigoryan directed the project from scratch: defined the problem and scope, made every product and architectural call, challenged scoring formulas and VRAM budgets, wrote the core Stage 1 embedding math (`compute_anchor_scores`, `passes_embedding_gate`) and Stage 2 rubric math (`compute_rubric_score`, `assign_tier_with_guardrails`), tested the bot and generated PDFs live, and triaged every audit finding.

This document was compiled by reviewing the full development conversation and git history.

## Hayk's own ideas

| Idea | What became of it |
|---|---|
| Skip full auto-apply to avoid LinkedIn bans; build a smart daily job finder first and leave ATS form-field checking for a separate tool later | Core architecture: public LinkedIn guest search + unauthenticated Greenhouse/Lever/Ashby JSON boards with zero logged-in automation or auto-submit |
| Run 100% locally on a laptop instead of paying for cloud AI APIs, while keeping it clean enough for anyone to fork | Local CPU `BAAI/bge-m3` embeddings + local Ollama `qwen3:8b`, MIT license, and gitignored `profile.yaml` / `resume_bank.yaml` with generic `.example` files committed |
| Generalize language filtering instead of hardcoding one language | Replaced `hungarian_required` with configurable `blocked_mandatory_languages` (`blocked_language_required`) so any forker can filter arbitrary mandatory languages |
| Redesign Telegram alerts and evening digests into concise cards with interactive `Applied`, `Save`, and `Deny` buttons that teach the local judge over time | Rebuilt `notify/telegram.py` and added `notify/bot.py` (`hungrier bot`) with in-place card edits, 1-tap deny reasons, slash commands (`/help`, `/status`, `/top`, `/saved`, `/applied`, `/scan`, `/digest`), and sleep-safe update draining |
| Question whether piling past feedback into the prompt would bloat context and make an 8B model hallucinate or ignore it | Replaced unbounded history with O(1) bounded Top-K retrieval (`scoring/feedback.py`: at most 3 relevant Denied + 2 relevant Applied past roles per scoring call) |
| Retire `--lan` from the local web dashboard once Telegram already works over 4G anywhere | Removed `--lan` and `DASHBOARD_TOKEN`, keeping `hungrier serve` strictly localhost-only (`127.0.0.1:8765`) with Cloudflare Tunnel noted as an optional future Mini App path |
| Add on-demand per-job CV tailoring that keeps the exact 1-page visual design untouched and triggers by replying `/tailor` to any job card in Telegram | Built `hungrier.tailor` with parameterized `.docx` rendering (`docxtpl`), Word COM / LibreOffice PDF export, 1-page `pypdf` verification, `Tailor CV` inline buttons, and `reply_to_message` `/tailor` resolution |
| Auto-delete local tailored CV files after 2 days so disk space does not grow indefinitely | Added `retention_days: 2` cleanup on `hungrier run` and new tailor calls while preserving SQLite score history and delivered PDFs in Telegram chat |
| Show a live progress message after hitting `/tailor` with expected wait time, then delete it once the tailored PDF arrives | Added `[1/4]` through `[4/4]` live in-place status edits in `notify/bot.py` + automatic `deleteMessage` cleanup on finish |
| Add `/original` to the bot so the default un-tailored CV PDF can be grabbed on a phone anytime | Added `/original` backed by a SHA-256 cached default PDF under `data/resumes/.base_cv/` (exempt from 2-day tailored-CV cleanup) |
| Add `/off` and `/on` Telegram commands to pause hourly scans/GPU ranking during gaming or local model training, automatically resuming on reboot so forgetting `/on` never leaves it stuck off | Added `/off` (persists current OS boot ID in `app_state` and unloads Ollama models from VRAM) and `/on`; `is_scanner_paused()` auto-clears whenever the OS boot ID changes (`BootId` registry counter on Windows, `/proc/sys/kernel/random/boot_id` on Linux) |
| Build a modular codebase where future stages can be added without refactoring the core | Split subsystems cleanly into `collectors`, `scoring`, `tailor`, `storage`, `notify`, `runtime`, and `web` sharing typed Pydantic models |

## Found by testing it live

- **First `qwen3:8b` digest had too many false positives:** Triggered a 3-auditor review and a full rubric overhaul (PR #4: causal JSON field order, `<untrusted_job_posting>` prompt-injection delimiters, stricter primary-coding rules, broad-remote `Borderline` guardrail, head+tail `1500+2500` char embeddings, and a 14-case benchmark hitting 13/14 exact matches and 0/9 false-positive traps).
- **First live tailored CV jumped `55% -> 71%` without earning it:** Hayk inspected the generated PDF and called out that adding a single keyword (`C++`) on a 4-keyword JD inflated the score by 16 points while semantic similarity barely moved (`0.576 -> 0.577`), projects did not swap, and section divider lines were missing. That led to PR #8: small-JD keyword damping (`< 6` keywords), per-group skill-row allowlisting, a higher bullet character cap, stricter project-swapping and student-tone prompt rules, and exact 1:1 `.docx` divider lines (`57% -> 73%` with real project swaps and `0.576 -> 0.594` semantic gain).
- **Project links in the exported PDF were not clickable:** Caught while checking the generated CV on mobile/desktop; fixed in PR #12 using real OOXML external hyperlinks (`docxtpl` `RichText`) verified via `pypdf` `/URI` annotations.
- **Independent audit caught silent benchmark leaks and a `RichText` scoring bug:** Hayk challenged an early `gemma4:e4b` vs `qwen3:8b` comparison and requested a fresh-eyes audit, which caught test-set phrase leakage, 100% CPU fallback distorting latency, and `extract_docx_text()` silently skipping hyperlinked project headers since PR #12. Fixing those and running a clean held-out GPU benchmark (`qwen3:8b` vs `gemma4:e4b` vs `qwen3.5:9b`) showed `gemma4:e4b` won Stage 2 scoring (`14/14` at `1.5s/JD` on GPU) while `qwen3.5:9b` won held-out CV tailoring (`5/6` generated, `+3.0%` avg lift, 0 retries).
- **Unpinning all project slots:** Decided every project in the Master Bank should stay swappable rather than pinning a default slot, so SWE/backend/Java roles can pull in stronger coding projects.

## Choices between options

AI laid out options and tradeoffs; Hayk chose or pushed back:

- **Two-stage filtering + 4-rubric scoring (`qwen3:8b`)** over raw embedding thresholds or holistic 0-100 LLM scoring, after questioning how the 65% threshold actually worked.
- **3-tier alerting** (`Strong Fit` instant push, `Worth a Shot` evening digest, `Borderline` silent HTML report + dashboard, `Reject` dropped) with battery-aware AC-only GPU scoring and sleep/wake catch-up.
- **Grounded Master Bank + deterministic allowlist + prose metric/tool validator** over letting `qwen3:8b` infer and inject unlisted skills into the PDF, specifically because 8B models already showed small hallucinations during job ranking. Unverified JD skills are surfaced separately as optional suggestions.
- **Parameterized `.docx` (`docxtpl`) + local Word COM PDF export (LibreOffice fallback)** over Typst, to keep editable `.docx` outputs and avoid maintaining Typst layouts.
- **Calibrated Hybrid ATS score (65% exact JD keyword coverage + 35% normalized `[0.45, 0.65]` `bge-m3` cosine)** over an uncalibrated 55/45 split or pure cosine threshold, after insisting on a low-compute CPU calibration check against real database jobs first.
- **Bounded Top-K few-shot examples + strict schema + validator** over LoRA/QLoRA fine-tuning, keeping Day-1 usability, instant bank updates, and easy model swaps (`qwen3:8b` vs `gemma4`) while saving SQLite history for potential future experiments.
- **Split local models (`gemma4:e4b` for Stage 2 scoring + `qwen3.5:9b` for CV tailoring) with a Telegram model switcher** over forcing a single model for both stages, once the held-out GPU benchmark showed a clear gap on both tasks.
- **Reduced `tailor` context budget (`num_ctx=6144`, `num_predict=2048`)** over `8192`, keeping VRAM tight on an 8 GB GPU while preventing JSON truncation on richer schemas.
- **On-demand CV tailoring** over auto-tailoring every Strong Fit during hourly runs.
- **Staying local on laptop** over moving to a CPU-only free VPS (avoiding slow CPU 8B inference and cloud datacenter IP rate limits on LinkedIn).
- **Native inline execution** over opaque autonomous subagents during core build milestones so Hayk stayed in control of the architecture and learned the pipeline.

## Keeping it honest

- Ordered a dedicated 3-auditor check for secret/env leaks, bent tests written just to pass, hidden security/logic bugs, live `qwen3:8b` mistakes, and code quality, then personally triaged which findings were worth implementing (PRs #2-#4).
- Ordered a full `git-filter-repo` history scrub so zero early test PII or personal email metadata remained anywhere in the public git history.
- Enforced strict test-driven development, GitHub Actions CI (`ruff` + `pytest`), clean feature branches, and real merge commits with no rebases.
- Enforced zero AI slop, zero em-dashes, byte-level clean CV checks, minimal non-obvious comments, and DRY reusable helpers across the repo.
