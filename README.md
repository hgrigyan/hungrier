# hungrier

A 100% local job finder and per-job CV tailor that pulls listings from LinkedIn public guest search and company ATS APIs (Greenhouse, Lever, Ashby, SmartRecruiters), ranks them with multilingual embeddings and a local Ollama rubric judge, learns from your Telegram taps, and generates 1-page tailored PDF resumes on demand.

No external AI API keys. No logged-in LinkedIn automation. No auto-submit.

## How it works

1. **Collect (`collectors`):** Pulls fresh listings from LinkedIn guest search (`python-jobspy`), public Greenhouse, Lever, Ashby, and SmartRecruiters JSON feeds, NoFluffJobs (`nofluffjobs.com`), and `staff.am`, then deduplicates into SQLite (`storage`) while upgrading duplicate LinkedIn postings to direct ATS apply links.
2. **Stage 0 Rules (`scoring/stage0.py`):** Filters out senior/executive titles, blacklisted companies, and tiny or empty descriptions.
3. **Stage 1 Embeddings (`scoring/embeddings.py`):** Scores head+tail job text locally on CPU with `BAAI/bge-m3` (supports English, Russian, Armenian, Hungarian, and more) against positive and negative role anchors.
4. **Stage 2 Local LLM Judge (`scoring/llm_judge.py`):** Runs `gemma4:e4b` in Ollama with a strict causal Pydantic JSON schema, prompt-injection delimiters, and bounded Top-K few-shot feedback (`scoring/feedback.py`, at most 3 Denied + 2 Applied past roles). Python computes the calibrated 0-100% score and enforces deterministic guardrails (work authorization, blocked mandatory languages, non-programming roles, broad-remote caps).
5. **Interactive Telegram Bot (`notify`):** Pushes instant cards for Strong Fits (>= 65%) and an evening digest with a standalone offline HTML report. Every card includes inline `Applied`, `Save`, `Deny` (with 1-tap reasons that feed back into future scoring), `Undo`, and `Tailor CV` buttons, plus commands `/help`, `/status`, `/top`, `/saved`, `/applied`, `/tailor` (with optional model override like `/tailor gemma`), `/original`, `/scan`, `/digest`, `/off` (pauses hourly scans/GPU ranking and frees Ollama VRAM for gaming or local training, auto-resuming on next reboot), and `/on`.
6. **On-Demand 1-Page CV Tailoring (`tailor`):** Tap `Tailor CV` or reply `/tailor [model]` to any card (or trigger from the local dashboard / CLI) to build a tailored 1-page CV with `qwen3.5:9b` (with one-tap inline retry using `gemma4:e4b`) that keeps your exact `.docx` layout (`docxtpl`):
   - Measures before/after alignment with a calibrated Hybrid ATS score (exact JD technical keyword coverage with small-JD damping + `BAAI/bge-m3` similarity).
   - Pulls strictly from your private verified Master Bank (`config/resume_bank.yaml`) with deterministic allowlist checks on skill rows, coursework, projects, and rewritten prose metrics/tools so zero unverified tools or fabricated numbers enter the PDF.
   - Surfaces strongly implied skills outside your bank separately as optional suggestions instead of inserting them silently.
   - Exports to PDF via isolated local Word COM on Windows (LibreOffice fallback on Linux/macOS), verifies exact 1-page fit with `pypdf`, streams live progress updates in Telegram, and deletes local generated files automatically after `retention_days` (default 2 days).

## Fork and run with your own profile

1. Clone your fork and install dependencies with `uv`:
   ```bash
   uv sync --extra ml --dev
   ```
2. Copy the example config, resume bank, template, and secrets files (all personal copies are gitignored):
   ```bash
   cp config/profile.example.yaml config/profile.yaml
   cp config/resume_bank.example.yaml config/resume_bank.yaml
   cp config/resume_template.example.docx config/resume_template.docx
   cp .env.example .env
   ```
3. Edit `config/profile.yaml` with your background, location/language rules, and target anchors. Edit `config/sources.yaml` (or gitignored `config/sources.local.yaml`) with your target queries and ATS company boards. Fill `config/resume_bank.yaml` with your verified projects, courses, and skills, and replace `config/resume_template.docx` with your parameterized `.docx` layout.
4. Install [Ollama](https://ollama.com) and pull the local models (`gemma4:e4b` for fast Stage 2 scoring, `qwen3.5:9b` for CV tailoring):
   ```bash
   ollama pull gemma4:e4b
   ollama pull qwen3.5:9b
   ```
5. Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to `.env`, then verify end-to-end:
   ```bash
   uv run hungrier collect
   uv run hungrier run --dry-run
   ```

## CLI commands

| Command | Purpose |
|---|---|
| `uv run hungrier run` | Drain queued Telegram taps, clean expired CVs, collect, score (defers GPU on battery), and send alerts/digest |
| `uv run hungrier collect` | Collect fresh LinkedIn and ATS listings into SQLite |
| `uv run hungrier score` | Run Stage 0, Stage 1 embeddings, and Stage 2 Ollama scoring |
| `uv run hungrier status` | Print DB counts, power state, last LinkedIn pull, and last digest |
| `uv run hungrier bot` | Run the interactive Telegram bot poller (`--once` to drain queued updates and exit) |
| `uv run hungrier tailor <job_id>` | Build a tailored 1-page CV for a specific job (`--force`, `--model <tag>`) |
| `uv run hungrier benchmark` | Evaluate the local judge against `tests/fixtures/golden_jds.json` |
| `uv run hungrier benchmark-tailor` | Compare CV tailoring models (e.g. `qwen3:8b` vs `gemma4:e4b`) on DB jobs |
| `uv run hungrier serve` | Launch the localhost-only web dashboard at `http://127.0.0.1:8765` |
| `uv run hungrier install-task` | Install the hidden hourly Windows Task Scheduler catch-up job (`HungrierHourlyRun`) |
| `uv run hungrier install-bot-task` | Install the hidden logon Windows Task Scheduler bot task (`HungrierTelegramBot`) |

## Architecture

Each subsystem lives in its own package under `src/hungrier/`:

- `collectors`: LinkedIn guest search (`python-jobspy`), async Greenhouse/Lever/Ashby/SmartRecruiters JSON clients, and NoFluffJobs / `staff.am` regional SSR collectors with strict location pre-filtering.
- `scoring`: Stage 0 rules, Stage 1 `BAAI/bge-m3` embeddings, Stage 2 Ollama rubric judge, bounded Top-K feedback retrieval, and battery-aware pipeline orchestration.
- `tailor`: Master Bank schema, Hybrid ATS scorer with SHA-256 base CV cache, grounded Ollama tailor + prose validator, `docxtpl`/Word/LibreOffice PDF renderer, and 2-day retention cleanup.
- `storage`: SQLite WAL repository (`jobs`, `app_state`, `tailored_resumes`, `telegram_messages`).
- `notify`: Telegram Bot API client, interactive command/callback handler, and standalone offline HTML digest renderer.
- `runtime`: Ollama gateway, Windows AC power detection, and hidden Task Scheduler XML installers.
- `web`: Localhost-only FastAPI dashboard with Host allowlisting, CSRF header checks, and path-safe PDF downloads.

See [docs/DECISIONS.md](docs/DECISIONS.md) for the product, ML, and engineering decisions behind the project, and [docs/IDEAS.md](docs/IDEAS.md) for the planned backlog.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

MIT
