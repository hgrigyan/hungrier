# hungrier

A 100% local job finder that collects roles from LinkedIn public search and company ATS APIs (Greenhouse, Lever, Ashby), filters them with local multilingual embeddings and a local Ollama LLM rubric, and sends ranked alerts to Telegram.

No external AI API keys. No logged-in LinkedIn automation. No auto-submit.

## How it works

1. **Collect:** Pulls fresh jobs from LinkedIn guest search (`python-jobspy`) and public Greenhouse, Lever, and Ashby JSON feeds, then deduplicates into SQLite (preferring direct ATS apply links).
2. **Stage 0 (Rules):** Drops obvious senior/executive titles, blacklisted companies, and empty descriptions.
3. **Stage 1 (Embeddings):** Scores semantic fit locally with `BAAI/bge-m3` (supports English, Russian, Armenian, Hungarian, and more) against positive and negative role anchors.
4. **Stage 2 (Local LLM Judge):** Runs `qwen3:8b` in Ollama with a strict Pydantic JSON schema to extract constraints and 4 anchored 0-5 rubric sub-scores. Python computes the final calibrated 0-100% score and enforces hard guardrails.
5. **Notify and track:** Sends instant Telegram alerts for strong matches (>= 65%), sends an evening digest with a standalone offline HTML report, and provides a local FastAPI dashboard (`hungrier serve`).

## Fork and run with your own profile

1. Clone your fork and install dependencies with `uv`:
   ```bash
   uv sync --extra ml --dev
   ```
2. Copy the example config and secrets files (both are gitignored):
   ```bash
   cp config/profile.example.yaml config/profile.yaml
   cp .env.example .env
   ```
3. Edit `config/profile.yaml` with your education, skills, languages, location rules, and target anchors. Edit `config/sources.yaml` with your target locations and company boards.
4. Install [Ollama](https://ollama.com) and pull the local judge model:
   ```bash
   ollama pull qwen3:8b
   ```
5. Add your Telegram bot token and chat ID to `.env`, then run:
   ```bash
   uv run hungrier collect
   uv run hungrier run --dry-run
   ```

## Telegram bot, CV tailoring, and dashboard

* **Interactive Telegram bot:** Job cards include inline `Applied`, `Save`, `Deny` (with 1-tap reasons that feed bounded Top-K examples back into Ollama), and `Tailor CV` buttons. Run `uv run hungrier bot` (or install it as a background logon task via `uv run hungrier install-bot-task`) to handle button taps and commands (`/help`, `/status`, `/top`, `/saved`, `/applied`, `/tailor`, `/scan`, `/digest`). Queued taps made while your laptop sleeps also sync automatically on the next hourly run.
* **Per-job CV tailoring:** Copy `config/resume_bank.example.yaml` to `config/resume_bank.yaml` and place your parameterized `.docx` template at `config/resume_template.docx` (both gitignored). Tap `Tailor CV` on any Telegram card, reply `/tailor` to a card, use the local dashboard button, or run `uv run hungrier tailor <job_id>`. Every tailored skill, project, and metric is validated deterministically against your Master Bank, exported as a 1-page PDF (Word COM on Windows, LibreOffice fallback on Linux/macOS), and auto-cleaned locally after `retention_days` (default 2 days). Compare local models with `uv run hungrier benchmark-tailor --model <tag>`.
* **Local dashboard:** `uv run hungrier serve` binds to `127.0.0.1:8765` on your laptop for browsing full JDs and downloading tailored PDFs. For optional future Telegram Mini App access over 4G, expose localhost privately through a Cloudflare Tunnel.

## Architecture

Each subsystem lives in its own package under `src/hungrier/` (`collectors`, `scoring`, `storage`, `notify`, `runtime`, `web`) and communicates through typed models in `models.py` and `config.py`. Future modules such as per-job resume tailoring can read the same `ProfileConfig`, `JobRecord`, and `JobEvaluation` models without refactoring existing code.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

MIT
