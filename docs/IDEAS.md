# Future Ideas and Backlog

A running list of optional features, ML experiments, and infrastructure ideas discussed during `hungrier` development, along with context, trade-offs, and honest evaluation of when each is worth building.

---

## 1. Additional Job Sources and Regional Boards

- **Context:** Plug new collectors into the existing modular `JobSource` protocol:
  - Armenian remote tech board: `staff.am`
  - CEE / Budapest transparent-salary tech board: `nofluffjobs.com`
  - Hungarian student co-op (*diakszovetkezet*) boards (e.g., Schonherz) and `Profession.hu`
  - Expanded curated Greenhouse, Lever, and Ashby company slugs in `config/sources.yaml`
- **Evaluation:** **Highest ROI for landing interviews.** SmartRecruiters + 13 curated entry-level ATS boards, `nofluffjobs.com`, and `staff.am` are now shipped; `profession.hu` was skipped due to Cloudflare 403 challenge.
- **Status:** Done (Track 3 shipped in PRs #18-#20; Hungarian student co-op portals remain optional if an active endpoint is needed later).

---

## 2. Phase 2: ATS Form-Field Comparator / Autofill Extension (Chrome + Firefox)

- **Context:** Platforms like Greenhouse, Lever, Ashby, and Workday already try to auto-parse uploaded resumes, but frequently misplace descriptions or skip fields. Build a separate Manifest V3 browser extension that reads a local profile/bank JSON export (or read-only `127.0.0.1:8765` endpoint), compares auto-parsed form fields against ground truth, flags mismatches/gaps, and fixes them in one click. Always stops before Submit; never automates LinkedIn.
- **Evaluation:** **High real-world time saver** once core job discovery and CV tailoring are finalized. Keep decoupled from the core Python package (separate `extension/` directory).
- **Status:** Planned (Track 4).

---

## 3. Local LLM Model Benchmarks (CV Tailor and Stage 2 Scoring Judge)

- **Context:** Evaluate 8 GB VRAM open-weight models in Ollama (`qwen3:8b`, `gemma4:e4b`, `qwen3.5:9b`, and optionally `ministral-3:8b`) on GPU across both:
  - **Stage 2 job-scoring judge:** 14-case `golden_jds.json` suite (`uv run hungrier benchmark --model <tag>`).
  - **CV tailoring:** 6 to 8 held-out jobs with uniform `num_predict`, fixed `extract_docx_text()`, retry/fallback telemetry, and real `force=False` regression gating.
- **Evaluation:** Completed on GPU (`gemma4:e4b` won Stage 2 at `14/14` and `~1.5s/JD`; `qwen3.5:9b` won held-out CV tailoring at `5/6` generated, `+3.0%` avg lift, `0` retries). Keep `ministral-3:8b` as a future optional contender if needed.
- **Status:** Done (Tracks 1 and 2 shipped with split defaults and Telegram `/tailor <model>` + inline retry button).

---

## 4. Periodic LoRA / QLoRA Fine-Tuning (Unsloth / PEFT) or Calibration Head

- **Context:** Discussed as an alternative to bounded Top-K few-shot RAG for learning user preferences over time (`Applied` vs `Bad Match` + written rejection reasons in SQLite).
- **Evaluation:** **Data-gated; premature until 300 to 1,000 labeled outcomes exist.** Fine-tuning an 8B/9B model on a few dozen rows causes severe overfitting and catastrophic forgetting, and locks you into a single base model version. Bounded Top-K RAG works immediately with small data while SQLite passively collects the future training dataset.
- **Status:** Deferred until dataset volume justifies it (Track 6).

---

## 5. Embedding-Based Feedback Retrieval and Cross-Source Semantic Dedup

- **Context:**
  - Upgrade `scoring/feedback.py` from lexical token overlap to `BAAI/bge-m3` cosine similarity over stored job embeddings.
  - Add optional `embedding_sim >= 0.95` cross-source deduplication between LinkedIn and direct ATS boards.
- **Evaluation:** **Medium value.** Lexical overlap is plenty for small feedback histories; cosine retrieval becomes genuinely useful once 30 to 50+ feedback notes accumulate.
- **Status:** Deferred (Track 6).

---

## 6. 24/7 Cloud Hosting and Optional Free Cloud LLM API Backend

- **Context:** Run `hungrier` off-laptop so alerts and `/tailor` work while away from home:
  - **Oracle Cloud Always Free** (ARM instances, $0/month) + Linux `systemd` + LibreOffice PDF export.
  - **GitHub Student Developer Pack** (Azure for Students / DigitalOcean credits, subject to student verification).
  - **Hetzner Cloud** (~5-6 EUR/month EU VPS) or a spare always-on home laptop (residential IP avoids datacenter LinkedIn rate limits).
  - **Optional Cloud API Backend in `OllamaGateway`** (~30 lines): Gemini API free tier or Groq free tier so a CPU-only VPS scores and tailors in a few seconds instead of minutes.
  - **Caveat:** Datacenter IPs trigger LinkedIn guest-search 429 limits much faster than residential Wi-Fi; ATS boards work cleanly from any VPS.
- **Evaluation:** **Medium-high value** if laptop sleep interrupts daily runs; low urgency if the laptop is usually awake.
- **Status:** Optional infrastructure (Track 5).

---

## 7. Cloudflare Tunnel and Telegram Mini App (Private 4G Dashboard)

- **Context:** After retiring `--lan` and `DASHBOARD_TOKEN`, expose localhost `hungrier serve` (`127.0.0.1:8765`) privately over HTTPS via a free Cloudflare Tunnel and wire it as a Telegram Mini App for full JD browsing on mobile data while the laptop is on.
- **Evaluation:** **Nice-to-have UX polish.** Lower priority than expanding job sources and building the ATS field comparator.
- **Status:** Optional infrastructure (Track 5).

---

## 8. CV Tailoring Feedback Loop and Balanced Multi-Domain Few-Shot Examples

- **Context:**
  - Add Approve / Reject feedback buttons on tailored CV PDFs in Telegram to log which edits worked well.
  - If zero-shot prompting leaves quality gaps on held-out benchmarks, add 2 to 3 balanced, domain-neutral gold examples (ML, SWE, Data) instead of a single-domain example.
- **Evaluation:** **Low-medium priority.** Revisit after seeing held-out GPU benchmark results.
- **Status:** Deferred.

---

## 9. Minor Technical Debt and Polish

- Populate or drop the currently unused `runs` table in SQLite (`src/hungrier/storage/db.py`).
- Add retry/fallback telemetry (`attempts`, `prose_violations`, `fallback_used`) to `TailorResult` and benchmark output.
- Prevent mid-sentence truncation and raw internal project IDs in `changes_summary`.
- Optional Windows startup shortcut for `hungrier serve`.

---

## Explicitly Rejected Ideas (Recorded So We Do Not Revisit By Accident)

- **GitHub Pages dashboard:** Rejected because pushing job/application state to a public repo leaks personal data and a static page is read-only.
- **LinkedIn Easy Apply / full auto-submit bot:** Rejected due to high risk of LinkedIn account bans and poor application quality.
- **Typst CV rewrite:** Rejected in favor of parameterized `.docx` (`docxtpl`) to preserve exact visual styling and recruiter compatibility.
- **Over-engineered abstractions (YAML scraper DSL, dynamic plugin loader, full async rewrite, embedded TLS proxy for `--lan`):** Rejected as YAGNI.
