from __future__ import annotations

import html

from hungrier.models import JobRecord, JobTier, safe_http_url

_TIER_LABELS = {
    JobTier.STRONG_FIT: ("strong_fit", "Strong Fit"),
    JobTier.WORTH_A_SHOT: ("worth_a_shot", "Worth a Shot"),
    JobTier.BORDERLINE: ("borderline", "Borderline"),
    JobTier.REJECT: ("reject", "Rejected"),
}


def _render_card(job: JobRecord) -> str:
    tier_key, tier_label = _TIER_LABELS.get(
        job.tier or JobTier.BORDERLINE,
        ("borderline", "Borderline"),
    )
    title = html.escape(job.title)
    company = html.escape(job.company)
    location = html.escape(job.location or "Unspecified")
    source = html.escape(job.source)
    apply_url = html.escape(safe_http_url(job.apply_url), quote=True)
    score_text = f"{job.score}%" if job.score is not None else "N/A"
    status_badge = html.escape(job.user_status.value)

    why_items = ""
    missing_items = ""
    flags_items = ""
    work_auth = ""
    override_html = ""
    if job.assessment is not None:
        if job.assessment.why_it_fits:
            lis = "".join(f"<li>{html.escape(item)}</li>" for item in job.assessment.why_it_fits)
            why_items = f"<div class='block'><strong>Why it fits:</strong><ul>{lis}</ul></div>"
        if job.assessment.missing_required_skills:
            missing = ", ".join(
                html.escape(item) for item in job.assessment.missing_required_skills
            )
            missing_items = f"<p class='meta'>Missing skills: {missing}</p>"
        if job.assessment.red_flags:
            lis = "".join(f"<li>{html.escape(item)}</li>" for item in job.assessment.red_flags)
            flags_items = (
                f"<div class='block flags'><strong>Red Flags:</strong><ul>{lis}</ul></div>"
            )
        if job.assessment.work_auth_note:
            work_auth = (
                f"<p class='meta'>Work auth ({html.escape(job.assessment.work_auth_eligibility)}): "
                f"{html.escape(job.assessment.work_auth_note)}</p>"
            )
    if job.guardrail_override:
        override_html = (
            f"<p class='meta flags'>Guardrail: {html.escape(job.guardrail_override)}</p>"
        )

    return (
        f"<article class='card' data-tier='{tier_key}'>"
        f"<div class='card-top'>"
        f"<span class='badge {tier_key}'>{tier_label} ({score_text})</span>"
        f"<span class='source'>{source} | {status_badge}</span>"
        f"</div>"
        f"<h2>{title}</h2>"
        f"<p class='meta'>{company} | {location}</p>"
        f"{work_auth}{override_html}{missing_items}{why_items}{flags_items}"
        f"<a class='apply-btn' href='{apply_url}' target='_blank' rel='noopener'>"
        f"Open Application</a>"
        f"</article>"
    )


def render_mobile_report(
    jobs: list[JobRecord],
    report_date: str,
    summary_counts: dict[str, int],
) -> str:
    escaped_date = html.escape(report_date)
    cards_html = "\n".join(_render_card(job) for job in jobs) or (
        "<p class='empty'>No matching jobs in this period.</p>"
    )
    strong_n = summary_counts.get("strong_fit", 0)
    worth_n = summary_counts.get("worth_a_shot", 0)
    border_n = summary_counts.get("borderline", 0)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>hungrier report ({escaped_date})</title>
<style>
  :root {{ color-scheme: dark light; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0; padding: 16px; background: #111318; color: #eceff4;
    line-height: 1.45;
  }}
  header {{ max-width: 760px; margin: 0 auto 14px; }}
  h1 {{ font-size: 1.25rem; margin: 0 0 6px; }}
  .stats {{ font-size: 0.9rem; color: #a7b0c0; margin: 0 0 12px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab {{
    border: 1px solid #2b3140; background: #1a1e28; color: #dce2ee;
    padding: 8px 12px; border-radius: 8px; font-size: 0.9rem; cursor: pointer;
  }}
  .tab.active {{ background: #2d6cdf; border-color: #2d6cdf; color: #fff; }}
  main {{ max-width: 760px; margin: 0 auto; display: grid; gap: 12px; }}
  .card {{
    background: #1a1e28; border: 1px solid #2b3140; border-radius: 10px;
    padding: 14px;
  }}
  .card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .badge {{ font-size: 0.8rem; font-weight: 600; padding: 3px 8px; border-radius: 6px; }}
  .badge.strong_fit {{ background: #1d4d32; color: #8ef0b5; }}
  .badge.worth_a_shot {{ background: #1e3a5f; color: #90c8ff; }}
  .badge.borderline {{ background: #4d3d18; color: #f6d57a; }}
  .source {{ font-size: 0.78rem; color: #9aa4b5; }}
  h2 {{ font-size: 1.05rem; margin: 8px 0 4px; }}
  .meta {{ font-size: 0.88rem; color: #b7c0d0; margin: 2px 0 8px; }}
  .block {{ font-size: 0.88rem; margin: 6px 0; }}
  .block ul {{ margin: 4px 0 0 18px; padding: 0; }}
  .flags {{ color: #f3c47a; }}
  .apply-btn {{
    display: inline-block; margin-top: 10px; padding: 8px 14px;
    background: #2d6cdf; color: #fff; text-decoration: none;
    border-radius: 7px; font-size: 0.88rem; font-weight: 600;
  }}
  .empty {{ color: #9aa4b5; }}
</style>
</head>
<body>
<header>
  <h1>hungrier daily report: {escaped_date}</h1>
  <p class="stats">Strong Fit: {strong_n} | Worth a Shot: {worth_n} | Borderline: {border_n}</p>
  <div class="tabs">
    <button class="tab active" onclick="filterTier('all', this)">All ({len(jobs)})</button>
    <button class="tab" onclick="filterTier('strong_fit', this)">Strong Fit ({strong_n})</button>
    <button class="tab" onclick="filterTier('worth_a_shot', this)">Worth a Shot ({worth_n})</button>
    <button class="tab" onclick="filterTier('borderline', this)">Borderline ({border_n})</button>
  </div>
</header>
<main id="jobs">
{cards_html}
</main>
<script>
function filterTier(tier, btn) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(card => {{
    card.style.display = (tier === 'all' || card.dataset.tier === tier) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
