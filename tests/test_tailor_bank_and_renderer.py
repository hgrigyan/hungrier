import os
import time
from pathlib import Path

from hungrier.config import load_config
from hungrier.tailor.bank import load_resume_bank
from hungrier.tailor.renderer import (
    cleanup_expired_resumes,
    extract_docx_text,
    extract_locked_template_text,
    render_docx,
    sanitize_filename_part,
)


def test_load_resume_bank_example_and_defaults() -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    cfg = load_config(config_dir=repo_config, profile_path=repo_config / "profile.example.yaml")
    assert cfg.settings.tailor.retention_days == 2
    assert cfg.settings.tailor.ollama_num_ctx == 6144

    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")
    defaults = bank.default_projects()
    assert len(defaults) == bank.project_slots == 4
    assert [p.id for p in defaults] == [
        "streaming_anomaly",
        "recommender_vae",
        "telemetry_analytics",
        "image_captioner",
    ]
    verified = bank.all_verified_skills()
    assert "JUnit 5" in verified
    assert "Python" in verified
    assert "PyTorch" in verified


def test_render_docx_and_extract_text_preserves_locked_sections(tmp_path: Path) -> None:
    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")
    template_path = repo_config / "resume_template.example.docx"

    locked = extract_locked_template_text(template_path)
    assert "Example University" in locked
    assert "4.50/5.00" in locked
    assert "TypeScript" in locked
    assert "{{" not in locked
    assert "alex@example.com" not in locked

    out_docx = tmp_path / "rendered.docx"
    render_docx(template_path, bank.build_render_context(), out_docx)
    text = extract_docx_text(out_docx)
    assert "Anomaly Detection Pipeline" in text
    assert "TasteSpace VAE" in text
    assert "Programming & Databases: Python, Java, C, PostgreSQL, SQL" in text
    assert "Example University" in text
    assert "{{" not in text
    assert "{%" not in text


def test_render_docx_creates_real_clickable_hyperlink_for_project_url(tmp_path: Path) -> None:
    import zipfile

    from docx import Document

    tpl = tmp_path / "tpl.docx"
    doc = Document()
    doc.add_paragraph("{%p for project in projects %}")
    doc.add_paragraph("{{ project.header_rt }}")
    doc.add_paragraph("{%p endfor %}")
    doc.save(str(tpl))

    repo_config = Path(__file__).resolve().parents[1] / "config"
    bank = load_resume_bank(repo_config / "resume_bank.example.yaml")
    out_docx = tmp_path / "linked.docx"
    render_docx(tpl, bank.build_render_context(), out_docx)

    with zipfile.ZipFile(out_docx) as zf:
        rels_xml = zf.read("word/_rels/document.xml.rels").decode("utf-8")
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    assert "https://example.com/tastespace" in rels_xml
    assert "w:hyperlink" in doc_xml

    extracted = extract_docx_text(out_docx)
    assert "TasteSpace VAE" in extracted
    assert "example.com/tastespace" in extracted
    assert "Anomaly Detection Pipeline" in extracted


def test_cleanup_expired_resumes_deletes_old_files_only(tmp_path: Path) -> None:
    old_dir = tmp_path / "10_old_role"
    fresh_dir = tmp_path / "11_fresh_role"
    old_dir.mkdir()
    fresh_dir.mkdir()

    old_pdf = old_dir / "cv_old.pdf"
    old_docx = old_dir / "cv_old.docx"
    fresh_pdf = fresh_dir / "cv_fresh.pdf"
    cache_file = tmp_path / ".base_cache.json"

    for p in (old_pdf, old_docx, fresh_pdf, cache_file):
        p.write_text("x", encoding="utf-8")

    three_days_ago = time.time() - 3 * 86400
    os.utime(old_pdf, (three_days_ago, three_days_ago))
    os.utime(old_docx, (three_days_ago, three_days_ago))
    os.utime(cache_file, (three_days_ago, three_days_ago))

    deleted = cleanup_expired_resumes(tmp_path, retention_days=2)
    assert old_pdf in deleted
    assert old_docx in deleted
    assert not old_pdf.exists()
    assert not old_dir.exists()
    assert fresh_pdf.exists()
    assert cache_file.exists()


def test_sanitize_filename_part_blocks_traversal() -> None:
    assert sanitize_filename_part("../../Evil Corp / ML*") == "Evil_Corp_ML"
    assert sanitize_filename_part("   ") == "item"
    assert len(sanitize_filename_part("A" * 60, limit=24)) == 24
