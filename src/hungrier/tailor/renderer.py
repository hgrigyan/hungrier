from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docx import Document
from docxtpl import DocxTemplate, RichText
from pypdf import PdfReader

from hungrier.models import safe_http_url
from hungrier.runtime.scheduler import _ps_single_quote

_JINJA_TAG_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"(?<!/)\+\d[\d\s\-()]{7,}\d|\b\d{3}[\s\-]\d{3}[\s\-]\d{4}\b")
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class PDFConversionError(RuntimeError):
    pass


def sanitize_filename_part(value: str, limit: int = 32) -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", (value or "").strip()).strip("_")
    if not cleaned:
        return "item"
    return cleaned[:limit].rstrip("_") or "item"


def _paragraph_text(paragraph: Any) -> str:
    parts: list[str] = []
    for elem in paragraph._p.iter():
        tag = elem.tag
        if tag == f"{_W_NS}t" and elem.text:
            parts.append(elem.text)
        elif tag == f"{_W_NS}tab":
            parts.append("\t")
        elif tag == f"{_W_NS}br":
            parts.append("\n")
    return "".join(parts).strip()


def extract_docx_text(docx_path: Path) -> str:
    doc = Document(str(docx_path))
    lines: list[str] = []
    for paragraph in doc.paragraphs:
        text = _paragraph_text(paragraph)
        if text:
            lines.append(text)
    for table in doc.tables:
        for row in table.rows:
            cells = [
                " ".join(t for p in cell.paragraphs if (t := _paragraph_text(p)))
                for cell in row.cells
            ]
            cells = [c for c in cells if c]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract_locked_template_text(template_path: Path) -> str:
    raw_lines = extract_docx_text(template_path).splitlines()
    kept: list[str] = []
    for line in raw_lines:
        if "{%" in line:
            continue
        cleaned = _JINJA_TAG_RE.sub("", line).strip()
        if not cleaned or _EMAIL_RE.search(cleaned) or _PHONE_RE.search(cleaned):
            continue
        kept.append(cleaned)
    return "\n".join(kept)


def _build_project_header_richtext(template: DocxTemplate, project: dict[str, Any]) -> RichText:
    rt = RichText()
    title = str(project.get("title") or "").strip()
    context_str = str(project.get("context") or "").strip()
    period = str(project.get("period") or "").strip()
    raw_url = str(project.get("url") or "").strip()
    safe_url = safe_http_url(raw_url) if raw_url else "#"

    if safe_url != "#" and title:
        display_url = re.sub(r"^https?://(www\.)?", "", safe_url).rstrip("/")
        rt.add(title, bold=True)
        rt.add(" (", bold=True)
        rt.add(display_url, url_id=template.build_url_id(safe_url), bold=True, color="000000")
        rt.add(")", bold=True)
        for part in (context_str, period):
            if part:
                rt.add(f" | {part}", bold=True)
        return rt

    rt.add(str(project.get("header") or ""), bold=True)
    return rt


def render_docx(
    template_path: Path,
    context: dict[str, Any],
    output_docx: Path,
) -> Path:
    if not template_path.exists():
        raise FileNotFoundError(
            f"Resume template not found at {template_path}. "
            "Place your parameterized .docx template at config/resume_template.docx."
        )
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    template = DocxTemplate(str(template_path))
    enriched = dict(context)
    if isinstance(context.get("projects"), list):
        enriched_projects = []
        for idx, proj in enumerate(context["projects"], start=1):
            if isinstance(proj, dict):
                copied = dict(proj)
                copied["header_rt"] = _build_project_header_richtext(template, copied)
                enriched_projects.append(copied)
                enriched[f"p{idx}"] = copied
            else:
                enriched_projects.append(proj)
        enriched["projects"] = enriched_projects
    template.render(enriched, autoescape=True)
    template.save(str(output_docx))
    return output_docx


def _list_winword_pids() -> set[int] | None:
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq WINWORD.EXE", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    pids: set[int] = set()
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) >= 2 and row[0].strip().lower() == "winword.exe" and row[1].strip().isdigit():
            pids.add(int(row[1].strip()))
    return pids


def _terminate_pids(pids: set[int]) -> None:
    for pid in pids:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception:
            continue


def _convert_via_word_com(docx_path: Path, pdf_path: Path, timeout_seconds: int) -> None:
    src = str(docx_path.resolve())
    dst = str(pdf_path.resolve())
    script = (
        "$ErrorActionPreference = 'Stop'\n"
        "$word = $null\n"
        "$doc = $null\n"
        "try {\n"
        "  $word = New-Object -ComObject Word.Application\n"
        "  $word.Visible = $false\n"
        "  $word.DisplayAlerts = 0\n"
        f"  $doc = $word.Documents.Open({_ps_single_quote(src)}, $false, $true)\n"
        f"  $doc.SaveAs2({_ps_single_quote(dst)}, 17)\n"
        "} finally {\n"
        "  if ($doc -ne $null) {\n"
        "    try { $doc.Close($false) | Out-Null } catch {}\n"
        "    try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($doc) } "
        "catch {}\n"
        "  }\n"
        "  if ($word -ne $null) {\n"
        "    try { $word.Quit() | Out-Null } catch {}\n"
        "    try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) } "
        "catch {}\n"
        "  }\n"
        "}\n"
    )
    before_pids = _list_winword_pids()
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        after_pids = _list_winword_pids()
        if before_pids is not None and after_pids is not None:
            new_pids = after_pids - before_pids
            if new_pids:
                _terminate_pids(new_pids)
        raise PDFConversionError(f"Word COM PDF export timed out after {timeout_seconds}s") from exc

    if result.returncode != 0 or not pdf_path.exists():
        detail = result.stderr.strip() or result.stdout.strip() or "unknown Word COM error"
        raise PDFConversionError(f"Word COM PDF export failed: {detail}")


def _convert_via_libreoffice(docx_path: Path, pdf_path: Path, timeout_seconds: int) -> None:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise PDFConversionError("Neither Microsoft Word nor LibreOffice (soffice) is available.")
    generated = pdf_path.parent / f"{docx_path.stem}.pdf"
    generated.unlink(missing_ok=True)
    try:
        result = subprocess.run(
            [
                soffice,
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(pdf_path.parent.resolve()),
                str(docx_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PDFConversionError(
            f"LibreOffice PDF export timed out after {timeout_seconds}s"
        ) from exc

    generated = pdf_path.parent / f"{docx_path.stem}.pdf"
    if result.returncode != 0 or not generated.exists():
        detail = result.stderr.strip() or result.stdout.strip() or "unknown LibreOffice error"
        raise PDFConversionError(f"LibreOffice PDF export failed: {detail}")
    if generated.resolve() != pdf_path.resolve():
        generated.replace(pdf_path)


def convert_docx_to_pdf(
    docx_path: Path,
    pdf_path: Path,
    timeout_seconds: int = 30,
) -> Path:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.unlink(missing_ok=True)
    if sys.platform == "win32":
        try:
            _convert_via_word_com(docx_path, pdf_path, timeout_seconds)
            return pdf_path
        except PDFConversionError:
            if shutil.which("soffice") or shutil.which("libreoffice"):
                _convert_via_libreoffice(docx_path, pdf_path, timeout_seconds)
                return pdf_path
            raise
    _convert_via_libreoffice(docx_path, pdf_path, timeout_seconds)
    return pdf_path


def count_pdf_pages(pdf_path: Path) -> int:
    reader = PdfReader(str(pdf_path))
    return len(reader.pages)


def cleanup_expired_resumes(
    resumes_dir: Path,
    retention_days: int,
    now: datetime | None = None,
) -> list[Path]:
    if retention_days < 0 or not resumes_dir.exists():
        return []

    now_ts = now.timestamp() if now is not None else datetime.now(UTC).timestamp()
    cutoff_ts = now_ts - (retention_days * 86400)
    deleted: list[Path] = []

    for root, dirs, files in os.walk(resumes_dir, topdown=False):
        root_path = Path(root)
        if any(part.startswith(".") for part in root_path.relative_to(resumes_dir).parts):
            continue
        for filename in files:
            if filename.startswith("."):
                continue
            file_path = root_path / filename
            try:
                if file_path.stat().st_mtime < cutoff_ts:
                    file_path.unlink(missing_ok=True)
                    deleted.append(file_path)
            except OSError:
                continue
        for dirname in dirs:
            if dirname.startswith("."):
                continue
            dir_path = root_path / dirname
            try:
                if not any(dir_path.iterdir()):
                    dir_path.rmdir()
            except OSError:
                continue
    return deleted
