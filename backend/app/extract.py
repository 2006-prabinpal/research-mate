"""Extract text from uploaded files.

Every piece of text is returned as a Segment that remembers its PDF page number
and the section heading it belongs to. That metadata is what lets answers cite
exact locations such as "Section: Limitations, page 12".
"""
from __future__ import annotations

import io
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field

import docx
import pymupdf
from docx.table import Table
from docx.text.paragraph import Paragraph

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# "1. Introduction", "2.3 Results", "IV. Discussion" (no sentence punctuation allowed).
NUMBERED_HEADING = re.compile(r"^(\d+(\.\d+)*|[IVXLC]+)[.)]?\s+[A-Z][^.!?]{0,90}$")
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


class ExtractionError(Exception):
    """A problem with an uploaded file. The message is shown to the user as-is."""


@dataclass
class Segment:
    number: int | None  # PDF page (1-based). None for formats without fixed pages.
    section: str | None
    text: str


@dataclass
class Extracted:
    title: str
    page_count: int | None
    segments: list[Segment] = field(default_factory=list)


def extract(filename: str, data: bytes) -> Extracted:
    """Extract structured text from one file. Raises ExtractionError on any problem."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        shown = ext or "this file type"
        raise ExtractionError(f"{shown} is not supported. Upload PDF, DOCX, TXT or MD files.")
    if not data:
        raise ExtractionError("The file is empty.")

    if ext == ".pdf":
        result = _extract_pdf(data, filename)
    elif ext == ".docx":
        result = _extract_docx(data, filename)
    else:
        result = _extract_text(data, filename, is_markdown=(ext == ".md"))

    result.segments = [s for s in result.segments if s.text.strip()]
    if not result.segments:
        hint = " If this is a scanned PDF, install Tesseract OCR and upload it again." if ext == ".pdf" else ""
        raise ExtractionError("No readable text was found." + hint)
    return result


# ---------------------------------------------------------------- PDF

def _extract_pdf(data: bytes, filename: str) -> Extracted:
    if b"%PDF-" not in data[:1024]:
        raise ExtractionError("The file is not a valid PDF.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"Could not open the PDF: {exc}") from exc

    try:
        if doc.needs_pass:
            raise ExtractionError("This PDF is password-protected. Remove the password and upload it again.")
        if doc.page_count == 0:
            raise ExtractionError("This PDF has no pages.")
        pages = [_pdf_page_lines(page) for page in doc]
        meta_title = (doc.metadata or {}).get("title") or ""
        page_count = doc.page_count
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read this PDF: {exc}") from exc
    finally:
        doc.close()

    body = _body_font_size(pages)
    title = _pdf_title(pages[0] if pages else [], body, meta_title, filename)

    segments: list[Segment] = []
    section: str | None = None
    for page_no, lines in enumerate(pages, start=1):
        pending: list[str] = []
        for text, size in lines:
            if _is_heading(text, size, body):
                _add_segment(segments, page_no, section, _join_pdf_lines(pending))
                pending = []
                section = text
            else:
                pending.append(text)
        _add_segment(segments, page_no, section, _join_pdf_lines(pending))

    return Extracted(title=title, page_count=page_count, segments=segments)


def _pdf_page_lines(page) -> list[tuple[str, float]]:
    """Return (text, font_size) for each line on a page. Falls back to OCR for scanned pages."""
    lines: list[tuple[str, float]] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # 0 = text block; skip images
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            size = round(max(s["size"] for s in spans), 1)
            lines.append((text, size))

    if not lines and shutil.which("tesseract"):
        try:
            textpage = page.get_textpage_ocr(language="eng", dpi=300, full=True)
            ocr_text = page.get_text(textpage=textpage)
            lines = [(ln.strip(), 0.0) for ln in ocr_text.splitlines() if ln.strip()]
        except Exception:
            lines = []  # OCR failed on this page; the file-level check will report it if nothing is left
    return lines


def _body_font_size(pages: list[list[tuple[str, float]]]) -> float:
    """The most common font size, weighted by characters. That is the body text size."""
    weight: Counter = Counter()
    for lines in pages:
        for text, size in lines:
            if size > 0:
                weight[size] += len(text)
    return weight.most_common(1)[0][0] if weight else 0.0


def _is_heading(text: str, size: float, body: float) -> bool:
    if not (2 <= len(text) <= 120):
        return False
    if text.endswith((".", ";", ",")):
        return False
    if body and size >= body * 1.12 and not text.isdigit():
        return True
    return bool(NUMBERED_HEADING.match(text))


def _pdf_title(first_page: list[tuple[str, float]], body: float, meta_title: str, filename: str) -> str:
    """Prefer the largest heading on page 1, then the PDF's metadata title, then the file name."""
    if first_page and body:
        text, size = max(first_page, key=lambda line: line[1])
        if size >= body * 1.3 and 4 <= len(text) <= 150:
            return text
    if len(meta_title.strip()) >= 4:
        return meta_title.strip()
    return _fallback_title(filename)


def _join_pdf_lines(lines: list[str]) -> str:
    """Join wrapped lines. Repairs words split by a hyphen at the end of a line."""
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        else:
            out = out + " " + line
    return out


# ---------------------------------------------------------------- DOCX

def _extract_docx(data: bytes, filename: str) -> Extracted:
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Could not open the Word file: {exc}") from exc

    segments: list[Segment] = []
    section: str | None = None
    first_heading: str | None = None
    pending: list[str] = []

    # Walk the body in order so tables appear where they occur in the document.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style is not None else "") or ""
            if style_name.startswith(("Heading", "Title")):
                _add_segment(segments, None, section, "\n".join(pending))
                pending = []
                section = text
                first_heading = first_heading or text
            else:
                pending.append(text)
        elif tag == "tbl":
            for row in Table(child, document).rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = cell.text.strip()
                    if value and (not cells or cells[-1] != value):
                        cells.append(value)
                if cells:
                    pending.append(" | ".join(cells))
    _add_segment(segments, None, section, "\n".join(pending))

    core_title = (document.core_properties.title or "").strip()
    title = core_title if len(core_title) >= 4 else (first_heading or _fallback_title(filename))
    return Extracted(title=title, page_count=None, segments=segments)


# ---------------------------------------------------------------- TXT / MD

def _extract_text(data: bytes, filename: str, is_markdown: bool) -> Extracted:
    text = data.decode("utf-8-sig", errors="replace")
    segments: list[Segment] = []
    section: str | None = None
    first_heading: str | None = None
    pending: list[str] = []

    for line in text.splitlines():
        match = MARKDOWN_HEADING.match(line) if is_markdown else None
        if match:
            _add_segment(segments, None, section, "\n".join(pending))
            pending = []
            section = match.group(1).strip()
            first_heading = first_heading or section
        else:
            pending.append(line.rstrip())
    _add_segment(segments, None, section, "\n".join(pending))

    return Extracted(title=first_heading or _fallback_title(filename), page_count=None, segments=segments)


# ---------------------------------------------------------------- helpers

def _add_segment(segments: list[Segment], number: int | None, section: str | None, text: str) -> None:
    text = text.strip()
    if text:
        segments.append(Segment(number=number, section=section, text=text))


def _fallback_title(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return re.sub(r"[_\-]+", " ", stem).strip() or "Untitled document"
