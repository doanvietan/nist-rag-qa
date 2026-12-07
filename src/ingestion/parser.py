"""Trích xuất văn bản và cấu trúc mục từ tài liệu PDF tiêu chuẩn NIST."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pypdf import PdfReader


# Patterns for NIST headings and control/subcategory identifiers
HEADING_PATTERNS = [
    re.compile(r"^(?:Section\s+)?\d+(?:\.\d+){0,3}\.?\s+[A-Z][^\n]{2,110}$"),
    re.compile(r"^(?:Appendix\s+[A-Z]|Annex\s+[A-Z])[:.\s—–-]+[A-Z][^\n]{2,110}$"),
    re.compile(r"^(?:GOVERN|IDENTIFY|PROTECT|DETECT|RESPOND|RECOVER|MAP|MEASURE|MANAGE)\s*\([A-Z]{2}\)\s*[:—–-]?.*$"),
    re.compile(r"^(?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}(?:-\d{2})?\b[^\n]{0,110}$"),
    re.compile(r"^(?:Executive Summary|Introduction|References|Glossary|Acronyms|Table of Contents)$", re.I),
]

NIST_CODE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}(?:-\d{2})?"
    r"|AAL[123]|IAL[123]|FAL[123]"
    r"|(?:GOVERN|MAP|MEASURE|MANAGE)\s+\d+(?:\.\d+)?"
    r"|SP\s*800-\d+[A-Za-z0-9-]*"
    r"|CSWP\s*\d+"
    r"|PEP|PDP|PE|PA|ZTA|CDM|SIEM|PKI|MFA|FIDO|PIV|CSF|RMF"
    r")\b"
)

RUNNING_HEADER_PATTERN = re.compile(
    r"^(?:NIST\s+(?:SP|CSWP|AI)\s+[0-9A-Za-z.\- ]+|"
    r"THE\s+NIST\s+CYBERSECURITY\s+FRAMEWORK.*|"
    r"ZERO\s+TRUST\s+ARCHITECTURE|"
    r"DIGITAL\s+IDENTITY\s+GUIDELINES.*|"
    r"ARTIFICIAL\s+INTELLIGENCE\s+RISK\s+MANAGEMENT\s+FRAMEWORK.*|"
    r"INCIDENT\s+RESPONSE\s+RECOMMENDATIONS.*|"
    r"\d{1,3}|[ivxlcdm]{1,6})$",
    re.IGNORECASE,
)


@dataclass
class ParsedPage:
    page_num: int
    text: str
    headings: List[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    doc_id: str
    code: str
    title: str
    short_name: str
    year: int
    topic: str
    source_path: str
    num_pages: int
    pages: List[ParsedPage]


def is_heading(line: str) -> bool:
    s = line.strip()
    if len(s) < 4 or len(s) > 120:
        return False
    if s.endswith(".") and not re.match(r"^\d+\.", s):
        return False
    # Reject table-of-contents lines with dot leaders
    if "...." in s or ". . ." in s:
        return False
    return any(p.match(s) for p in HEADING_PATTERNS)


def extract_nist_codes(text: str) -> List[str]:
    matches = NIST_CODE_PATTERN.findall(text)
    seen = set()
    ordered = []
    for m in matches:
        norm = re.sub(r"\s+", " ", m.strip())
        if norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered[:25]


def clean_page_text(raw_text: str) -> tuple[str, List[str]]:
    # Fix soft hyphens and Windows line endings
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    # De-hyphenate words split across lines
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    raw_lines = text.split("\n")
    cleaned_lines: List[str] = []
    headings: List[str] = []

    for idx, line in enumerate(raw_lines):
        stripped = re.sub(r"[ \t]+", " ", line).strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        # Drop running page headers/footers at top or bottom of page
        if (idx < 3 or idx >= len(raw_lines) - 3) and RUNNING_HEADER_PATTERN.match(stripped):
            continue
        # Drop pure dot-leader TOC lines
        if re.search(r"\.{5,}\s*\d+\s*$", stripped):
            continue
        if is_heading(stripped):
            headings.append(stripped)
            cleaned_lines.append(f"\n## {stripped}\n")
        else:
            cleaned_lines.append(stripped)

    # Reflow wrapped lines within paragraphs while preserving heading and blank-line breaks
    paragraphs: List[str] = []
    buf: List[str] = []
    for line in cleaned_lines:
        if line == "":
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
        elif line.startswith("\n## "):
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
            paragraphs.append(line.strip())
        elif re.match(r"^(?:•|▪|–|-|\*|\d+\)|[a-z]\))\s+", line):
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
            buf.append(line)
        else:
            buf.append(line)
    if buf:
        paragraphs.append(" ".join(buf))

    merged = "\n\n".join(p.strip() for p in paragraphs if p.strip())
    merged = re.sub(r"\n{3,}", "\n\n", merged).strip()
    return merged, headings


def parse_nist_pdf(doc_meta: dict, pdf_path: Path) -> ParsedDocument:
    reader = PdfReader(str(pdf_path))
    pages: List[ParsedPage] = []
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned, headings = clean_page_text(raw)
        if len(cleaned) < 40:
            continue
        pages.append(ParsedPage(page_num=i, text=cleaned, headings=headings))

    num_pages = len(reader.pages)

    return ParsedDocument(
        doc_id=doc_meta["doc_id"],
        code=doc_meta["code"],
        title=doc_meta["title"],
        short_name=doc_meta["short_name"],
        year=doc_meta["year"],
        topic=doc_meta["topic"],
        source_path=str(pdf_path.name),
        num_pages=num_pages,
        pages=pages,
    )
