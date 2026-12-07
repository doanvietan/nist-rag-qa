"""Các chiến lược phân đoạn tài liệu (Chunking): Fixed, Recursive và Structure-Aware NIST."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List

from src.ingestion.parser import ParsedDocument, extract_nist_codes


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_code: str
    doc_title: str
    doc_short_name: str
    page_start: int
    page_end: int
    section: str
    nist_codes: List[str] = field(default_factory=list)
    text: str = ""
    context_text: str = ""
    strategy: str = "structure"
    char_len: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


def _format_context(short_name: str, section: str, page_start: int, page_end: int, text: str) -> str:
    page_label = f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
    clean_body = re.sub(r"^##\s+", "", text, flags=re.MULTILINE).strip()
    return f"[{short_name} | {section} | {page_label}]\n{clean_body}"


def _recursive_split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", "; ", " "]

    def split_with_sep(s: str, sep_idx: int) -> List[str]:
        if len(s) <= chunk_size or sep_idx >= len(separators):
            # Hard window split fallback
            out = []
            step = max(1, chunk_size - overlap)
            for start in range(0, len(s), step):
                part = s[start : start + chunk_size].strip()
                if part:
                    out.append(part)
                if start + chunk_size >= len(s):
                    break
            return out

        sep = separators[sep_idx]
        pieces = s.split(sep)
        if len(pieces) == 1:
            return split_with_sep(s, sep_idx + 1)

        chunks: List[str] = []
        current = ""
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            candidate = f"{current}{sep}{piece}" if current else piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(piece) > chunk_size:
                    chunks.extend(split_with_sep(piece, sep_idx + 1))
                    current = ""
                else:
                    # Add tail overlap from previous chunk if available
                    if chunks and overlap > 0:
                        tail = chunks[-1][-overlap:].strip()
                        # Align overlap to word boundary
                        space_idx = tail.find(" ")
                        if space_idx > 0:
                            tail = tail[space_idx + 1 :]
                        if len(tail) + len(sep) + len(piece) <= chunk_size:
                            current = f"{tail}{sep}{piece}"
                        else:
                            current = piece
                    else:
                        current = piece
        if current:
            chunks.append(current)
        return chunks

    return split_with_sep(text, 0)


def chunk_fixed(doc: ParsedDocument, chunk_size: int = 700, overlap: int = 120) -> List[Chunk]:
    """Fixed-size sliding window chunking across concatenated document pages."""
    page_spans: List[tuple[int, int, int]] = []  # (start_char, end_char, page_num)
    parts: List[str] = []
    cursor = 0
    for p in doc.pages:
        clean = re.sub(r"^##\s+", "", p.text, flags=re.MULTILINE).strip()
        if not clean:
            continue
        start = cursor
        parts.append(clean)
        cursor += len(clean) + 2
        page_spans.append((start, cursor, p.page_num))

    full_text = "\n\n".join(parts)
    step = max(1, chunk_size - overlap)
    chunks: List[Chunk] = []
    idx = 0
    for start in range(0, len(full_text), step):
        end = min(len(full_text), start + chunk_size)
        body = full_text[start:end].strip()
        if len(body) < 80:
            continue

        matched_pages = [pg for s, e, pg in page_spans if not (e <= start or s >= end)]
        p_start = min(matched_pages) if matched_pages else 1
        p_end = max(matched_pages) if matched_pages else p_start

        idx += 1
        ctx = _format_context(doc.short_name, "Full Document", p_start, p_end, body)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}__fixed__{idx:04d}",
                doc_id=doc.doc_id,
                doc_code=doc.code,
                doc_title=doc.title,
                doc_short_name=doc.short_name,
                page_start=p_start,
                page_end=p_end,
                section="Full Document",
                nist_codes=extract_nist_codes(body),
                text=body,
                context_text=ctx,
                strategy="fixed",
                char_len=len(body),
            )
        )
        if end >= len(full_text):
            break
    return chunks


def chunk_recursive(doc: ParsedDocument, chunk_size: int = 850, overlap: int = 150) -> List[Chunk]:
    """Recursive paragraph/sentence-aware chunking per page window."""
    chunks: List[Chunk] = []
    idx = 0
    current_section = "Overview"

    for p in doc.pages:
        if p.headings:
            current_section = p.headings[0]
        clean = re.sub(r"^##\s+", "", p.text, flags=re.MULTILINE).strip()
        splits = _recursive_split_text(clean, chunk_size=chunk_size, overlap=overlap)
        for body in splits:
            if len(body) < 80:
                continue
            idx += 1
            ctx = _format_context(doc.short_name, current_section, p.page_num, p.page_num, body)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}__recursive__{idx:04d}",
                    doc_id=doc.doc_id,
                    doc_code=doc.code,
                    doc_title=doc.title,
                    doc_short_name=doc.short_name,
                    page_start=p.page_num,
                    page_end=p.page_num,
                    section=current_section,
                    nist_codes=extract_nist_codes(body),
                    text=body,
                    context_text=ctx,
                    strategy="recursive",
                    char_len=len(body),
                )
            )
    return chunks


def chunk_structure_aware(doc: ParsedDocument, chunk_size: int = 900, overlap: int = 150) -> List[Chunk]:
    """NIST structure-aware chunking: splits by section headings and preserves section breadcrumbs."""
    sections: List[dict] = []
    cur_sec = {"title": "Front Matter & Overview", "page_start": 1, "page_end": 1, "paragraphs": []}

    for p in doc.pages:
        blocks = [b.strip() for b in p.text.split("\n\n") if b.strip()]
        for block in blocks:
            if block.startswith("## "):
                heading = block[3:].strip()
                if cur_sec["paragraphs"]:
                    sections.append(cur_sec)
                cur_sec = {
                    "title": heading,
                    "page_start": p.page_num,
                    "page_end": p.page_num,
                    "paragraphs": [heading],
                }
            else:
                if not cur_sec["paragraphs"]:
                    cur_sec["page_start"] = p.page_num
                cur_sec["page_end"] = p.page_num
                cur_sec["paragraphs"].append(block)

    if cur_sec["paragraphs"]:
        sections.append(cur_sec)

    chunks: List[Chunk] = []
    idx = 0
    for sec in sections:
        sec_text = "\n\n".join(sec["paragraphs"]).strip()
        if len(sec_text) < 80:
            continue
        sub_chunks = _recursive_split_text(sec_text, chunk_size=chunk_size, overlap=overlap)
        for body in sub_chunks:
            if len(body) < 80:
                continue
            idx += 1
            ctx = _format_context(
                doc.short_name,
                sec["title"],
                sec["page_start"],
                sec["page_end"],
                body,
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}__structure__{idx:04d}",
                    doc_id=doc.doc_id,
                    doc_code=doc.code,
                    doc_title=doc.title,
                    doc_short_name=doc.short_name,
                    page_start=sec["page_start"],
                    page_end=sec["page_end"],
                    section=sec["title"],
                    nist_codes=extract_nist_codes(f"{sec['title']} {body}"),
                    text=body,
                    context_text=ctx,
                    strategy="structure",
                    char_len=len(body),
                )
            )
    return chunks


def chunk_document(doc: ParsedDocument, strategy: str = "structure", chunk_size: int = 900, overlap: int = 150) -> List[Chunk]:
    if strategy == "fixed":
        return chunk_fixed(doc, chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return chunk_recursive(doc, chunk_size=chunk_size, overlap=overlap)
    if strategy == "structure":
        return chunk_structure_aware(doc, chunk_size=chunk_size, overlap=overlap)
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def save_chunks_jsonl(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch.to_dict(), ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(Chunk.from_dict(json.loads(line)))
    return chunks
