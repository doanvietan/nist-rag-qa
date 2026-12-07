#!/usr/bin/env python3
"""Parse toàn bộ tài liệu NIST PDF và sinh corpus chunks theo 3 chiến lược: fixed, recursive, structure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CHUNK_CONFIGS, NIST_DOCUMENTS, PROCESSED_DIR, RAW_DIR
from src.ingestion.chunker import chunk_document, save_chunks_jsonl
from src.ingestion.parser import parse_nist_pdf


def build_corpus() -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    parsed_docs = []
    doc_stats = []

    for meta in NIST_DOCUMENTS:
        pdf_path = RAW_DIR / meta["filename"]
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {pdf_path}. Hãy chạy scripts/download_nist.py trước."
            )
        parsed = parse_nist_pdf(meta, pdf_path)
        parsed_docs.append(parsed)
        total_chars = sum(len(p.text) for p in parsed.pages)
        total_headings = sum(len(p.headings) for p in parsed.pages)
        doc_stats.append(
            {
                "doc_id": parsed.doc_id,
                "code": parsed.code,
                "short_name": parsed.short_name,
                "year": parsed.year,
                "num_pages": parsed.num_pages,
                "extracted_pages": len(parsed.pages),
                "total_chars": total_chars,
                "detected_headings": total_headings,
            }
        )
        print(
            f"[PARSED] {parsed.short_name}: {parsed.num_pages} trang "
            f"({len(parsed.pages)} trang có nội dung, {total_chars:,} ký tự, {total_headings} tiêu đề)"
        )

    strategy_stats = {}
    for strategy, cfg in CHUNK_CONFIGS.items():
        all_chunks = []
        for doc in parsed_docs:
            all_chunks.extend(
                chunk_document(
                    doc,
                    strategy=strategy,
                    chunk_size=cfg["chunk_size"],
                    overlap=cfg["overlap"],
                )
            )
        out_path = PROCESSED_DIR / f"chunks_{strategy}.jsonl"
        save_chunks_jsonl(all_chunks, out_path)
        avg_len = sum(c.char_len for c in all_chunks) / max(1, len(all_chunks))
        strategy_stats[strategy] = {
            "num_chunks": len(all_chunks),
            "avg_char_len": round(avg_len, 1),
            "chunk_size": cfg["chunk_size"],
            "overlap": cfg["overlap"],
            "path": str(out_path.name),
        }
        print(
            f"[CHUNKED:{strategy}] {len(all_chunks)} chunks "
            f"(trung bình {avg_len:.1f} ký tự) -> {out_path.name}"
        )

    summary = {"documents": doc_stats, "strategies": strategy_stats}
    with open(PROCESSED_DIR / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Đã lưu thống kê corpus tại {PROCESSED_DIR / 'corpus_stats.json'}")
    return summary


if __name__ == "__main__":
    build_corpus()
