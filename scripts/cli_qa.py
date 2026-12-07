#!/usr/bin/env python3
"""Giao diện dòng lệnh (CLI) hỏi đáp tiêu chuẩn NIST ứng dụng RAG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.pipeline import NISTRAGPipeline
from src.retrieval.registry import METHOD_ORDER


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hỏi đáp tiêu chuẩn NIST ứng dụng RAG (CLI)."
    )
    parser.add_argument("question", nargs="?", help="Câu hỏi (nếu bỏ trống sẽ vào chế độ tương tác).")
    parser.add_argument("--method", default="hybrid_rerank", choices=METHOD_ORDER, help="Kỹ thuật truy xuất.")
    parser.add_argument(
        "--backend",
        default="local_hf",
        choices=["local_hf", "extractive", "gemini", "openai", "ollama"],
        help="Backend sinh câu trả lời.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Số đoạn ngữ cảnh truy xuất.")
    parser.add_argument("--doc", default=None, help="Lọc theo doc_id (vd: NIST_CSF_2.0, NIST_SP_800_207).")
    args = parser.parse_args()

    pipeline = NISTRAGPipeline(default_method=args.method, default_backend=args.backend)

    def handle(q: str) -> None:
        resp = pipeline.ask(q, method=args.method, top_k=args.top_k, doc_filter=args.doc, backend=args.backend)
        print("\n" + "=" * 78)
        print(f"CÂU HỎI : {resp.question}")
        print(f"CẤU HÌNH: {resp.method} | {resp.backend_used} ({resp.model_name}) | {resp.total_ms:.0f} ms")
        print("=" * 78)
        print(resp.answer)
        print("\n--- NGUỒN TRÍCH DẪN ---")
        for i, src in enumerate(resp.sources, start=1):
            ch = src["chunk"]
            pg = f"p.{ch['page_start']}" if ch["page_start"] == ch["page_end"] else f"pp.{ch['page_start']}-{ch['page_end']}"
            print(f"  [{i}] {ch['doc_short_name']} | {ch['section']} ({pg}) | score={src['score']}")
        print(
            f"\n[KIỂM CHỨNG] Trích dẫn hợp lệ: {resp.grounding['cited_sources']} | "
            f"Citation Precision: {resp.grounding['citation_precision']:.0%} | "
            f"Technical Grounding: {resp.grounding['technical_term_grounding']:.0%}"
        )

    if args.question:
        handle(args.question)
        return

    print("Nhập câu hỏi về tiêu chuẩn NIST (gõ 'exit' để thoát):")
    while True:
        try:
            q = input("\nNIST-RAG> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        handle(q)


if __name__ == "__main__":
    main()
