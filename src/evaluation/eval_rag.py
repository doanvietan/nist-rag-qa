#!/usr/bin/env python3
"""Đánh giá End-to-End hệ thống RAG (Retrieval + Generation) trên tập mẫu câu hỏi Anh & Việt."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_CHUNKING, TABLES_DIR
from src.evaluation.benchmark_dataset import load_benchmark_file
from src.rag.pipeline import NISTRAGPipeline
from src.retrieval.registry import RetrievalManager


# Representative 12-question subset (3 per category across all 5 NIST standards)
SAMPLE_QIDS = [
    "Q01", "Q05", "Q09",  # en_exact
    "Q14", "Q17", "Q21",  # en_semantic
    "Q25", "Q27", "Q29",  # vi_crosslingual
    "Q37", "Q39", "Q45",  # vi_conceptual
]


def token_f1(pred: str, ref: str) -> float:
    p_toks = set(re.findall(r"[a-zA-Z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ._-]{3,}", pred.lower()))
    r_toks = set(re.findall(r"[a-zA-Z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ._-]{3,}", ref.lower()))
    if not p_toks or not r_toks:
        return 0.0
    common = len(p_toks & r_toks)
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def run_rag_eval(backends: List[str] | None = None, method: str = "hybrid_rerank") -> dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_queries = {q["qid"]: q for q in load_benchmark_file()}
    sample_queries = [all_queries[qid] for qid in SAMPLE_QIDS if qid in all_queries]

    manager = RetrievalManager(strategy=DEFAULT_CHUNKING)
    pipeline = NISTRAGPipeline(retrieval_manager=manager, default_method=method)

    # Compare BM25 + Local LLM vs Hybrid+Rerank + Local LLM vs Hybrid+Rerank + Extractive
    configs = backends or [
        ("bm25", "extractive"),
        ("hybrid_rerank", "extractive"),
        ("hybrid_rerank", "local_hf"),
    ]

    summary_rows = []
    detailed = []

    for ret_method, gen_backend in configs:
        label = f"{ret_method} + {gen_backend}"
        print(f"\n[RAG-EVAL] Evaluating {label} on {len(sample_queries)} queries...")
        rows = []
        for q in sample_queries:
            resp = pipeline.ask(
                question=q["query"],
                method=ret_method,
                top_k=4,
                backend=gen_backend,
            )
            ref_overlap = token_f1(resp.answer, q["reference_answer"])
            target_hit = int(any(s["chunk"]["doc_id"] in q["target_docs"] for s in resp.sources))
            rec = {
                "config": label,
                "qid": q["qid"],
                "category": q["category"],
                "language": q["language"],
                "target_doc_hit": target_hit,
                "has_valid_citation": resp.grounding["has_valid_citation"],
                "citation_precision": resp.grounding["citation_precision"],
                "technical_grounding": resp.grounding["technical_term_grounding"],
                "reference_overlap_f1": ref_overlap,
                "retrieval_ms": resp.retrieval_ms,
                "generation_ms": resp.generation_ms,
                "total_ms": resp.total_ms,
                "backend_used": resp.backend_used,
                "model_name": resp.model_name,
                "answer_preview": resp.answer[:320],
            }
            rows.append(rec)
            detailed.append(rec)
            print(
                f"  {q['qid']} ({q['category']:15s}): doc_hit={target_hit}, "
                f"cit_prec={rec['citation_precision']:.2f}, tech_gnd={rec['technical_grounding']:.2f}, "
                f"total={resp.total_ms:.0f}ms"
            )

        df_cfg = pd.DataFrame(rows)
        summary_rows.append(
            {
                "config": label,
                "retriever": ret_method,
                "generator": gen_backend,
                "target_doc_hit_rate": round(float(df_cfg["target_doc_hit"].mean()), 4),
                "valid_citation_rate": round(float(df_cfg["has_valid_citation"].mean()), 4),
                "citation_precision": round(float(df_cfg["citation_precision"].mean()), 4),
                "technical_grounding": round(float(df_cfg["technical_grounding"].mean()), 4),
                "reference_overlap_f1": round(float(df_cfg["reference_overlap_f1"].mean()), 4),
                "avg_retrieval_ms": round(float(df_cfg["retrieval_ms"].mean()), 1),
                "avg_generation_ms": round(float(df_cfg["generation_ms"].mean()), 1),
                "avg_total_ms": round(float(df_cfg["total_ms"].mean()), 1),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "rag_eval_summary.csv", index=False)
    out_json = {"summary": summary_rows, "details": detailed}
    (TABLES_DIR / "rag_eval_summary.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n--- TỔNG HỢP ĐÁNH GIÁ END-TO-END RAG ---")
    print(summary_df.to_string(index=False))
    return out_json


if __name__ == "__main__":
    run_rag_eval()
