#!/usr/bin/env python3
"""Chạy toàn bộ thực nghiệm đánh giá 8 kỹ thuật IR, phân tích theo nhóm truy vấn, ablation chunking & alpha sweep, và sinh biểu đồ."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_CHUNKING, FIGURES_DIR, PROCESSED_DIR, RERANKER_MODEL, TABLES_DIR
from src.evaluation.benchmark_dataset import compute_relevance_grades, load_benchmark_file, save_benchmark_file
from src.evaluation.metrics import aggregate_metrics, evaluate_query
from src.retrieval.hybrid import HybridLinearRetriever
from src.retrieval.registry import METHOD_ORDER, RetrievalManager
from src.retrieval.reranker import CrossEncoderReranker

CATEGORY_LABELS = {
    "en_exact": "EN-Exact\n(Mã & thuật ngữ NIST)",
    "en_semantic": "EN-Semantic\n(Ngữ nghĩa tiếng Anh)",
    "vi_crosslingual": "VI-CrossLingual\n(Tiếng Việt + mã NIST)",
    "vi_conceptual": "VI-Conceptual\n(Thuần tiếng Việt)",
}

SHORT_METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "bm25_prf": "BM25+PRF",
    "dense_en": "Dense-EN\n(BGE)",
    "dense_multi": "Dense-Multi\n(E5)",
    "hybrid_rrf": "Hybrid\n(RRF)",
    "hybrid_linear": "Hybrid\n(Linear)",
    "hybrid_rerank": "Hybrid +\nRerank",
}


def verify_benchmark_coverage(queries: List[dict], manager: RetrievalManager) -> Dict[str, dict]:
    """Kiểm tra mọi truy vấn đều có đoạn liên quan thực sự trong corpus."""
    qrels: Dict[str, Dict[str, float]] = {}
    stats = {"total_queries": len(queries), "with_grade2": 0, "with_any_rel": 0, "empty_queries": []}

    for q in queries:
        grades = compute_relevance_grades(q, manager.chunks)
        qrels[q["qid"]] = grades
        n_g2 = sum(1 for v in grades.values() if v >= 2.0)
        if n_g2 > 0:
            stats["with_grade2"] += 1
        if len(grades) > 0:
            stats["with_any_rel"] += 1
        else:
            stats["empty_queries"].append(q["qid"])

    print(
        f"[QRELS:{manager.strategy}] {stats['with_any_rel']}/{stats['total_queries']} queries have relevant chunks "
        f"({stats['with_grade2']} with Grade-2 exact evidence)."
    )
    if stats["empty_queries"]:
        print(f"  [WARN] Empty qrels for: {stats['empty_queries']}")
    return {"qrels": qrels, "stats": stats}


def evaluate_methods(
    queries: List[dict],
    qrels: Dict[str, Dict[str, float]],
    manager: RetrievalManager,
    methods: List[str] = METHOD_ORDER,
    top_k: int = 10,
) -> dict:
    overall_rows = []
    by_category: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_query_records = []

    for method in methods:
        retriever = manager.get(method)
        print(f"  [EVAL] Running {method} ({retriever.display_name})...")
        # Warmup 1 query for fair latency timing
        _ = retriever.retrieve(queries[0]["query"], top_k=top_k)

        method_metrics = []
        latencies_ms = []
        cat_buckets: Dict[str, List[Dict[str, float]]] = {}

        for q in queries:
            t0 = time.perf_counter()
            res = retriever.retrieve(q["query"], top_k=top_k)
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)

            retrieved_ids = [r.chunk.chunk_id for r in res]
            grades = qrels[q["qid"]]
            m = evaluate_query(retrieved_ids, grades)
            method_metrics.append(m)
            cat_buckets.setdefault(q["category"], []).append(m)
            per_query_records.append(
                {
                    "qid": q["qid"],
                    "category": q["category"],
                    "method": method,
                    "latency_ms": round(elapsed, 2),
                    **m,
                }
            )

        agg = aggregate_metrics(method_metrics)
        agg["Latency_ms"] = round(float(np.mean(latencies_ms)), 2)
        agg["P95_Latency_ms"] = round(float(np.percentile(latencies_ms, 95)), 2)
        overall_rows.append(
            {
                "method": method,
                "display_name": retriever.display_name,
                "category": retriever.category,
                **agg,
            }
        )

        by_category[method] = {
            cat: aggregate_metrics(ms) for cat, ms in cat_buckets.items()
        }

    return {
        "overall": overall_rows,
        "by_category": by_category,
        "per_query": per_query_records,
    }


def run_alpha_sweep(
    queries: List[dict],
    qrels: Dict[str, Dict[str, float]],
    manager: RetrievalManager,
) -> List[dict]:
    """Khảo sát trọng số kết hợp α trong Hybrid Linear: score = α·Dense + (1-α)·BM25."""
    hybrid = manager.get("hybrid_linear")
    assert isinstance(hybrid, HybridLinearRetriever)
    alphas = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    rows = []
    for alpha in alphas:
        metrics_list = []
        for q in queries:
            res = hybrid.retrieve(q["query"], top_k=10, alpha_override=alpha)
            retrieved_ids = [r.chunk.chunk_id for r in res]
            metrics_list.append(evaluate_query(retrieved_ids, qrels[q["qid"]]))
        agg = aggregate_metrics(metrics_list)
        rows.append({"alpha": alpha, **agg})
        print(f"  [ALPHA={alpha:.2f}] nDCG@10={agg['nDCG@10']:.4f} | MRR@10={agg['MRR@10']:.4f} | Hit@5={agg['Hit@5']:.4f}")
    return rows


def run_chunking_ablation(
    queries: List[dict],
    shared_reranker: CrossEncoderReranker,
) -> List[dict]:
    """So sánh 3 chiến lược phân đoạn: fixed vs recursive vs structure-aware trên BM25, Dense-Multi, Hybrid RRF và Hybrid+Rerank."""
    strategies = ["fixed", "recursive", "structure"]
    eval_methods = ["bm25", "dense_multi", "hybrid_rrf", "hybrid_rerank"]
    rows = []

    for strat in strategies:
        print(f"\n[ABLATION] Chunking strategy = {strat}")
        mgr = RetrievalManager(strategy=strat, shared_reranker=shared_reranker)
        cov = verify_benchmark_coverage(queries, mgr)
        qrels = cov["qrels"]

        for method in eval_methods:
            retriever = mgr.get(method)
            m_list = []
            for q in queries:
                res = retriever.retrieve(q["query"], top_k=10)
                m_list.append(evaluate_query([r.chunk.chunk_id for r in res], qrels[q["qid"]]))
            agg = aggregate_metrics(m_list)
            rows.append(
                {
                    "strategy": strat,
                    "num_chunks": len(mgr.chunks),
                    "method": method,
                    **agg,
                }
            )
            print(
                f"  [{strat:9s} | {method:13s}] Hit@5={agg['Hit@5']:.4f} | "
                f"MRR@10={agg['MRR@10']:.4f} | nDCG@10={agg['nDCG@10']:.4f}"
            )
    return rows


def generate_figures(
    overall_df: pd.DataFrame,
    by_category: dict,
    alpha_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Overall IR Metrics Bar Chart (Hit@5, MRR@10, nDCG@10, MAP@10)
    fig, ax = plt.subplots(figsize=(12, 5.8))
    plot_metrics = ["Hit@5", "MRR@10", "nDCG@10", "MAP@10"]
    x = np.arange(len(overall_df))
    width = 0.19
    colors = ["#2563eb", "#0891b2", "#7c3aed", "#059669"]

    for i, metric in enumerate(plot_metrics):
        vals = overall_df[metric].values
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=metric, color=colors[i], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_METHOD_LABELS[m] for m in overall_df["method"]], fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("So sánh hiệu năng tổng thể 8 kỹ thuật truy xuất thông tin trên bộ chuẩn NIST (48 truy vấn)", fontweight="bold", pad=12)
    ax.legend(frameon=True, ncol=4, loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_overall_ir_comparison.png", dpi=220)
    plt.close(fig)

    # 2. Heatmap: nDCG@10 across 4 Query Categories x 8 IR Methods
    cats = ["en_exact", "en_semantic", "vi_crosslingual", "vi_conceptual"]
    mat = pd.DataFrame(
        {
            CATEGORY_LABELS[c]: [by_category[m][c]["nDCG@10"] for m in overall_df["method"]]
            for c in cats
        },
        index=[SHORT_METHOD_LABELS[m].replace("\n", " ") for m in overall_df["method"]],
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.6,
        cbar_kws={"label": "nDCG@10"},
        ax=ax,
    )
    ax.set_title("Hiệu năng nDCG@10 theo 4 nhóm truy vấn: Đơn ngữ (Anh) vs Xuyên ngôn ngữ (Việt → Anh)", fontweight="bold", pad=12)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_category_heatmap_ndcg10.png", dpi=220)
    plt.close(fig)

    # 3. Quality vs Latency Trade-off Scatter
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    cat_palette = {"lexical": "#f59e0b", "dense": "#2563eb", "hybrid": "#10b981", "rerank": "#7c3aed"}
    for _, row in overall_df.iterrows():
        c = cat_palette.get(row["category"], "#334155")
        ax.scatter(row["Latency_ms"], row["nDCG@10"], s=170, color=c, edgecolor="black", linewidth=0.8, zorder=4)
        label = SHORT_METHOD_LABELS[row["method"]].replace("\n", " ")
        offset_y = 0.018 if row["method"] != "bm25_prf" else -0.032
        ax.annotate(
            label,
            (row["Latency_ms"], row["nDCG@10"]),
            textcoords="offset points",
            xytext=(6, 7 if offset_y > 0 else -14),
            fontsize=8.8,
            fontweight="semibold",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Độ trễ trung bình mỗi truy vấn (ms, thang log)")
    ax.set_ylabel("nDCG@10")
    ax.set_ylim(0, 1.02)
    ax.set_title("Đánh đổi giữa Độ chính xác (nDCG@10) và Độ trễ truy vấn (Latency)", fontweight="bold", pad=12)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=9, label=lbl)
        for lbl, col in [("Lexical", "#f59e0b"), ("Dense Bi-Encoder", "#2563eb"), ("Hybrid Fusion", "#10b981"), ("Two-Stage Rerank", "#7c3aed")]
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_quality_vs_latency.png", dpi=220)
    plt.close(fig)

    # 4. Hybrid Weight Alpha Sweep
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(alpha_df["alpha"], alpha_df["nDCG@10"], marker="o", linewidth=2.4, label="nDCG@10", color="#7c3aed")
    ax.plot(alpha_df["alpha"], alpha_df["MRR@10"], marker="s", linewidth=2.2, label="MRR@10", color="#2563eb")
    ax.plot(alpha_df["alpha"], alpha_df["Hit@5"], marker="^", linewidth=2.2, label="Hit@5", color="#059669")
    ax.set_xticks(alpha_df["alpha"])
    ax.set_xlabel("Trọng số α (0.0 = 100% BM25  →  1.0 = 100% Dense Multilingual E5)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.2, 1.02)
    ax.set_title("Phân tích độ nhạy trọng số α trong Hybrid Weighted Fusion", fontweight="bold", pad=12)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_hybrid_alpha_sweep.png", dpi=220)
    plt.close(fig)

    # 5. Chunking Strategy Ablation
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    pivot = ablation_df.pivot(index="method", columns="strategy", values="nDCG@10").loc[
        ["bm25", "dense_multi", "hybrid_rrf", "hybrid_rerank"],
        ["fixed", "recursive", "structure"],
    ]
    pivot.index = ["BM25", "Dense Multilingual", "Hybrid RRF", "Hybrid + Rerank"]
    pivot.columns = ["Fixed Window (700c)", "Recursive Split (850c)", "NIST Structure-Aware (900c)"]
    pivot.plot(kind="bar", ax=ax, color=["#94a3b8", "#38bdf8", "#2563eb"], edgecolor="white", width=0.72)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)
    ax.set_ylabel("nDCG@10")
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_title("Nghiên cứu Ablation: Ảnh hưởng của chiến lược phân đoạn (Chunking) đến nDCG@10", fontweight="bold", pad=12)
    ax.legend(title="Chiến lược phân đoạn", frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_chunking_ablation.png", dpi=220)
    plt.close(fig)

    print(f"[FIGURES] Đã xuất 5 biểu đồ độ phân giải cao tại {FIGURES_DIR}")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    save_benchmark_file()
    queries = load_benchmark_file()
    print(f"[START] Đánh giá {len(queries)} truy vấn trên bộ tiêu chuẩn NIST...")

    shared_reranker = CrossEncoderReranker(RERANKER_MODEL)
    manager = RetrievalManager(strategy=DEFAULT_CHUNKING, shared_reranker=shared_reranker)
    cov = verify_benchmark_coverage(queries, manager)
    qrels = cov["qrels"]

    print("\n=== 1. Đánh giá 8 kỹ thuật truy xuất trên chiến lược chuẩn (structure) ===")
    main_eval = evaluate_methods(queries, qrels, manager, METHOD_ORDER, top_k=10)
    overall_df = pd.DataFrame(main_eval["overall"])
    overall_df.to_csv(TABLES_DIR / "ir_overall_benchmark.csv", index=False)

    print("\n--- BẢNG KẾT QUẢ TỔNG THỂ (Structure-Aware Chunking) ---")
    cols = ["method", "Hit@1", "Hit@5", "Recall@5", "Precision@5", "MRR@10", "nDCG@10", "MAP@10", "Latency_ms"]
    print(overall_df[cols].to_string(index=False))

    print("\n=== 2. Khảo sát trọng số α cho Hybrid Linear ===")
    alpha_rows = run_alpha_sweep(queries, qrels, manager)
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(TABLES_DIR / "hybrid_alpha_sweep.csv", index=False)

    print("\n=== 3. Ablation chiến lược phân đoạn (Fixed vs Recursive vs Structure) ===")
    ablation_rows = run_chunking_ablation(queries, shared_reranker=shared_reranker)
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(TABLES_DIR / "chunking_ablation.csv", index=False)

    # Save unified JSON summary for Web UI dashboard & academic report
    corpus_stats_path = PROCESSED_DIR / "corpus_stats.json"
    corpus_stats = json.loads(corpus_stats_path.read_text(encoding="utf-8")) if corpus_stats_path.exists() else {}

    summary = {
        "corpus": corpus_stats,
        "benchmark_meta": {
            "num_queries": len(queries),
            "categories": {
                c: sum(1 for q in queries if q["category"] == c)
                for c in ["en_exact", "en_semantic", "vi_crosslingual", "vi_conceptual"]
            },
            "coverage": cov["stats"],
        },
        "overall": main_eval["overall"],
        "by_category": main_eval["by_category"],
        "alpha_sweep": alpha_rows,
        "chunking_ablation": ablation_rows,
    }
    (TABLES_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    generate_figures(overall_df, main_eval["by_category"], alpha_df, ablation_df)
    print(f"\n[DONE] Đã lưu toàn bộ kết quả thực nghiệm tại {TABLES_DIR} và {FIGURES_DIR}")


if __name__ == "__main__":
    main()
