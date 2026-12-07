"""Các độ đo đánh giá Truy xuất thông tin (IR Metrics): Recall@k, Precision@k, MRR@k, nDCG@k, MAP@k."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Set


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / len(relevant)


def hit_rate_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return 1.0 if any(cid in relevant for cid in retrieved[:k]) else 0.0


def precision_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant)
    return hits / k


def mrr_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance_grades: Dict[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain @ k (hỗ trợ cả binary và graded relevance)."""
    if not relevance_grades or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, cid in enumerate(retrieved[:k], start=1):
        rel = relevance_grades.get(cid, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)

    ideal_rels = sorted((r for r in relevance_grades.values() if r > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1.0) for rank, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def average_precision_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            hits += 1
            sum_prec += hits / rank
    denom = min(len(relevant), k)
    return sum_prec / denom if denom > 0 else 0.0


def evaluate_query(
    retrieved_ids: Sequence[str],
    relevance_grades: Dict[str, float],
) -> Dict[str, float]:
    relevant = {cid for cid, g in relevance_grades.items() if g > 0}
    return {
        "Hit@1": hit_rate_at_k(retrieved_ids, relevant, 1),
        "Hit@3": hit_rate_at_k(retrieved_ids, relevant, 3),
        "Hit@5": hit_rate_at_k(retrieved_ids, relevant, 5),
        "Recall@1": recall_at_k(retrieved_ids, relevant, 1),
        "Recall@3": recall_at_k(retrieved_ids, relevant, 3),
        "Recall@5": recall_at_k(retrieved_ids, relevant, 5),
        "Recall@10": recall_at_k(retrieved_ids, relevant, 10),
        "Precision@5": precision_at_k(retrieved_ids, relevant, 5),
        "MRR@10": mrr_at_k(retrieved_ids, relevant, 10),
        "nDCG@5": ndcg_at_k(retrieved_ids, relevance_grades, 5),
        "nDCG@10": ndcg_at_k(retrieved_ids, relevance_grades, 10),
        "MAP@10": average_precision_at_k(retrieved_ids, relevant, 10),
    }


def aggregate_metrics(per_query_metrics: Iterable[Dict[str, float]]) -> Dict[str, float]:
    rows = list(per_query_metrics)
    if not rows:
        return {}
    keys = list(rows[0].keys())
    return {
        k: round(sum(r[k] for r in rows) / len(rows), 4)
        for k in keys
    }
