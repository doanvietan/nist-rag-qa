"""Truy xuất lai (Hybrid IR): Reciprocal Rank Fusion (RRF) & Linear Convex Combination."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.retrieval.base import BaseRetriever, RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.lexical import BM25Retriever


class HybridRRFRetriever(BaseRetriever):
    name = "hybrid_rrf"
    display_name = "Hybrid RRF (BM25 + Multilingual E5)"
    category = "hybrid"
    description = "Kết hợp thứ hạng BM25 và Dense Multilingual E5 bằng Reciprocal Rank Fusion (k=60)."

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        rrf_k: int = 60,
        candidate_pool: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.chunks = bm25.chunks
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        pool_k = max(self.candidate_pool, top_k * 4)
        bm25_res = self.bm25.retrieve(query, top_k=pool_k, doc_filter=doc_filter)
        dense_res = self.dense.retrieve(query, top_k=pool_k, doc_filter=doc_filter)

        chunk_map = {}
        rrf_scores: Dict[str, float] = {}
        bm25_ranks: Dict[str, int] = {}
        dense_ranks: Dict[str, int] = {}
        bm25_raw: Dict[str, float] = {}
        dense_raw: Dict[str, float] = {}

        for item in bm25_res:
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            bm25_ranks[cid] = item.rank
            bm25_raw[cid] = item.score
            if item.score > 0:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + item.rank)
            else:
                rrf_scores.setdefault(cid, 0.0)

        for item in dense_res:
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            dense_ranks[cid] = item.rank
            dense_raw[cid] = item.score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + item.rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        results: List[RetrievedChunk] = []
        for cid in ranked_ids[:top_k]:
            results.append(
                RetrievedChunk(
                    chunk=chunk_map[cid],
                    score=float(rrf_scores[cid]),
                    rank=len(results) + 1,
                    method=self.name,
                    details={
                        "rrf_score": round(float(rrf_scores[cid]), 6),
                        "bm25_rank": bm25_ranks.get(cid),
                        "dense_rank": dense_ranks.get(cid),
                        "bm25_score": round(float(bm25_raw.get(cid, 0.0)), 4),
                        "dense_score": round(float(dense_raw.get(cid, 0.0)), 4),
                    },
                )
            )
        return results


class HybridLinearRetriever(BaseRetriever):
    name = "hybrid_linear"
    display_name = "Hybrid Weighted Fusion (α·Dense + (1-α)·BM25)"
    category = "hybrid"
    description = "Kết hợp tuyến tính điểm chuẩn hóa min-max giữa Dense Multilingual E5 và Okapi BM25."

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        alpha: float = 0.65,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.chunks = bm25.chunks
        self.alpha = alpha

    @staticmethod
    def _minmax(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-9:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - lo) / (hi - lo)).astype(np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
        alpha_override: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        alpha = self.alpha if alpha_override is None else alpha_override
        s_bm25 = self.bm25.score_all(query)
        s_dense = self.dense.score_all(query)

        n_bm25 = self._minmax(s_bm25)
        n_dense = self._minmax(s_dense)
        fused = alpha * n_dense + (1.0 - alpha) * n_bm25

        indices = np.argsort(fused)[::-1]
        results: List[RetrievedChunk] = []
        for idx in indices:
            ch = self.chunks[int(idx)]
            if doc_filter and ch.doc_id != doc_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    score=float(fused[idx]),
                    rank=len(results) + 1,
                    method=self.name,
                    details={
                        "alpha": alpha,
                        "fused_score": round(float(fused[idx]), 5),
                        "dense_norm": round(float(n_dense[idx]), 4),
                        "bm25_norm": round(float(n_bm25[idx]), 4),
                    },
                )
            )
            if len(results) >= top_k:
                break
        return results
