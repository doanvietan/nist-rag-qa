"""Giai đoạn 2: Cross-Encoder Reranking đa ngôn ngữ trên tập ứng viên Hybrid."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from src.retrieval.base import BaseRetriever, RetrievedChunk


def _detect_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.device = _detect_device()
        self.model = CrossEncoder(model_name, max_length=512, device=self.device)

    def score_pairs(self, query: str, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype=np.float32)
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs, show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)


class TwoStageRerankRetriever(BaseRetriever):
    name = "hybrid_rerank"
    display_name = "Two-Stage Hybrid + Cross-Encoder Rerank"
    category = "rerank"
    description = "Truy xuất 2 giai đoạn: Hybrid RRF chọn top-25 ứng viên, sau đó Cross-Encoder đa ngôn ngữ xếp hạng lại."

    def __init__(
        self,
        base_retriever: BaseRetriever,
        reranker: CrossEncoderReranker,
        candidate_k: int = 25,
    ) -> None:
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        pool_k = max(self.candidate_k, top_k * 3)
        candidates = self.base_retriever.retrieve(query, top_k=pool_k, doc_filter=doc_filter)
        if not candidates:
            return []

        texts = [c.chunk.context_text for c in candidates]
        ce_scores = self.reranker.score_pairs(query, texts)
        order = np.argsort(ce_scores)[::-1]

        results: List[RetrievedChunk] = []
        for idx in order[:top_k]:
            orig = candidates[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk=orig.chunk,
                    score=float(ce_scores[idx]),
                    rank=len(results) + 1,
                    method=self.name,
                    details={
                        "rerank_score": round(float(ce_scores[idx]), 5),
                        "stage1_rank": orig.rank,
                        "stage1_score": round(float(orig.score), 5),
                    },
                )
            )
        return results
