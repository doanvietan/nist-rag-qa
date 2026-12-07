"""Quản lý tập trung tất cả các bộ truy xuất (IR Registry) theo chiến lược chunking."""

from __future__ import annotations

from typing import Dict, List, Optional

from src.config import (
    DEFAULT_CHUNKING,
    DENSE_EN_MODEL,
    DENSE_MULTI_MODEL,
    HYBRID_ALPHA,
    PROCESSED_DIR,
    RERANKER_MODEL,
    RERANK_CANDIDATES,
    RRF_K,
)
from src.ingestion.chunker import Chunk, load_chunks_jsonl
from src.retrieval.base import BaseRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridLinearRetriever, HybridRRFRetriever
from src.retrieval.lexical import BM25PRFRetriever, BM25Retriever, TFIDFRetriever
from src.retrieval.reranker import CrossEncoderReranker, TwoStageRerankRetriever


METHOD_ORDER = [
    "tfidf",
    "bm25",
    "bm25_prf",
    "dense_en",
    "dense_multi",
    "hybrid_rrf",
    "hybrid_linear",
    "hybrid_rerank",
]


class RetrievalManager:
    def __init__(
        self,
        strategy: str = DEFAULT_CHUNKING,
        chunks: Optional[List[Chunk]] = None,
        shared_reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        self.strategy = strategy
        if chunks is None:
            path = PROCESSED_DIR / f"chunks_{strategy}.jsonl"
            if not path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy {path}. Hãy chạy scripts/build_corpus.py trước."
                )
            chunks = load_chunks_jsonl(path)
        self.chunks = chunks
        self._retrievers: Dict[str, BaseRetriever] = {}
        self._shared_reranker = shared_reranker

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._shared_reranker is None:
            self._shared_reranker = CrossEncoderReranker(RERANKER_MODEL)
        return self._shared_reranker

    def get(self, method: str) -> BaseRetriever:
        if method in self._retrievers:
            return self._retrievers[method]

        if method == "tfidf":
            r = TFIDFRetriever(self.chunks)
        elif method == "bm25":
            r = BM25Retriever(self.chunks)
        elif method == "bm25_prf":
            bm25 = self.get("bm25")
            assert isinstance(bm25, BM25Retriever)
            r = BM25PRFRetriever(bm25)
        elif method == "dense_en":
            r = DenseRetriever(
                chunks=self.chunks,
                model_name=DENSE_EN_MODEL,
                name="dense_en",
                display_name="Dense English (BGE-small-en-v1.5)",
                description="Bi-Encoder tiếng Anh BAAI/bge-small-en-v1.5 + FAISS IndexFlatIP.",
                strategy=self.strategy,
            )
        elif method == "dense_multi":
            r = DenseRetriever(
                chunks=self.chunks,
                model_name=DENSE_MULTI_MODEL,
                name="dense_multi",
                display_name="Dense Multilingual (E5-small)",
                description="Bi-Encoder đa ngôn ngữ intfloat/multilingual-e5-small + FAISS (hỗ trợ Việt–Anh).",
                strategy=self.strategy,
            )
        elif method == "hybrid_rrf":
            bm25 = self.get("bm25")
            dense = self.get("dense_multi")
            assert isinstance(bm25, BM25Retriever) and isinstance(dense, DenseRetriever)
            r = HybridRRFRetriever(bm25=bm25, dense=dense, rrf_k=RRF_K)
        elif method == "hybrid_linear":
            bm25 = self.get("bm25")
            dense = self.get("dense_multi")
            assert isinstance(bm25, BM25Retriever) and isinstance(dense, DenseRetriever)
            r = HybridLinearRetriever(bm25=bm25, dense=dense, alpha=HYBRID_ALPHA)
        elif method == "hybrid_rerank":
            base = self.get("hybrid_rrf")
            r = TwoStageRerankRetriever(
                base_retriever=base,
                reranker=self._get_reranker(),
                candidate_k=RERANK_CANDIDATES,
            )
        else:
            raise ValueError(f"Unknown retrieval method: {method}. Available: {METHOD_ORDER}")

        self._retrievers[method] = r
        return r

    def load_all(self, methods: Optional[List[str]] = None) -> Dict[str, BaseRetriever]:
        targets = methods or METHOD_ORDER
        for m in targets:
            self.get(m)
        return self._retrievers

    def list_methods(self) -> List[dict]:
        info = []
        for m in METHOD_ORDER:
            r = self.get(m)
            info.append(
                {
                    "name": r.name,
                    "display_name": r.display_name,
                    "category": r.category,
                    "description": r.description,
                }
            )
        return info
