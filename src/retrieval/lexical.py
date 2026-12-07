"""Các kỹ thuật truy xuất từ vựng (Lexical IR): TF-IDF, Okapi BM25, và BM25 + Pseudo-Relevance Feedback."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.ingestion.chunker import Chunk
from src.retrieval.base import BaseRetriever, RetrievedChunk

EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "to", "was", "were", "will", "with", "this", "these",
    "those", "their", "they", "them", "we", "our", "you", "your", "can",
    "may", "should", "must", "not", "but", "if", "into", "such", "than",
    "then", "there", "what", "which", "who", "how", "when", "where", "why",
    "do", "does", "did", "about", "also", "more", "most", "other", "some",
}

# Preserve NIST codes like gv.oc-01, 800-63b, sp800-207, aal2, etc.
TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")


def nist_tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenizer chuyên biệt cho tài liệu kỹ thuật NIST: giữ nguyên mã tiêu chuẩn lẫn từ con."""
    lower = text.lower()
    raw_tokens = TOKEN_RE.findall(lower)
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in EN_STOPWORDS:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        tokens.append(tok)
        # Also emit sub-parts for dotted/hyphenated NIST codes (e.g., gv.oc-01 -> gv, oc, 01)
        if any(sep in tok for sep in (".", "-", "_")):
            for sub in re.split(r"[._-]+", tok):
                if sub and len(sub) >= 2 and (not remove_stopwords or sub not in EN_STOPWORDS):
                    tokens.append(sub)
    return tokens


class TFIDFRetriever(BaseRetriever):
    name = "tfidf"
    display_name = "TF-IDF + Cosine"
    category = "lexical"
    description = "Mô hình không gian vector TF-IDF (unigram + bigram, sublinear TF) đo bằng Cosine Similarity."

    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        corpus = [c.context_text for c in chunks]
        self.vectorizer = TfidfVectorizer(
            tokenizer=nist_tokenize,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=60_000,
        )
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        q_vec = self.vectorizer.transform([query])
        scores = linear_kernel(q_vec, self.doc_matrix).ravel()
        return self._top_k_from_scores(scores, top_k, doc_filter)

    def _top_k_from_scores(
        self, scores: np.ndarray, top_k: int, doc_filter: Optional[str]
    ) -> List[RetrievedChunk]:
        indices = np.argsort(scores)[::-1]
        results: List[RetrievedChunk] = []
        for idx in indices:
            ch = self.chunks[int(idx)]
            if doc_filter and ch.doc_id != doc_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    score=float(scores[idx]),
                    rank=len(results) + 1,
                    method=self.name,
                    details={"tfidf_cosine": round(float(scores[idx]), 5)},
                )
            )
            if len(results) >= top_k:
                break
        return results


class BM25Retriever(BaseRetriever):
    name = "bm25"
    display_name = "Okapi BM25"
    category = "lexical"
    description = "Truy xuất xác suất Okapi BM25 (k1=1.5, b=0.75) với bộ tách từ giữ mã tiêu chuẩn NIST."

    def __init__(self, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [nist_tokenize(c.context_text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b)

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = nist_tokenize(query)
        if not q_tokens:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        scores = self.score_all(query)
        indices = np.argsort(scores)[::-1]
        results: List[RetrievedChunk] = []
        for idx in indices:
            ch = self.chunks[int(idx)]
            if doc_filter and ch.doc_id != doc_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    score=float(scores[idx]),
                    rank=len(results) + 1,
                    method=self.name,
                    details={"bm25_score": round(float(scores[idx]), 5)},
                )
            )
            if len(results) >= top_k:
                break
        return results


class BM25PRFRetriever(BaseRetriever):
    name = "bm25_prf"
    display_name = "BM25 + PRF (Query Expansion)"
    category = "lexical"
    description = "BM25 kết hợp Pseudo-Relevance Feedback (RM3-style): tự động mở rộng truy vấn từ top-3 tài liệu phản hồi."

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        fb_docs: int = 3,
        fb_terms: int = 6,
        orig_weight: float = 0.65,
    ) -> None:
        self.bm25 = bm25_retriever
        self.chunks = bm25_retriever.chunks
        self.fb_docs = fb_docs
        self.fb_terms = fb_terms
        self.orig_weight = orig_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        q_tokens = nist_tokenize(query)
        if not q_tokens:
            return self.bm25.retrieve(query, top_k=top_k, doc_filter=doc_filter)

        first_scores = self.bm25.score_all(query)
        top_fb_idx = np.argsort(first_scores)[::-1][: self.fb_docs]

        # Compute feedback term weights (TF in top feedback docs * IDF from BM25)
        term_scores: Dict[str, float] = Counter()
        q_set = set(q_tokens)
        idf_map = self.bm25.bm25.idf
        for idx in top_fb_idx:
            if first_scores[idx] <= 0:
                continue
            doc_weight = float(first_scores[idx])
            tf_counts = Counter(self.bm25.tokenized_corpus[int(idx)])
            for term, tf in tf_counts.items():
                if term in q_set or len(term) < 3 or term.isdigit():
                    continue
                idf = max(0.0, float(idf_map.get(term, 0.0)))
                term_scores[term] += doc_weight * math.log1p(tf) * idf

        expansion_terms = [t for t, _ in Counter(term_scores).most_common(self.fb_terms)]
        if not expansion_terms:
            return self.bm25.retrieve(query, top_k=top_k, doc_filter=doc_filter)

        exp_scores = np.asarray(self.bm25.bm25.get_scores(expansion_terms), dtype=np.float32)

        # Normalize both score vectors before blending
        def norm(arr: np.ndarray) -> np.ndarray:
            mx = float(arr.max())
            return arr / mx if mx > 0 else arr

        blended = self.orig_weight * norm(first_scores) + (1.0 - self.orig_weight) * norm(exp_scores)
        indices = np.argsort(blended)[::-1]
        results: List[RetrievedChunk] = []
        for idx in indices:
            ch = self.chunks[int(idx)]
            if doc_filter and ch.doc_id != doc_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    score=float(blended[idx]),
                    rank=len(results) + 1,
                    method=self.name,
                    details={
                        "prf_blended": round(float(blended[idx]), 5),
                        "bm25_orig": round(float(first_scores[idx]), 4),
                        "expanded_terms": expansion_terms,
                    },
                )
            )
            if len(results) >= top_k:
                break
        return results
