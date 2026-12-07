"""Truy xuất ngữ nghĩa dày đặc (Dense Retrieval) dùng Bi-Encoder + FAISS IndexFlatIP."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import List, Optional

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config import INDEX_DIR
from src.ingestion.chunker import Chunk
from src.retrieval.base import BaseRetriever, RetrievedChunk


def _detect_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


class DenseRetriever(BaseRetriever):
    category = "dense"

    def __init__(
        self,
        chunks: List[Chunk],
        model_name: str,
        name: str,
        display_name: str,
        description: str,
        strategy: str = "structure",
        batch_size: int = 32,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.chunks = chunks
        self.model_name = model_name
        self.name = name
        self.display_name = display_name
        self.description = description
        self.strategy = strategy
        self.batch_size = batch_size
        self.device = _detect_device()

        self.is_e5 = "e5" in model_name.lower()
        self.is_bge = "bge" in model_name.lower()

        self.model = SentenceTransformer(model_name, device=self.device)
        self.cache_dir = (cache_dir or INDEX_DIR) / f"{strategy}__{_slugify(model_name)}"
        self.embeddings = self._load_or_encode()

        dim = self.embeddings.shape[1]
        if faiss is not None:
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.embeddings)
        else:
            self.index = None

    def _corpus_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        h.update(str(len(self.chunks)).encode("utf-8"))
        for ch in self.chunks:
            h.update(ch.chunk_id.encode("utf-8"))
            h.update(str(ch.char_len).encode("utf-8"))
        return h.hexdigest()[:16]

    def _format_passage(self, text: str) -> str:
        if self.is_e5:
            return f"passage: {text}"
        return text

    def _format_query(self, query: str) -> str:
        if self.is_e5:
            return f"query: {query}"
        if self.is_bge:
            return f"Represent this sentence for searching relevant passages: {query}"
        return query

    def _load_or_encode(self) -> np.ndarray:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        emb_path = self.cache_dir / "embeddings.npy"
        meta_path = self.cache_dir / "meta.json"
        fp = self._corpus_fingerprint()

        if emb_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == fp and meta.get("num_chunks") == len(self.chunks):
                    arr = np.load(emb_path).astype(np.float32)
                    if arr.shape[0] == len(self.chunks):
                        return arr
            except Exception:
                pass

        passages = [self._format_passage(c.context_text) for c in self.chunks]
        emb = self.model.encode(
            passages,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        np.save(emb_path, emb)
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "strategy": self.strategy,
                    "num_chunks": len(self.chunks),
                    "dim": int(emb.shape[1]),
                    "fingerprint": fp,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return emb

    def encode_query(self, query: str) -> np.ndarray:
        q_text = self._format_query(query)
        vec = self.model.encode(
            [q_text],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return vec

    def score_all(self, query: str) -> np.ndarray:
        q_vec = self.encode_query(query)
        # Inner product on L2-normalized vectors == Cosine similarity
        return (self.embeddings @ q_vec[0]).astype(np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        q_vec = self.encode_query(query)
        search_k = min(len(self.chunks), top_k * 6 if doc_filter else top_k)
        if self.index is not None:
            scores_2d, indices_2d = self.index.search(q_vec, search_k)
            top_scores, top_indices = scores_2d[0], indices_2d[0]
        else:
            all_scores = (self.embeddings @ q_vec[0]).astype(np.float32)
            top_indices = np.argsort(all_scores)[::-1][:search_k]
            top_scores = all_scores[top_indices]

        results: List[RetrievedChunk] = []
        for score, idx in zip(top_scores, top_indices):
            if idx < 0:
                continue
            ch = self.chunks[int(idx)]
            if doc_filter and ch.doc_id != doc_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    score=float(score),
                    rank=len(results) + 1,
                    method=self.name,
                    details={"cosine_sim": round(float(score), 5)},
                )
            )
            if len(results) >= top_k:
                break
        return results
