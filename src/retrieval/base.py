"""Giao diện cơ sở cho mọi kỹ thuật truy xuất thông tin (Information Retrieval)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.ingestion.chunker import Chunk


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int
    method: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "method": self.method,
            "details": self.details,
            "chunk": {
                "chunk_id": self.chunk.chunk_id,
                "doc_id": self.chunk.doc_id,
                "doc_code": self.chunk.doc_code,
                "doc_short_name": self.chunk.doc_short_name,
                "doc_title": self.chunk.doc_title,
                "page_start": self.chunk.page_start,
                "page_end": self.chunk.page_end,
                "section": self.chunk.section,
                "nist_codes": self.chunk.nist_codes,
                "text": self.chunk.text,
            },
        }


class BaseRetriever(ABC):
    name: str = "base"
    display_name: str = "Base Retriever"
    category: str = "lexical"
    description: str = ""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Truy xuất top-k đoạn văn bản liên quan nhất cho câu truy vấn."""
        raise NotImplementedError
