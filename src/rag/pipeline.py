"""Pipeline RAG hoàn chỉnh cho hệ thống hỏi đáp tiêu chuẩn NIST kèm kiểm chứng trích dẫn."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.config import DEFAULT_CHUNKING, LLM_BACKEND
from src.rag.generator import GenerationResult, LLMGenerator
from src.retrieval.base import RetrievedChunk
from src.retrieval.registry import RetrievalManager


CITATION_RE = re.compile(r"\[(\d+)\]")


def verify_grounding(answer: str, retrieved: List[RetrievedChunk]) -> Dict[str, float | int | List[int]]:
    """Kiểm chứng trích dẫn [1]..[k] và mức độ bám sát ngữ cảnh (faithfulness proxy)."""
    cited_raw = [int(m) for m in CITATION_RE.findall(answer)]
    valid_range = set(range(1, len(retrieved) + 1))
    valid_citations = sorted({c for c in cited_raw if c in valid_range})
    invalid_citations = sorted({c for c in cited_raw if c not in valid_range})

    # Lexical grounding ratio for technical/content tokens (>=4 chars) appearing in context
    ctx_text = " ".join(r.chunk.context_text for r in retrieved).lower()
    ctx_tokens = set(re.findall(r"[a-z0-9._-]{3,}", ctx_text))
    ans_tech_tokens = set(re.findall(r"[a-z0-9._-]{4,}", answer.lower()))
    if ans_tech_tokens:
        tech_overlap = len(ans_tech_tokens & ctx_tokens) / len(ans_tech_tokens)
    else:
        tech_overlap = 0.0

    citation_precision = (
        len(valid_citations) / (len(valid_citations) + len(invalid_citations))
        if (valid_citations or invalid_citations)
        else 0.0
    )

    return {
        "cited_sources": valid_citations,
        "invalid_citations": invalid_citations,
        "has_valid_citation": int(len(valid_citations) > 0),
        "citation_precision": round(citation_precision, 4),
        "technical_term_grounding": round(tech_overlap, 4),
    }


@dataclass
class RAGResponse:
    question: str
    answer: str
    method: str
    backend_used: str
    model_name: str
    language: str
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    sources: List[dict] = field(default_factory=list)
    grounding: Dict[str, float | int | List[int]] = field(default_factory=dict)
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "method": self.method,
            "backend_used": self.backend_used,
            "model_name": self.model_name,
            "language": self.language,
            "retrieval_ms": self.retrieval_ms,
            "generation_ms": self.generation_ms,
            "total_ms": self.total_ms,
            "sources": self.sources,
            "grounding": self.grounding,
            "fallback_reason": self.fallback_reason,
        }


class NISTRAGPipeline:
    def __init__(
        self,
        retrieval_manager: Optional[RetrievalManager] = None,
        generator: Optional[LLMGenerator] = None,
        strategy: str = DEFAULT_CHUNKING,
        default_method: str = "hybrid_rerank",
        default_backend: str = LLM_BACKEND,
    ) -> None:
        self.manager = retrieval_manager or RetrievalManager(strategy=strategy)
        self.generator = generator or LLMGenerator(default_backend=default_backend)
        self.default_method = default_method

    def ask(
        self,
        question: str,
        method: Optional[str] = None,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> RAGResponse:
        t_start = time.perf_counter()
        use_method = method or self.default_method
        retriever = self.manager.get(use_method)

        t_ret = time.perf_counter()
        retrieved = retriever.retrieve(question, top_k=top_k, doc_filter=doc_filter)
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 1)

        gen: GenerationResult = self.generator.generate(
            question=question,
            chunks=retrieved,
            backend=backend,
        )
        grounding = verify_grounding(gen.answer, retrieved)
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)

        return RAGResponse(
            question=question,
            answer=gen.answer,
            method=use_method,
            backend_used=gen.backend_used,
            model_name=gen.model_name,
            language=gen.language,
            retrieval_ms=retrieval_ms,
            generation_ms=gen.latency_ms,
            total_ms=total_ms,
            sources=[item.to_dict() for item in retrieved],
            grounding=grounding,
            fallback_reason=gen.fallback_reason,
        )
