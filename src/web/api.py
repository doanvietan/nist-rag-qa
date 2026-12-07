"""FastAPI REST API & Web Server cho hệ thống hỏi đáp tiêu chuẩn NIST ứng dụng RAG."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_CHUNKING,
    FIGURES_DIR,
    GEMINI_API_KEY,
    LLM_BACKEND,
    LOCAL_HF_MODEL,
    NIST_DOCUMENTS,
    OPENAI_API_KEY,
    TABLES_DIR,
)
from src.rag.pipeline import NISTRAGPipeline
from src.retrieval.registry import METHOD_ORDER, RetrievalManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1500)
    method: str = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=10)
    doc_filter: Optional[str] = Field(default=None)
    backend: Optional[str] = Field(default=None)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1500)
    method: str = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=15)
    doc_filter: Optional[str] = Field(default=None)


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1500)
    methods: List[str] = Field(default_factory=lambda: ["bm25", "dense_en", "dense_multi", "hybrid_rerank"])
    top_k: int = Field(default=5, ge=1, le=10)
    doc_filter: Optional[str] = Field(default=None)


def create_app(
    retrieval_manager: Optional[RetrievalManager] = None,
    pipeline: Optional[NISTRAGPipeline] = None,
) -> FastAPI:
    app = FastAPI(
        title="NIST Standards RAG & IR Research System",
        description="Hệ thống nghiên cứu đánh giá truy xuất thông tin và hỏi đáp tiêu chuẩn NIST ứng dụng RAG.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state: dict = {
        "manager": retrieval_manager,
        "pipeline": pipeline,
    }

    def get_pipeline() -> NISTRAGPipeline:
        if state["pipeline"] is None:
            mgr = state["manager"] or RetrievalManager(strategy=DEFAULT_CHUNKING)
            state["manager"] = mgr
            state["pipeline"] = NISTRAGPipeline(retrieval_manager=mgr, default_method="hybrid_rerank")
        return state["pipeline"]

    def get_manager() -> RetrievalManager:
        return get_pipeline().manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if FIGURES_DIR.exists():
        app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

    @app.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            return {"message": "NIST RAG API is running. Static UI not found."}
        return FileResponse(str(idx))

    @app.get("/api/health")
    def health():
        mgr = get_manager()
        return {
            "status": "ok",
            "strategy": mgr.strategy,
            "num_chunks": len(mgr.chunks),
            "default_backend": LLM_BACKEND,
            "local_hf_model": LOCAL_HF_MODEL,
            "available_methods": METHOD_ORDER,
            "configured_cloud_backends": {
                "gemini": bool(GEMINI_API_KEY),
                "openai": bool(OPENAI_API_KEY),
            },
        }

    @app.get("/api/metadata")
    def metadata():
        mgr = get_manager()
        return {
            "documents": [
                {
                    "doc_id": d["doc_id"],
                    "code": d["code"],
                    "short_name": d["short_name"],
                    "title": d["title"],
                    "year": d["year"],
                    "topic": d["topic"],
                }
                for d in NIST_DOCUMENTS
            ],
            "methods": [
                {"name": "tfidf", "label": "TF-IDF + Cosine (Lexical)"},
                {"name": "bm25", "label": "Okapi BM25 (Lexical)"},
                {"name": "bm25_prf", "label": "BM25 + PRF Query Expansion"},
                {"name": "dense_en", "label": "Dense English (BGE-small-en-v1.5)"},
                {"name": "dense_multi", "label": "Dense Multilingual (E5-small)"},
                {"name": "hybrid_rrf", "label": "Hybrid RRF (BM25 + E5-small)"},
                {"name": "hybrid_linear", "label": "Hybrid Linear Fusion (α=0.65)"},
                {"name": "hybrid_rerank", "label": "Two-Stage Hybrid + Cross-Encoder Rerank ★"},
            ],
            "backends": [
                {"name": "local_hf", "label": f"Local LLM ({LOCAL_HF_MODEL}) — Miễn phí cục bộ"},
                {"name": "extractive", "label": "Grounded Extractive Synthesis — Siêu nhanh (<50ms)"},
                {"name": "gemini", "label": "Google Gemini API" + (" (Đã cấu hình)" if GEMINI_API_KEY else " (Cần API Key)")},
                {"name": "openai", "label": "OpenAI-Compatible API" + (" (Đã cấu hình)" if OPENAI_API_KEY else " (Cần API Key)")},
                {"name": "ollama", "label": "Ollama Local Server (localhost:11434)"},
            ],
            "num_chunks": len(mgr.chunks),
            "strategy": mgr.strategy,
        }

    @app.post("/api/ask")
    def ask(req: AskRequest):
        if req.method not in METHOD_ORDER:
            raise HTTPException(status_code=400, detail=f"Invalid method: {req.method}")
        pipe = get_pipeline()
        resp = pipe.ask(
            question=req.question,
            method=req.method,
            top_k=req.top_k,
            doc_filter=req.doc_filter or None,
            backend=req.backend or None,
        )
        return resp.to_dict()

    @app.post("/api/retrieve")
    def retrieve(req: RetrieveRequest):
        if req.method not in METHOD_ORDER:
            raise HTTPException(status_code=400, detail=f"Invalid method: {req.method}")
        mgr = get_manager()
        t0 = time.perf_counter()
        results = mgr.get(req.method).retrieve(
            query=req.query,
            top_k=req.top_k,
            doc_filter=req.doc_filter or None,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "query": req.query,
            "method": req.method,
            "latency_ms": elapsed_ms,
            "results": [r.to_dict() for r in results],
        }

    @app.post("/api/compare")
    def compare(req: CompareRequest):
        mgr = get_manager()
        out = []
        for m in req.methods:
            if m not in METHOD_ORDER:
                raise HTTPException(status_code=400, detail=f"Invalid method: {m}")
            retriever = mgr.get(m)
            t0 = time.perf_counter()
            res = retriever.retrieve(
                query=req.query,
                top_k=req.top_k,
                doc_filter=req.doc_filter or None,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            out.append(
                {
                    "method": m,
                    "display_name": retriever.display_name,
                    "category": retriever.category,
                    "latency_ms": elapsed_ms,
                    "results": [r.to_dict() for r in res],
                }
            )
        return {"query": req.query, "comparisons": out}

    @app.get("/api/benchmark")
    def benchmark():
        summary_path = TABLES_DIR / "benchmark_summary.json"
        if not summary_path.exists():
            return {"available": False, "message": "Chưa chạy benchmark. Chạy src/evaluation/run_benchmark.py."}
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        rag_path = TABLES_DIR / "rag_eval_summary.json"
        if rag_path.exists():
            data["rag_eval"] = json.loads(rag_path.read_text(encoding="utf-8"))
        figures = sorted(p.name for p in FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
        data["figures"] = [f"/figures/{name}" for name in figures]
        data["available"] = True
        return data

    return app


app = create_app()
