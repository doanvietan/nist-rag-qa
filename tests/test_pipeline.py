"""Unit & integration tests cho hệ thống nghiên cứu IR & hỏi đáp tiêu chuẩn NIST ứng dụng RAG."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.config import DEFAULT_CHUNKING, PROCESSED_DIR
from src.evaluation.benchmark_dataset import BENCHMARK_QUERIES, compute_relevance_grades
from src.evaluation.metrics import (
    average_precision_at_k,
    evaluate_query,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.ingestion.chunker import load_chunks_jsonl
from src.rag.generator import detect_language, extractive_synthesize
from src.rag.pipeline import NISTRAGPipeline, verify_grounding
from src.retrieval.lexical import BM25PRFRetriever, BM25Retriever, TFIDFRetriever, nist_tokenize
from src.retrieval.registry import RetrievalManager
from src.web.api import create_app


def test_nist_tokenizer_preserves_codes():
    tokens = nist_tokenize("NIST SP 800-63B requires AAL3 and CSF GV.OC-01 compliance.")
    assert "800-63b" in tokens
    assert "aal3" in tokens
    assert "gv.oc-01" in tokens
    assert "gv" in tokens
    assert "oc" in tokens


def test_ir_metrics_math():
    retrieved = ["c1", "c2", "c3", "c4", "c5"]
    grades = {"c1": 2.0, "c3": 1.0, "c9": 2.0}
    rel = {"c1", "c3", "c9"}

    assert hit_rate_at_k(retrieved, rel, 1) == 1.0
    assert recall_at_k(retrieved, rel, 5) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, rel, 5) == pytest.approx(2 / 5)
    assert mrr_at_k(retrieved, rel, 5) == 1.0
    assert average_precision_at_k(retrieved, rel, 5) == pytest.approx((1.0 + 2 / 3) / 3)
    assert 0.0 < ndcg_at_k(retrieved, grades, 5) < 1.0

    # Perfect ranking gives nDCG = 1.0
    assert ndcg_at_k(["c1", "c9", "c3"], grades, 3) == pytest.approx(1.0)

    ev = evaluate_query(retrieved, grades)
    assert ev["Hit@1"] == 1.0
    assert ev["MRR@10"] == 1.0


def test_language_detection():
    assert detect_language("Sáu chức năng của NIST CSF 2.0 là gì?") == "vi"
    assert detect_language("What are the six functions of NIST CSF 2.0?") == "en"


def test_corpus_and_lexical_retrievers():
    chunks = load_chunks_jsonl(PROCESSED_DIR / f"chunks_{DEFAULT_CHUNKING}.jsonl")
    assert len(chunks) > 500
    doc_ids = {c.doc_id for c in chunks}
    assert doc_ids == {
        "NIST_CSF_2.0",
        "NIST_SP_800_207",
        "NIST_SP_800_61r3",
        "NIST_SP_800_63B",
        "NIST_AI_100_1",
    }

    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    prf = BM25PRFRetriever(bm25)

    for ret in (tfidf, bm25, prf):
        res = ret.retrieve("Policy Engine Policy Administrator Policy Enforcement Point", top_k=5)
        assert len(res) == 5
        assert any(r.chunk.doc_id == "NIST_SP_800_207" for r in res)


def test_benchmark_every_query_has_ground_truth():
    chunks = load_chunks_jsonl(PROCESSED_DIR / f"chunks_{DEFAULT_CHUNKING}.jsonl")
    assert len(BENCHMARK_QUERIES) == 48
    for q in BENCHMARK_QUERIES:
        grades = compute_relevance_grades(q, chunks)
        assert len(grades) > 0, f"{q['qid']} has no relevant chunks"
        assert any(v >= 2.0 for v in grades.values()), f"{q['qid']} has no Grade-2 chunk"


def test_rag_grounding_and_api_endpoints():
    mgr = RetrievalManager(strategy=DEFAULT_CHUNKING)
    pipe = NISTRAGPipeline(retrieval_manager=mgr, default_method="bm25", default_backend="extractive")

    resp = pipe.ask(
        "What are the roles of Policy Engine and Policy Enforcement Point in NIST SP 800-207?",
        method="bm25",
        top_k=4,
        backend="extractive",
    )
    assert resp.language == "en"
    assert resp.grounding["has_valid_citation"] == 1
    assert resp.grounding["citation_precision"] == 1.0
    assert any(s["chunk"]["doc_id"] == "NIST_SP_800_207" for s in resp.sources)

    # Verify grounding check catches hallucinated citation numbers
    bad = verify_grounding("Claim [1] and fake citation [9].", mgr.get("bm25").retrieve("AAL3", top_k=3))
    assert bad["invalid_citations"] == [9]
    assert bad["citation_precision"] == 0.5

    # FastAPI endpoints test
    app = create_app(retrieval_manager=mgr, pipeline=pipe)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_meta = client.get("/api/metadata")
    assert r_meta.status_code == 200
    assert len(r_meta.json()["documents"]) == 5

    r_ask = client.post(
        "/api/ask",
        json={
            "question": "What is AAL3 in NIST SP 800-63B?",
            "method": "bm25",
            "backend": "extractive",
            "top_k": 3,
        },
    )
    assert r_ask.status_code == 200
    payload = r_ask.json()
    assert len(payload["sources"]) == 3
    assert "[1]" in payload["answer"]

    r_cmp = client.post(
        "/api/compare",
        json={
            "query": "NIST CSF 2.0 Govern function",
            "methods": ["tfidf", "bm25"],
            "top_k": 3,
        },
    )
    assert r_cmp.status_code == 200
    assert len(r_cmp.json()["comparisons"]) == 2
