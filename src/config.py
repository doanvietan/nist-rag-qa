"""Cấu hình trung tâm cho hệ thống nghiên cứu IR & hỏi đáp tiêu chuẩn NIST ứng dụng RAG."""

from __future__ import annotations

import os
from pathlib import Path

# Disable XetHub CDN transport so HuggingFace uses reliable standard HTTPS downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):
        return False

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = DATA_DIR / "eval"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Official NIST publications (US Government Public Domain, from nvlpubs.nist.gov)
NIST_DOCUMENTS = [
    {
        "doc_id": "NIST_CSF_2.0",
        "code": "NIST CSWP 29",
        "title": "The NIST Cybersecurity Framework (CSF) 2.0",
        "short_name": "NIST CSF 2.0",
        "year": 2024,
        "topic": "Cybersecurity Risk Management Framework",
        "filename": "NIST.CSWP.29.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
    },
    {
        "doc_id": "NIST_SP_800_207",
        "code": "NIST SP 800-207",
        "title": "Zero Trust Architecture",
        "short_name": "NIST SP 800-207 (Zero Trust)",
        "year": 2020,
        "topic": "Zero Trust Architecture",
        "filename": "NIST.SP.800-207.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
    },
    {
        "doc_id": "NIST_SP_800_61r3",
        "code": "NIST SP 800-61 Rev. 3",
        "title": "Incident Response Recommendations and Considerations for Cybersecurity Risk Management",
        "short_name": "NIST SP 800-61r3 (Incident Response)",
        "year": 2025,
        "topic": "Incident Response & CSF 2.0 Community Profile",
        "filename": "NIST.SP.800-61r3.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf",
    },
    {
        "doc_id": "NIST_SP_800_63B",
        "code": "NIST SP 800-63B",
        "title": "Digital Identity Guidelines: Authentication and Lifecycle Management",
        "short_name": "NIST SP 800-63B (Authentication)",
        "year": 2017,
        "topic": "Digital Identity & Authentication Assurance",
        "filename": "NIST.SP.800-63b.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
    },
    {
        "doc_id": "NIST_AI_100_1",
        "code": "NIST AI 100-1",
        "title": "Artificial Intelligence Risk Management Framework (AI RMF 1.0)",
        "short_name": "NIST AI RMF 1.0",
        "year": 2023,
        "topic": "AI Risk Management",
        "filename": "NIST.AI.100-1.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
    },
]

# Retrieval models
DENSE_EN_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_MULTI_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Default chunking parameters
DEFAULT_CHUNKING = "structure"
CHUNK_CONFIGS = {
    "fixed": {"chunk_size": 700, "overlap": 120},
    "recursive": {"chunk_size": 850, "overlap": 150},
    "structure": {"chunk_size": 900, "overlap": 150},
}

# Hybrid & Reranking hyperparameters
RRF_K = 60
HYBRID_ALPHA = 0.65  # Weight for dense score in convex combination
RERANK_CANDIDATES = 25

# LLM Generation Settings
LLM_BACKEND = os.getenv("LLM_BACKEND", "local_hf")
LOCAL_HF_MODEL = os.getenv("LOCAL_HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8000"))
