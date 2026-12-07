# NIST-RAG (`nist-rag-qa`) — Nghiên cứu, Đánh giá Kỹ thuật Truy xuất Thông tin & Hệ thống Hỏi Đáp Tiêu chuẩn NIST Ứng dụng RAG

Đồ án cuối kỳ môn **Xử lý Ngôn ngữ Tự nhiên (NLP)**. Dự án triển khai trọn vẹn từ thu thập dữ liệu tiêu chuẩn NIST chính thức, phân đoạn văn bản, thực nghiệm định lượng **8 kỹ thuật truy xuất thông tin (IR)** trên bộ truy vấn song ngữ **Anh & Việt → Anh**, nghiên cứu ablation (chiến lược chunking & trọng số lai $\alpha$), đến xây dựng **hệ thống Hỏi Đáp (Q&A) ứng dụng RAG** có kiểm chứng trích dẫn và giao diện Web tương tác.

---

## 1. Bộ dữ liệu tiêu chuẩn NIST chính thức

Hệ thống sử dụng **5 ấn phẩm tiêu chuẩn chính thức** (public domain) tải trực tiếp từ cổng lưu trữ `nvlpubs.nist.gov` (**267 trang PDF, ~605 nghìn ký tự**):

| Mã tài liệu | Tên tiêu chuẩn | Năm | Số trang | Chủ đề trọng tâm |
| :--- | :--- | :---: | :---: | :--- |
| **NIST CSWP 29** | *The NIST Cybersecurity Framework (CSF) 2.0* | 2024 | 32 | Khung quản trị rủi ro an ninh mạng (6 chức năng GV/ID/PR/DE/RS/RC, Tiers, Profiles) |
| **NIST SP 800-207** | *Zero Trust Architecture* | 2020 | 59 | Kiến trúc Zero Trust (7 tenets, PE/PA/PEP, Trust Algorithm, triển khai & mối đe dọa) |
| **NIST SP 800-61r3** | *Incident Response Recommendations & Considerations* | 2025 | 48 | Ứng phó sự cố an ninh mạng tích hợp CSF 2.0 Community Profile |
| **NIST SP 800-63B** | *Digital Identity Guidelines: Authentication* | 2017 | 80 | Xác thực danh tính số (AAL1–AAL3, Memorized Secrets, MFA, Session Management) |
| **NIST AI 100-1** | *Artificial Intelligence Risk Management Framework 1.0* | 2023 | 48 | Khung quản trị rủi ro AI (Govern/Map/Measure/Manage, 7 đặc tính Trustworthy AI) |

---

## 2. Các kỹ thuật Truy xuất Thông tin (IR) được cài đặt & đánh giá

| # | Mã phương pháp | Kỹ thuật | Nhóm | Mô tả ngắn |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `tfidf` | **TF-IDF + Cosine** | Lexical | Vector Space Model (unigram + bigram, sublinear TF) với bộ tách từ giữ mã NIST (`GV.OC-01`, `800-63b`, `AAL3`) |
| 2 | `bm25` | **Okapi BM25** | Lexical | Mô hình xác suất Okapi BM25 ($k_1=1.5, b=0.75$) |
| 3 | `bm25_prf` | **BM25 + PRF** | Lexical | Mở rộng truy vấn Pseudo-Relevance Feedback (RM3-style) từ top-3 tài liệu phản hồi |
| 4 | `dense_en` | **Dense English** | Dense | Bi-Encoder tiếng Anh `BAAI/bge-small-en-v1.5` (384-d) |
| 5 | `dense_multi` | **Dense Multilingual** | Dense | Bi-Encoder đa ngôn ngữ `intfloat/multilingual-e5-small` (384-d, hỗ trợ xuyên ngôn ngữ Việt → Anh) |
| 6 | `hybrid_rrf` | **Hybrid RRF** | Hybrid | Kết hợp thứ hạng BM25 + Multilingual E5 bằng Reciprocal Rank Fusion ($k=60$) |
| 7 | `hybrid_linear` | **Hybrid Linear** | Hybrid | Kết hợp tuyến tính điểm chuẩn hóa min-max: $\alpha \cdot \tilde{s}_{\text{dense}} + (1-\alpha) \cdot \tilde{s}_{\text{bm25}}$ |
| 8 | `hybrid_rerank` | **Hybrid + Rerank** | Rerank | Truy xuất 2 giai đoạn: Hybrid RRF chọn top-25 ứng viên → Cross-Encoder đa ngôn ngữ `mmarco-mMiniLMv2-L12-H384-v1` xếp hạng lại |

---

## 3. Cấu trúc thư mục dự án

```text
nist-rag-qa/
├── app.py                              # Điểm khởi chạy Web Application (FastAPI + Uvicorn)
├── run.sh                              # Script khởi chạy nhanh một lệnh
├── requirements.txt                    # Thư viện Python (đã cố định phiên bản tương thích)
├── .env.example                        # Cấu hình mẫu cho LLM cục bộ & API (Gemini/OpenAI/Ollama)
├── README.md                           # Hướng dẫn cài đặt và vận hành
├── REPORT.md                           # Báo cáo học thuật chi tiết kèm số liệu thực nghiệm
├── scripts/
│   ├── download_nist.py                # Tải 5 tài liệu PDF chính thức từ nvlpubs.nist.gov
│   ├── build_corpus.py                 # Trích xuất PDF & phân đoạn theo 3 chiến lược (fixed/recursive/structure)
│   └── cli_qa.py                       # Giao diện dòng lệnh hỏi đáp nhanh NIST RAG
├── src/
│   ├── config.py                       # Cấu hình đường dẫn, danh mục NIST, siêu tham số IR & LLM
│   ├── ingestion/
│   │   ├── parser.py                   # Trích xuất PDF, làm sạch header/footer, nhận diện mục & mã NIST
│   │   └── chunker.py                  # 3 chiến lược chunking: fixed, recursive, structure-aware
│   ├── retrieval/
│   │   ├── base.py                     # Interface BaseRetriever & RetrievedChunk
│   │   ├── lexical.py                  # NIST tokenizer, TF-IDF, Okapi BM25, BM25+PRF
│   │   ├── dense.py                    # Dense Bi-Encoder + cache embedding trên đĩa
│   │   ├── hybrid.py                   # Hybrid RRF & Hybrid Weighted Linear Fusion
│   │   ├── reranker.py                 # Multilingual Cross-Encoder Reranker (Two-Stage)
│   │   └── registry.py                 # Quản lý tập trung 8 bộ truy xuất
│   ├── evaluation/
│   │   ├── benchmark_dataset.py        # 48 truy vấn (EN-Exact, EN-Semantic, VI-CrossLingual, VI-Conceptual)
│   │   ├── metrics.py                  # Hit@k, Recall@k, Precision@k, MRR@10, nDCG@k, MAP@10
│   │   ├── run_benchmark.py            # Chạy toàn bộ thực nghiệm IR, alpha sweep, chunking ablation & vẽ biểu đồ
│   │   └── eval_rag.py                 # Đánh giá End-to-End hệ thống RAG (grounding, citation, latency)
│   ├── rag/
│   │   ├── generator.py                # Bộ sinh đa backend: Local Qwen2.5 (HF), Extractive, Gemini, OpenAI, Ollama
│   │   └── pipeline.py                 # Pipeline RAG hoàn chỉnh + module kiểm chứng trích dẫn
│   └── web/
│       ├── api.py                      # FastAPI REST API (/api/ask, /api/retrieve, /api/compare, /api/benchmark)
│       └── static/                     # Giao diện Web 3 tab (Hỏi đáp RAG, IR Lab, Dashboard thực nghiệm)
├── data/
│   ├── raw/                            # 5 file PDF gốc từ NIST
│   ├── processed/                      # chunks_{fixed,recursive,structure}.jsonl & corpus_stats.json
│   ├── index/                          # Cache vector embedding đã tính sẵn
│   └── eval/                           # nist_benchmark.json (48 truy vấn chuẩn)
├── results/
│   ├── tables/                         # Bảng CSV & JSON kết quả benchmark IR và RAG
│   └── figures/                        # 5 biểu đồ độ phân giải cao (.png)
└── tests/
    └── test_pipeline.py                # Bộ kiểm thử tự động (pytest)
```

---

## 4. Cài đặt & Khởi chạy

### Bước 1: Tạo môi trường ảo và cài đặt thư viện (đã cài sẵn trong `.venv/`)
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu NIST & xây dựng corpus (đã chạy sẵn)
```bash
.venv/bin/python scripts/download_nist.py
.venv/bin/python scripts/build_corpus.py
```

### Bước 3: Chạy lại thực nghiệm đánh giá IR & RAG (tùy chọn, kết quả đã lưu sẵn trong `results/`)
```bash
.venv/bin/python src/evaluation/run_benchmark.py
.venv/bin/python src/evaluation/eval_rag.py
```

### Bước 4: Khởi chạy Web Application
```bash
./run.sh
# Hoặc:
.venv/bin/python app.py
```
Mở trình duyệt tại: **http://127.0.0.1:8000**

Web App cung cấp 3 chức năng trực tiếp:
1. **Hỏi đáp NIST RAG**: Đặt câu hỏi tiếng Việt hoặc tiếng Anh, chọn bộ truy xuất (trong 8 kỹ thuật), chọn LLM cục bộ (`Qwen2.5-0.5B-Instruct`) hoặc chế độ trích xuất siêu nhanh (`extractive`), xem câu trả lời kèm trích dẫn `[1]..[k]` và kiểm chứng độ bám sát nguồn.
2. **So sánh IR trực tiếp (IR Lab)**: Nhập một truy vấn và đối chiếu trực tiếp Top-K kết quả giữa `BM25`, `Dense-EN`, `Dense-Multi`, `Hybrid + Rerank` theo thời gian thực.
3. **Thực nghiệm & Biểu đồ**: Xem toàn bộ bảng điểm thực nghiệm, so sánh theo 4 nhóm truy vấn và 5 biểu đồ trực quan.

### Chế độ dòng lệnh (CLI) & Kiểm thử tự động
```bash
# Hỏi nhanh qua CLI
.venv/bin/python scripts/cli_qa.py "Ba mức độ đảm bảo xác thực AAL1, AAL2 và AAL3 trong NIST SP 800-63B khác nhau như thế nào?"

# Chạy kiểm thử tự động
.venv/bin/pytest -v
```

### Tùy chọn dùng Cloud LLM API (Gemini / OpenAI / Ollama)
Sao chép `.env.example` thành `.env`, điền `GEMINI_API_KEY` (hoặc `OPENAI_API_KEY`) và đổi `LLM_BACKEND=gemini` nếu muốn dùng LLM đám mây thay cho mô hình cục bộ `Qwen2.5-0.5B-Instruct`.
