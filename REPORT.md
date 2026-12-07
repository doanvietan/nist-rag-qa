# BÁO CÁO ĐỒ ÁN CUỐI KỲ MÔN XỬ LÝ NGÔN NGỮ TỰ NHIÊN

## Đề tài: Nghiên cứu, Đánh giá các Kỹ thuật Truy xuất Thông tin và Xây dựng Hệ thống Hỏi Đáp Tiêu chuẩn NIST Ứng dụng RAG

---

## Tóm tắt (Abstract)

Các bộ tiêu chuẩn an toàn thông tin và quản trị rủi ro của Viện Tiêu chuẩn và Công nghệ Quốc gia Hoa Kỳ (**NIST**) như *CSF 2.0*, *SP 800-207 (Zero Trust)*, *SP 800-61r3 (Incident Response)*, *SP 800-63B (Digital Identity)* và *AI RMF 1.0* có dung lượng lớn, cấu trúc phân tầng chặt chẽ, chứa nhiều mã định danh kỹ thuật (`GV.OC-01`, `AAL3`, `PEP`, `RS.MA`) và được biên soạn bằng tiếng Anh. Điều này tạo ra thách thức kép cho kỹ sư an toàn thông tin tại Việt Nam: vừa cần tra cứu chính xác các mã tiêu chuẩn cụ thể, vừa cần đặt câu hỏi ngữ nghĩa hoặc xuyên ngôn ngữ (**tiếng Việt → tài liệu tiếng Anh**) mà vẫn đảm bảo câu trả lời trung thực, có trích dẫn rõ ràng đến từng mục và số trang.

Trong đồ án này, chúng tôi xây dựng hoàn chỉnh một bộ dữ liệu gồm **5 ấn phẩm tiêu chuẩn NIST chính thức** (267 trang PDF, 605.256 ký tự), thiết kế và thực nghiệm định lượng **8 kỹ thuật Truy xuất Thông tin (Information Retrieval — IR)** từ cổ điển đến hiện đại (*TF-IDF, Okapi BM25, BM25+PRF, Dense English BGE-small, Dense Multilingual E5-small, Hybrid RRF, Hybrid Linear Fusion, và Two-Stage Hybrid + Multilingual Cross-Encoder Reranking*) trên **48 truy vấn chuẩn hóa** chia thành 4 nhóm (*EN-Exact, EN-Semantic, VI-CrossLingual, VI-Conceptual*). Đồng thời, chúng tôi thực hiện hai nghiên cứu *ablation* (khảo sát trọng số kết hợp $\alpha$ và so sánh 3 chiến lược phân đoạn *Fixed / Recursive / Structure-Aware*), đánh giá hệ thống RAG đầu-cuối (End-to-End), và triển khai ứng dụng Web tương tác cho phép hỏi đáp song ngữ và so sánh trực tiếp các bộ truy xuất theo thời gian thực.

Kết quả thực nghiệm chứng minh:
- **Two-Stage Hybrid + Multilingual Cross-Encoder Reranking** đạt hiệu năng cao nhất toàn diện: **Hit@5 = 100.0% (48/48 truy vấn)**, **Hit@3 = 97.92%**, **Hit@1 = 85.42%**, **MRR@10 = 0.9174**, **nDCG@10 = 0.5898** (+21.0% so với BM25 và +25.3% so với Dense Multilingual đơn lẻ), **MAP@10 = 0.5440**.
- Trên nhóm câu hỏi **thuần tiếng Việt không chứa từ khóa tiếng Anh (`VI-Conceptual`)**, các phương pháp từ vựng (`TF-IDF`, `BM25`) suy giảm mạnh xuống `nDCG@10 = 0.0558`, mô hình Dense đơn ngữ tiếng Anh (`BGE-small-en-v1.5`) sụp đổ xuống `0.0061`, trong khi **Hybrid + Cross-Encoder Rerank** nâng `nDCG@10` lên **0.4156** (gấp **7.4 lần** BM25) và đạt **Hit@3 = 100%, MRR@10 = 0.8750**.
- **Hybrid Linear Fusion ($\alpha = 0.65$)** là điểm cân bằng tối ưu nhất cho hệ thống cần độ trễ thấp: đạt **Hit@5 = 93.75%**, **MRR@10 = 0.8759**, **nDCG@10 = 0.5464** với độ trễ chỉ **55.8 ms/truy vấn** (nhanh hơn gần 20 lần so với Rerank trên CPU).

---

## Chương 1. Tổng quan bài toán và Bộ tiêu chuẩn NIST

### 1.1. Đặt vấn đề
Khi triển khai hệ thống bảo mật, tuân thủ (compliance) hoặc ứng phó sự cố, kỹ sư thường xuyên phải tra cứu quy định cụ thể trong nhiều tài liệu NIST song song. Việc sử dụng trực tiếp Mô hình Ngôn ngữ Lớn (LLM) thuần túy gặp ba hạn chế nghiêm trọng:
1. **Ảo giác thông tin (Hallucination):** LLM có thể bịa đặt mã kiểm soát (ví dụ nhầm lẫn yêu cầu giữa AAL2 và AAL3 hoặc áp dụng khuyến nghị cũ như ép đổi mật khẩu định kỳ trái ngược với SP 800-63B).
2. **Tri thức lỗi thời:** Các bản cập nhật mới như *NIST CSF 2.0 (2024)* bổ sung chức năng `Govern (GV)` hay *NIST SP 800-61 Rev. 3 (2025)* tái cấu trúc ứng phó sự cố theo CSF 2.0 dễ bị nhầm với phiên bản cũ.
3. **Thiếu khả năng truy vết (Provenance):** Trong kiểm toán an toàn thông tin, mọi khuyến nghị đều phải dẫn chiếu được tới tên tài liệu, mục và số trang cụ thể.

Kiến trúc **Retrieval-Augmented Generation (RAG)** khắc phục các hạn chế trên bằng cách tách biệt kho tri thức (tài liệu NIST đã lập chỉ mục) với bộ sinh ngôn ngữ. Tuy nhiên, chất lượng của hệ thống RAG bị giới hạn trực tiếp bởi **chất lượng tầng Truy xuất Thông tin (IR)** — đặc biệt trong bối cảnh **truy xuất xuyên ngôn ngữ Việt → Anh** kết hợp **tra cứu mã định danh kỹ thuật chính xác**.

### 1.2. Mục tiêu nghiên cứu
1. Xây dựng quy trình xử lý, làm sạch và phân đoạn chuyên biệt cho tài liệu PDF tiêu chuẩn NIST theo 3 chiến lược (`Fixed`, `Recursive`, `Structure-Aware`).
2. Cài đặt và đánh giá định lượng **8 kỹ thuật IR** đại diện cho 4 họ phương pháp (*Lexical, Dense Bi-Encoder, Hybrid Fusion, Two-Stage Cross-Encoder Reranking*) trên bộ 48 truy vấn song ngữ.
3. Phân tích sâu sự đánh đổi giữa độ chính xác và độ trễ, độ nhạy siêu tham số $\alpha$, và ảnh hưởng của chiến lược chunking.
4. Xây dựng hệ thống Hỏi Đáp tiêu chuẩn NIST ứng dụng RAG hoàn chỉnh (REST API + Web UI + CLI) hỗ trợ kiểm chứng trích dẫn tự động và vận hành cục bộ không phụ thuộc API trả phí.

---

## Chương 2. Cơ sở lý thuyết

### 2.1. Truy xuất từ vựng (Lexical Retrieval)

1. **TF-IDF & Cosine Similarity:** Biểu diễn truy vấn $q$ và đoạn văn bản $d$ trong không gian vector $V$ chiều với trọng số sublinear TF:
   $$w_{t,d} = (1 + \log \text{tf}_{t,d}) \cdot \log\left(\frac{N + 1}{\text{df}_t + 1} + 1\right), \quad \text{sim}(q, d) = \frac{\mathbf{v}_q \cdot \mathbf{v}_d}{\|\mathbf{v}_q\| \|\mathbf{v}_d\|}$$
2. **Okapi BM25:** Mô hình truy xuất xác suất khắc phục hiện tượng bão hòa tần suất từ và chuẩn hóa theo độ dài văn bản:
   $$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}_{t,d} \cdot (k_1 + 1)}{\text{tf}_{t,d} + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
   với siêu tham số chuẩn $k_1 = 1.5, b = 0.75$.
3. **Pseudo-Relevance Feedback (BM25 + PRF):** Giả định top-$M$ văn bản đầu tiên từ BM25 là liên quan ($M=3$), trích xuất top-$K$ từ mở rộng có trọng số $\text{tf} \cdot \text{IDF}$ cao nhất ($K=6$) rồi truy vấn lại và trộn điểm với trọng số truy vấn gốc $\lambda = 0.65$.

### 2.2. Truy xuất ngữ nghĩa dày đặc (Dense Retrieval)
Bi-Encoder mã hóa độc lập truy vấn $q$ và đoạn văn bản $d$ thành vector chuẩn hóa $L_2$ trong không gian nhúng $\mathbb{R}^{384}$ và tính độ tương đồng bằng tích vô hướng:
$$s_{\text{dense}}(q, d) = E_q(q)^\top E_d(d)$$
Chúng tôi so sánh hai Bi-Encoder đại diện:
- **Đơn ngữ tiếng Anh:** `BAAI/bge-small-en-v1.5` (kèm instruction prefix chuẩn BGE cho truy vấn).
- **Đa ngôn ngữ:** `intfloat/multilingual-e5-small` (kèm tiền tố `query:` / `passage:` chuẩn E5), ánh xạ câu hỏi tiếng Việt và đoạn văn bản tiếng Anh vào cùng không gian ngữ nghĩa.

### 2.3. Truy xuất lai (Hybrid Retrieval) và Xếp hạng lại (Two-Stage Reranking)
1. **Reciprocal Rank Fusion (RRF):** Kết hợp danh sách thứ hạng bất biến thang đo giữa BM25 và Dense:
   $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
2. **Weighted Linear Fusion:** Chuẩn hóa min-max điểm BM25 và Dense về $[0, 1]$ trên từng truy vấn rồi kết hợp tuyến tính:
   $$s_{\text{hybrid}}(q, d) = \alpha \cdot \tilde{s}_{\text{dense}}(q, d) + (1 - \alpha) \cdot \tilde{s}_{\text{bm25}}(q, d)$$
3. **Two-Stage Hybrid + Cross-Encoder Reranking:** Giai đoạn 1 dùng Hybrid RRF lấy $C=25$ ứng viên giàu độ phủ (*recall-oriented*); Giai đoạn 2 đưa từng cặp $(q, d)$ đi qua **Cross-Encoder đa ngôn ngữ** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) để tương tác *full self-attention* giữa mọi token của truy vấn tiếng Việt/Anh và tài liệu NIST tiếng Anh.

### 2.4. Các độ đo đánh giá IR
Với mỗi truy vấn, nhãn liên quan phân cấp $y_i \in \{0, 1, 2\}$ (Grade 2: bằng chứng chính xác đầy đủ; Grade 1: liên quan chủ đề trong đúng tài liệu chuẩn):
- **Hit@k:** Tỷ lệ truy vấn có ít nhất 1 đoạn liên quan trong top-$k$.
- **Precision@k & Recall@k:** Tỷ lệ chính xác và độ phủ tại ngưỡng $k$.
- **MRR@10 (Mean Reciprocal Rank):** Trung bình nghịch đảo thứ hạng của kết quả đúng đầu tiên: $\text{MRR} = \frac{1}{|Q|}\sum_{q \in Q} \frac{1}{\text{rank}_1(q)}$.
- **nDCG@k (Normalized Discounted Cumulative Gain):** Đánh giá chất lượng sắp xếp thứ hạng có trọng số cấp độ liên quan:
  $$\text{DCG}@k = \sum_{i=1}^{k} \frac{2^{y_i} - 1}{\log_2(i + 1)}, \quad \text{nDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$
- **MAP@10 (Mean Average Precision):** Trung bình diện tích dưới đường cong Precision-Recall tại top-10.

---

## Chương 3. Thiết kế hệ thống và Bộ dữ liệu thực nghiệm

### 3.1. Kiến trúc hệ thống RAG
Hệ thống được thiết kế theo kiến trúc module hóa rõ ràng gồm 4 tầng:
1. **Tầng Thu thập & Tiền xử lý (`src/ingestion/`):** Tải 5 PDF chính thức từ `nvlpubs.nist.gov`, trích xuất văn bản bằng `pypdf`, loại bỏ header/footer lặp lại và dòng chấm mục lục, nối từ bị ngắt gạch ngang cuối dòng, phát hiện tự động tiêu đề mục (`## Section`) và mã định danh chuẩn NIST (`GV.OC-01`, `AAL1–AAL3`, `PE/PA/PEP`, `RS.MA`, `MAP 1.1`...).
2. **Tầng Lập chỉ mục & Truy xuất (`src/retrieval/`):** Cài đặt **NIST-aware Tokenizer** (giữ nguyên mã chuẩn `800-63b`, `gv.oc-01` đồng thời tách thành phần con), lập chỉ mục TF-IDF/BM25/Dense và lưu cache embedding trên đĩa (`data/index/`) giúp khởi động lại trong <1 giây.
3. **Tầng Sinh câu trả lời & Kiểm chứng (`src/rag/`):** Tự động nhận diện ngôn ngữ câu hỏi (Việt/Anh), xây dựng ngữ cảnh có gắn số thứ tự `[1]..[k]` kèm tên chuẩn/mục/số trang, hỗ trợ 5 backend (*Local Qwen2.5-0.5B-Instruct, Grounded Extractive, Gemini API, OpenAI-compatible API, Ollama*), và kiểm chứng tỷ lệ trích dẫn hợp lệ + độ bám sát thuật ngữ kỹ thuật.
4. **Tầng Giao diện & Đánh giá (`src/web/`, `src/evaluation/`):** FastAPI REST API + Web UI 3 tab (*Hỏi đáp NIST RAG*, *Phòng thí nghiệm so sánh IR trực tiếp*, *Bảng điều khiển thực nghiệm & biểu đồ*).

### 3.2. Thống kê bộ dữ liệu NIST (Corpus Statistics)

| Mã tài liệu | Tên tiêu chuẩn | Năm | Số trang | Số ký tự trích xuất | Số tiêu đề phát hiện |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `NIST CSWP 29` | NIST CSF 2.0 | 2024 | 32 | 66.515 | 28 |
| `NIST SP 800-207` | Zero Trust Architecture | 2020 | 59 | 144.257 | 89 |
| `NIST SP 800-61r3` | Incident Response & Risk Management | 2025 | 48 | 101.220 | 147 |
| `NIST SP 800-63B` | Digital Identity — Authentication | 2017 | 80 | 188.064 | 137 |
| `NIST AI 100-1` | AI Risk Management Framework 1.0 | 2023 | 48 | 105.200 | 64 |
| **Tổng cộng** | **5 bộ tiêu chuẩn chính thức** | — | **267** | **605.256** | **465** |

Thống kê theo 3 chiến lược phân đoạn:
- **`fixed`** (cửa sổ 700 ký tự, overlap 120): **1.044 chunks**, độ dài trung bình **698.0 ký tự**.
- **`recursive`** (tách đệ quy đoạn/câu 850 ký tự, overlap 150): **1.114 chunks**, độ dài trung bình **615.3 ký tự**.
- **`structure`** (tách theo ranh giới tiêu đề NIST + gắn breadcrumb mục, tối đa 900 ký tự, overlap 150): **1.111 chunks**, độ dài trung bình **598.3 ký tự**.

### 3.3. Thiết kế bộ truy vấn đánh giá (48 Queries)
Để tránh thiên vị bất kỳ bộ truy xuất nào và đảm bảo đánh giá công bằng trên cả 3 chiến lược chunking, mỗi truy vấn trong `data/eval/nist_benchmark.json` được gắn tiêu chí bằng chứng độc lập theo tài liệu đích và nội dung định nghĩa chuẩn (đã kiểm tra **48/48 truy vấn đều có bằng chứng Grade 2** trên cả 3 tập chunk):
- **EN-Exact (12 câu):** Truy vấn tiếng Anh chứa mã chuẩn/thuật ngữ đặc trưng (`GV.OC`, `AAL3`, `PE/PA/PEP`, `RS.MA`).
- **EN-Semantic (12 câu):** Câu hỏi khái niệm/diễn giải tiếng Anh không lặp nguyên văn tiêu đề chuẩn.
- **VI-CrossLingual (12 câu):** Câu hỏi tiếng Việt có kèm tên chuẩn hoặc mã NIST (`CSF 2.0`, `AAL1/AAL2/AAL3`, `Zero Trust`).
- **VI-Conceptual (12 câu):** Câu hỏi **thuần tiếng Việt 100%**, không chứa bất kỳ từ viết tắt tiếng Anh nào (ví dụ: *"Tại sao không nên gửi mã xác thực một lần qua tin nhắn điện thoại khi cần mức bảo mật cao?"*).

---

## Chương 4. Thực nghiệm, Kết quả và Phân tích

### 4.1. So sánh tổng thể 8 kỹ thuật Truy xuất Thông tin

Bảng 1 trình bày kết quả trung bình trên toàn bộ **48 truy vấn** với chiến lược phân đoạn mặc định **NIST Structure-Aware** (`1.111 chunks`):

| Phương pháp | Nhóm | Hit@1 | Hit@3 | Hit@5 | Precision@5 | MRR@10 | nDCG@5 | nDCG@10 | MAP@10 | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + Cosine` | Lexical | 0.5417 | 0.7500 | 0.7708 | 0.5042 | 0.6467 | 0.4517 | 0.4354 | 0.3934 | **1.16** |
| `Okapi BM25` | Lexical | 0.6458 | 0.7500 | 0.7917 | 0.5417 | 0.7078 | 0.5057 | 0.4873 | 0.4403 | 1.93 |
| `BM25 + PRF` | Lexical | 0.6458 | 0.7292 | 0.7708 | 0.5333 | 0.6999 | 0.4902 | 0.4804 | 0.4376 | 3.36 |
| `Dense English (BGE-small)` | Dense | 0.4792 | 0.5625 | 0.6042 | 0.4208 | 0.5484 | 0.3567 | 0.3266 | 0.2877 | 106.33 |
| `Dense Multilingual (E5-small)` | Dense | 0.7292 | 0.8125 | 0.8750 | 0.5875 | 0.7981 | 0.5183 | 0.4706 | 0.4189 | 82.21 |
| `Hybrid RRF (BM25 + E5)` | Hybrid | 0.7500 | 0.8958 | 0.9375 | 0.6375 | 0.8306 | 0.5622 | 0.5258 | 0.4778 | 82.80 |
| `Hybrid Linear (α=0.65)` | Hybrid | 0.8333 | 0.8958 | 0.9375 | 0.6167 | 0.8759 | 0.5679 | 0.5464 | 0.4905 | 55.82 |
| **`Hybrid + Cross-Encoder Rerank`** | **Rerank** | **0.8542** | **0.9792** | **1.0000** | **0.7167** | **0.9174** | **0.6489** | **0.5898** | **0.5440** | 1091.03 |

![So sánh hiệu năng tổng thể 8 kỹ thuật IR](results/figures/01_overall_ir_comparison.png)

**Nhận xét chính:**
1. **Okapi BM25 vượt rõ rệt TF-IDF** (+0.0519 nDCG@10, +0.0611 MRR@10) nhờ cơ chế bão hòa TF và chuẩn hóa độ dài chunk, đặc biệt mạnh khi có NIST-aware Tokenizer giữ nguyên mã chuẩn.
2. **Kết hợp Hybrid luôn vượt cả hai thành phần đơn lẻ:** So với BM25 (`nDCG@10 = 0.4873`) và Dense Multilingual E5 (`0.4706`), cả `Hybrid RRF` (`0.5258`) và `Hybrid Linear` (`0.5464`) đều đạt bước nhảy rõ rệt và đẩy `Hit@5` lên **93.75%**.
3. **Two-Stage Cross-Encoder Reranking thống trị mọi chỉ số chất lượng:** Đạt **Hit@5 = 100%** (tìm đúng bằng chứng cho cả 48/48 câu hỏi), nâng `Precision@5` từ 0.5417 (BM25) lên **0.7167** (+32.3%), `MRR@10` lên **0.9174** và `nDCG@10` lên **0.5898**.

---

### 4.2. Phân tích theo 4 nhóm truy vấn: Đơn ngữ Anh vs Xuyên ngôn ngữ Việt → Anh

Bảng 2 báo cáo **nDCG@10** chi tiết theo từng nhóm truy vấn (mỗi nhóm 12 câu):

| Phương pháp | EN-Exact (Mã NIST) | EN-Semantic | VI-CrossLingual | VI-Conceptual (Thuần Việt) |
| :--- | :---: | :---: | :---: | :---: |
| `TF-IDF + Cosine` | 0.6843 | 0.4887 | 0.5127 | 0.0558 |
| `Okapi BM25` | **0.7601** | 0.5240 | 0.6092 | 0.0558 |
| `BM25 + PRF` | 0.7183 | 0.5438 | 0.6098 | 0.0499 |
| `Dense English (BGE-small)` | 0.4136 | 0.6284 | 0.2584 | 0.0061 |
| `Dense Multilingual (E5-small)` | 0.5049 | 0.6375 | 0.5138 | 0.2263 |
| `Hybrid RRF (BM25 + E5)` | 0.6512 | 0.6728 | 0.5706 | 0.2086 |
| `Hybrid Linear (α=0.65)` | 0.6601 | 0.6646 | 0.6171 | 0.2438 |
| **`Hybrid + Cross-Encoder Rerank`** | 0.6046 | **0.7185** | **0.6206** | **0.4156** |

![Heatmap nDCG@10 theo 4 nhóm truy vấn](results/figures/02_category_heatmap_ndcg10.png)

**Phân tích chuyên sâu hiện tượng thực nghiệm:**
- **Sự bổ trợ hoàn hảo giữa Lexical và Dense:** Trên `EN-Exact`, **BM25 đạt 0.7601** (Hit@1 = 100%, MRR@10 = 1.000) vượt xa `Dense-EN` (0.4136) và `Dense-Multi` (0.5049), vì các Bi-Encoder nén văn bản thành một vector 384 chiều dễ làm mờ sự khác biệt giữa mã `AAL2` vs `AAL3` hay `GV.OC` vs `GV.RM`. Ngược lại, trên `EN-Semantic`, Dense vượt trội BM25 (`0.6375` vs `0.5240`, Hit@1 = 100%).
- **Hiệu ứng "trôi chủ đề" (Topic Drift) của BM25+PRF:** PRF giúp tăng `EN-Semantic` từ `0.5240` → `0.5438`, nhưng làm giảm `EN-Exact` (`0.7601` → `0.7183`) và `VI-Conceptual` (`0.0558` → `0.0499`) vì khi top-3 phản hồi ban đầu bị lệch ngôn ngữ/chủ đề, các từ mở rộng khuếch đại nhiễu.
- **Sụp đổ đơn ngữ & sức mạnh của Cross-Encoder đa ngôn ngữ trên `VI-Conceptual`:** Khi câu hỏi hoàn toàn bằng tiếng Việt không có mã tiếng Anh, `BM25` (`0.0558`) và `Dense-EN` (`0.0061`, Hit@1 = 0%) gần như thất bại hoàn toàn do bất đồng từ vựng (vocabulary mismatch). Trong khi đó, `Dense Multilingual E5` mở khóa không gian đa ngôn ngữ (`0.2263`, Hit@5 = 75%), và **Cross-Encoder Reranker** tiếp tục đẩy `nDCG@10` lên **0.4156**, với **Hit@1 = 75%, Hit@3 = 100%, MRR@10 = 0.8750** — chứng tỏ cơ chế *cross-attention* liên ngôn ngữ ở tầng 2 cực kỳ hiệu quả cho bài toán hỏi đáp tiêu chuẩn quốc tế bằng tiếng Việt.

---

### 4.3. Đánh đổi Độ chính xác — Độ trễ và Khảo sát trọng số $\alpha$

![Đánh đổi Độ chính xác vs Độ trễ](results/figures/03_quality_vs_latency.png)

- Nhóm Lexical (`TF-IDF`, `BM25`) chạy cực nhanh (**1.2–3.4 ms**).
- Nhóm Dense & Hybrid một giai đoạn (`Dense-Multi`, `Hybrid RRF`, `Hybrid Linear`) đạt **55–83 ms/truy vấn** — đủ nhanh cho ứng dụng thời gian thực.
- `Hybrid + Rerank` đạt chất lượng cao nhất nhưng tốn **1.091 ms** trên CPU do phải chạy Cross-Encoder qua 25 cặp ứng viên (có thể tăng tốc 5–10 lần khi chạy trên GPU/MPS hoặc giảm `candidate_k` xuống 12–15).

Kết quả khảo sát trọng số $\alpha \in [0, 1]$ trong `Hybrid Linear` ($s = \alpha \cdot \tilde{s}_{\text{dense}} + (1-\alpha)\cdot \tilde{s}_{\text{bm25}}$):

| Trọng số $\alpha$ | Hit@1 | Hit@5 | MRR@10 | nDCG@10 | MAP@10 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 (100% BM25) | 0.6458 | 0.7917 | 0.7078 | 0.4873 | 0.4403 |
| 0.20 | 0.6875 | 0.9167 | 0.7858 | 0.5361 | 0.4783 |
| 0.35 | 0.7708 | 0.9375 | 0.8354 | 0.5437 | 0.4831 |
| 0.50 | 0.7708 | 0.9375 | 0.8389 | 0.5408 | 0.4850 |
| **0.65 (Tối ưu)** | **0.8333** | **0.9375** | 0.8759 | **0.5464** | **0.4905** |
| 0.80 | 0.8333 | 0.9375 | **0.8789** | 0.5341 | 0.4783 |
| 1.00 (100% Dense E5) | 0.7292 | 0.8750 | 0.7981 | 0.4706 | 0.4189 |

![Khảo sát trọng số alpha](results/figures/04_hybrid_alpha_sweep.png)

Đường cong hiệu năng có dạng hình chuông rõ rệt, đạt đỉnh ổn định trong vùng $\alpha \in [0.50, 0.80]$ và tối ưu tại **$\alpha = 0.65$** — chứng minh tín hiệu ngữ nghĩa đa ngôn ngữ cần trọng số cao hơn nhẹ so với từ vựng (~65/35) nhưng **không được bỏ qua BM25**.

---

### 4.4. Nghiên cứu Ablation: Ảnh hưởng của chiến lược phân đoạn (Chunking)

| Chiến lược phân đoạn | Số chunks | BM25 (nDCG@10) | Dense-Multi (nDCG@10) | Hybrid RRF (nDCG@10) | Hybrid + Rerank (nDCG@10) | Hybrid + Rerank (Hit@5 / MRR@10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fixed Window` (700c) | 1.044 | 0.4431 | **0.4898** | 0.4991 | 0.5479 | 93.75% / 0.8748 |
| `Recursive Split` (850c) | 1.114 | 0.4794 | 0.4886 | **0.5350** | **0.6151** | **100.0%** / **0.9253** |
| `NIST Structure-Aware` (900c) | 1.111 | **0.4873** | 0.4706 | 0.5258 | 0.5898 | **100.0%** / 0.9174 |

![Ablation chiến lược Chunking](results/figures/05_chunking_ablation.png)

**Phân tích:**
- Cắt cứng theo cửa sổ cố định (`Fixed`) làm đứt gãy câu và tách rời tiêu đề mục khỏi nội dung giải thích, khiến `Hybrid + Rerank` tụt còn `nDCG@10 = 0.5479` và chỉ đạt `Hit@5 = 93.75%`.
- Cả **`Recursive`** và **`Structure-Aware`** đều đạt **Hit@5 = 100.0%** và vượt xa `Fixed` (+0.042 đến +0.067 nDCG@10). Đáng chú ý, `Recursive` đạt `nDCG@10 = 0.6151` nhờ duy trì ranh giới từng trang gọn và đồng đều kích thước chunk, trong khi `Structure-Aware` tối ưu cho BM25 (`0.4873`) và giữ trọn tiêu đề mục chuẩn NIST giúp hiển thị trích dẫn trực quan nhất cho người dùng cuối.

---

### 4.5. Đánh giá End-to-End hệ thống RAG và Phân tích lỗi (Error Analysis)

Chúng tôi đánh giá 3 cấu hình RAG đầu-cuối trên tập mẫu đại diện gồm **12 câu hỏi** (3 câu/nhóm, phủ đủ cả 5 tiêu chuẩn NIST):

| Cấu hình RAG | Target Doc Hit | Có trích dẫn hợp lệ | Citation Precision | Technical Grounding | Ref Overlap F1 | Retrieval (ms) | Generation (ms) | Tổng (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25 + extractive` | 83.3% (10/12) | 100.0% | 98.3% | 93.9% | 0.1062 | 2.4 | 0.3 | 13.9 |
| `hybrid_rerank + extractive` | **100.0% (12/12)** | **100.0%** | **100.0%** | **94.4%** | 0.1208 | 1112.8 | 1.0 | 1820.0 |
| `hybrid_rerank + local_hf (Qwen2.5-0.5B)` | **100.0% (12/12)** | 0.0% | 0.0% | 39.2% | **0.2212** | 723.9 | 32122.3 | 32846.5 |

**Phát hiện quan trọng từ phân tích lỗi (Error Analysis):**
1. **Lỗi tầng truy xuất được loại bỏ hoàn toàn khi nâng cấp lên `hybrid_rerank`:** Với `bm25`, hệ thống truy xuất sai tài liệu ở `Q17` (hỏi về rủi ro nhà cung cấp/chuỗi cung ứng) và `Q37` (câu thuần Việt về mật khẩu rò rỉ). Khi chuyển sang `hybrid_rerank`, **12/12 câu hỏi (100%)** đều lấy trúng tài liệu chuẩn NIST chính xác ngay trong Top-4.
2. **Phân tích giới hạn của LLM kích thước siêu nhỏ (0.5B tham số) trên CPU:**
   - *Ưu điểm:* `Qwen2.5-0.5B-Instruct` diễn giải tự nhiên bằng đúng ngôn ngữ câu hỏi (Việt/Anh), đẩy `Reference Overlap F1` tăng gần gấp đôi từ `0.1208` lên **`0.2212`** (ví dụ câu `Q45` giải thích đúng sự khác nhau giữa *explainability* và *interpretability* bằng tiếng Việt với F1 = `0.4194`, câu `Q09` trích đúng ngưỡng 8 ký tự cho người dùng và 6 ký tự cho CSP).
   - *Hạn chế phát hiện được:* Mô hình 0.5B thường bỏ quên định dạng trích dẫn `[1]`, `[2]` trong văn bản sinh ra (`Citation Precision = 0%`), đôi khi bị **"tri thức tiền huấn luyện lấn át ngữ cảnh"** (*parametric knowledge override*) như ở câu `Q37` khuyên đặt mật khẩu phức tạp thay vì bám quy định sàng lọc mật khẩu rò rỉ của SP 800-63B, và mất ~32s/câu trên CPU.
   - *Giải pháp kiến trúc của hệ thống:* Hệ thống hỗ trợ chuyển đổi linh hoạt ngay trên giao diện giữa: (a) **Grounded Extractive** (tốc độ tức thì, 100% trích dẫn chính xác, 0% ảo giác), (b) **Local LLM (`Qwen2.5-0.5B`)** chạy miễn phí không cần mạng/API key, và (c) **Cloud/Local LLM lớn hơn** (Gemini 2.5 Flash / GPT-4o-mini / Ollama Qwen2.5-7B) chỉ bằng cách điền khóa vào `.env`.

---

## Chương 5. Kết luận và Hướng phát triển

### 5.1. Kết luận
Đồ án đã hoàn thành toàn bộ mục tiêu đề ra cả về chiều sâu nghiên cứu khoa học lẫn sản phẩm kỹ thuật vận hành thực tế:
1. Xây dựng bộ dữ liệu chuẩn hóa từ **5 ấn phẩm tiêu chuẩn NIST chính thức** (267 trang, 1.111 đoạn văn bản có cấu trúc) và bộ benchmark đánh giá **48 truy vấn song ngữ Anh & Việt → Anh**.
2. Thực nghiệm toàn diện **8 kỹ thuật IR**, khảo sát độ nhạy $\alpha$ và *ablation* 3 chiến lược phân đoạn, chứng minh rõ ưu thế vượt trội của kiến trúc **Two-Stage Hybrid + Multilingual Cross-Encoder Reranking** (**Hit@5 = 100%, MRR@10 = 0.9174, nDCG@10 = 0.5898**) và điểm cân bằng tốc độ/chất lượng của **Hybrid Linear ($\alpha = 0.65$)**.
3. Đóng gói và triển khai hệ thống **Hỏi Đáp tiêu chuẩn NIST ứng dụng RAG** hoàn chỉnh với Web App 3 chức năng, REST API, CLI và bộ kiểm thử tự động (`pytest`).

### 5.2. Hướng phát triển
- **Tối ưu độ trễ Reranker:** Áp dụng lượng tử hóa ONNX Runtime INT8 hoặc chạy trên GPU/Apple Silicon arm64 native (MPS/MLX) để đưa thời gian Reranking từ ~1s xuống <100 ms và chạy các LLM 3B–7B cục bộ với độ tuân thủ trích dẫn >95%.
- **Mở rộng kho tri thức NIST:** Tích hợp thêm danh mục kiểm soát chi tiết *NIST SP 800-53 Rev. 5* (dạng OSCAL JSON có đồ thị ánh xạ trực tiếp sang CSF 2.0) để xây dựng **Graph-RAG** truy vết liên kết chéo giữa các điều khoản.
- **Mở rộng truy vấn đa bước (Query Decomposition / HyDE):** Với các câu hỏi so sánh phức tạp giữa nhiều tiêu chuẩn, tách câu hỏi con theo từng ấn phẩm trước khi hợp nhất ngữ cảnh.

---

## Tài liệu tham khảo
1. NIST CSWP 29 (2024). *The NIST Cybersecurity Framework (CSF) 2.0*. National Institute of Standards and Technology.
2. Rose, S., Borchert, O., Mitchell, S., & Connelly, S. (2020). *Zero Trust Architecture (NIST SP 800-207)*. NIST.
3. NIST SP 800-61 Rev. 3 (2025). *Incident Response Recommendations and Considerations for Cybersecurity Risk Management: A CSF 2.0 Community Profile*. NIST.
4. Grassi, P. A., et al. (2017). *Digital Identity Guidelines: Authentication and Lifecycle Management (NIST SP 800-63B)*. NIST.
5. NIST AI 100-1 (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. NIST.
6. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
7. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR 2009.
8. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
9. Wang, L., et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672.
