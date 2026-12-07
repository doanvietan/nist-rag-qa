const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderAnswerMarkdown(text) {
  let html = escHtml(text);
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\[(\d+)\]/g, '<a class="cite-pill" href="#src-$1">[$1]</a>');
  return html;
}

// Tab switching
$$(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab").forEach((t) => t.classList.remove("active"));
    $$(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "benchmark" && !window.__benchLoaded) {
      loadBenchmark();
    }
  });
});

// Sample chips
$$("#qa-samples .chip").forEach((c) => {
  c.addEventListener("click", () => {
    $("#qa-input").value = c.dataset.q;
    $("#qa-input").focus();
  });
});

$$("#cmp-samples .chip").forEach((c) => {
  c.addEventListener("click", () => {
    $("#cmp-input").value = c.dataset.q;
    $("#cmp-input").focus();
  });
});

$("#qa-topk").addEventListener("input", (e) => {
  $("#qa-topk-val").textContent = e.target.value;
});

async function bootstrap() {
  try {
    const [healthRes, metaRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/metadata"),
    ]);
    const health = await healthRes.json();
    const meta = await metaRes.json();

    $("#health-pill").textContent = `Sẵn sàng · ${health.num_chunks} chunks (${health.strategy})`;

    const methodSel = $("#qa-method");
    meta.methods.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = m.label;
      if (m.name === "hybrid_rerank") opt.selected = true;
      methodSel.appendChild(opt);
    });

    const backendSel = $("#qa-backend");
    meta.backends.forEach((b) => {
      const opt = document.createElement("option");
      opt.value = b.name;
      opt.textContent = b.label;
      if (b.name === health.default_backend) opt.selected = true;
      backendSel.appendChild(opt);
    });

    const docSel = $("#qa-doc-filter");
    meta.documents.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.doc_id;
      opt.textContent = `${d.short_name} (${d.year})`;
      docSel.appendChild(opt);
    });

    const cmpMethods = $("#cmp-methods");
    const defaultChecked = new Set(["bm25", "dense_en", "dense_multi", "hybrid_rerank"]);
    meta.methods.forEach((m) => {
      const lbl = document.createElement("label");
      lbl.innerHTML = `<input type="checkbox" value="${m.name}" ${defaultChecked.has(m.name) ? "checked" : ""}/> ${escHtml(m.label)}`;
      cmpMethods.appendChild(lbl);
    });
  } catch (err) {
    $("#health-pill").textContent = "Lỗi kết nối API";
    console.error(err);
  }
}

// Q&A submit
$("#qa-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("#qa-input").value.trim();
  if (!question) return;

  const btn = $("#qa-submit");
  btn.disabled = true;
  btn.textContent = "Đang truy xuất & sinh câu trả lời...";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        method: $("#qa-method").value,
        backend: $("#qa-backend").value,
        doc_filter: $("#qa-doc-filter").value || null,
        top_k: Number($("#qa-topk").value),
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    $("#qa-result").classList.remove("hidden");
    $("#qa-answer-body").innerHTML = renderAnswerMarkdown(data.answer);

    if (data.fallback_reason) {
      $("#qa-fallback-banner").textContent = `Đã tự động chuyển sang chế độ trích xuất dự phòng (${data.fallback_reason}).`;
      $("#qa-fallback-banner").classList.remove("hidden");
    } else {
      $("#qa-fallback-banner").classList.add("hidden");
    }

    $("#qa-meta-badges").innerHTML = `
      <span class="badge badge-purple">Retriever: ${escHtml(data.method)}</span>
      <span class="badge badge-blue">Generator: ${escHtml(data.backend_used)} (${escHtml(data.model_name)})</span>
      <span class="badge badge-green">Ngôn ngữ: ${data.language === "vi" ? "Tiếng Việt" : "English"}</span>
    `;

    const g = data.grounding || {};
    $("#qa-metrics-strip").innerHTML = `
      <span>⏱️ Truy xuất: <strong>${data.retrieval_ms} ms</strong></span>
      <span>🧠 Sinh câu trả lời: <strong>${data.generation_ms} ms</strong></span>
      <span>📚 Trích dẫn hợp lệ: <strong>${(g.cited_sources || []).map((i) => `[${i}]`).join(", ") || "Không"}</strong></span>
      <span>✅ Độ chính xác trích dẫn: <strong>${Math.round((g.citation_precision || 0) * 100)}%</strong></span>
      <span>🔎 Độ bám sát thuật ngữ NIST: <strong>${Math.round((g.technical_term_grounding || 0) * 100)}%</strong></span>
    `;

    $("#qa-sources").innerHTML = data.sources
      .map((src, i) => {
        const ch = src.chunk;
        const page = ch.page_start === ch.page_end ? `p.${ch.page_start}` : `pp.${ch.page_start}-${ch.page_end}`;
        const codes = (ch.nist_codes || []).slice(0, 6).map((c) => `<span class="badge badge-amber">${escHtml(c)}</span>`).join(" ");
        const details = Object.entries(src.details || {})
          .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`)
          .join(" · ");
        return `
          <div class="source-item" id="src-${i + 1}">
            <div class="source-top">
              <div class="source-title">[${i + 1}] ${escHtml(ch.doc_short_name)} — ${escHtml(ch.section)} (${page})</div>
              <div class="badges">
                <span class="badge badge-blue">Score: ${src.score}</span>
                ${codes}
              </div>
            </div>
            <div class="hint" style="margin-bottom:6px">${escHtml(details)}</div>
            <div class="source-text">${escHtml(ch.text)}</div>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    alert("Lỗi gọi API: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Truy xuất & Trả lời";
  }
});

// Side-by-side IR Comparison
$("#cmp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = $("#cmp-input").value.trim();
  const methods = $$("#cmp-methods input:checked").map((el) => el.value);
  if (!query || methods.length === 0) return;

  const btn = $("#cmp-submit");
  btn.disabled = true;
  btn.textContent = "Đang truy xuất...";

  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        methods,
        top_k: Number($("#cmp-topk").value),
      }),
    });
    const data = await res.json();
    $("#cmp-results").innerHTML = data.comparisons
      .map((col) => {
        const hits = col.results
          .map((r) => {
            const ch = r.chunk;
            const pg = ch.page_start === ch.page_end ? `p.${ch.page_start}` : `pp.${ch.page_start}-${ch.page_end}`;
            return `
              <div class="cmp-hit">
                <div class="cmp-hit-meta">
                  <span>#${r.rank} · ${escHtml(ch.doc_short_name)} (${pg})</span>
                  <span class="badge badge-blue">${r.score}</span>
                </div>
                <div style="color:#1e40af;font-size:12px;margin-bottom:4px">${escHtml(ch.section)}</div>
                <div>${escHtml(ch.text.slice(0, 260))}${ch.text.length > 260 ? "..." : ""}</div>
              </div>
            `;
          })
          .join("");
        return `
          <div class="cmp-col">
            <div class="cmp-col-head">
              <strong>${escHtml(col.display_name)}</strong>
              <span class="badge badge-green">${col.latency_ms} ms</span>
            </div>
            ${hits}
          </div>
        `;
      })
      .join("");
  } catch (err) {
    alert("Lỗi so sánh: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "So sánh ngay";
  }
});

// Benchmark dashboard
async function loadBenchmark() {
  try {
    const res = await fetch("/api/benchmark");
    const data = await res.json();
    if (!data.available) {
      $("#bench-loading").textContent = data.message || "Chưa có dữ liệu benchmark.";
      return;
    }
    window.__benchLoaded = true;
    $("#bench-loading").classList.add("hidden");
    $("#bench-content").classList.remove("hidden");

    const overall = data.overall || [];
    const best = overall.reduce((a, b) => (b["nDCG@10"] > a["nDCG@10"] ? b : a), overall[0]);
    const docs = (data.corpus && data.corpus.documents) || [];
    const totalPages = docs.reduce((s, d) => s + d.num_pages, 0);
    const structChunks = data.corpus?.strategies?.structure?.num_chunks || 0;

    $("#bench-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">Tiêu chuẩn NIST</div><div class="kpi-value">${docs.length}</div><div class="kpi-sub">${totalPages} trang PDF chính thức</div></div>
      <div class="kpi"><div class="kpi-label">Số đoạn văn bản</div><div class="kpi-value">${structChunks}</div><div class="kpi-sub">Chiến lược Structure-Aware</div></div>
      <div class="kpi"><div class="kpi-label">Bộ truy vấn đánh giá</div><div class="kpi-value">${data.benchmark_meta.num_queries}</div><div class="kpi-sub">4 nhóm (Anh &amp; Việt → Anh)</div></div>
      <div class="kpi"><div class="kpi-label">Kỹ thuật tốt nhất</div><div class="kpi-value">${best["nDCG@10"].toFixed(3)}</div><div class="kpi-sub">${escHtml(best.display_name)} (nDCG@10)</div></div>
      <div class="kpi"><div class="kpi-label">Hit@5 cao nhất</div><div class="kpi-value">${Math.round(best["Hit@5"] * 100)}%</div><div class="kpi-sub">MRR@10 = ${best["MRR@10"].toFixed(3)}</div></div>
    `;

    // Overall table
    const metricCols = ["Hit@1", "Hit@5", "Recall@5", "Precision@5", "MRR@10", "nDCG@10", "MAP@10"];
    const bestVal = {};
    metricCols.forEach((c) => { bestVal[c] = Math.max(...overall.map((r) => r[c])); });

    $("#bench-overall-table").innerHTML = `
      <thead><tr><th>Phương pháp</th><th>Nhóm</th>${metricCols.map((c) => `<th>${c}</th>`).join("")}<th>Latency (ms)</th></tr></thead>
      <tbody>
        ${overall
          .map(
            (r) => `<tr>
              <td><strong>${escHtml(r.display_name)}</strong></td>
              <td><span class="badge">${escHtml(r.category)}</span></td>
              ${metricCols
                .map((c) => `<td class="${r[c] === bestVal[c] ? "best-cell" : ""}">${r[c].toFixed(4)}</td>`)
                .join("")}
              <td>${r.Latency_ms.toFixed(1)}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    `;

    // Category breakdown table
    const cats = [
      ["en_exact", "EN-Exact"],
      ["en_semantic", "EN-Semantic"],
      ["vi_crosslingual", "VI-CrossLingual"],
      ["vi_conceptual", "VI-Conceptual (Thuần Việt)"],
    ];
    const catBest = {};
    cats.forEach(([k]) => {
      catBest[k] = Math.max(...overall.map((r) => data.by_category[r.method][k]["nDCG@10"]));
    });

    $("#bench-category-table").innerHTML = `
      <thead><tr><th>Phương pháp</th>${cats.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>
      <tbody>
        ${overall
          .map(
            (r) => `<tr>
              <td><strong>${escHtml(r.display_name)}</strong></td>
              ${cats
                .map(([k]) => {
                  const v = data.by_category[r.method][k]["nDCG@10"];
                  return `<td class="${v === catBest[k] ? "best-cell" : ""}">${v.toFixed(4)}</td>`;
                })
                .join("")}
            </tr>`
          )
          .join("")}
      </tbody>
    `;

    // RAG Eval table
    if (data.rag_eval && data.rag_eval.summary) {
      $("#bench-rag-table").innerHTML = `
        <thead><tr><th>Cấu hình RAG</th><th>Target Doc Hit</th><th>Có trích dẫn hợp lệ</th><th>Citation Precision</th><th>Technical Grounding</th><th>Ref Overlap F1</th><th>Tổng Latency (ms)</th></tr></thead>
        <tbody>
          ${data.rag_eval.summary
            .map(
              (r) => `<tr>
                <td><strong>${escHtml(r.config)}</strong></td>
                <td>${(r.target_doc_hit_rate * 100).toFixed(1)}%</td>
                <td>${(r.valid_citation_rate * 100).toFixed(1)}%</td>
                <td>${(r.citation_precision * 100).toFixed(1)}%</td>
                <td>${(r.technical_grounding * 100).toFixed(1)}%</td>
                <td>${r.reference_overlap_f1.toFixed(4)}</td>
                <td>${r.avg_total_ms.toFixed(0)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      `;
    } else {
      $("#rag-eval-card").classList.add("hidden");
    }

    // Figures
    $("#bench-figures").innerHTML = (data.figures || [])
      .map(
        (src) => `
          <div class="figure-card" onclick="openLightbox('${src}')">
            <img src="${src}" alt="${escHtml(src)}" loading="lazy" />
          </div>
        `
      )
      .join("");

    // Corpus table
    $("#bench-corpus-table").innerHTML = `
      <thead><tr><th>Mã tài liệu</th><th>Tên tiêu chuẩn</th><th>Năm</th><th>Số trang</th><th>Số ký tự</th><th>Số tiêu đề phát hiện</th></tr></thead>
      <tbody>
        ${docs
          .map(
            (d) => `<tr>
              <td><span class="badge badge-blue">${escHtml(d.code)}</span></td>
              <td><strong>${escHtml(d.short_name)}</strong></td>
              <td>${d.year}</td>
              <td>${d.num_pages}</td>
              <td>${d.total_chars.toLocaleString()}</td>
              <td>${d.detected_headings}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    `;
  } catch (err) {
    $("#bench-loading").textContent = "Lỗi tải dữ liệu thực nghiệm: " + err.message;
  }
}

window.openLightbox = (src) => {
  $("#lightbox-img").src = src;
  $("#lightbox").classList.remove("hidden");
};

bootstrap();
