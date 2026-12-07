"""Bộ sinh câu trả lời RAG đa backend: Local HuggingFace (Qwen2.5), Extractive, Gemini, OpenAI, Ollama."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx

from src.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_BACKEND,
    LOCAL_HF_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)
from src.retrieval.base import RetrievedChunk

VI_DIACRITICS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Phát hiện ngôn ngữ câu hỏi (vi hoặc en) để trả lời đúng ngôn ngữ người dùng."""
    if VI_DIACRITICS_RE.search(text):
        return "vi"
    vi_markers = {"la gi", "nhu the nao", "tieu chuan", "bao mat", "xac thuc", "su co", "rui ro"}
    low = text.lower()
    if any(m in low for m in vi_markers):
        return "vi"
    return "en"


def build_context_block(chunks: List[RetrievedChunk], max_chars_per_chunk: int = 750) -> str:
    blocks = []
    for i, item in enumerate(chunks, start=1):
        ch = item.chunk
        page = f"p.{ch.page_start}" if ch.page_start == ch.page_end else f"pp.{ch.page_start}-{ch.page_end}"
        excerpt = ch.text.strip()
        if len(excerpt) > max_chars_per_chunk:
            excerpt = excerpt[:max_chars_per_chunk].rsplit(" ", 1)[0] + "..."
        blocks.append(
            f"[{i}] Source: {ch.doc_short_name} ({ch.doc_code}) | Section: {ch.section} | {page}\n"
            f"{excerpt}"
        )
    return "\n\n".join(blocks)


def build_prompts(question: str, chunks: List[RetrievedChunk], lang: str) -> tuple[str, str]:
    context = build_context_block(chunks)
    if lang == "vi":
        system_prompt = (
            "Bạn là trợ lý chuyên gia về các tiêu chuẩn an toàn thông tin và quản trị rủi ro NIST "
            "(NIST CSF 2.0, SP 800-207, SP 800-61r3, SP 800-63B, AI RMF 1.0).\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. Chỉ sử dụng thông tin có trong phần NGỮ CẢNH ĐƯỢC TRUY XUẤT bên dưới.\n"
            "2. Trả lời bằng tiếng Việt rõ ràng, mạch lạc, có cấu trúc gạch đầu dòng khi phù hợp, "
            "giữ nguyên các thuật ngữ/mã chuẩn NIST quan trọng (ví dụ: Govern, AAL2, PEP, GV.OC).\n"
            "3. Mọi ý chính PHẢI kèm trích dẫn nguồn dạng [1], [2]... tương ứng với đoạn ngữ cảnh.\n"
            "4. Nếu ngữ cảnh không chứa đủ thông tin để trả lời, hãy nói thẳng là tài liệu NIST hiện tại "
            "không cung cấp đủ thông tin và KHÔNG tự suy diễn."
        )
        user_prompt = (
            f"NGỮ CẢNH ĐƯỢC TRUY XUẤT:\n{context}\n\n"
            f"CÂU HỎI: {question}\n\n"
            "Hãy trả lời ngắn gọn, chính xác bằng tiếng Việt kèm trích dẫn [1], [2]...:"
        )
    else:
        system_prompt = (
            "You are an expert assistant on NIST cybersecurity and risk management standards "
            "(NIST CSF 2.0, SP 800-207, SP 800-61r3, SP 800-63B, AI RMF 1.0).\n"
            "STRICT RULES:\n"
            "1. Answer ONLY using facts explicitly supported by the RETRIEVED CONTEXT below.\n"
            "2. Be accurate, structured, and concise, preserving official NIST terminology and control IDs.\n"
            "3. Cite supporting context chunks inline using [1], [2], etc. for every key claim.\n"
            "4. If the retrieved context does not contain enough information, state that clearly instead of guessing."
        )
        user_prompt = (
            f"RETRIEVED CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            "Provide a grounded, well-cited answer:"
        )
    return system_prompt, user_prompt


@dataclass
class GenerationResult:
    answer: str
    backend_used: str
    model_name: str
    language: str
    latency_ms: float
    fallback_reason: Optional[str] = None


class LocalHFGenerator:
    """Chạy LLM mã nguồn mở cục bộ (Qwen2.5-0.5B-Instruct) bằng HuggingFace Transformers — không cần API key."""

    def __init__(self, model_name: str = LOCAL_HF_MODEL) -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        self._model.generation_config.temperature = None
        self._model.generation_config.top_p = None
        self._model.generation_config.top_k = None
        self._model.eval()

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 380) -> str:
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def extractive_synthesize(question: str, chunks: List[RetrievedChunk], lang: str) -> str:
    """Tổng hợp trích xuất có căn cứ (Grounded Extractive Baseline): tốc độ tức thì, 100% trung thực với nguồn."""
    if not chunks:
        return (
            "Không tìm thấy đoạn tài liệu NIST phù hợp cho câu hỏi này."
            if lang == "vi"
            else "No relevant NIST standard passages were retrieved for this question."
        )

    q_terms = set(re.findall(r"[a-zA-Z0-9._-]{2,}", question.lower()))
    bullets: List[str] = []

    for idx, item in enumerate(chunks[:4], start=1):
        ch = item.chunk
        page = f"p.{ch.page_start}" if ch.page_start == ch.page_end else f"pp.{ch.page_start}-{ch.page_end}"
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ch.text.replace("\n", " ")) if len(s.strip()) > 35]
        if not sentences:
            snippet = ch.text[:260].strip()
        else:
            # Rank sentences by query overlap + position prior
            scored = []
            for pos, sent in enumerate(sentences):
                s_terms = set(re.findall(r"[a-zA-Z0-9._-]{2,}", sent.lower()))
                overlap = len(q_terms & s_terms)
                score = overlap * 2.0 + (1.0 / (pos + 1.0))
                scored.append((score, pos, sent))
            scored.sort(key=lambda x: x[0], reverse=True)
            best = sorted(scored[:2], key=lambda x: x[1])
            snippet = " ".join(s for _, _, s in best)
            if len(snippet) > 360:
                snippet = snippet[:357].rsplit(" ", 1)[0] + "..."

        bullets.append(
            f"- **[{idx}] {ch.doc_short_name} — {ch.section} ({page})**: {snippet} [{idx}]"
        )

    if lang == "vi":
        header = (
            "Dựa trên các đoạn tài liệu tiêu chuẩn NIST được truy xuất liên quan nhất "
            "(chế độ trích xuất có căn cứ):\n\n"
        )
    else:
        header = "Based on the top retrieved NIST standard passages (grounded extractive synthesis):\n\n"
    return header + "\n".join(bullets)


class LLMGenerator:
    """Router thống nhất cho các backend sinh câu trả lời RAG."""

    def __init__(self, default_backend: str = LLM_BACKEND) -> None:
        self.default_backend = default_backend
        self._local_hf: Optional[LocalHFGenerator] = None

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY chưa được cấu hình trong .env")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 650},
        }
        resp = httpx.post(url, json=payload, timeout=45.0)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY chưa được cấu hình trong .env")
        url = f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
        payload = {
            "model": OPENAI_MODEL,
            "temperature": 0.1,
            "max_tokens": 650,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = httpx.post(url, headers=headers, json=payload, timeout=45.0)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat"
        payload = {
            "model": OLLAMA_MODEL,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = httpx.post(url, json=payload, timeout=90.0)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()

    def _call_local_hf(self, system_prompt: str, user_prompt: str) -> str:
        if self._local_hf is None:
            self._local_hf = LocalHFGenerator(LOCAL_HF_MODEL)
        return self._local_hf.generate(system_prompt, user_prompt)

    def generate(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        backend: Optional[str] = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        lang = detect_language(question)
        chosen = (backend or self.default_backend).lower().strip()
        system_prompt, user_prompt = build_prompts(question, chunks, lang)

        if chosen == "extractive":
            ans = extractive_synthesize(question, chunks, lang)
            return GenerationResult(
                answer=ans,
                backend_used="extractive",
                model_name="grounded-extractive-synthesizer",
                language=lang,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        model_map = {
            "local_hf": LOCAL_HF_MODEL,
            "gemini": GEMINI_MODEL,
            "openai": OPENAI_MODEL,
            "ollama": OLLAMA_MODEL,
        }
        try:
            if chosen == "local_hf":
                ans = self._call_local_hf(system_prompt, user_prompt)
            elif chosen == "gemini":
                ans = self._call_gemini(system_prompt, user_prompt)
            elif chosen == "openai":
                ans = self._call_openai(system_prompt, user_prompt)
            elif chosen == "ollama":
                ans = self._call_ollama(system_prompt, user_prompt)
            else:
                raise ValueError(f"Unsupported LLM backend: {chosen}")

            return GenerationResult(
                answer=ans,
                backend_used=chosen,
                model_name=model_map.get(chosen, chosen),
                language=lang,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
        except Exception as exc:
            # Graceful fallback to extractive synthesis so the system never crashes
            ans = extractive_synthesize(question, chunks, lang)
            return GenerationResult(
                answer=ans,
                backend_used="extractive",
                model_name="grounded-extractive-fallback",
                language=lang,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                fallback_reason=f"{chosen} unavailable: {exc}",
            )
