#!/usr/bin/env python3
"""Khởi chạy Web Application cho hệ thống hỏi đáp tiêu chuẩn NIST ứng dụng RAG."""

from __future__ import annotations

import uvicorn

from src.config import APP_HOST, APP_PORT

if __name__ == "__main__":
    print(f"🚀 Khởi động hệ thống Hỏi Đáp Tiêu Chuẩn NIST (RAG) tại http://{APP_HOST}:{APP_PORT}")
    uvicorn.run("src.web.api:app", host=APP_HOST, port=APP_PORT, reload=False)
