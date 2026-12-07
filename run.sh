#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Chưa có môi trường .venv. Hãy chạy: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

if [ ! -f "data/processed/chunks_structure.jsonl" ]; then
  echo "Đang tải và xử lý bộ dữ liệu NIST..."
  .venv/bin/python scripts/download_nist.py
  .venv/bin/python scripts/build_corpus.py
fi

echo "Khởi chạy Web App tại http://127.0.0.1:8000 ..."
exec .venv/bin/python app.py
