#!/usr/bin/env python3
"""Tải bộ tài liệu tiêu chuẩn NIST chính thức từ nvlpubs.nist.gov (có retry tự động)."""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import NIST_DOCUMENTS, RAW_DIR


def download_file(url: str, dest: Path, max_retries: int = 4) -> None:
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) NIST-RAG-Research/1.0",
        "Accept": "application/pdf,*/*",
    }
    tmp = dest.with_suffix(".pdf.part")
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.stat().st_size < 50_000:
                raise RuntimeError(f"File quá nhỏ ({tmp.stat().st_size} bytes), có thể bị lỗi tải.")
            tmp.replace(dest)
            return
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError) as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == max_retries:
                raise
            wait = 2 * attempt
            print(f"  [RETRY {attempt}/{max_retries}] Lỗi ({exc}), thử lại sau {wait}s...")
            time.sleep(wait)


def download_all(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for doc in NIST_DOCUMENTS:
        dest = RAW_DIR / doc["filename"]
        if dest.exists() and dest.stat().st_size > 100_000 and not force:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {doc['short_name']} đã tồn tại ({size_mb:.2f} MB): {dest.name}")
            continue

        print(f"[DOWNLOAD] {doc['short_name']} <- {doc['url']}")
        download_file(doc["url"], dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[OK] Đã tải {dest.name} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    download_all(force=force_flag)
