"""app/cli — REPL hỏi đáp nhanh với engine (không cần Gradio).

Nạp model 1 lần rồi gõ câu hỏi liên tục. Dùng để test hệ thống.

Chạy (venv D:):
    D:\\fin-graphrag\\.venv\\Scripts\\python.exe src/app/cli.py
hoặc một câu một lần:
    D:\\fin-graphrag\\.venv\\Scripts\\python.exe src/app/cli.py "Doanh thu thuần FPT 2023?"
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
ROOT = SRC.parent
for _p in (ROOT, SRC, SRC / "engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
os.environ.setdefault("HF_HOME", r"D:\BOT\hf-cache")

# Nạp engine.py theo đường file (tránh nhầm với package thư mục 'engine').
_spec = importlib.util.spec_from_file_location("fin_engine", SRC / "engine" / "engine.py")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)  # type: ignore[union-attr]

_SAMPLES = [
    "Doanh thu thuần FPT năm 2023 là bao nhiêu?",
    "Lợi nhuận sau thuế của VCB năm 2023?",
    "FPT và HPG, công ty nào lãi cao hơn năm 2023?",
    "Công ty ngành Thép nào có tổng tài sản lớn nhất năm 2023?",
    "Rủi ro và chính sách kế toán chính của HPG là gì?",
]


def main() -> int:
    if len(sys.argv) > 1:  # một câu một lần
        print(engine.ask(" ".join(sys.argv[1:]), verbose=True))
        return 0

    print("Đang nạp bge-m3 (CPU) + kết nối Ollama... lần đầu ~1 phút.")
    engine._get_retriever().vector._ensure_loaded()  # warm-up
    print("\nSẵn sàng. Gõ câu hỏi rồi Enter. (Enter rỗng hoặc Ctrl+C để thoát.)")
    print("Gợi ý câu mẫu:")
    for s in _SAMPLES:
        print("  -", s)
    while True:
        try:
            q = input("\nHỏi> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt.")
            return 0
        if not q:
            return 0
        try:
            print("\n" + engine.ask(q, verbose=True))
        except Exception as ex:  # không để 1 câu lỗi làm sập REPL
            print(f"[Lỗi: {type(ex).__name__}: {ex}]")


if __name__ == "__main__":
    raise SystemExit(main())
