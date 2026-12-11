"""pipeline/run — Orchestrator chạy offline pipeline tuần tự, idempotent.

Chạy đúng thứ tự phụ thuộc (PROJECT_SPEC §3) và DỪNG khi một bước fail:

    download → parse → metrics → [entities] → [graph] → [index] → audit

Mỗi bước là một script độc lập (thư mục đánh số không import được như package nên
gọi qua subprocess — đúng tinh thần "chạy tuần tự, mỗi script xong giải phóng RAM"
ở MEMORY_BUDGET). Bước nào CHƯA implement thì bỏ qua kèm cảnh báo.

Vì download đã incremental và parse/metrics build lại rất nhanh, chạy lại toàn
pipeline để BỔ SUNG dữ liệu năm mới là an toàn & rẻ.

Chạy:
    python src/pipeline/run.py                      # full: download→…→audit
    python src/pipeline/run.py --steps parse,metrics,audit   # bỏ tải
    python src/pipeline/run.py --from metrics       # chạy từ bước metrics trở đi
    python src/pipeline/run.py --tickers FPT HPG    # truyền xuống bước download
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

# (tên bước, đường dẫn script tương đối repo, đã-implement?)
STEPS: list[tuple[str, str]] = [
    ("download", "src/01_download/download.py"),
    ("parse", "src/02_parse/parse.py"),
    ("metrics", "src/03_extract_metrics/extract.py"),
    ("entities", "src/04_extract_entities/extract.py"),
    ("graph", "src/05_build_graph/build.py"),
    ("index", "src/06_build_index/build_index.py"),
    ("audit", "src/pipeline/audit.py"),
]
STEP_NAMES = [s[0] for s in STEPS]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Orchestrate offline data pipeline.")
    p.add_argument("--steps", help="Danh sách bước (phẩy), vd 'parse,metrics,audit'.")
    p.add_argument("--from", dest="from_step", help="Chạy từ bước này trở đi.")
    p.add_argument("--tickers", nargs="+", help="Truyền xuống bước download.")
    p.add_argument("--force", action="store_true", help="Truyền --force xuống download.")
    return p.parse_args()


def select_steps(args: argparse.Namespace) -> list[str]:
    if args.steps:
        chosen = [s.strip() for s in args.steps.split(",") if s.strip()]
        bad = [s for s in chosen if s not in STEP_NAMES]
        if bad:
            raise SystemExit(f"Bước không hợp lệ: {bad}. Hợp lệ: {STEP_NAMES}")
        return chosen
    if args.from_step:
        if args.from_step not in STEP_NAMES:
            raise SystemExit(f"--from không hợp lệ: {args.from_step}. Hợp lệ: {STEP_NAMES}")
        return STEP_NAMES[STEP_NAMES.index(args.from_step):]
    return STEP_NAMES


def run_step(name: str, script: str, args: argparse.Namespace) -> str:
    """Chạy 1 bước. Trả 'ok' | 'skip' | 'fail'."""
    path = PROJECT_ROOT / script
    if not path.exists():
        print(f" [{name}] chưa implement ({script}) — bỏ qua.")
        return "skip"

    cmd = [sys.executable, str(path)]
    if name == "download":
        if args.tickers:
            cmd += ["--tickers", *args.tickers]
        if args.force:
            cmd += ["--force"]

    print(f"\n{'='*70}\n[{name}] {script}\n{'='*70}", flush=True)
    t0 = time.time()
    env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(cmd, env=env)
    dt = time.time() - t0
    if proc.returncode == 0:
        print(f"[{name}] xong sau {dt:.1f}s")
        return "ok"
    print(f"[{name}] FAIL (exit {proc.returncode}) sau {dt:.1f}s")
    return "fail"


def main() -> int:
    args = parse_args()
    steps = select_steps(args)
    script_of = dict(STEPS)

    print(f"Pipeline: {' → '.join(steps)}")
    results: list[tuple[str, str]] = []
    for name in steps:
        status = run_step(name, script_of[name], args)
        results.append((name, status))
        if status == "fail":
            print(f"\nDừng pipeline vì bước '{name}' lỗi.")
            break

    print(f"\n{'='*70}\nTổng kết:")
    for name, status in results:
        print(f"   - {name}: {status}")
    return 1 if any(s == "fail" for _, s in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
