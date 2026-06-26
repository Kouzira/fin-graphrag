"""pipeline/audit — Dò "lỗ hổng" dữ liệu trên toàn bộ offline pipeline.

Cross-reference 3 tầng: data/raw (đã tải) → chunks.jsonl (đã parse) →
metrics.jsonl (đã trích) để chỉ ra chỗ thiếu:
  • Năm bị khuyết trong chuỗi của mỗi mã (vd có 2015–2025 nhưng thiếu 2023).
  • Báo cáo đã tải nhưng KHÔNG ra chunk (02_parse fail) hoặc thiếu section
    balance_sheet / income_stmt.
  • Báo cáo thiếu chỉ tiêu chính (total_assets / net_revenue / net_profit).
  • Báo cáo lệch cân đối kế toán (SK-04 sanity fail).

Xuất: bảng coverage (mã × năm) ra màn hình + `data/processed/coverage.json`
(máy đọc được, cho bước bổ sung sau này).

Chạy:
    python src/pipeline/audit.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import config  # noqa: E402

_FIN_SECTIONS = ("balance_sheet", "income_stmt")
# Chỉ tiêu phổ quát cho MỌI loại hình (kể cả ngân hàng) — net_revenue/gross_profit
# không áp dụng cho ngân hàng nên KHÔNG đưa vào đây để tránh báo động giả.
_KEY_METRICS = ("total_assets", "net_profit")
_BALANCE_TRIO = ("total_assets", "total_liabilities", "equity")


def report_type_of(dirname: str) -> str:
    return "consolidated" if "hopnhat" in dirname.lower() else "parent"


def scan_raw(raw_dir: Path) -> dict[tuple, int]:
    """{(ticker, year, report_type): số file *_extracted.txt} từ cây thư mục raw."""
    out: dict[tuple, int] = defaultdict(int)
    for f in raw_dir.rglob("*_extracted.txt"):
        parts = f.relative_to(raw_dir).parts
        if len(parts) >= 3:
            ticker, year, report_dir = parts[0], parts[1], parts[2]
            out[(ticker, year, report_type_of(report_dir))] += 1
    return out


def load_chunks(path: Path) -> dict[tuple, set[str]]:
    """{(ticker, year, report_type): set(section)} từ chunks.jsonl."""
    out: dict[tuple, set[str]] = defaultdict(set)
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            out[(o["ticker"], o["year"], o["report_type"])].add(o["section"])
    return out


def load_metrics(path: Path) -> dict[tuple, dict[str, float]]:
    """{(ticker, year, report_type): {metric: value}} từ metrics.jsonl."""
    out: dict[tuple, dict[str, float]] = defaultdict(dict)
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            out[(o["ticker"], o["year"], o["report_type"])][o["metric"]] = o["value"]
    return out


def sanity(m: dict[str, float], tol: float = 0.02) -> bool | None:
    if not all(k in m for k in _BALANCE_TRIO) or not m["total_assets"]:
        return None
    ta = m["total_assets"]
    return abs(ta - (m["total_liabilities"] + m["equity"])) / abs(ta) <= tol


def build(raw_dir: Path, chunks_path: Path, metrics_path: Path) -> dict:
    raw = scan_raw(raw_dir)
    chunks = load_chunks(chunks_path)
    metrics = load_metrics(metrics_path)

    tickers = sorted({k[0] for k in raw} | {k[0] for k in chunks})
    years_all = sorted({k[1] for k in raw} | {k[1] for k in chunks})

    reports = []
    for key in sorted(set(raw) | set(chunks) | set(metrics)):
        ticker, year, rtype = key
        secs = chunks.get(key, set())
        mets = metrics.get(key, {})
        reports.append({
            "ticker": ticker, "year": year, "report_type": rtype,
            "in_raw": key in raw,
            "n_pages": None,  # (không cần; có thể bổ sung)
            "has_chunks": key in chunks,
            "missing_sections": [s for s in _FIN_SECTIONS if s not in secs],
            "n_metrics": len(mets),
            "missing_key_metrics": [m for m in _KEY_METRICS if m not in mets],
            "sanity": sanity(mets),
        })

    # Lỗ hổng năm theo mã (khuyết giữa min..max của chính mã đó)
    years_by_ticker: dict[str, set[str]] = defaultdict(set)
    for (t, y, _r) in set(raw) | set(chunks):
        years_by_ticker[t].add(y)
    year_gaps = {}
    latest = max(years_all) if years_all else None
    for t, ys in years_by_ticker.items():
        iy = sorted(int(y) for y in ys)
        miss = [str(y) for y in range(iy[0], iy[-1] + 1) if str(y) not in ys]
        behind = latest and str(iy[-1]) < latest  # chưa có tới năm mới nhất chung
        if miss or behind:
            year_gaps[t] = {"have": sorted(ys), "missing_in_range": miss,
                            "latest_have": str(iy[-1]), "global_latest": latest}

    return {"tickers": tickers, "years": years_all, "reports": reports,
            "year_gaps": year_gaps}


# ──────────────────────────────────────────────────────────────────────────
# In báo cáo
# ──────────────────────────────────────────────────────────────────────────
def print_report(data: dict) -> int:
    tickers, years, reports = data["tickers"], data["years"], data["reports"]
    by_key = {(r["ticker"], r["year"], r["report_type"]): r for r in reports}

    # Bảng coverage: mã × năm. B=cả 2 loại, C=hợp nhất, P=riêng, ·=trống,
    # x = có raw nhưng thiếu section tài chính.
    print("COVERAGE (mã × năm)   B=cả 2  C=hợp nhất  P=riêng  ·=trống  x=parse lỗi/thiếu")
    print("      " + " ".join(y[2:] for y in years))
    for t in tickers:
        cells = []
        for y in years:
            c = by_key.get((t, y, "consolidated"))
            p = by_key.get((t, y, "parent"))
            present = []
            broken = False
            for r, mark in ((c, "C"), (p, "P")):
                if r and r["in_raw"]:
                    present.append(mark)
                    if not r["has_chunks"] or r["missing_sections"]:
                        broken = True
            if not present:
                cell = " ·"
            elif broken:
                cell = " x"
            elif len(present) == 2:
                cell = " B"
            else:
                cell = " " + present[0]
            cells.append(cell)
        print(f"  {t:5s}" + "".join(cells))

    # Tổng quan
    n_raw = sum(1 for r in reports if r["in_raw"])
    n_chunks = sum(1 for r in reports if r["has_chunks"])
    n_full = sum(1 for r in reports if r["has_chunks"] and not r["missing_sections"])
    san = [r["sanity"] for r in reports if r["sanity"] is not None]
    print(f"\n{n_raw} báo cáo đã tải · {n_chunks} ra chunk · "
          f"{n_full} đủ cả balance+income · sanity pass "
          f"{sum(san)}/{len(san)} ({100*sum(san)/max(len(san),1):.1f}%)")

    # Lỗ hổng năm
    gaps = data["year_gaps"]
    if gaps:
        print(f"\n Lỗ hổng NĂM ({len(gaps)} mã):")
        for t in sorted(gaps):
            g = gaps[t]
            bits = []
            if g["missing_in_range"]:
                bits.append("khuyết " + ",".join(g["missing_in_range"]))
            if g["latest_have"] < (g["global_latest"] or ""):
                bits.append(f"mới nhất {g['latest_have']} < {g['global_latest']}")
            print(f"   {t:5s}: {'; '.join(bits)}")

    # Báo cáo tải nhưng parse hỏng / thiếu section
    broken = [r for r in reports if r["in_raw"] and (not r["has_chunks"] or r["missing_sections"])]
    if broken:
        print(f"\n {len(broken)} báo cáo tải được nhưng PARSE thiếu:")
        for r in broken[:20]:
            why = "không ra chunk" if not r["has_chunks"] else "thiếu " + ",".join(r["missing_sections"])
            print(f"   {r['ticker']} {r['year']} {r['report_type']}: {why}")

    # Thiếu chỉ tiêu chính
    miss_metric = [r for r in reports if r["has_chunks"] and r["missing_key_metrics"]]
    if miss_metric:
        print(f"\n {len(miss_metric)} báo cáo thiếu chỉ tiêu chính ({'/'.join(_KEY_METRICS)}):")
        for r in miss_metric[:20]:
            print(f"   {r['ticker']} {r['year']} {r['report_type']}: thiếu {','.join(r['missing_key_metrics'])}")

    # Sanity fail
    bad = [r for r in reports if r["sanity"] is False]
    if bad:
        print(f"\n {len(bad)} báo cáo LỆCH cân đối (TS≠NPT+VCSH ±2%):")
        for r in bad[:20]:
            print(f"   {r['ticker']} {r['year']} {r['report_type']}")

    if not gaps and not broken and not miss_metric and not bad:
        print("\nKhông phát hiện lỗ hổng đáng kể.")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit lỗ hổng dữ liệu offline pipeline.")
    p.add_argument("--raw-dir", default=str(config.RAW_DIR))
    p.add_argument("--chunks", default=str(config.CHUNKS_PATH))
    p.add_argument("--metrics", default=str(config.METRICS_PATH))
    p.add_argument("--out", default=str(config.PROCESSED_DIR / "coverage.json"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data = build(Path(args.raw_dir), Path(args.chunks), Path(args.metrics))
    rc = print_report(data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nChi tiết máy-đọc-được: {out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
