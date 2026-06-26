"""eval/run_eval — So sánh Naive RAG (chỉ vector) vs Fin-GraphRAG (full engine).

SK-18. Bộ câu hỏi 5 cấp, ground-truth TÍNH THẲNG từ metrics.jsonl (luôn đúng).
Chấm tự động: số = khớp giá trị (sai số <1%); kết luận = đúng mã/ngành.
Xuất bảng accuracy theo cấp + ghi eval/results.md (bằng chứng cho portfolio).

Chạy (venv D:, Ollama đang chạy):
    D:\\fin-graphrag\\.venv\\Scripts\\python.exe eval/run_eval.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (ROOT, SRC, SRC / "engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
os.environ.setdefault("HF_HOME", r"D:\BOT\hf-cache")

import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("fin_engine", SRC / "engine" / "engine.py")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)  # type: ignore[union-attr]

LABEL = engine._METRIC_LABEL
INDUSTRY = {t: ind for ind, ts in config.TICKERS_BY_INDUSTRY.items() for t in ts}


# ── Dữ liệu nền (ground truth) ─────────────────────────────────────────────
def load_metrics() -> dict:
    """M[(ticker, year)][metric] = value  (chỉ consolidated)."""
    M: dict = defaultdict(dict)
    with config.METRICS_PATH.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["report_type"] == "consolidated":
                M[(o["ticker"], o["year"])][o["metric"]] = o["value"]
    return M


M = load_metrics()


def val(t, y, metric):
    return M.get((t, y), {}).get(metric)


# ── Sinh bộ câu hỏi + ground truth ─────────────────────────────────────────
def build_questions() -> list[dict]:
    qs: list[dict] = []
    y = "2023"

    # L1 single-fact (value)
    for t, m in [("FPT", "net_revenue"), ("VNM", "net_profit"), ("VIC", "total_assets"),
                 ("MWG", "net_profit"), ("HPG", "total_assets")]:
        gt = val(t, y, m)
        if gt is not None:
            qs.append({"level": "single-fact", "kind": "value", "gt": gt,
                       "q": f"{LABEL[m]} của {t} năm {y} là bao nhiêu?"})

    # L2 multi-year (trend)
    for t, m, y1, y2 in [("HPG", "net_profit", "2022", "2023"), ("FPT", "net_revenue", "2022", "2023"),
                         ("VNM", "net_profit", "2021", "2023"), ("VIC", "total_assets", "2022", "2023"),
                         ("MSN", "net_profit", "2022", "2023")]:
        a, b = val(t, y1, m), val(t, y2, m)
        if a is not None and b is not None:
            qs.append({"level": "multi-year", "kind": "trend", "gt": "tăng" if b > a else "giảm",
                       "q": f"{LABEL[m]} của {t} năm {y2} so với {y1} tăng hay giảm?"})

    # L3 cross-company (compare)
    for pair, m in [(["FPT", "HPG"], "net_profit"), (["MWG", "FRT"], "net_revenue"),
                    (["VIC", "NVL"], "total_assets"), (["VCB", "ACB"], "net_profit"),
                    (["HPG", "HSG"], "equity")]:
        vals = {t: val(t, y, m) for t in pair if val(t, y, m) is not None}
        if len(vals) == 2:
            gt = max(vals, key=vals.get)
            qs.append({"level": "cross-company", "kind": "winner", "gt": gt,
                       "q": f"{pair[0]} và {pair[1]}, công ty nào có {LABEL[m]} cao hơn năm {y}?"})

    # L4 industry-filter (top trong ngành)
    for ind, m in [("Thép", "total_assets"), ("Ngân hàng", "net_profit"),
                   ("Bán lẻ", "net_revenue"), ("Công nghệ thông tin", "net_profit"),
                   ("Bất động sản", "total_assets")]:
        cands = {t: val(t, y, m) for t in config.TICKERS_BY_INDUSTRY[ind] if val(t, y, m) is not None}
        if cands:
            gt = max(cands, key=cands.get)
            qs.append({"level": "industry-filter", "kind": "winner", "gt": gt,
                       "q": f"Công ty ngành {ind} nào có {LABEL[m]} lớn nhất năm {y}?"})

    # L5 multi-hop (ngành nào có DN [metric] lớn nhất)
    for m in ["net_profit", "total_assets", "net_revenue", "equity", "profit_before_tax"]:
        cands = {t: val(t, y, m) for t in INDUSTRY if val(t, y, m) is not None}
        if cands:
            best = max(cands, key=cands.get)
            qs.append({"level": "multi-hop", "kind": "winner", "gt": best, "gt2": INDUSTRY[best],
                       "q": f"Ngành nào có doanh nghiệp đạt {LABEL[m]} lớn nhất năm {y}?"})
    return qs


# ── Chấm điểm ──────────────────────────────────────────────────────────────
_NUM = re.compile(r"\d[\d.,]*\d|\d")


def _parse_vn(s: str) -> float | None:
    s = s.strip()
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def _candidates(tok: str) -> set[float]:
    """Mọi cách hiểu 1 token số: VN (. nghìn , thập phân), Anh (, nghìn . thập phân),
    và thuần chữ số. Để chấm công bằng dù LLM viết kiểu nào."""
    out: set[float] = set()
    for s in (tok.replace(".", "").replace(",", "."),     # VN
              tok.replace(",", ""),                        # Anh
              re.sub(r"[^\d]", "", tok)):                  # thuần số
        try:
            if s:
                out.add(float(s))
        except ValueError:
            pass
    return out


def score(qd: dict, answer: str) -> bool:
    a = answer.lower()
    if qd["kind"] == "value":
        gt, gt_ty = qd["gt"], qd["gt"] / 1e9
        for tok in _NUM.findall(answer):
            for v in _candidates(tok):
                for cand in (v, v / 1e9, v * 1e9):  # số có thể ở 'tỷ' hoặc 'đồng'
                    if gt and abs(cand - gt) / abs(gt) < 0.01:
                        return True
                    if gt_ty and abs(cand - gt_ty) / abs(gt_ty) < 0.01:
                        return True
        return False
    if qd["kind"] == "trend":
        return qd["gt"] in a and (qd["gt"] == "tăng") != ("giảm" in a and "tăng" not in a)
    if qd["kind"] == "winner":
        ok = qd["gt"].lower() in a
        if "gt2" in qd:  # multi-hop: chấp nhận tên ngành HOẶC mã
            ok = ok or qd["gt2"].lower() in a
        return ok
    return False


# ── Hai cấu hình ───────────────────────────────────────────────────────────
def naive_ask(question: str) -> str:
    """Naive RAG THUẦN: vector top-k trên CHUNK báo cáo gốc (level='chunk', KHÔNG
    dùng doc-summary engineered của ta), không lọc metadata, không graph → LLM."""
    vr = engine._get_retriever().vector
    hits = vr.search(question, k=5, level="chunk")
    ctx = [f"[{h['ticker']} {h['year']} {h['section']}] {h['text']}" for h in hits]
    if not ctx:
        return "(không có ngữ cảnh)"
    return engine.synthesize(question, ctx, "ollama")


def graph_ask(question: str) -> str:
    return engine.ask(question)


# ── Chạy ───────────────────────────────────────────────────────────────────
def main() -> int:
    qs = build_questions()
    print(f"Bộ câu hỏi: {len(qs)} câu / 5 cấp. Nạp model (lần đầu ~1 phút)...")
    engine._get_retriever().vector._ensure_loaded()

    rows = []
    agg: dict = defaultdict(lambda: {"n": 0, "naive": 0, "graph": 0})
    for i, qd in enumerate(qs, 1):
        t0 = time.time()
        try:
            an = naive_ask(qd["q"])
        except Exception as e:
            an = f"[ERR {e}]"
        try:
            ag = graph_ask(qd["q"])
        except Exception as e:
            ag = f"[ERR {e}]"
        sn, sg = score(qd, an), score(qd, ag)
        agg[qd["level"]]["n"] += 1
        agg[qd["level"]]["naive"] += sn
        agg[qd["level"]]["graph"] += sg
        rows.append((qd, sn, sg, an, ag))
        print(f"  [{i}/{len(qs)}] {qd['level']:15s} naive={'O' if sn else 'X'} "
              f"graph={'O' if sg else 'X'}  ({time.time()-t0:.0f}s)  {qd['q'][:50]}")

    # Bảng markdown
    order = ["single-fact", "multi-year", "cross-company", "industry-filter", "multi-hop"]
    lines = ["# Kết quả đánh giá: Naive RAG vs Fin-GraphRAG", "",
             f"Bộ {len(qs)} câu hỏi, 18 mã, ground-truth tính từ metrics.jsonl. "
             "Backend LLM: qwen2.5:3b (local).", "",
             "| Cấp độ | Số câu | Naive RAG | Fin-GraphRAG |", "|---|---|---|---|"]
    tn = tg = tot = 0
    for lv in order:
        a = agg[lv]
        if not a["n"]:
            continue
        tn += a["naive"]; tg += a["graph"]; tot += a["n"]
        lines.append(f"| {lv} | {a['n']} | {a['naive']}/{a['n']} "
                     f"({100*a['naive']/a['n']:.0f}%) | {a['graph']}/{a['n']} "
                     f"({100*a['graph']/a['n']:.0f}%) |")
    lines.append(f"| **TỔNG** | **{tot}** | **{tn}/{tot} ({100*tn/tot:.0f}%)** "
                 f"| **{tg}/{tot} ({100*tg/tot:.0f}%)** |")
    lines += ["", "## Chi tiết từng câu", "",
              "| Cấp | Câu hỏi | Đáp án đúng | Naive | Graph |", "|---|---|---|---|---|"]
    for qd, sn, sg, an, ag in rows:
        gt = qd.get("gt2") or (f"{qd['gt']/1e9:,.0f} tỷ" if qd["kind"] == "value" else qd["gt"])
        lines.append(f"| {qd['level']} | {qd['q']} | {gt} | "
                     f"{'đúng' if sn else 'sai'} | {'đúng' if sg else 'sai'} |")

    out = ROOT / "eval" / "results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "eval" / "test_questions.jsonl").write_text(
        "\n".join(json.dumps({"q": q["q"], "level": q["level"], "kind": q["kind"]},
                             ensure_ascii=False) for q in qs), encoding="utf-8")

    print("\n" + "\n".join(lines[:6 + len(order) + 1]))
    print(f"\nĐã ghi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
