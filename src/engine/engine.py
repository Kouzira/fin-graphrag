"""engine — Orchestration 5 tầng (SK-11→SK-15). Export `ask(question) -> str`.

Luồng (state machine):
  decompose → retrieve → grade ─┬─(đủ)──────→ synthesize → self_check → END
                     ▲          └─(thiếu & hops<MAX)→ reformulate ─┘

Thực dụng cho qwen2.5:3b (yếu): DECOMPOSE & ROUTE làm DETERMINISTIC (tách theo mã
phát hiện được + keyword định lượng/định tính) thay vì phó mặc 3B; LLM chỉ lo
SYNTHESIZE + SELF_CHECK (việc nó làm ổn khi đã có context). Câu phức → llm_router
tự đẩy sang Gemini (nếu có key). Mọi context gắn NHÃN nguồn để self_check đối chiếu.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # src/engine
SRC = HERE.parent                                # src
PROJECT_ROOT = SRC.parent                        # gốc repo
for _p in (PROJECT_ROOT, SRC, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config  # noqa: E402
import llm_router  # noqa: E402  (src/engine/llm_router.py)
from retrieval import HybridRetriever  # noqa: E402  (src/retrieval/)


# ──────────────────────────────────────────────────────────────────────────
# LLM call (local ollama / gemini)
# ──────────────────────────────────────────────────────────────────────────
def call_ollama(prompt: str, num_predict: int = 600) -> str:
    import requests
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": config.LLM_MODEL, "prompt": prompt, "stream": False,
                            "options": {"temperature": 0, "num_ctx": config.LLM_NUM_CTX,
                                        "num_predict": num_predict}},
                      timeout=180)
    r.raise_for_status()
    return r.json().get("response", "")


def call_gemini(prompt: str, num_predict: int = 600) -> str:
    import google.generativeai as genai
    genai.configure(api_key=config.GEMINI_API_KEY)
    return genai.GenerativeModel(config.GEMINI_MODEL).generate_content(prompt).text


def llm(prompt: str, backend: str, num_predict: int = 600) -> str:
    try:
        return (call_gemini(prompt, num_predict) if backend == "gemini"
                else call_ollama(prompt, num_predict))
    except Exception as e:
        return f"[LLM_ERROR {type(e).__name__}: {e}]"


# ──────────────────────────────────────────────────────────────────────────
# Tầng 1 — DECOMPOSE (deterministic) + route
# ──────────────────────────────────────────────────────────────────────────
_RE_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_QUAL = ["rủi ro", "chính sách", "kiểm toán nói", "thuyết minh", "diễn giải", "cam kết",
         "sự kiện", "ghi nhận", "phương pháp", "nguyên tắc", "vì sao", "tại sao", "nhận định"]
_QUANT = ["doanh thu", "lợi nhuận", "tài sản", "nợ", "vốn", "eps", "biên", "tăng trưởng",
          "so sánh", "cao nhất", "thấp nhất", "lớn nhất", "nào", "bao nhiêu", "tổng"]


def detect_tickers(q: str) -> list[str]:
    found = [t for t in config.TICKERS if re.search(rf"\b{t}\b", q, re.I)]
    return found


def detect_year(q: str) -> str | None:
    ys = _RE_YEAR.findall(q)
    return ys[0] if ys else None


def route_of(q: str) -> str:
    low = q.lower()
    has_q = any(k in low for k in _QUAL)
    has_n = any(k in low for k in _QUANT)
    if has_q and not has_n:
        return "vector"
    if has_n and not has_q:
        return "graph"
    return "both"


def decompose(question: str) -> list[dict]:
    """Tách sub-question DETERMINISTIC. Câu so sánh nhiều mã → mỗi mã 1 sub-question."""
    tickers = detect_tickers(question)
    year = detect_year(question)
    route = route_of(question)
    if len(tickers) >= 2:  # so sánh chéo → tách theo từng mã
        return [{"q": question, "ticker": t, "year": year, "route": route} for t in tickers]
    return [{"q": question, "ticker": tickers[0] if tickers else None,
             "year": year, "route": route}]


# ──────────────────────────────────────────────────────────────────────────
# Tầng 3 — GRADE (đủ context chưa) — deterministic + nhẹ
# ──────────────────────────────────────────────────────────────────────────
def grade(contexts: list[str]) -> bool:
    """Đủ khi có ít nhất 1 context thực chất (graph có rows, hoặc vector có text)."""
    real = [c for c in contexts if c.strip() and "không có dữ liệu" not in c]
    chars = sum(len(c) for c in real)
    return len(real) >= 1 and chars >= 40


# ──────────────────────────────────────────────────────────────────────────
# Định lượng — TRẢ LỜI DETERMINISTIC từ graph (KHÔNG để 3B chép số: 3B từng đọc
# nhầm 33.054 thành 32.438). Templated Cypher, không LLM. LLM chỉ lo định tính.
# ──────────────────────────────────────────────────────────────────────────
_METRIC_RULES = [
    (("lãi cơ bản", "eps", "trên cổ phiếu"), "eps"),
    (("lợi nhuận gộp", "lãi gộp"), "gross_profit"),
    (("thuần từ hoạt động", "lợi nhuận hoạt động"), "operating_profit"),
    (("trước thuế",), "profit_before_tax"),
    (("doanh thu thuần", "doanh thu"), "net_revenue"),
    (("tổng tài sản", "tài sản"), "total_assets"),
    (("nợ phải trả", "tổng nợ"), "total_liabilities"),
    (("vốn chủ sở hữu", "vốn chủ"), "equity"),
    (("sau thuế", "lợi nhuận", "lãi", "lỗ"), "net_profit"),  # generic cuối cùng
]
_METRIC_LABEL = {
    "net_revenue": "Doanh thu thuần", "gross_profit": "Lợi nhuận gộp",
    "operating_profit": "Lợi nhuận thuần từ HĐKD", "profit_before_tax": "Lợi nhuận trước thuế",
    "net_profit": "Lợi nhuận sau thuế", "total_assets": "Tổng tài sản",
    "total_liabilities": "Nợ phải trả", "equity": "Vốn chủ sở hữu",
    "eps": "Lãi cơ bản trên cổ phiếu"}
_INDUSTRY_OF = {t: ind for ind, ts in config.TICKERS_BY_INDUSTRY.items() for t in ts}
_SUPERLATIVE = ("lớn nhất", "cao nhất", "nhiều nhất", "đứng đầu", "dẫn đầu", "tốt nhất")


def detect_metric(q: str) -> str | None:
    low = q.lower()
    for kws, metric in _METRIC_RULES:
        if any(k in low for k in kws):
            return metric
    return None


def _vnd(v: float, metric: str) -> str:
    if metric == "eps":
        return f"{v:,.0f} đồng/cổ phiếu".replace(",", ".")
    return f"{v/1e9:,.1f} tỷ đồng".replace(",", "X").replace(".", ",").replace("X", ".")


def graph_metric_value(graph, ticker: str, year: str, metric: str,
                       report_type: str = "consolidated") -> float | None:
    node = "{ticker:'%s'}" % ticker
    rep = "{year:%d, report_type:'%s'}" % (int(year), report_type)
    mv = "{metric:'%s'}" % metric
    cy = (f"MATCH (c:Company {node})-[:HAS_REPORT]->(r:Report {rep})"
          f"-[:REPORTS]->(m:MetricValue {mv}) RETURN m.value")
    rows = graph.run_cypher(cy)["rows"]
    return rows[0][0] if rows else None


def deterministic_quant_answer(question: str, subs: list[dict], graph) -> str | None:
    """Trả lời định lượng CHÍNH XÁC từ graph (không LLM): single / trend / so sánh /
    lọc-ngành-top / multi-hop ngành. None nếu không phải dạng định lượng."""
    metric = detect_metric(question)
    if not metric:
        return None
    low = question.lower()
    label = _METRIC_LABEL[metric]
    years = sorted(set(_RE_YEAR.findall(question)))
    tickers = [s["ticker"] for s in subs if s["ticker"]]
    sup = any(k in low for k in _SUPERLATIVE)

    def gv(t, y):
        return graph_metric_value(graph, t, y, metric)

    # TREND: 1 mã, ≥2 năm
    if len(tickers) == 1 and len(years) >= 2:
        ps = [(y, gv(tickers[0], y)) for y in years]
        ps = sorted((y, v) for y, v in ps if v is not None)
        if len(ps) >= 2:
            (y0, v0), (y1, v1) = ps[0], ps[-1]
            d = "tăng" if v1 > v0 else ("giảm" if v1 < v0 else "không đổi")
            return (f"{label} của {tickers[0]} {d} từ {_vnd(v0, metric)} (năm {y0}) "
                    f"thành {_vnd(v1, metric)} (năm {y1}).")

    year = years[-1] if years else None
    if not year:
        return None

    # SO SÁNH: ≥2 mã
    if len(tickers) >= 2:
        res = [(t, gv(t, year)) for t in tickers]
        res = sorted(((t, v) for t, v in res if v is not None), key=lambda x: -x[1])
        if len(res) >= 2:
            lines = "\n".join(f"- {t}: {_vnd(v, metric)}" for t, v in res)
            return f"So sánh {label} năm {year}:\n{lines}\n=> {res[0][0]} cao hơn."

    # LỌC NGÀNH — top trong 1 ngành cụ thể
    ind = next((i for i in config.TICKERS_BY_INDUSTRY if i.lower() in low), None)
    if sup and ind:
        cands = [(t, gv(t, year)) for t in config.TICKERS_BY_INDUSTRY[ind]]
        cands = [(t, v) for t, v in cands if v is not None]
        if cands:
            t, v = max(cands, key=lambda x: x[1])
            return f"Trong ngành {ind}, {t} có {label} lớn nhất năm {year}: {_vnd(v, metric)}."

    # MULTI-HOP — "ngành nào ... lớn nhất" (không nêu ngành cụ thể)
    if sup and "ngành" in low and not tickers:
        allc = [(t, gv(t, year)) for t in _INDUSTRY_OF]
        allc = [(t, v) for t, v in allc if v is not None]
        if allc:
            t, v = max(allc, key=lambda x: x[1])
            return (f"Ngành {_INDUSTRY_OF[t]} dẫn đầu năm {year} "
                    f"(đại diện {t}, {label} {_vnd(v, metric)}).")

    # SINGLE: 1 mã
    if len(tickers) == 1 and (v := gv(tickers[0], year)) is not None:
        return f"{label} của {tickers[0]} năm {year} là {_vnd(v, metric)}."
    return None


# ──────────────────────────────────────────────────────────────────────────
# Tầng 4/5 — SYNTHESIZE + SELF_CHECK (LLM, cho phần ĐỊNH TÍNH)
# ──────────────────────────────────────────────────────────────────────────
_SYNTH = """Bạn là trợ lý phân tích tài chính. Trả lời ngắn gọn bằng tiếng Việt, CHỈ
dựa vào NGỮ CẢNH dưới (mỗi đoạn có nhãn nguồn). TUYỆT ĐỐI KHÔNG bịa con số ngoài
ngữ cảnh — câu định tính (rủi ro/chính sách/kiểm toán) thì mô tả BẰNG LỜI, chỉ nêu
số nếu nó xuất hiện nguyên văn. Nếu so sánh, nêu số từng bên rồi kết luận.

CÂU HỎI: {question}

NGỮ CẢNH:
{context}

TRẢ LỜI:"""

_CHECK = """Soát lại CÂU TRẢ LỜI: mọi con số có phải đều xuất hiện trong NGỮ CẢNH không?
Nếu có số KHÔNG có trong ngữ cảnh → sửa lại, bỏ/sửa số đó, chỉ giữ số có thật.
Nếu đã đúng → giữ nguyên. Trả về CÂU TRẢ LỜI cuối cùng (tiếng Việt), không giải thích.

NGỮ CẢNH:
{context}

CÂU TRẢ LỜI:
{answer}

CÂU TRẢ LỜI ĐÃ SOÁT:"""


def synthesize(question: str, contexts: list[str], backend: str) -> str:
    ctx = "\n".join(contexts)[:config.GEMINI_CONTEXT_CHARS]
    return llm(_SYNTH.format(question=question, context=ctx), backend).strip()


def self_check(answer: str, contexts: list[str], backend: str) -> str:
    ctx = "\n".join(contexts)[:config.GEMINI_CONTEXT_CHARS]
    out = llm(_CHECK.format(context=ctx, answer=answer), backend).strip()
    return out if out and not out.startswith("[LLM_ERROR") else answer


# ──────────────────────────────────────────────────────────────────────────
# Orchestration
# ──────────────────────────────────────────────────────────────────────────
_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def ask(question: str, verbose: bool = False) -> str:
    decision = llm_router.pick_backend(question)
    backend = decision.backend
    hr = _get_retriever()

    subs = decompose(question)

    # Đường tắt ĐỊNH LƯỢNG: trả lời chính xác từ graph, bỏ qua LLM (tránh chép sai số).
    # CHỈ cho câu THUẦN số — câu mang ý định ĐỊNH TÍNH (vì sao/chính sách/rủi ro…) phải đi
    # tiếp xuống retrieve+synthesize, không trả con số trần.
    if not any(k in question.lower() for k in _QUAL):
        quant = deterministic_quant_answer(question, subs, hr.graph)
        if quant is not None:
            if verbose:
                print("[deterministic-quant: trả thẳng từ graph, không LLM]")
            return quant

    contexts: list[str] = []
    seen: set[str] = set()
    hops = 0
    # retrieve → grade → (reformulate loop)
    while True:
        added = 0
        for s in subs:
            for c in hr.retrieve(s["q"], route=s["route"], ticker=s["ticker"], year=s["year"]):
                if c not in seen:                 # khử trùng lặp context giữa các hop
                    seen.add(c); contexts.append(c); added += 1
        # Tầng B: context to / đã lặp → escalate synthesize sang heavy nếu có
        esc, why = llm_router.should_escalate(
            n_subq=len(subs), context_chars=sum(map(len, contexts)), hops=hops)
        if esc and decision.tier != "heavy":
            backend = llm_router._resolve(True, decision.score, decision.reasons + [why]).backend
        # Dừng khi: đủ context | hết hop | vòng reformulate KHÔNG thêm gì mới (subs lặp lại).
        if grade(contexts) or hops >= config.MAX_HOPS or added == 0:
            break
        hops += 1
        subs = [{"q": question, "ticker": None, "year": detect_year(question), "route": "both"}]

    if verbose:
        print(f"[backend={backend} hops={hops} subs={len(decompose(question))} ctx={len(contexts)}]")
    if not contexts:
        return "Xin lỗi, không tìm thấy dữ liệu liên quan trong kho."
    answer = synthesize(question, contexts, backend)
    return self_check(answer, contexts, backend)


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    qs = sys.argv[1:] or [
        "Doanh thu thuần FPT năm 2023 là bao nhiêu?",
        "FPT và HPG, ai lãi cao hơn năm 2023?",
        "Công ty ngành Thép nào có tổng tài sản lớn nhất năm 2023?",
    ]
    for q in qs:
        print(f"\n{q}\n{ask(q, verbose=True)}")
