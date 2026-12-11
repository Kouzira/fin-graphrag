"""engine/llm_router — Quy chuẩn chọn LLM backend theo ĐỘ PHỨC TẠP câu hỏi.

Câu đơn giản → qwen2.5:3b LOCAL (rẻ, nhanh, đủ). Câu dài/phức tạp/ghép nhiều
thông tin → Gemini API (mạnh, ổn định). Quyết định ở 2 tầng:

  • Tầng A (tĩnh, `pick_backend`): chấm điểm độ phức tạp trên câu hỏi THÔ bằng
    regex/đếm — 0 chi phí LLM. điểm ≥ GEMINI_ESCALATE_SCORE → heavy (gemini).
  • Tầng B (động, `should_escalate`): engine gọi GIỮA luồng — dù tầng A chọn local
    vẫn nhảy heavy nếu nhiều sub-question / context quá to cho 3B / đã reformulate.

Ngưỡng & backend đặt trong config (LLM_ROUTING/GEMINI_*). Nếu thiếu GEMINI_API_KEY
hoặc thư viện → tự degrade về local (không gãy).

Demo:  python src/engine/llm_router.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

# Mã 2–4 chữ HOA thường KHÔNG phải mã CK → loại khi đếm "số công ty".
_TICKER_STOP = {
    "VND", "USD", "EUR", "JPY", "GDP", "CPI", "EPS", "ROE", "ROA", "ROS", "ROIC",
    "CEO", "CFO", "COO", "BCTC", "TNHH", "TMCP", "TNDN", "GTGT", "VAT", "HDQT",
    "KQKD", "LCTT", "TSCD", "VCSH", "NPT", "TS", "API", "AI", "IT", "HOSE", "HNX",
    "UPCOM", "ROE", "PE", "PB", "Q1", "Q2", "Q3", "Q4", "USD",
}
_RE_TICKERISH = re.compile(r"\b[A-Z]{2,4}\b")
_RE_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

# Cụm khóa (so khớp trên câu đã lowercase, có dấu — giữ nguyên để khớp tiếng Việt).
_AGG = ["ngành nào", "công ty nào", "doanh nghiệp nào", "mã nào", "xếp hạng",
        "trung bình", "tổng cộng", "bao nhiêu công ty", "lớn nhất", "cao nhất",
        "thấp nhất", "tốt nhất", "nhỏ nhất", "mạnh nhất", "đứng đầu", "dẫn đầu"]
_COMPARE = ["so sánh", " vs ", "với nhau", "cao hơn", "thấp hơn", "lớn hơn", "kém hơn",
            "chênh lệch", "hơn hay", "ai lãi", "ai lỗ", "bên nào"]
_TREND = ["tăng trưởng", "tăng hay giảm", "tăng/giảm", "xu hướng", "biến động",
          "thay đổi", "tăng bao nhiêu", "giảm bao nhiêu", "cagr"]
_RANGE = ["qua các năm", "giai đoạn", "các năm", "hàng năm", "nhiều năm", "từng năm"]
_FROM_TO = re.compile(r"từ\s*(?:năm\s*)?(?:19|20)\d{2}\s*(?:đến|tới|-|–)\s*(?:năm\s*)?(?:19|20)\d{2}")


@dataclass
class Decision:
    backend: str                       # backend THỰC dùng (đã xét key/lib)
    tier: str                          # "local" | "heavy"
    score: int
    reasons: list[str] = field(default_factory=list)
    wanted_heavy: bool = False         # router muốn heavy nhưng có thể bị degrade

    def __str__(self) -> str:
        why = ", ".join(self.reasons) or "đơn giản"
        deg = " (degrade: thiếu Gemini key/lib)" if self.wanted_heavy and self.backend != config.LLM_HEAVY_BACKEND else ""
        return f"{self.backend} [{self.tier}] score={self.score} ({why}){deg}"


def count_companies(q: str) -> int:
    cand = {t for t in _RE_TICKERISH.findall(q) if t not in _TICKER_STOP}
    cand |= {t for t in config.TICKERS if re.search(rf"\b{t}\b", q, re.I)}
    return len(cand)


def count_years(q: str) -> int:
    return len(set(_RE_YEAR.findall(q)))


def complexity(question: str) -> tuple[int, list[str]]:
    """Điểm phức tạp (tầng A) + lý do, deterministic."""
    q = question.strip()
    low = q.lower()
    score = 0
    reasons: list[str] = []

    nco = count_companies(q)
    if nco >= 3:
        score += 3; reasons.append(f"{nco} công ty")
    elif nco == 2:
        score += 2; reasons.append("2 công ty")

    nyr = count_years(q)
    if nyr >= 3 or any(k in low for k in _RANGE) or _FROM_TO.search(low):
        score += 2; reasons.append("đa năm/khoảng năm")
    elif nyr == 2:
        score += 1; reasons.append("2 năm")

    if any(k in low for k in _AGG):
        score += 3; reasons.append("tổng hợp/so-sánh-nhất")
    if any(k in low for k in _COMPARE):
        score += 1; reasons.append("so sánh")
    if any(k in low for k in _TREND):
        score += 1; reasons.append("xu hướng")
    if len(q.split()) > 25:
        score += 1; reasons.append("câu dài")
    return score, reasons


def gemini_available() -> bool:
    if not getattr(config, "GEMINI_API_KEY", None):
        return False
    try:
        import google.generativeai  # noqa: F401
        return True
    except ImportError:
        try:
            import google.genai  # noqa: F401
            return True
        except ImportError:
            return False


def pick_backend(question: str) -> Decision:
    """Tầng A: chọn backend cho câu hỏi. Tôn trọng LLM_ROUTING ép cứng."""
    routing = getattr(config, "LLM_ROUTING", "auto")
    if routing in ("ollama", "gemini"):           # ép cứng
        return Decision(backend=routing, tier="heavy" if routing == "gemini" else "local",
                        score=-1, reasons=[f"ép cứng LLM_ROUTING={routing}"])

    score, reasons = complexity(question)
    want_heavy = score >= config.GEMINI_ESCALATE_SCORE
    return _resolve(want_heavy, score, reasons)


def should_escalate(n_subq: int = 0, context_chars: int = 0, hops: int = 0) -> tuple[bool, str]:
    """Tầng B (engine gọi lúc chạy): có nên nhảy heavy cho synthesize không."""
    if n_subq >= config.GEMINI_SUBQ_THRESHOLD:
        return True, f"{n_subq} sub-question"
    if context_chars > config.GEMINI_CONTEXT_CHARS:
        return True, f"context {context_chars} ký tự > {config.GEMINI_CONTEXT_CHARS}"
    if config.ESCALATE_ON_MULTIHOP and hops >= 1:
        return True, f"đã reformulate {hops} lần"
    return False, ""


def _resolve(want_heavy: bool, score: int, reasons: list[str]) -> Decision:
    if want_heavy:
        if gemini_available():
            return Decision(config.LLM_HEAVY_BACKEND, "heavy", score, reasons, wanted_heavy=True)
        # Muốn heavy nhưng không có Gemini → degrade local (vẫn chạy được)
        return Decision(config.LLM_LOCAL_BACKEND, "local", score, reasons, wanted_heavy=True)
    return Decision(config.LLM_LOCAL_BACKEND, "local", score, reasons)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    samples = [
        ("L1 single-fact", "Doanh thu thuần FPT năm 2023 là bao nhiêu?"),
        ("L2 multi-year", "Lợi nhuận HPG tăng hay giảm từ 2022 sang 2023?"),
        ("L3 cross-company", "FPT và CMG, ai lãi cao hơn năm 2023?"),
        ("L4 industry-filter", "Công ty ngành thép nào có tổng tài sản lớn nhất?"),
        ("L5 multi-hop", "Ngành nào có doanh nghiệp tăng trưởng lợi nhuận tốt nhất giai đoạn 2021 đến 2023?"),
        ("dài+ghép", "So sánh hiệu quả của FPT, VNM và VCB qua các năm 2021 2022 2023 "
                     "rồi cho biết doanh nghiệp nào cải thiện biên lợi nhuận tốt nhất và vì sao?"),
    ]
    print(f"LLM_ROUTING={config.LLM_ROUTING}  ngưỡng={config.GEMINI_ESCALATE_SCORE}  "
          f"Gemini sẵn sàng={gemini_available()}\n")
    for label, q in samples:
        print(f"  {label:18s} → {pick_backend(q)}")
        print(f"  {'':18s}   « {q[:70]}{'…' if len(q)>70 else ''} »")
