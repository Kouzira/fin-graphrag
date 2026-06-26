"""04_extract_entities — Trích thông tin định tính (ngành, kiểm toán, công ty con,
vốn điều lệ) → entities.jsonl. OFFLINE. Theo src/04_extract_entities/SPEC.md (SK-05).

Backend (chọn qua --backend hoặc config.LLM_BACKEND):
  • rule   — DETERMINISTIC, chạy được ngay không cần LLM:
        industry  = tra config.TICKERS_BY_INDUSTRY (đáng tin với subset đã chọn)
        auditor   = regex danh sách hãng kiểm toán (Big4 + phổ biến VN)
        charter_capital = regex 'vốn điều lệ/vốn cổ phần' (best-effort, hay null)
        subsidiaries = []  (cần LLM mới trích được tin cậy)
  • ollama / gemini — LLM theo SK-05 (prompt cố định, JSON). Tự fallback sang
    `rule` nếu backend không reachable → pipeline không gãy.

Gom theo (ticker, year, report_type), mỗi báo cáo xử lý 1 lần, chỉ dùng FRONT
matter (section other/audit_report) — nơi có thông tin doanh nghiệp & kiểm toán.

Chạy:
    python src/04_extract_entities/extract.py                  # backend từ config (auto-fallback rule)
    python src/04_extract_entities/extract.py --backend rule
    python src/04_extract_entities/extract.py --backend gemini
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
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

_FRONT_SECTIONS = ("other", "audit_report")
_MAX_FRONT_CHARS = 3500  # cắt cho LLM (token economy, SPEC)

# Ngành tra ngược từ config (đáng tin với subset đã chọn).
_INDUSTRY_OF: dict[str, str] = {
    t: ind for ind, ts in config.TICKERS_BY_INDUSTRY.items() for t in ts
}

# Hãng kiểm toán: (regex trên text thường, tên chuẩn). \b để 'http' không thành 'TTP'.
_AUDIT_FIRMS: list[tuple[str, str]] = [
    (r"deloitte", "Deloitte Việt Nam"),
    (r"\bkpmg\b", "KPMG Việt Nam"),
    (r"ernst\s*&?\s*young|\bey\b", "Ernst & Young Việt Nam"),
    (r"\bpwc\b|pricewaterhouse", "PwC Việt Nam"),
    (r"grant\s+thornton", "Grant Thornton Việt Nam"),
    (r"\baasc\b", "AASC"),
    (r"\bttp\b", "Kiểm toán TTP"),
    (r"\ba\s*&\s*c\b", "A&C"),
    (r"\baisc\b", "AISC"),
    (r"\buhy\b", "UHY"),
    (r"\bbdo\b", "BDO"),
    (r"mazars", "Mazars"),
    (r"\bmoore\b", "Moore"),
    (r"\bcrowe\b", "Crowe"),
    (r"\brsm\b", "RSM"),
]
_AUDIT_RE = [(re.compile(p, re.I), name) for p, name in _AUDIT_FIRMS]


def fold(s: str) -> str:
    s = s.replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


def parse_vn(s: str) -> float | None:
    s = s.strip().replace(" ", "").replace("\xa0", "").strip("().")
    if not re.fullmatch(r"[\d.,]+", s):
        return None
    s = s.replace(".", "").replace(",", ".") if "," in s else s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


# ──────────────────────────────────────────────────────────────────────────
# Trích bằng RULE (deterministic)
# ──────────────────────────────────────────────────────────────────────────
def rule_auditor(text: str) -> str | None:
    for rx, name in _AUDIT_RE:
        if rx.search(text):
            return name
    return None


def rule_charter_capital(text: str) -> float | None:
    """Best-effort: 'vốn điều lệ/vốn cổ phần … <số> đồng'. Thường null."""
    for m in re.finditer(r"vốn\s+(?:điều lệ|cổ phần|góp[^\n:]{0,25})[^\n]{0,80}", text, re.I):
        nums = re.findall(r"\d[\d.]{6,}", m.group())  # số đủ lớn (≥ triệu)
        if nums:
            v = parse_vn(nums[-1])
            if v and v >= 1_000_000:
                return v
    return None


# Bảng "công ty con" trong notes — nguồn ĐÚNG của subsidiaries (front-matter không có).
_RE_TABLE = re.compile(r"<table>.*?</table>", re.S)
_RE_TR = re.compile(r"<tr>(.*?)</tr>", re.S)
_RE_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_RE_TAG = re.compile(r"<[^>]+>")
_RE_SUBNAME = re.compile(r"^(Công ty|CTCP|Tổng [Cc]ông ty|Ngân hàng|Quỹ)\b", re.I)
_RE_PCT = re.compile(r"\d{1,3}[,.]?\d{0,2}\s*%")
_SUB_JUNK = {"cong ty", "cong ty con", "cong ty me", "cong ty lien ket", "cong ty lien doanh"}


def _is_subsidiary_table(header_folded: str) -> bool:
    """Header bảng công ty con: có 'công ty con' HOẶC 'hoạt động chính' + tỷ lệ
    (sở hữu/lợi ích/biểu quyết). Loại bảng trái phiếu/tiền gửi/đối tác (VIC)."""
    if "cong ty con" in header_folded:
        return True
    return "hoat dong chinh" in header_folded and any(
        k in header_folded for k in ("so huu", "loi ich", "bieu quyet"))


def rule_subsidiaries(notes_text: str) -> list[str]:
    """Trích tên công ty con từ BẢNG trong notes (deterministic). Đáng tin hơn
    LLM 3B (vốn bịa khi đọc front-matter không chứa danh sách)."""
    out: list[str] = []
    seen: set[str] = set()
    for tbl in _RE_TABLE.findall(notes_text):
        rows = [[_RE_TAG.sub("", c).strip() for c in _RE_TD.findall(tr)]
                for tr in _RE_TR.findall(tbl)]
        if not rows or not _is_subsidiary_table(fold(" ".join(c for r in rows[:3] for c in r))):
            continue
        for cs in rows:
            name = next((c for c in cs if _RE_SUBNAME.match(c)), None)
            if not name or not any(_RE_PCT.search(c) for c in cs):
                continue
            name = re.sub(r"\s*\([^)]{0,6}\)\s*$", "", re.sub(r"\s+", " ", name)).strip()
            if 10 <= len(name) <= 90 and fold(name) not in _SUB_JUNK and fold(name) not in seen:
                seen.add(fold(name))
                out.append(name)
    return out[:60]


def rule_extract(ticker: str, front: str, notes: str = "") -> dict:
    return {
        "industry": _INDUSTRY_OF.get(ticker),
        "auditor": rule_auditor(front),
        "subsidiaries": rule_subsidiaries(notes),
        "charter_capital": rule_charter_capital(front),
    }


# ──────────────────────────────────────────────────────────────────────────
# Trích bằng LLM (SK-05)
# ──────────────────────────────────────────────────────────────────────────
_PROMPT = """Bạn trích thông tin từ trang đầu báo cáo tài chính Việt Nam.
Trả về DUY NHẤT một JSON đúng các trường (không giải thích, không markdown):
{{"industry": <ngành KD chính, string hoặc null>,
  "auditor": <tên công ty kiểm toán, string hoặc null>,
  "subsidiaries": <mảng tên công ty con/đơn vị trực thuộc, [] nếu không có>,
  "charter_capital": <vốn điều lệ bằng số VND, number hoặc null>}}
Tuyệt đối KHÔNG bịa: không thấy thì để null hoặc [].

VĂN BẢN:
{text}
"""


def _coerce(obj: dict, ticker: str) -> dict:
    def s(v):
        return v.strip() if isinstance(v, str) and v.strip() else None
    subs = obj.get("subsidiaries") or []
    if not isinstance(subs, list):
        subs = []
    cc = obj.get("charter_capital")
    cc = float(cc) if isinstance(cc, (int, float)) else (parse_vn(str(cc)) if cc else None)
    return {
        "industry": s(obj.get("industry")) or _INDUSTRY_OF.get(ticker),
        "auditor": s(obj.get("auditor")),
        "subsidiaries": [x.strip() for x in subs if isinstance(x, str) and x.strip()][:20],
        "charter_capital": cc,
    }


def _parse_json(resp: str) -> dict:
    m = re.search(r"\{.*\}", resp, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return {}


def call_ollama(prompt: str, model: str) -> str:
    import requests
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
                      timeout=120)
    r.raise_for_status()
    return r.json().get("response", "")


def call_gemini(prompt: str, model: str) -> str:
    try:
        import google.generativeai as genai
        genai.configure(api_key=config.GEMINI_API_KEY)
        return genai.GenerativeModel(model).generate_content(prompt).text
    except ImportError:
        from google import genai  # SDK mới
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        return client.models.generate_content(model=model, contents=prompt).text


def llm_extract(front: str, ticker: str, backend: str) -> dict | None:
    prompt = _PROMPT.format(text=front[:_MAX_FRONT_CHARS])  # cắt cho LLM (token)
    try:
        resp = (call_ollama(prompt, config.LLM_MODEL) if backend == "ollama"
                else call_gemini(prompt, config.GEMINI_MODEL))
    except Exception as e:
        print(f"    LLM lỗi ({ticker}): {type(e).__name__}: {e} → fallback rule")
        return None
    return _coerce(_parse_json(resp), ticker)


# ──────────────────────────────────────────────────────────────────────────
# Backend resolve + driver
# ──────────────────────────────────────────────────────────────────────────
def resolve_backend(requested: str) -> str:
    """Trả backend THỰC dùng được; không reachable → 'rule' (pipeline không gãy)."""
    if requested == "rule":
        return "rule"
    if requested == "ollama":
        try:
            import requests
            requests.get("http://localhost:11434/api/tags", timeout=3).raise_for_status()
            return "ollama"
        except Exception:
            print("ℹ Ollama không chạy (localhost:11434) → dùng backend 'rule'.")
            return "rule"
    if requested == "gemini":
        try:
            import google.generativeai  # noqa: F401
        except ImportError:
            try:
                import google.genai  # noqa: F401
            except ImportError:
                print("ℹ Thiếu thư viện google-generativeai → dùng 'rule'.")
                return "rule"
        if not config.GEMINI_API_KEY:
            print("ℹ Chưa set GEMINI_API_KEY → dùng 'rule'.")
            return "rule"
        return "gemini"
    print(f"ℹ Backend '{requested}' lạ → dùng 'rule'.")
    return "rule"


def gather(chunks_path: Path) -> dict[tuple, tuple[str, str]]:
    """{(ticker,year,report_type): (front_text, notes_subsidiary_text)}.

    front = section other+audit (công ty kiểm toán); notes_subsidiary = các trang
    notes có dấu hiệu danh sách công ty con. Mọi báo cáo trong chunks đều có 1 key
    (để industry-from-config luôn có dòng entity)."""
    front: dict[tuple, list[tuple[int, str]]] = defaultdict(list)
    notes: dict[tuple, list[tuple[int, str]]] = defaultdict(list)
    all_keys: set[tuple] = set()
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            key = (o["ticker"], o["year"], o["report_type"])
            all_keys.add(key)
            if o["section"] in _FRONT_SECTIONS:
                front[key].append((o["page"], o["text"]))
            elif o["section"] == "notes":
                fl = fold(o["text"])
                if "cong ty con" in fl or "hoat dong chinh" in fl:
                    notes[key].append((o["page"], o["text"]))
    # KHÔNG cắt front ở đây — rule cần đủ (tên hãng kiểm toán có thể ở trang sau);
    # truncate chỉ khi gọi LLM.
    return {
        k: ("\n".join(t for _, t in sorted(front.get(k, []))),
            "\n".join(t for _, t in sorted(notes.get(k, []))))
        for k in all_keys
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Trích entity định tính → entities.jsonl")
    p.add_argument("--chunks", default=str(config.CHUNKS_PATH))
    p.add_argument("--out", default=str(config.ENTITIES_PATH))
    p.add_argument("--backend", default=None, help="rule | ollama | gemini (mặc định config.LLM_BACKEND)")
    p.add_argument("--tickers", nargs="+", help="Chỉ xử lý các mã này (debug/mẫu).")
    p.add_argument("--limit", type=int, default=0, help="Chỉ xử lý N báo cáo đầu (debug/mẫu).")
    p.add_argument("--only-consolidated", action="store_true",
                   help="Bỏ báo cáo 'parent' (công ty con chỉ có ở báo cáo hợp nhất).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    chunks_path = Path(args.chunks)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not chunks_path.exists():
        print(f" Không thấy {chunks_path} — chạy 02_parse trước?")
        return 1

    # Mặc định RULE: trên phần cứng yếu (3B) rule cho industry/auditor/subsidiaries
    # CHÍNH XÁC hơn LLM (LLM 3B bịa qualifier ngành, tên hãng KT không nhất quán,
    # bịa công ty con từ front-matter). config.LLM_BACKEND là cho engine, không
    # phải bước này. Người dùng có thể ép --backend ollama/gemini.
    backend = resolve_backend(args.backend or "rule")
    reports = gather(chunks_path)
    keys = sorted(reports)
    if args.only_consolidated:
        keys = [k for k in keys if k[2] == "consolidated"]
    if args.tickers:
        ts = set(args.tickers)
        keys = [k for k in keys if k[0] in ts]
    if args.limit:
        keys = keys[: args.limit]
    print(f" Trích entity cho {len(keys)} báo cáo (backend={backend}) → {out_path}")

    n = n_ind = n_aud = n_sub = n_cc = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for key in keys:
            ticker, year, rtype = key
            front, notes = reports[key]
            ent = rule_extract(ticker, front, notes)          # industry/auditor/subs/charter
            if backend in ("ollama", "gemini"):
                # LLM chỉ BỔ SUNG subsidiaries khi rule không tìm được (không ghi
                # đè industry/auditor canonical của rule).
                llm = llm_extract(front, ticker, backend)
                if llm and not ent["subsidiaries"] and llm.get("subsidiaries"):
                    ent["subsidiaries"] = llm["subsidiaries"]
            row = {"ticker": ticker, "year": year, "report_type": rtype, **ent}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            n_ind += row["industry"] is not None
            n_aud += row["auditor"] is not None
            n_sub += len(row["subsidiaries"]) > 0
            n_cc += row["charter_capital"] is not None

    print(f"\nXong: {n} báo cáo.")
    print(f"   industry: {n_ind}/{n}  ·  auditor: {n_aud}/{n}  ·  "
          f"subsidiaries(≥1): {n_sub}/{n}  ·  charter_capital: {n_cc}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
