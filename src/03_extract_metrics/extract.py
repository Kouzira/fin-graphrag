"""03_extract_metrics — Trích số liệu tài chính bằng RULE (regex) → metrics.jsonl.

Theo src/03_extract_metrics/SPEC.md + data/processed/SCHEMA.md §2. KHÔNG dùng LLM.

Nhận diện chỉ tiêu theo 2 khóa (xử lý được cả doanh nghiệp lẫn ngân hàng):
  • MÃ SỐ (Thông tư 200, doanh nghiệp) — cột đầu bảng:
      balance: 270→total_assets, 300→total_liabilities, 400→equity
      income : 10→net_revenue, 20→gross_profit, 30→operating_profit,
               50→profit_before_tax, 60→net_profit, 70→eps
  • NHÃN (fold dấu) — cho NGÂN HÀNG (cột đầu là STT La Mã, không có mã số) và
    fallback khi OCR mất mã. VD 'tổng tài sản có', 'tổng nợ phải trả', 'lợi nhuận
    sau thuế', 'lãi cơ bản trên cổ phiếu'…

Đơn vị: bảng ngân hàng thường ghi 'Triệu VND' → value ×1e6 để chuẩn hoá VND.
Phát hiện đơn vị theo HEADER của từng (báo cáo, section). EPS luôn là VND/cp,
KHÔNG nhân hệ số đơn vị.

Quy định: lấy CỘT ĐẦU (năm báo cáo); dedup (ticker,year,report_type,metric) lấy
lần xuất hiện đầu; số không parse được → bỏ qua. SK-04: kiểm tra cân đối kế toán
TS ≈ NPT + VCSH (±2%), lệch thì cảnh báo (flag review) chứ không nạp mù.

Cách chạy:
    python src/03_extract_metrics/extract.py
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


# ──────────────────────────────────────────────────────────────────────────
# SK-02 — Parse số kiểu Việt Nam
# ──────────────────────────────────────────────────────────────────────────
_DASHES = {"-", "—", "–", ""}


def fold(s: str) -> str:
    s = s.replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.lower()


def parse_vn(s: str) -> float | None:
    """'1.234.567,89'→float; '(123)'→-123; '-'/''→None. '.'=nghìn, ','=thập phân."""
    s = s.strip().replace("\xa0", "").replace(" ", "")
    if s in _DASHES:
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    if not re.fullmatch(r"[\d.,]+", s):
        return None
    if "," in s:                       # có phần thập phân
        s = s.replace(".", "").replace(",", ".")
    else:                              # chỉ có phân cách nghìn
        s = s.replace(".", "")
    if not s or s == ".":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def _has_sep(s: str) -> bool:
    return "." in s or "," in s


def is_money(s: str) -> bool:
    """Ô số tiền thật (có phân cách nghìn hoặc ≥1000) — loại cột 'Mã số'/'Thuyết minh'."""
    v = parse_vn(s)
    return v is not None and (_has_sep(s) or abs(v) >= 1000)


# ──────────────────────────────────────────────────────────────────────────
# SK-03 — Map nhãn/mã → chỉ tiêu chuẩn
# ──────────────────────────────────────────────────────────────────────────
_CODE_MAP: dict[str, dict[int, str]] = {
    "balance_sheet": {270: "total_assets", 300: "total_liabilities", 400: "equity"},
    "income_stmt": {10: "net_revenue", 20: "gross_profit", 30: "operating_profit",
                    50: "profit_before_tax", 60: "net_profit", 70: "eps"},
}

# BALANCE: khớp CHÍNH XÁC dòng tổng (fullmatch trên nhãn đã chuẩn hoá) — tránh
# dính dòng tài sản 'Các công cụ tài chính phái sinh và nợ phải trả…' hay dòng
# tổng nguồn vốn 'Tổng nợ phải trả VÀ vốn chủ sở hữu'.
# INCOME: nhãn mô tả dài → dùng .search trên nhãn đã fold.
_LABEL_MAP: dict[str, list[tuple[str, re.Pattern]]] = {
    "balance_sheet": [
        ("total_assets", re.compile(r"(?:tong\s+)?(?:cong\s+)?tai san(?:\s+co)?")),
        ("total_liabilities", re.compile(r"(?:tong\s+)?no phai tra")),
        ("equity", re.compile(r"(?:tong\s+)?von chu so huu")),
    ],
    "income_stmt": [
        ("net_revenue", re.compile(r"doanh thu thuan")),
        ("gross_profit", re.compile(r"loi nhuan gop")),
        ("operating_profit", re.compile(r"loi nhuan thuan tu hoat dong kinh doanh")),
        ("profit_before_tax", re.compile(r"loi nhuan.{0,14}truoc thue")),
        ("net_profit", re.compile(r"loi nhuan sau thue")),
        ("eps", re.compile(r"lai co ban tren co phieu")),
    ],
}


def norm_label(label: str) -> str:
    """Chuẩn hoá nhãn balance để fullmatch dòng tổng: fold + bỏ '(270=…)' và tiền
    tố enumerator 'A.'/'B -'/'IV.'."""
    f = re.sub(r"\([^)]*\)", "", fold(label))
    f = re.sub(r"^\s*(?:[a-d]|[ivx]{1,5})\s*[.\-)]\s*", "", f)  # 'a.' 'b -' 'iv.'
    f = re.sub(r"^[\s.\-)]+", "", f)
    return re.sub(r"\s+", " ", f).strip()

# Thứ tự ghi ra (để báo cáo gọn)
_METRIC_ORDER = ["net_revenue", "gross_profit", "operating_profit", "profit_before_tax",
                 "net_profit", "total_assets", "total_liabilities", "equity", "eps"]
_NO_UNIT_SCALE = {"eps"}  # EPS là VND/cổ phiếu, không nhân hệ số đơn vị bảng


def find_code_col(rows: list[list[str]]) -> int | None:
    """Chỉ số cột 'Mã số' lấy từ HEADER (thứ tự cột khác nhau giữa các công ty:
    FPT 'Mã số|nhãn|…' nhưng HPG 'nhãn|Mã số|…'). Ngân hàng dùng STT → None."""
    for cells in rows[:6]:
        for i, c in enumerate(cells):
            if fold(c).strip() == "ma so":
                return i
    return None


def label_of(cells: list[str]) -> str:
    """Ô nhãn = ô nhiều chữ cái nhất (độc lập vị trí cột)."""
    return max(cells, key=lambda c: sum(ch.isalpha() for ch in c), default="")


def row_metric(cells: list[str], section: str, code_col: int | None) -> str | None:
    # 1) Mã số (Thông tư 200) — chỉ nhận ô đúng định dạng mã ngắn ở cột Mã số
    if code_col is not None and code_col < len(cells):
        cc = cells[code_col].strip()
        if re.fullmatch(r"\d{1,3}", cc) and (metric := _CODE_MAP[section].get(int(cc))):
            return metric
    # 2) Nhãn (ngân hàng / fallback khi mất mã)
    label = label_of(cells)
    if section == "balance_sheet":
        n = norm_label(label)                       # khớp CHÍNH XÁC dòng tổng
        for metric, pat in _LABEL_MAP[section]:
            if pat.fullmatch(n):
                return metric
    else:
        f = fold(label)                             # nhãn income dài → contains
        for metric, pat in _LABEL_MAP[section]:
            if pat.search(f):
                return metric
    return None


def row_value(cells: list[str]) -> float | None:
    """Giá trị năm báo cáo = ô KẾ CUỐI (layout 2 năm: current|prior); fallback ô
    tiền trái nhất. Tránh nhầm cột 'Mã số'/'Thuyết minh' (vd note '8.2')."""
    if len(cells) >= 2 and is_money(cells[-2]):
        return parse_vn(cells[-2])
    for c in cells:
        if is_money(c):
            return parse_vn(c)
    return None


# ──────────────────────────────────────────────────────────────────────────
# Đọc bảng HTML đơn giản trong text OCR
# ──────────────────────────────────────────────────────────────────────────
_RE_TR = re.compile(r"<tr>(.*?)</tr>", re.S)
_RE_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_RE_TAG = re.compile(r"<[^>]+>")


def table_rows(text: str) -> list[list[str]]:
    rows = []
    for tr in _RE_TR.findall(text):
        cells = [_RE_TAG.sub("", c).replace("&quot;", '"').strip() for c in _RE_TD.findall(tr)]
        if cells:
            rows.append(cells)
    return rows


_SCALE_OF = {"trieu": 1_000_000, "nghin": 1_000, "ty": 1_000_000_000}
# Khai báo 'Đơn vị tính: triệu/tỷ/nghìn (VND/đồng)' — VIC… ghi ở dòng prose NGOÀI bảng.
_RE_UNIT_DECL = re.compile(r"don vi(?:\s*tinh)?[:\s]{0,6}(trieu|nghin|ty)\s*(?:vnd|dong)")


def detect_scale_text(text: str) -> int | None:
    """Hệ số đơn vị từ dòng 'Đơn vị tính: …' trong text (None nếu không khai báo)."""
    m = _RE_UNIT_DECL.search(fold(text))
    return _SCALE_OF[m.group(1)] if m else None


def detect_scale(rows: list[list[str]]) -> int:
    """Hệ số đơn vị từ HEADER bảng (vài dòng đầu): 'Triệu'→1e6, 'Tỷ'→1e9, 'Nghìn'→1e3."""
    for cells in rows[:4]:
        for c in cells:
            f = fold(c)
            if "vnd" in f or "dong" in f:
                if "trieu" in f:
                    return 1_000_000
                if "nghin" in f:
                    return 1_000
                if re.search(r"(?:^|[^a-z])ty(?:[^a-z]|$)", f):
                    return 1_000_000_000
                return 1
    return 1


# ──────────────────────────────────────────────────────────────────────────
# Trích cho 1 báo cáo (gộp các trang theo section)
# ──────────────────────────────────────────────────────────────────────────
def extract_report(sections: dict[str, list[str]]) -> dict[str, float]:
    """sections: {section: [text trang theo thứ tự]} → {metric: value(VND)}."""
    out: dict[str, float] = {}
    # Đơn vị áp cho CẢ báo cáo: khai báo 'Đơn vị tính:' ở BẤT KỲ trang tài chính nào
    # (vd ở trang income) đều áp cho mọi section — bền hơn dò theo từng section.
    report_scale = detect_scale_text(
        "\n".join(t for s in ("balance_sheet", "income_stmt") for t in sections.get(s, [])))
    for section in ("balance_sheet", "income_stmt"):
        pages = sections.get(section)
        if not pages:
            continue
        rows = [r for text in pages for r in table_rows(text)]
        scale = report_scale or detect_scale(rows)  # fallback header bảng
        code_col = find_code_col(rows)
        for cells in rows:
            if len(cells) < 2:
                continue
            metric = row_metric(cells, section, code_col)
            if metric is None or metric in out:   # dedup: giữ lần đầu
                continue
            value = row_value(cells)
            if value is None:
                continue
            out[metric] = value if metric in _NO_UNIT_SCALE else value * scale
    return out


def sanity_balance(m: dict[str, float], tol: float = 0.02) -> bool | None:
    """TS ≈ NPT + VCSH (±tol). None nếu thiếu chỉ tiêu để kiểm."""
    if not all(k in m for k in ("total_assets", "total_liabilities", "equity")):
        return None
    ta = m["total_assets"]
    if ta == 0:
        return None
    return abs(ta - (m["total_liabilities"] + m["equity"])) / abs(ta) <= tol


# ──────────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Trích số liệu tài chính (rule) → metrics.jsonl")
    p.add_argument("--chunks", default=str(config.CHUNKS_PATH))
    p.add_argument("--out", default=str(config.METRICS_PATH))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    chunks_path = Path(args.chunks)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not chunks_path.exists():
        print(f" Không thấy {chunks_path} — chạy 02_parse trước?")
        return 1

    # Gom text theo (ticker, year, report_type) → section → [text]
    reports: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["section"] in ("balance_sheet", "income_stmt"):
                key = (o["ticker"], o["year"], o["report_type"])
                reports[key][o["section"]].append(o["text"])

    n_metric = 0
    metric_count: dict[str, int] = defaultdict(int)
    sanity_pass = sanity_fail = sanity_na = 0
    failed_reports: list[str] = []

    print(f"Trích metrics từ {len(reports)} báo cáo → {out_path}")
    with out_path.open("w", encoding="utf-8") as fout:
        for (ticker, year, rtype), sections in sorted(reports.items()):
            metrics = extract_report(sections)
            for metric, value in metrics.items():
                fout.write(json.dumps({
                    "ticker": ticker, "year": year, "report_type": rtype,
                    "metric": metric, "value": value,
                }, ensure_ascii=False) + "\n")
                metric_count[metric] += 1
                n_metric += 1
            ok = sanity_balance(metrics)
            if ok is True:
                sanity_pass += 1
            elif ok is False:
                sanity_fail += 1
                failed_reports.append(f"{ticker} {year} {rtype}")
            else:
                sanity_na += 1

    checked = sanity_pass + sanity_fail
    print(f"\nXong: {n_metric} metric từ {len(reports)} báo cáo.")
    print("   Số báo cáo có mỗi chỉ tiêu:")
    for k in _METRIC_ORDER:
        if metric_count[k]:
            print(f"      {k:18s}: {metric_count[k]}")
    print(f"\n   SK-04 sanity (TS≈NPT+VCSH ±2%): "
          f"pass {sanity_pass}/{checked} "
          f"({100*sanity_pass/max(checked,1):.1f}%); thiếu chỉ tiêu: {sanity_na}")
    if failed_reports:
        print(f"    {len(failed_reports)} báo cáo lệch cân đối (flag review):")
        for r in failed_reports[:15]:
            print(f"        {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
