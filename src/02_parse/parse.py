"""02_parse — Tách trang OCR, gắn nhãn section, xuất chunks.jsonl.

Theo src/02_parse/SPEC.md + data/processed/SCHEMA.md §1.

Nhận diện section (SK-01) theo 2 tầng tín hiệu, ưu tiên độ tin cậy:
  1. MÃ MẪU BIỂU (mạnh nhất) — khác nhau giữa doanh nghiệp (DN) và TCTD (ngân hàng):
        DN  : B01→cân đối, B02→KQKD, B03→LCTT, B09→thuyết minh
        TCTD: B02→cân đối, B03→KQKD, B04→LCTT, B05→thuyết minh
     Trang chứa >1 mã (trang bìa/mục lục) → coi như không có tín hiệu.
  2. KEYWORD TIÊU ĐỀ (fallback) — chỉ quét VÀI DÒNG ĐẦU (vùng tiêu đề) để tránh
     keyword xuất hiện trong văn bản tường thuật. Bắt cả audit_report (không có mã).
Mọi so khớp đều FOLD DẤU (bỏ dấu thanh + đ→d) vì OCR sai dấu rất nhiều
('LƯU CHUYÊN', 'BẢO CÁO'...). Section "dính" xuống trang sau cho tới khi gặp
section mới (SK-01: nhiều trang cùng một bảng).

Cách chạy (từ gốc repo):
    python src/02_parse/parse.py
    python src/02_parse/parse.py --limit-files 5      # thử nhanh
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):  # console Windows cp1252 → ép UTF-8
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import config  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────
# Chuẩn hoá & nhận diện
# ──────────────────────────────────────────────────────────────────────────
def fold(s: str) -> str:
    """Lowercase + bỏ dấu thanh tiếng Việt + đ→d + chuẩn hoá gạch ngang.

    Giúp khớp bền với lỗi OCR dấu (vd 'LƯU CHUYÊN' ~ 'luu chuyen')."""
    s = s.replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("–", "-").replace("—", "-")
    return s.lower()


# Marker trang: '===== PAGE n ====='
_RE_PAGE = re.compile(r"={2,}\s*PAGE\s*(\d+)\s*={2,}", re.IGNORECASE)

# Mã mẫu biểu (so khớp trên text đã fold). DN và TCTD ánh xạ section KHÁC nhau.
_RE_FORM_TCTD = re.compile(r"\bb\s*0?(\d{1,2})\s*/\s*tctd\b")
_RE_FORM_DN = re.compile(r"\bb\s*0?(\d{1,2})\s*[-/]?\s*dn\b")
_DN_MAP = {1: "balance_sheet", 2: "income_stmt", 3: "cash_flow", 9: "notes"}
_TCTD_MAP = {2: "balance_sheet", 3: "income_stmt", 4: "cash_flow", 5: "notes"}

# Keyword tiêu đề (đã fold) — fallback khi không có mã mẫu biểu. Thứ tự = ưu tiên.
_TITLE_RULES: list[tuple[str, tuple[str, ...]]] = [
    # Keyword đủ đặc trưng để KHÔNG trùng tiểu mục trong "Báo cáo của Ban Giám đốc"
    # (vd 'Kết quả hoạt động kinh doanh và cổ tức') → yêu cầu tiền tố 'bao cao'/'bang'.
    ("balance_sheet", ("bang can doi ke toan", "bao cao tinh hinh tai chinh")),
    # 'bao cao ket qua' (không buộc 'hoat dong') vì OCR/ELC ghi 'Báo cáo KẾT QUẢ
    # KINH DOANH' thiếu 'hoạt động'. Các biến thể không có tiền tố 'báo cáo' phải
    # kèm 'hợp nhất'/'riêng' để phân biệt tiêu đề BCTC với tiểu mục 'Kết quả hoạt
    # động kinh doanh VÀ CỔ TỨC' trong Báo cáo của Ban Giám đốc.
    ("income_stmt", ("bao cao ket qua",
                     "ket qua hoat dong kinh doanh hop nhat",
                     "ket qua hoat dong kinh doanh rieng",
                     "ket qua kinh doanh hop nhat",
                     "ket qua kinh doanh rieng")),
    ("cash_flow", ("bao cao luu chuyen tien te",)),
    ("notes", ("thuyet minh bao cao tai chinh",)),
    ("audit_report", ("bao cao kiem toan doc lap", "bao cao cua kiem toan",
                       "kiem toan doc lap", "y kien cua kiem toan vien")),
]
_HEAD_SCAN = 22     # quét tối đa N dòng (không rỗng) đầu trang để tìm tiêu đề
_HEAD_MAXLEN = 75   # dòng dài hơn = câu văn tường thuật, KHÔNG coi là tiêu đề
                    # (khối địa chỉ công ty thường chiếm vài dòng ngắn trước tiêu đề)


def _form_sections(folded_page: str) -> set[str]:
    """Tập section suy từ mã mẫu biểu trên cả trang."""
    secs: set[str] = set()
    for m in _RE_FORM_TCTD.finditer(folded_page):
        if (s := _TCTD_MAP.get(int(m.group(1)))):
            secs.add(s)
    for m in _RE_FORM_DN.finditer(folded_page):
        if (s := _DN_MAP.get(int(m.group(1)))):
            secs.add(s)
    return secs


def _title_section(folded_head: str) -> str | None:
    """Section suy từ keyword tiêu đề trong vùng đầu trang (đã fold)."""
    for sec, kws in _TITLE_RULES:
        if any(k in folded_head for k in kws):
            return sec
    return None


def _heading_zone(body: str) -> str:
    """Ghép các DÒNG TIÊU ĐỀ ngắn ở đầu trang (đã fold), bỏ đoạn văn tường thuật.

    Mã mẫu biểu (tín hiệu chính) nằm dòng đầu nên fallback này chủ yếu cho
    audit_report (không có mã) và trang statement bị mất mã do OCR."""
    head: list[str] = []
    scanned = 0
    for ln in body.splitlines():
        s = ln.strip()
        if not s:
            continue
        if len(s) <= _HEAD_MAXLEN:
            head.append(s)
        scanned += 1
        if scanned >= _HEAD_SCAN:
            break
    return fold(" \n ".join(head))


def detect_section(body: str) -> str | None:
    """Tín hiệu section của 1 trang, hoặc None nếu không có (để sticky kế thừa).

    Ưu tiên TIÊU ĐỀ trang (đã siết đặc trưng + chỉ xét dòng ngắn) hơn mã mẫu biểu,
    vì mã OCR có thể bị 'stale' dính từ trang trước (vd DGW: trang KQKD vẫn mang
    mã 'B01-DN' của bảng cân đối). Khi không có tiêu đề rõ → dùng mã mẫu biểu."""
    title = _title_section(_heading_zone(body))
    if title is not None:
        return title
    secs = _form_sections(fold(body))
    if len(secs) == 1:
        return next(iter(secs))
    return None  # 0 hoặc >1 mã (bìa/mục lục) → mơ hồ, để sticky kế thừa


# ──────────────────────────────────────────────────────────────────────────
# Đọc & tách
# ──────────────────────────────────────────────────────────────────────────
def meta_from_path(path: Path, raw_dir: Path) -> tuple[str, str, str]:
    """ticker/year/report_type từ ĐƯỜNG DẪN (không từ nội dung). NT-3 / SCHEMA §1."""
    rel = path.relative_to(raw_dir)
    ticker = rel.parts[0]
    year = rel.parts[1] if len(rel.parts) > 1 else ""
    # Bỏ MỌI ký tự không chữ-số (sau khi fold dấu) để khớp cả 'hop-nhat'/'hop nhat'
    # (tên thật: bao-cao-tai-chinh-hop-nhat..., BCTC HOP NHAT...) chứ không chỉ 'hopnhat' liền.
    flat = re.sub(r"[^a-z0-9]", "", fold(str(rel)))
    report_type = "consolidated" if "hopnhat" in flat else "parent"
    return ticker, year, report_type


def split_pages(text: str) -> list[tuple[int, str]]:
    """Tách theo marker PAGE. Không có marker → coi cả file là 1 trang (page=1)."""
    parts = _RE_PAGE.split(text)
    if len(parts) < 3:  # không tìm thấy marker
        body = text.strip()
        return [(1, body)] if body else []
    pages: list[tuple[int, str]] = []
    for i in range(1, len(parts), 2):
        pno = int(parts[i])
        body = parts[i + 1].strip()
        if body:
            pages.append((pno, body))
    return pages


def parse_file(path: Path, raw_dir: Path) -> list[dict]:
    """Đọc 1 file → list chunk dict (schema §1). Giữ nguyên thẻ <table>."""
    text = path.read_text(encoding="utf-8", errors="replace")
    ticker, year, report_type = meta_from_path(path, raw_dir)
    carried: str | None = None
    chunks: list[dict] = []
    for pno, body in split_pages(text):
        sec = detect_section(body)
        if sec is not None:
            carried = sec
        chunks.append({
            "ticker": ticker,
            "year": year,
            "report_type": report_type,
            "section": carried if carried is not None else "other",
            "page": pno,
            "text": body,
        })
    return chunks


# ──────────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tách trang OCR + gắn section → chunks.jsonl")
    p.add_argument("--raw-dir", default=str(config.RAW_DIR))
    p.add_argument("--out", default=str(config.CHUNKS_PATH))
    p.add_argument("--limit-files", type=int, default=0, help="Chỉ xử lý N file đầu (debug).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_dir.rglob("*.txt"))
    if args.limit_files:
        files = files[: args.limit_files]
    if not files:
        print(f" Không thấy file .txt nào trong {raw_dir} — chạy 01_download trước?")
        return 1

    n_files = n_err = n_chunks = 0
    sec_count: dict[str, int] = {}
    print(f"Parse {len(files)} file → {out_path}")
    with out_path.open("w", encoding="utf-8") as fout:
        for path in files:
            try:
                chunks = parse_file(path, raw_dir)
            except Exception as e:  # lỗi 1 file không dừng cả batch (SPEC)
                n_err += 1
                print(f"    Lỗi {path.relative_to(raw_dir)}: {type(e).__name__}: {e}")
                continue
            for c in chunks:
                fout.write(json.dumps(c, ensure_ascii=False) + "\n")
                sec_count[c["section"]] = sec_count.get(c["section"], 0) + 1
            n_chunks += len(chunks)
            n_files += 1

    non_other = n_chunks - sec_count.get("other", 0)
    print(f"\nXong: {n_files} file ok, {n_err} lỗi, {n_chunks} chunk.")
    print(f"   Trang gắn section ≠ other: {non_other}/{n_chunks} "
          f"({100*non_other/max(n_chunks,1):.1f}%)")
    print("   Phân bố section:")
    for sec in ["balance_sheet", "income_stmt", "cash_flow", "notes", "audit_report", "other"]:
        if sec in sec_count:
            print(f"      {sec:14s}: {sec_count[sec]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
