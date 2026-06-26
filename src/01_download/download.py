"""01_download — Tải subset báo cáo từ HuggingFace về data/raw/ (INCREMENTAL).

Theo src/01_download/SPEC.md. Repo đặt text dưới `ocr_results/<TICKER>/...` và PDF
gốc (~2.53GB) dưới `pdf_files/` → CHỈ lấy `ocr_results/` của các mã trong config.

Idempotent & incremental theo TỪNG BÁO CÁO: chỉ tải report nào chưa có local →
năm mới phát hành về sau tự được bổ sung khi chạy lại (không cần xoá gì, không
cần --force). Tên file Windows-cấm (vd 'ACB_BCTC riêng ki?m toán nam 2023' chứa
'?') được tải bằng HfFileSystem rồi ghi ra tên đã chuẩn hoá — KHÔNG mất dữ liệu.

Cách chạy (từ gốc repo):
    python src/01_download/download.py                 # tải/bổ sung subset config
    python src/01_download/download.py --tickers FPT    # giới hạn mã (test)
    python src/01_download/download.py --force          # tải lại tất cả
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ── Cho phép `import config` khi chạy script trực tiếp (thư mục 01_download
#    bắt đầu bằng số nên không import được như package; thêm root vào sys.path).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Console Windows mặc định cp1252 → ép UTF-8 để in được tiếng Việt.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import config  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────
# Xử lý tên file hợp lệ trên Windows (dataset gốc tạo trên Linux)
# ──────────────────────────────────────────────────────────────────────────
_WIN_ILLEGAL = '<>:"|?*'


def _windows_unsafe(path: str) -> bool:
    """True nếu path chứa ký tự Windows cấm, hoặc có thành phần kết thúc bằng '.'/' '."""
    if any(c in _WIN_ILLEGAL for c in path):
        return True
    return any(part != part.rstrip(" .") for part in path.split("/"))


def _sanitize_component(name: str) -> str:
    safe = "".join("_" if c in _WIN_ILLEGAL else c for c in name).rstrip(" .")
    return safe or "_"


def _sanitize_relpath(rel: str) -> str:
    return "/".join(_sanitize_component(p) for p in rel.split("/"))


def _canonical_report_dir(ticker: str, year: str, report: str) -> str | None:
    """Chuẩn hoá tên báo cáo lệch chuẩn → `<T>_Baocaotaichinh_<Y>_Kiemtoan_<kind>`.

    'hợp nhất' → Hopnhat (consolidated); 'riêng'/'công ty mẹ' → Congtyme (parent).
    Không nhận diện được → None (fallback sanitize tên gốc).
    """
    low = report.lower()
    if "hopnhat" in low or "hợp nhất" in low or "hop nhat" in low:
        kind = "Hopnhat"
    elif "rieng" in low or "riêng" in low or "congtyme" in low \
            or "công ty mẹ" in low or "cong ty me" in low:
        kind = "Congtyme"
    else:
        return None
    return f"{ticker}_Baocaotaichinh_{year}_Kiemtoan_{kind}"


def local_path_for(repo_path: str, raw_dir: Path, prefix: str) -> Path:
    """Đường dẫn LOCAL cuối cùng cho 1 file repo: bỏ prefix `ocr_results/`; nếu tên
    Windows-cấm thì chuẩn hoá (canonical theo convention) hoặc sanitize ký tự cấm."""
    rel = repo_path[len(prefix) + 1:] if repo_path.startswith(prefix + "/") else repo_path
    if _windows_unsafe(rel):
        parts = rel.split("/")
        if len(parts) == 4 and (canon := _canonical_report_dir(parts[0], parts[1], parts[2])):
            return raw_dir / parts[0] / parts[1] / canon / f"{canon}_extracted.txt"
        return raw_dir / _sanitize_relpath(rel)
    return raw_dir / rel


# ──────────────────────────────────────────────────────────────────────────
# Tải
# ──────────────────────────────────────────────────────────────────────────
def list_wanted(tickers: list[str]) -> list[str]:
    """Mọi file text của các mã trên repo (chỉ `ocr_results/`, tránh `pdf_files/`)."""
    import fnmatch

    from huggingface_hub import HfApi

    prefix = config.HF_OCR_PREFIX
    pats = [f"{prefix}/{t}/*" for t in tickers]
    files = HfApi().list_repo_files(config.HF_REPO_ID, repo_type=config.HF_REPO_TYPE)
    return [f for f in files if any(fnmatch.fnmatch(f, p) for p in pats)]


def download(tickers: list[str], raw_dir: Path, force: bool = False, workers: int = 8) -> Path:
    """Tải incremental: chỉ tải báo cáo nào chưa có local (trừ khi force)."""
    try:
        from huggingface_hub import HfFileSystem
    except ImportError as e:
        raise SystemExit("Thiếu 'huggingface_hub'. Cài: pip install huggingface_hub") from e

    raw_dir.mkdir(parents=True, exist_ok=True)
    prefix = config.HF_OCR_PREFIX
    wanted = list_wanted(tickers)
    if not wanted:
        print(" Repo không có file nào cho các mã này — kiểm tra lại tên mã.")
        return raw_dir

    targets = [(f, local_path_for(f, raw_dir, prefix)) for f in wanted]
    missing = targets if force else [(f, p) for f, p in targets if not p.exists()]
    n_unsafe = sum(1 for f, _ in missing if _windows_unsafe(f))

    print(f"{config.HF_REPO_ID!r}: {len(wanted)} báo cáo / {len(tickers)} mã; "
          f"cần tải {len(missing)} (mới/thiếu), bỏ qua {len(wanted) - len(missing)} đã có.")
    if not missing:
        print("Dữ liệu đã đầy đủ — không tải gì thêm (dùng --force để tải lại).")
        return raw_dir

    fs = HfFileSystem()
    repo_prefix = f"datasets/{config.HF_REPO_ID}"

    def fetch(item: tuple[str, Path]):
        repo_path, dest = item
        try:
            data = fs.read_bytes(f"{repo_prefix}/{repo_path}")
        except Exception as e:  # mạng/đổi tên repo → báo lỗi file đó, không sập batch
            return repo_path, None, f"{type(e).__name__}: {e}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return repo_path, len(data), None

    ok = err = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for repo_path, _size, errmsg in ex.map(fetch, missing):
            if errmsg:
                err += 1
                print(f"    Lỗi tải {repo_path!r}: {errmsg}")
            else:
                ok += 1
                if _windows_unsafe(repo_path):
                    print(f"   Sửa tên Windows-cấm → {local_path_for(repo_path, raw_dir, prefix).name}")
    print(f"   Tải xong {ok} file"
          + (f", {err} lỗi" if err else "")
          + (f" (gồm {n_unsafe} file phải sửa tên)" if n_unsafe else "") + ".")
    return raw_dir


# ──────────────────────────────────────────────────────────────────────────
# Kiểm tra
# ──────────────────────────────────────────────────────────────────────────
def verify(tickers: list[str], raw_dir: Path) -> bool:
    """Acceptance: mỗi mã có ≥1 file *_extracted.txt. In báo cáo theo mã."""
    print("\nKiểm tra kết quả tải:")
    all_ok = True
    total_files = total_bytes = 0
    for t in tickers:
        tdir = raw_dir / t
        extracted = list(tdir.rglob("*_extracted.txt")) if tdir.exists() else []
        size = sum(f.stat().st_size for f in extracted)
        years = sorted({f.relative_to(tdir).parts[0] for f in extracted}) if extracted else []
        total_files += len(extracted)
        total_bytes += size
        ok = len(extracted) >= 1
        all_ok = all_ok and ok
        mark = "" if ok else ""
        print(f"  {mark} {t:5s}  {len(extracted):3d} file  {size/1e6:6.1f} MB  "
              f"năm: {','.join(years) if years else '(không có)'}")
    print(f"\n  Tổng: {total_files} file *_extracted.txt, {total_bytes/1e6:.1f} MB cho {len(tickers)} mã.")
    if not all_ok:
        print("   Có mã chưa có file — kiểm tra lại tên mã.")
    return all_ok


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tải/bổ sung subset báo cáo tài chính từ HuggingFace.")
    p.add_argument("--tickers", nargs="+", default=None, help="Ghi đè danh sách mã (mặc định config.TICKERS).")
    p.add_argument("--raw-dir", default=str(config.RAW_DIR), help="Thư mục đích (mặc định config.RAW_DIR).")
    p.add_argument("--force", action="store_true", help="Tải lại tất cả, kể cả file đã có.")
    p.add_argument("--workers", type=int, default=8, help="Số luồng tải song song (mặc định 8).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    tickers = args.tickers if args.tickers else config.TICKERS
    raw_dir = Path(args.raw_dir)
    download(tickers, raw_dir, force=args.force, workers=args.workers)
    return 0 if verify(tickers, raw_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
