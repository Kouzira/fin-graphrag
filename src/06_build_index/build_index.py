"""06_build_index — Embed chunks phân tầng (bge-m3) → FAISS index. Theo SPEC + SK-08.

2 tầng record (records[i] ↔ vector i):
  • doc   : 1 dòng summary/báo cáo (ticker, năm, ngành + chỉ tiêu chính) để ĐỊNH TUYẾN.
  • chunk : chỉ section TÀI CHÍNH + thuyết minh (income/balance/cash/notes) — bỏ
            other/audit_report để giảm rác.
bge-m3, normalize_embeddings=True (cosine = inner product) → FAISS IndexFlatIP.
Offline: embedding chạy GPU (config.EMBED_DEVICE_BUILD='cuda'), batch.

Chạy (venv D:, sau khi giải phóng VRAM của Ollama):
    D:\\fin-graphrag\\.venv\\Scripts\\python.exe src/06_build_index/build_index.py
    ... --batch-size 16 --max-seq 512 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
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

# Model bge-m3 (~2.2GB) tải về cache HF — ép sang D: để C: sạch.
os.environ.setdefault("HF_HOME", r"D:\BOT\hf-cache")

import config  # noqa: E402

_CHUNK_SECTIONS = {"income_stmt", "balance_sheet", "cash_flow", "notes"}
_STORE_TEXT_CAP = 4000  # giới hạn text lưu trong records (đủ cho synthesize, gọn pkl)


def _ty(v: float) -> str:
    return f"{v/1e9:,.0f} tỷ"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def doc_summaries(metrics: list[dict], entities: list[dict]) -> list[dict]:
    """1 record 'doc' / báo cáo: dòng tóm tắt deterministic để định tuyến."""
    ind = {(e["ticker"], e["year"], e["report_type"]): e.get("industry") for e in entities}
    mv: dict[tuple, dict[str, float]] = defaultdict(dict)
    for m in metrics:
        mv[(m["ticker"], m["year"], m["report_type"])][m["metric"]] = m["value"]
    out = []
    for key in sorted(mv.keys() | ind.keys()):
        ticker, year, rtype = key
        rt = "hợp nhất" if rtype == "consolidated" else "công ty mẹ"
        parts = [f"{ticker} năm {year} báo cáo tài chính {rt}"]
        if ind.get(key):
            parts.append(f"ngành {ind[key]}")
        m = mv.get(key, {})
        bits = []
        if "net_revenue" in m:
            bits.append(f"doanh thu thuần {_ty(m['net_revenue'])}")
        if "net_profit" in m:
            bits.append(f"lợi nhuận sau thuế {_ty(m['net_profit'])}")
        if "total_assets" in m:
            bits.append(f"tổng tài sản {_ty(m['total_assets'])}")
        if bits:
            parts.append("; ".join(bits))
        out.append({"level": "doc", "ticker": ticker, "year": year, "report_type": rtype,
                    "section": "summary", "page": 0, "text": ". ".join(parts) + "."})
    return out


def build_records(chunks: list[dict], metrics: list[dict], entities: list[dict]) -> list[dict]:
    recs = doc_summaries(metrics, entities)
    for o in chunks:
        if o["section"] in _CHUNK_SECTIONS:
            recs.append({"level": "chunk", "ticker": o["ticker"], "year": o["year"],
                         "report_type": o["report_type"], "section": o["section"],
                         "page": o["page"], "text": o["text"][:_STORE_TEXT_CAP]})
    return recs


def main() -> int:
    p = argparse.ArgumentParser(description="Embed phân tầng (bge-m3) → FAISS index.")
    p.add_argument("--chunks", default=str(config.CHUNKS_PATH))
    p.add_argument("--metrics", default=str(config.METRICS_PATH))
    p.add_argument("--entities", default=str(config.ENTITIES_PATH))
    p.add_argument("--out-dir", default=str(config.FAISS_DIR))
    p.add_argument("--device", default=config.EMBED_DEVICE_BUILD)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq", type=int, default=512)
    p.add_argument("--limit", type=int, default=0, help="Chỉ embed N record đầu (debug).")
    args = p.parse_args()

    chunks = load_jsonl(Path(args.chunks))
    if not chunks:
        print(f" {args.chunks} rỗng — chạy 02 trước?")
        return 1
    records = build_records(chunks, load_jsonl(Path(args.metrics)), load_jsonl(Path(args.entities)))
    if args.limit:
        records = records[: args.limit]

    n_doc = sum(r["level"] == "doc" for r in records)
    print(f"Embed {len(records)} record ({n_doc} doc + {len(records)-n_doc} chunk) "
          f"bằng {config.EMBED_MODEL} trên {args.device}")

    import faiss  # noqa: E402
    import numpy as np  # noqa: E402
    from sentence_transformers import SentenceTransformer  # noqa: E402

    try:
        model = SentenceTransformer(config.EMBED_MODEL, device=args.device)
    except Exception as e:
        if args.device != "cpu":
            print(f"    Không load được trên {args.device} ({type(e).__name__}) → thử CPU.")
            model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
        else:
            raise
    model.max_seq_length = args.max_seq

    texts = [r["text"] for r in records]
    emb = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True).astype("float32")
    assert emb.shape == (len(records), config.EMBED_DIM), emb.shape

    index = faiss.IndexFlatIP(config.EMBED_DIM)
    index.add(emb)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_INDEX_PATH))
    with config.FAISS_RECORDS_PATH.open("wb") as f:
        pickle.dump(records, f)

    print(f"\nXong: {index.ntotal} vector (dim {config.EMBED_DIM}) = {len(records)} record.")
    print(f"   {config.FAISS_INDEX_PATH}")
    print(f"   {config.FAISS_RECORDS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
