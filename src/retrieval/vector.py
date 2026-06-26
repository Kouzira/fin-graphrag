"""retrieval/vector — Dense Vector Retrieval + Metadata Filter (SK-09).

Chỉ NHẬN query, TRẢ hits — không chứa logic điều phối. Query embedding chạy CPU
(ràng buộc NT-2: GPU dành cho LLM khi serving). FAISS IndexFlatIP không filter
native → lấy dư k*OVERSAMPLE rồi lọc theo ticker/year/level.
"""

from __future__ import annotations

import pickle
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# bge-m3 nạp từ cache D: (đồng bộ với 06_build_index), tránh tải lại về C:.
os.environ.setdefault("HF_HOME", r"D:\BOT\hf-cache")

import config  # noqa: E402

_OVERSAMPLE = 6  # lấy dư để còn đủ sau khi lọc metadata


class VectorRetriever:
    """Load FAISS index + records, embed query trên CPU, trả hits đã lọc."""

    def __init__(self, index_path: Path | None = None, records_path: Path | None = None,
                 model_name: str = config.EMBED_MODEL, device: str = config.EMBED_DEVICE_QUERY):
        self.index_path = Path(index_path or config.FAISS_INDEX_PATH)
        self.records_path = Path(records_path or config.FAISS_RECORDS_PATH)
        self.model_name = model_name
        self.device = device  # "cpu" — NT-2
        self._index = None
        self._records: list[dict] | None = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._index is not None:
            return
        if not self.index_path.exists() or not self.records_path.exists():
            raise FileNotFoundError(
                f"Chưa có FAISS index ({self.index_path}). Chạy 06_build_index trước.")
        import faiss
        from sentence_transformers import SentenceTransformer
        self._index = faiss.read_index(str(self.index_path))
        with self.records_path.open("rb") as f:
            self._records = pickle.load(f)
        if self._index.ntotal != len(self._records):
            raise ValueError(f"Lệch index({self._index.ntotal}) vs records({len(self._records)}).")
        # Embedding model giữ ở CPU suốt vòng đời online (NT-2).
        self._model = SentenceTransformer(self.model_name, device=self.device)

    def search(self, query: str, k: int = config.TOP_K, ticker: str | None = None,
               year: str | None = None, level: str | None = None) -> list[dict]:
        self._ensure_loaded()
        assert self._index is not None and self._records is not None and self._model is not None
        qv = self._model.encode([query], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
        n_take = min(k * _OVERSAMPLE, self._index.ntotal)
        scores, idxs = self._index.search(qv, n_take)
        hits: list[dict] = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            r = self._records[i]
            if ticker and r["ticker"] != ticker:
                continue
            if year and str(r["year"]) != str(year):
                continue
            if level and r["level"] != level:
                continue
            hits.append({"score": float(score), **r})
            if len(hits) >= k:
                break
        return hits


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    vr = VectorRetriever()
    for q in ["doanh thu thuần FPT 2023", "rủi ro và chính sách kế toán của HPG"]:
        print(f"\n{q}")
        for h in vr.search(q, k=3):
            print(f"  [{h['score']:.3f}] {h['ticker']} {h['year']} {h['section']} p{h['page']} "
                  f"({h['level']}): {h['text'][:80].strip()}…")
