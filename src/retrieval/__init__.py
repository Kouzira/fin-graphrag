"""retrieval — Vector + Graph + Hybrid. Retriever CHỈ nhận query, trả hits/context;
KHÔNG quyết định route (engine truyền route vào).

  from retrieval import HybridRetriever
  hr = HybridRetriever()
  ctx = hr.retrieve("Doanh thu thuần FPT 2023", route="both", ticker="FPT", year="2023")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

from .graph import GraphRetriever  # noqa: E402
from .vector import VectorRetriever  # noqa: E402

__all__ = ["VectorRetriever", "GraphRetriever", "HybridRetriever"]


def _fmt_val(v) -> str:
    """Số tiền lớn → 'X tỷ' cho dễ đọc; còn lại để nguyên."""
    if isinstance(v, (int, float)) and abs(v) >= 1_000_000:
        return f"{v/1e9:,.1f} tỷ"
    return str(v)


def _fmt_graph(out: dict, max_rows: int = 12) -> str:
    if out.get("error") and not out["rows"]:
        return f"[GRAPH] (không có dữ liệu; {out['error']})"
    cols = out.get("columns") or []
    lines = [f"[GRAPH] {', '.join(cols)}"]
    for row in out["rows"][:max_rows]:
        lines.append("  " + " | ".join(_fmt_val(v) for v in row))
    return "\n".join(lines)


class HybridRetriever:
    """Theo route ∈ {vector, graph, both}: gọi đúng kho, gom CONTEXT STRING đã gắn
    nhãn nguồn ([ticker year section] / [GRAPH]) để engine self-check đối chiếu."""

    def __init__(self, vector: VectorRetriever | None = None,
                 graph: GraphRetriever | None = None,
                 cypher_llm: Callable[[str], str] | None = None):
        self.vector = vector or VectorRetriever()
        self.graph = graph or GraphRetriever(llm_call=cypher_llm)

    def retrieve(self, sub_question: str, route: str = "both", ticker: str | None = None,
                 year: str | None = None, k: int = config.TOP_K) -> list[str]:
        contexts: list[str] = []
        if route in ("vector", "both"):
            for h in self.vector.search(sub_question, k=k, ticker=ticker, year=year):
                tag = f"[{h['ticker']} {h['year']} {h['section']} p{h['page']}]"
                contexts.append(f"{tag} {h['text'].strip()}")
        if route in ("graph", "both"):
            contexts.append(_fmt_graph(self.graph.retrieve(sub_question)))
        return contexts


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    hr = HybridRetriever()
    for q, route, tk, yr in [
        ("Doanh thu thuần FPT 2023", "both", "FPT", "2023"),
        ("Công ty ngành Thép nào tổng tài sản lớn nhất 2023", "graph", None, None),
        ("rủi ro và chính sách kế toán của HPG", "vector", "HPG", None),
    ]:
        print(f"\n══ {q}  (route={route}) ══")
        for c in hr.retrieve(q, route=route, ticker=tk, year=yr):
            print("  " + c[:140].replace("\n", " "))
