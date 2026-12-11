"""retrieval/graph — Text-to-Cypher trên Kùzu (SK-10).

LLM nhận schema hint (config.GRAPH_SCHEMA_HINT, khớp 05) + câu hỏi → sinh Cypher.
Thực thi trên Kùzu; lỗi/Cypher hỏng → trả rows rỗng, KHÔNG crash. CHỈ cho phép
truy vấn ĐỌC (chặn CREATE/MERGE/DELETE/SET... để LLM không sửa đồ thị).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

_FORBIDDEN = re.compile(
    r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP|COPY|ALTER|DETACH"
    r"|LOAD|CALL|ATTACH|USE|EXPORT|IMPORT|INSTALL)\b", re.I)
_CODE_FENCE = re.compile(r"```(?:cypher)?\s*(.*?)```", re.S | re.I)
_CYPHER_START = re.compile(r"\b(MATCH|OPTIONAL\s+MATCH|WITH|RETURN|UNWIND)\b", re.I)

_PROMPT = """Bạn là bộ sinh truy vấn Cypher cho cơ sở dữ liệu đồ thị Kùzu.
{schema}

QUY TẮC:
- Lọc MetricValue CHỈ bằng {{metric:'<tên>'}} — TUYỆT ĐỐI KHÔNG thêm 'value'.
- Mặc định report_type='consolidated' nếu câu hỏi không nói "công ty mẹ"/"riêng".
- Chỉ trả về DUY NHẤT một câu Cypher ĐỌC (MATCH ... RETURN ...), không giải thích, không markdown.

Câu hỏi: {question}
Cypher:"""

# Gỡ filter 'value:<số>' thừa mà LLM hay bịa trong property map (vd {metric:'x', value:1}).
_RE_BAD_VALUE = re.compile(r"\s*,?\s*value\s*:\s*[\d.]+")


def call_ollama(prompt: str, model: str = config.LLM_MODEL) -> str:
    import requests
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False,
                            "options": {"temperature": 0}},
                      timeout=120)
    r.raise_for_status()
    return r.json().get("response", "")


def extract_cypher(text: str) -> str:
    """Lọc câu Cypher từ output LLM (bỏ code fence / lời dẫn)."""
    m = _CODE_FENCE.search(text)
    if m:
        text = m.group(1)
    m = _CYPHER_START.search(text)
    if not m:
        return ""
    cypher = text[m.start():].strip()
    # cắt phần giải thích sau câu (lấy tới dấu ; hoặc dòng trống đầu tiên sau RETURN)
    cypher = cypher.split(";")[0].strip()
    cypher = _RE_BAD_VALUE.sub("", cypher)        # gỡ 'value:<số>' thừa
    cypher = re.sub(r"\{\s*,", "{", re.sub(r",\s*\}", "}", cypher))  # dọn phẩy mồ côi
    return re.sub(r"\s+", " ", cypher)


class GraphRetriever:
    def __init__(self, kuzu_dir: Path | None = None,
                 llm_call: Callable[[str], str] | None = None):
        self.kuzu_dir = Path(kuzu_dir or config.KUZU_DIR)
        self.llm_call = llm_call or call_ollama
        self._conn = None

    def _ensure_conn(self):
        if self._conn is None:
            import kuzu
            db = kuzu.Database(str(self.kuzu_dir), buffer_pool_size=config.KUZU_BUFFER_BYTES)
            self._conn = kuzu.Connection(db)
        return self._conn

    def generate_cypher(self, question: str) -> str:
        out = self.llm_call(_PROMPT.format(schema=config.GRAPH_SCHEMA_HINT, question=question))
        return extract_cypher(out)

    def run_cypher(self, cypher: str) -> dict:
        """Thực thi 1 Cypher (đã có sẵn). Lỗi → rows rỗng."""
        if not cypher:
            return {"cypher": cypher, "rows": [], "columns": [], "error": "empty"}
        if _FORBIDDEN.search(cypher):
            return {"cypher": cypher, "rows": [], "columns": [], "error": "write-query blocked"}
        try:
            conn = self._ensure_conn()
            res = conn.execute(cypher)
            cols = res.get_column_names()
            rows = []
            while res.has_next():
                rows.append(res.get_next())
            return {"cypher": cypher, "rows": rows, "columns": cols}
        except Exception as e:  # Cypher hỏng → không sập pipeline
            return {"cypher": cypher, "rows": [], "columns": [], "error": f"{type(e).__name__}: {e}"}

    def retrieve(self, question: str) -> dict:
        """NL → Cypher → rows. Trả {cypher, rows, columns[, error]}."""
        return self.run_cypher(self.generate_cypher(question))


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    gr = GraphRetriever()
    for q in ["Doanh thu thuần FPT năm 2023 là bao nhiêu?",
              "Công ty ngành Thép nào có tổng tài sản lớn nhất năm 2023?"]:
        out = gr.retrieve(q)
        print(f"\n{q}\n  Cypher: {out['cypher']}")
        print(f"  cols={out.get('columns')} rows={out['rows'][:5]}"
              + (f"  ERR={out['error']}" if out.get('error') else ""))
