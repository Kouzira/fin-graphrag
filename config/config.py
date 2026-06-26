# config/config.py — Cấu hình tập trung cho Fin-GraphRAG
#
# Theo config/SPEC.md: chỉ khai báo HẰNG SỐ, KHÔNG chứa logic.
# Mọi module import tham số từ đây, không hard-code path/model.
#
# Hai ràng buộc cứng (PROJECT_SPEC NT-2 / MEMORY_BUDGET) được phản ánh ở đây:
#   - EMBED_DEVICE_QUERY = "cpu"  (online query embedding KHÔNG được dùng cuda)
#   - KUZU_BUFFER_BYTES  = 512MB  (giới hạn RAM cho Kùzu)

import os
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────
# Đường dẫn — tuyệt đối, suy ra từ vị trí file này (root = cha của config/)
# ──────────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FAISS_DIR: Path = PROJECT_ROOT / "store" / "faiss"
KUZU_DIR: Path = PROJECT_ROOT / "store" / "kuzu_db"

# Artifact cụ thể (theo store/README.md)
FAISS_INDEX_PATH: Path = FAISS_DIR / "index.faiss"
FAISS_RECORDS_PATH: Path = FAISS_DIR / "records.pkl"

# Artifact processed (theo data/processed/SCHEMA.md)
CHUNKS_PATH: Path = PROCESSED_DIR / "chunks.jsonl"
METRICS_PATH: Path = PROCESSED_DIR / "metrics.jsonl"
ENTITIES_PATH: Path = PROCESSED_DIR / "entities.jsonl"

# ──────────────────────────────────────────────────────────────────────────
# Model — cho phép đổi nhanh khi dev qua biến môi trường
# ──────────────────────────────────────────────────────────────────────────
# "ollama" cho serving local; "gemini" để test logic engine mà không tải GPU.
LLM_BACKEND: str = os.getenv("FIN_LLM_BACKEND", "ollama")  # "ollama" | "gemini"
LLM_MODEL: str = os.getenv("FIN_LLM_MODEL", "qwen2.5:3b-instruct-q4_K_M")

# Backend phụ (offline entity extraction / dev không GPU) — SK-05
GEMINI_MODEL: str = os.getenv("FIN_GEMINI_MODEL", "gemini-1.5-flash")
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")

EMBED_MODEL: str = "BAAI/bge-m3"
EMBED_DIM: int = 1024  # bge-m3 dense dimension
EMBED_DEVICE_BUILD: str = "cuda"  # offline build index (06) — dùng GPU
EMBED_DEVICE_QUERY: str = "cpu"   # online query embed — RÀNG BUỘC NT-2, không đổi

# ──────────────────────────────────────────────────────────────────────────
# Tài nguyên (MEMORY_BUDGET)
# ──────────────────────────────────────────────────────────────────────────
KUZU_BUFFER_BYTES: int = 512 * 1024 * 1024  # 512MB — ràng buộc cứng
LLM_NUM_CTX: int = 8192
MAX_HOPS: int = 3   # giới hạn vòng lặp multi-hop (SK-13)
TOP_K: int = 4

# ──────────────────────────────────────────────────────────────────────────
# Định tuyến LLM theo độ phức tạp câu hỏi (xem src/engine/llm_router.py)
# Câu phức/dài/ghép nhiều thông tin → Gemini API; câu đơn giản → qwen2.5:3b local.
# ──────────────────────────────────────────────────────────────────────────
LLM_ROUTING: str = "auto"        # "auto" (theo router) | "ollama" | "gemini" (ép cứng)
LLM_LOCAL_BACKEND: str = "ollama"  # backend cho câu "nhẹ"
LLM_HEAVY_BACKEND: str = "gemini"  # backend cho câu "nặng"
GEMINI_ESCALATE_SCORE: int = 3   # điểm phức tạp (tầng A) ≥ ngưỡng → dùng heavy
# Tầng B (engine escalate lúc chạy):
GEMINI_SUBQ_THRESHOLD: int = 3   # ≥ N sub-question → heavy
GEMINI_CONTEXT_CHARS: int = 9000  # context vượt ngưỡng (3B không kham) → heavy
ESCALATE_ON_MULTIHOP: bool = True  # đã phải reformulate → heavy cho synthesize

# ──────────────────────────────────────────────────────────────────────────
# Dataset nguồn (HuggingFace) — dùng cho 01_download
# ──────────────────────────────────────────────────────────────────────────
HF_REPO_ID: str = "tinixai/ocr_annual_financials"
HF_REPO_TYPE: str = "dataset"
# Repo đặt text OCR dưới `ocr_results/<TICKER>/...` và PDF gốc (2.53GB) dưới
# `pdf_files/...`. 01_download CHỈ lấy `ocr_results/` rồi flatten bỏ prefix này
# để khớp contract data/raw/<TICKER>/... (xem data/raw/README.md).
HF_OCR_PREFIX: str = "ocr_results"

# ──────────────────────────────────────────────────────────────────────────
# Schema hint cho Text-to-Cypher (retrieval) — PHẢI khớp DDL ở 05_build_graph.
# Một nguồn sự thật: cả 05 lẫn retrieval/graph đều tham chiếu hằng này.
# ──────────────────────────────────────────────────────────────────────────
GRAPH_SCHEMA_HINT: str = """\
Đồ thị Kùzu (Cypher). Node & thuộc tính:
  (:Company {ticker, name})
  (:Industry {name})        (:Auditor {name})        (:Subsidiary {name})
  (:Report {id, ticker, year:INT64, report_type})   report_type ∈ {'consolidated','parent'}
  (:MetricValue {id, metric, value:DOUBLE})          value đơn vị VND
Quan hệ (chiều):
  (Company)-[:HAS_REPORT]->(Report)
  (Report)-[:REPORTS]->(MetricValue)
  (Company)-[:IN_INDUSTRY]->(Industry)
  (Company)-[:AUDITED_BY]->(Auditor)
  (Company)-[:HAS_SUBSIDIARY]->(Subsidiary)
metric ∈ {net_revenue, gross_profit, operating_profit, profit_before_tax, net_profit,
          total_assets, total_liabilities, equity, eps}
Industry.name ví dụ: 'Công nghệ thông tin','Thép','Bán lẻ','Ngân hàng','Hàng tiêu dùng','Bất động sản'
Lưu ý: year là INT64 (vd 2023). Mặc định report_type='consolidated' nếu không nói rõ.
Ví dụ:
  Hỏi: "Doanh thu thuần FPT 2023"
  Cypher: MATCH (c:Company {ticker:'FPT'})-[:HAS_REPORT]->(r:Report {year:2023, report_type:'consolidated'})-[:REPORTS]->(m:MetricValue {metric:'net_revenue'}) RETURN m.value
  Hỏi: "Công ty ngành Thép có tổng tài sản lớn nhất năm 2023"
  Cypher: MATCH (c:Company)-[:IN_INDUSTRY]->(:Industry {name:'Thép'}), (c)-[:HAS_REPORT]->(r:Report {year:2023, report_type:'consolidated'})-[:REPORTS]->(m:MetricValue {metric:'total_assets'}) RETURN c.ticker, m.value ORDER BY m.value DESC LIMIT 1"""

# ──────────────────────────────────────────────────────────────────────────
# Subset mã CK tải về — ≥3 mã/ngành để câu so sánh & lọc ngành có ý nghĩa
# (theo data/raw/README.md). Khóa = ngành chỉ để con người đọc; pipeline chỉ
# dùng danh sách phẳng TICKERS bên dưới.
# ──────────────────────────────────────────────────────────────────────────
TICKERS_BY_INDUSTRY: dict[str, list[str]] = {
    # CMG (CMC) không có trong dataset → thay bằng SGT (Saigontel).
    "Công nghệ thông tin": ["FPT", "SGT", "ELC"],
    "Thép": ["HPG", "HSG", "NKG"],
    "Bán lẻ": ["MWG", "FRT", "DGW"],
    "Ngân hàng": ["VCB", "ACB", "TCB"],
    "Hàng tiêu dùng": ["VNM", "SAB", "MSN"],
    "Bất động sản": ["VIC", "NVL", "KDH"],
}

# Danh sách phẳng — đây là nguồn sự thật cho 01_download.
TICKERS: list[str] = [t for group in TICKERS_BY_INDUSTRY.values() for t in group]
