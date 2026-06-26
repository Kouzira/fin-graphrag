# Fin-GraphRAG — Hỏi đáp Báo cáo Tài chính Việt Nam (Graph RAG)

Hệ thống **Graph RAG** trả lời câu hỏi tài chính đa bước trên báo cáo tài chính
doanh nghiệp Việt Nam (dữ liệu OCR `tinixai/ocr_annual_financials`), chạy **hoàn
toàn local trên laptop GTX 1650 4GB VRAM**.

Kết hợp hai kho tri thức song song, điều phối bởi một state machine 5 tầng:
- **Knowledge Graph (Kùzu)** cho câu hỏi ĐỊNH LƯỢNG — số liệu, so sánh chéo công
  ty, lọc theo ngành, multi-hop.
- **Vector search (FAISS + bge-m3)** cho câu hỏi ĐỊNH TÍNH — rủi ro, chính sách
  kế toán, ý kiến kiểm toán.

## Điểm nổi bật

- **Số liệu chính xác tuyệt đối.** Câu định lượng trả lời *deterministic* từ graph
  (templated Cypher) — KHÔNG để LLM 3B tự chép số (model nhỏ từng đọc nhầm 33.054
  thành 32.438). LLM chỉ lo phần văn bản định tính.
- **Local & tiết kiệm.** qwen2.5:3b qua Ollama + embedding bge-m3, vừa 4GB VRAM;
  một bộ **định tuyến theo độ phức tạp** tự đẩy câu khó sang Gemini API khi cần.
- **Pipeline dữ liệu bền với OCR.** Parse số theo Thông tư 200 *và* mẫu biểu ngân
  hàng (TCTD), tự sửa lỗi đơn vị ("triệu đồng"), tên file Windows-cấm, biến thể
  tiêu đề OCR; sanity-check cân đối kế toán **99.7%**; audit dò lỗ hổng; download
  **incremental** (năm mới tự bổ sung).

## Kết quả đánh giá

Benchmark 25 câu hỏi / 5 cấp độ, ground-truth tính thẳng từ số liệu đã trích
(`eval/results.md`). Backend LLM: qwen2.5:3b local.

| Cấp độ | Ví dụ | Naive RAG | Fin-GraphRAG |
|---|---|---|---|
| Single-fact | "Doanh thu thuần FPT 2023?" | 0% | **100%** |
| Multi-year | "Lợi nhuận HPG 2023 so 2022 tăng/giảm?" | 80% | **100%** |
| Cross-company | "FPT vs HPG ai lãi cao hơn 2023?" | 100%* | **100%** |
| Industry-filter | "Ngành Thép, công ty nào tổng tài sản lớn nhất?" | 60% | **100%** |
| Multi-hop | "Ngành nào có DN lãi lớn nhất 2023?" | 20% | **100%** |
| **Tổng** | | **52%** | **100%** |

Khác biệt rõ và bền nhất ở **truy số chính xác (0% vs 100%)** và **multi-hop /
tổng hợp (20% vs 100%)** — nơi vector search về bản chất không tính toán được.
(*Cross-company của naive cao do tên 2 công ty nằm sẵn trong câu hỏi; điểm khác
biệt thật là độ chính xác con số.)

## Kiến trúc

```
OFFLINE (build 1 lần, cache ra store/)
  01_download → 02_parse → 03_extract_metrics ┐
                         → 04_extract_entities ┴→ 05_build_graph  (Kùzu)
                         → 06_build_index (FAISS + bge-m3)

ONLINE  engine.ask(question):
  decompose → retrieve (graph | vector | both) → grade ─┬─(đủ)→ synthesize → self_check
                              ▲                          └─(thiếu, hops<MAX)→ reformulate ┘
```

- **Định lượng** → graph (templated Cypher, không LLM) → số chính xác.
- **Định tính** → vector retrieve → LLM tổng hợp (cấm bịa số ngoài ngữ cảnh).
- **Router** chọn qwen2.5:3b (local) cho câu đơn, Gemini cho câu phức/dài.

## Chạy thử

```bash
# 1. Cài phụ thuộc (GPU: torch cu124; cần Ollama + model qwen2.5:3b)
pip install -r requirements.txt

# 2. Build dữ liệu + graph + index (download → … → audit)
python src/pipeline/run.py

# 3. Hỏi đáp
chat.bat "Doanh thu thuần FPT năm 2023?"
chat.bat "Ngành nào có doanh nghiệp lãi lớn nhất năm 2023?"
```

Subset mặc định: 18 mã / 6 ngành / 2015–2025 (đủ đa dạng để demo so sánh & lọc
ngành; mở rộng bằng cách thêm mã vào `config`). Mỗi module có `SPEC.md` mô tả
contract + tiêu chí nghiệm thu.

## Tech stack

`Kùzu` (graph DB nhúng) · `FAISS` + `BAAI/bge-m3` (vector) · `Ollama` /
`qwen2.5:3b` (LLM local) · `Gemini API` (fallback câu khó) · Python 3.12.

## Cấu trúc repo

```
src/01_download … 06_build_index   pipeline offline (mỗi bước có SPEC.md + .py)
src/retrieval/                     vector + graph (text-to-Cypher) + hybrid
src/engine/                        engine.ask() + llm_router (định tuyến LLM)
src/pipeline/                      run.py (orchestrator) + audit.py (dò lỗ hổng)
src/app/cli.py                     REPL hỏi đáp (chat.bat)
eval/                              benchmark naive vs Graph RAG + results.md
docs/                             ARCHITECTURE, MEMORY_BUDGET, TECH_STACK, ROADMAP
```

Dữ liệu thô, FAISS index và Kùzu DB KHÔNG commit (sinh lại bằng pipeline) — xem
`.gitignore`.

## License dữ liệu

Dataset gốc `tinixai/ocr_annual_financials` theo **CC BY-NC 4.0** (phi thương
mại). Dự án này phục vụ nghiên cứu/portfolio, tuân thủ điều khoản đó.
