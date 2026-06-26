"""05_build_graph — Nạp metrics.jsonl + entities.jsonl vào Kùzu (Knowledge Graph).

Theo src/05_build_graph/SPEC.md (SK-06 schema, SK-07 population).

Schema (PHẢI khớp SCHEMA_HINT của retrieval/ cho Text-to-Cypher):
  NODE Company(ticker PK, name), Industry(name PK), Auditor(name PK),
       Subsidiary(name PK), Report(id PK, ticker, year INT64, report_type),
       MetricValue(id PK, metric, value DOUBLE)
  REL  (Company)-[:HAS_REPORT]->(Report), (Report)-[:REPORTS]->(MetricValue),
       (Company)-[:IN_INDUSTRY]->(Industry), (Company)-[:AUDITED_BY]->(Auditor),
       (Company)-[:HAS_SUBSIDIARY]->(Subsidiary)

Quy ước id: Report = '<ticker>_<year>_<report_type>'; MetricValue = '<report_id>_<metric>'.
Idempotent: CREATE TABLE IF NOT EXISTS + MERGE → chạy lại không nhân đôi node/rel.
buffer_pool_size = config.KUZU_BUFFER_BYTES (512MB, ràng buộc cứng).

Chạy (bằng venv D:):
    D:\\fin-graphrag\\.venv\\Scripts\\python.exe src/05_build_graph/build.py
    ... --rebuild     # xoá store/kuzu_db cũ rồi dựng lại từ đầu
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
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

# Schema hint dùng chung với retrieval/ (Text-to-Cypher). Giữ ĐỒNG BỘ với DDL dưới.
SCHEMA_HINT = """\
NODE Company(ticker, name) | Industry(name) | Auditor(name) | Subsidiary(name)
NODE Report(id, ticker, year, report_type) | MetricValue(id, metric, value)
REL (Company)-[:HAS_REPORT]->(Report) | (Report)-[:REPORTS]->(MetricValue)
REL (Company)-[:IN_INDUSTRY]->(Industry) | (Company)-[:AUDITED_BY]->(Auditor)
REL (Company)-[:HAS_SUBSIDIARY]->(Subsidiary)
metric ∈ {net_revenue,gross_profit,operating_profit,profit_before_tax,net_profit,
          total_assets,total_liabilities,equity,eps}; value FLOAT (VND); year INT64"""

_DDL = [
    "CREATE NODE TABLE IF NOT EXISTS Company(ticker STRING, name STRING, PRIMARY KEY(ticker))",
    "CREATE NODE TABLE IF NOT EXISTS Industry(name STRING, PRIMARY KEY(name))",
    "CREATE NODE TABLE IF NOT EXISTS Auditor(name STRING, PRIMARY KEY(name))",
    "CREATE NODE TABLE IF NOT EXISTS Subsidiary(name STRING, PRIMARY KEY(name))",
    "CREATE NODE TABLE IF NOT EXISTS Report(id STRING, ticker STRING, year INT64, "
    "report_type STRING, PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS MetricValue(id STRING, metric STRING, value DOUBLE, "
    "PRIMARY KEY(id))",
    "CREATE REL TABLE IF NOT EXISTS HAS_REPORT(FROM Company TO Report)",
    "CREATE REL TABLE IF NOT EXISTS REPORTS(FROM Report TO MetricValue)",
    "CREATE REL TABLE IF NOT EXISTS IN_INDUSTRY(FROM Company TO Industry)",
    "CREATE REL TABLE IF NOT EXISTS AUDITED_BY(FROM Company TO Auditor)",
    "CREATE REL TABLE IF NOT EXISTS HAS_SUBSIDIARY(FROM Company TO Subsidiary)",
]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def report_id(r: dict) -> str:
    return f"{r['ticker']}_{r['year']}_{r['report_type']}"


def collect(metrics: list[dict], entities: list[dict]) -> dict:
    """Gom node/rel DUY NHẤT (đã dedup) để giảm số câu MERGE."""
    companies: dict[str, str] = {}          # ticker -> name
    industries: set[str] = set()
    auditors: set[str] = set()
    subsidiaries: set[str] = set()
    reports: dict[str, tuple] = {}          # id -> (ticker, year_int, rtype)
    metricvalues: dict[str, tuple] = {}     # id -> (metric, value)
    rel_report: set[tuple] = set()          # (ticker, report_id)
    rel_metric: set[tuple] = set()          # (report_id, mv_id)
    rel_industry: set[tuple] = set()
    rel_auditor: set[tuple] = set()
    rel_sub: set[tuple] = set()

    for r in metrics + entities:
        companies.setdefault(r["ticker"], r["ticker"])  # name=ticker (chưa trích tên đầy đủ)
        rid = report_id(r)
        reports[rid] = (r["ticker"], int(r["year"]), r["report_type"])
        rel_report.add((r["ticker"], rid))

    for m in metrics:
        rid = report_id(m)
        mvid = f"{rid}_{m['metric']}"
        metricvalues[mvid] = (m["metric"], float(m["value"]))
        rel_metric.add((rid, mvid))

    for e in entities:
        t = e["ticker"]
        if e.get("industry"):
            industries.add(e["industry"]); rel_industry.add((t, e["industry"]))
        if e.get("auditor"):
            auditors.add(e["auditor"]); rel_auditor.add((t, e["auditor"]))
        for s in e.get("subsidiaries") or []:
            subsidiaries.add(s); rel_sub.add((t, s))

    return dict(companies=companies, industries=industries, auditors=auditors,
                subsidiaries=subsidiaries, reports=reports, metricvalues=metricvalues,
                rel_report=rel_report, rel_metric=rel_metric, rel_industry=rel_industry,
                rel_auditor=rel_auditor, rel_sub=rel_sub)


def populate(conn, g: dict) -> None:
    ex = conn.execute
    for t, name in g["companies"].items():
        ex("MERGE (c:Company {ticker:$t}) SET c.name=$n", {"t": t, "n": name})
    for name in g["industries"]:
        ex("MERGE (:Industry {name:$n})", {"n": name})
    for name in g["auditors"]:
        ex("MERGE (:Auditor {name:$n})", {"n": name})
    for name in g["subsidiaries"]:
        ex("MERGE (:Subsidiary {name:$n})", {"n": name})
    for rid, (t, y, rt) in g["reports"].items():
        ex("MERGE (r:Report {id:$id}) SET r.ticker=$t, r.year=$y, r.report_type=$rt",
           {"id": rid, "t": t, "y": y, "rt": rt})
    for mvid, (metric, value) in g["metricvalues"].items():
        ex("MERGE (m:MetricValue {id:$id}) SET m.metric=$me, m.value=$v",
           {"id": mvid, "me": metric, "v": value})
    # Rel (node đã tồn tại)
    for t, rid in g["rel_report"]:
        ex("MATCH (c:Company {ticker:$t}),(r:Report {id:$rid}) MERGE (c)-[:HAS_REPORT]->(r)",
           {"t": t, "rid": rid})
    for rid, mvid in g["rel_metric"]:
        ex("MATCH (r:Report {id:$rid}),(m:MetricValue {id:$mid}) MERGE (r)-[:REPORTS]->(m)",
           {"rid": rid, "mid": mvid})
    for t, ind in g["rel_industry"]:
        ex("MATCH (c:Company {ticker:$t}),(i:Industry {name:$n}) MERGE (c)-[:IN_INDUSTRY]->(i)",
           {"t": t, "n": ind})
    for t, aud in g["rel_auditor"]:
        ex("MATCH (c:Company {ticker:$t}),(a:Auditor {name:$n}) MERGE (c)-[:AUDITED_BY]->(a)",
           {"t": t, "n": aud})
    for t, sub in g["rel_sub"]:
        ex("MATCH (c:Company {ticker:$t}),(s:Subsidiary {name:$n}) MERGE (c)-[:HAS_SUBSIDIARY]->(s)",
           {"t": t, "n": sub})


def main() -> int:
    p = argparse.ArgumentParser(description="Nạp metrics+entities vào Kùzu KG.")
    p.add_argument("--metrics", default=str(config.METRICS_PATH))
    p.add_argument("--entities", default=str(config.ENTITIES_PATH))
    p.add_argument("--kuzu-dir", default=str(config.KUZU_DIR))
    p.add_argument("--rebuild", action="store_true", help="Xoá DB cũ rồi dựng lại.")
    args = p.parse_args()

    try:
        import kuzu
    except ImportError as e:
        raise SystemExit("Thiếu 'kuzu'. Cài vào venv D:: "
                         r"D:\fin-graphrag\.venv\Scripts\python.exe -m pip install kuzu") from e

    metrics = load_jsonl(Path(args.metrics))
    entities = load_jsonl(Path(args.entities))
    if not metrics:
        print(f" {args.metrics} rỗng — chạy 03 trước?")
        return 1

    kuzu_dir = Path(args.kuzu_dir)
    if args.rebuild and kuzu_dir.exists():
        shutil.rmtree(kuzu_dir, ignore_errors=True)
        print(f" Đã xoá {kuzu_dir} (rebuild).")
    kuzu_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Dựng Knowledge Graph (Kùzu) tại {kuzu_dir}  buffer={config.KUZU_BUFFER_BYTES//1024//1024}MB")
    db = kuzu.Database(str(kuzu_dir), buffer_pool_size=config.KUZU_BUFFER_BYTES)
    conn = kuzu.Connection(db)
    for ddl in _DDL:
        conn.execute(ddl)

    g = collect(metrics, entities)
    populate(conn, g)

    # Thống kê
    def count(label):
        return conn.execute(f"MATCH (n:{label}) RETURN count(n)").get_next()[0]
    print("\nXong. Số node:")
    for lbl in ["Company", "Industry", "Auditor", "Subsidiary", "Report", "MetricValue"]:
        print(f"   {lbl:12s}: {count(lbl)}")
    nrel = sum(g[k].__len__() for k in ("rel_report", "rel_metric", "rel_industry",
                                        "rel_auditor", "rel_sub"))
    print(f"   (REL đã MERGE: {nrel})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
