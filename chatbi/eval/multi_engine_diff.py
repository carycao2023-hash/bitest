"""多引擎差分（T1.5）：同一 DSL 编译一次，SQLite 与 DuckDB 双跑比对结果集。

运行：python eval/multi_engine_diff.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chatbi.duckdb_engine import DuckDBEngine          # noqa: E402
from chatbi.dsl import GateError, parse_dsl            # noqa: E402
from chatbi.compiler import Compiler                   # noqa: E402
from chatbi.engine import ReadOnlyEngine               # noqa: E402
from chatbi.metamodel import load_domain               # noqa: E402
from chatbi.permissions import PermissionService, Principal  # noqa: E402

TABLES = ["dwd_order_detail", "dwd_promo_detail"]
JULY = ["2026-07-01", "2026-07-31"]

CASES = [
    ("简单聚合", {"metrics": ["sales_amount"],
                 "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]}, "u_hq"),
    ("区域分组", {"metrics": ["sales_amount"], "group_by": ["region"],
                 "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
                 "order_by": [{"field": "sales_amount", "dir": "desc"}]}, "u_hq"),
    ("月度粒度", {"metrics": ["sales_amount"], "group_by": ["pay_date@month"],
                 "filters": [{"dim": "pay_date", "op": "range",
                              "value": ["2026-06-01", "2026-08-25"]}]}, "u_hq"),
    ("同比双期", {"metrics": ["sales_amount"],
                 "calc": [{"template": "yoy", "on": "sales_amount"}],
                 "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]}, "u_hq"),
    ("复合指标", {"metrics": ["gross_margin_rate"],
                 "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]}, "u_fin"),
    ("RLS过滤", {"metrics": ["sales_amount"],
                 "filters": [{"dim": "pay_date", "op": "range", "value": JULY},
                             {"dim": "region", "op": "=", "value": "华东"}]}, "u_east"),
    ("fan-out拒绝", {"metrics": ["sales_amount"], "group_by": ["promo_name"],
                    "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]}, "u_hq"),
]

PRINCIPALS = {
    "u_hq": Principal("u_hq", roles=("hq_analyst",), clearance="internal"),
    "u_fin": Principal("u_fin", roles=("hq_analyst", "finance"), clearance="confidential"),
    "u_east": Principal("u_east", roles=("regional_manager",),
                        attributes={"regions": ("华东",)}, clearance="internal"),
}


def _normalize(rows: list[tuple]) -> list[tuple]:
    return tuple(tuple(round(v, 6) if isinstance(v, float) else v for v in r)
                 for r in rows)


def main() -> int:
    domain = load_domain(ROOT / "semantic" / "sales_domain.yaml")
    sqlite = ReadOnlyEngine(ROOT / "data" / "sales.db")
    duck = DuckDBEngine.from_sqlite(ROOT / "data" / "sales.db", TABLES)
    print(f"[i] DuckDB 装载完成：{duck.scalar('SELECT count(*) FROM dwd_order_detail')} 行")

    compiler = Compiler(domain, PermissionService(domain, query_fn=sqlite.run))
    passed = 0
    for name, dsl_raw, pid in CASES:
        snapshot = compiler.perms.take_snapshot(PRINCIPALS[pid])
        try:
            dsl = parse_dsl(dict(dsl_raw), domain)
            cr = compiler.compile(dsl, snapshot)
        except GateError as e:
            print(f"[GATE] {name}: {e.gate}/{e.code}（两引擎一致拒绝，无需差分）")
            passed += 1
            continue
        r1 = _normalize(sqlite.run(cr.sql, cr.params))
        r2 = _normalize(duck.run(cr.sql, cr.params))
        if r1 == r2:
            print(f"[PASS] {name}: {len(r1)} 行一致")
            passed += 1
        else:
            print(f"[FAIL] {name}: sqlite={len(r1)} 行 vs duckdb={len(r2)} 行")
            print(f"       sqlite 首行: {r1[:1]}  duckdb 首行: {r2[:1]}")
    print(f"\n差分结果：{passed}/{len(CASES)} 通过")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
