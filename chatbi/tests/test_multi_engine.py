"""T1.5 多引擎差分回归：SQLite 与 DuckDB 结果集一致（duckdb 未安装则跳过）。"""
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import sys  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chatbi.compiler import Compiler            # noqa: E402
from chatbi.dsl import parse_dsl                # noqa: E402
from chatbi.duckdb_engine import DuckDBEngine   # noqa: E402
from chatbi.permissions import PermissionService, Principal  # noqa: E402

TABLES = ["dwd_order_detail", "dwd_promo_detail"]
JULY = ["2026-07-01", "2026-07-31"]

DSL_CASES = [
    {"metrics": ["sales_amount"],
     "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]},
    {"metrics": ["sales_amount"], "group_by": ["region"],
     "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
     "order_by": [{"field": "sales_amount", "dir": "desc"}]},
    {"metrics": ["sales_amount"], "group_by": ["pay_date@month"],
     "filters": [{"dim": "pay_date", "op": "range", "value": ["2026-06-01", "2026-08-25"]}]},
    {"metrics": ["sales_amount"], "calc": [{"template": "yoy", "on": "sales_amount"}],
     "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]},
    {"metrics": ["gross_margin_rate"],
     "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]},
]


@pytest.fixture(scope="module")
def duck():
    return DuckDBEngine.from_sqlite(ROOT / "data" / "sales.db", TABLES)


@pytest.fixture(scope="module")
def compiler(domain, engine):
    return Compiler(domain, PermissionService(domain, query_fn=engine.run))


def _norm(rows):
    return tuple(tuple(round(v, 6) if isinstance(v, float) else v for v in r)
                 for r in rows)


@pytest.mark.parametrize("dsl_raw", DSL_CASES, ids=["agg", "group", "month", "yoy", "composite"])
def test_sqlite_duckdb_same_result(domain, engine, duck, compiler, dsl_raw):
    snapshot = compiler.perms.take_snapshot(
        Principal("u_fin", roles=("hq_analyst", "finance"), clearance="confidential"))
    cr = compiler.compile(parse_dsl(dict(dsl_raw), domain), snapshot)
    assert _norm(engine.run(cr.sql, cr.params)) == _norm(duck.run(cr.sql, cr.params))
