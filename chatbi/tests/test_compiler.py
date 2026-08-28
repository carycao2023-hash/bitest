"""编译器 golden 测试：以独立 SQL 直接计算的期望值为准（方案 §4.5 思想）。"""
import pytest

from chatbi.compiler import ClarificationNeeded, Compiler
from chatbi.dsl import GateError, parse_dsl

JULY = ["2026-07-01", "2026-07-31"]


@pytest.fixture()
def compiler(domain, perms):
    return Compiler(domain, perms)


def _run(engine, compiler, raw, snapshot):
    dsl = parse_dsl(raw, compiler.domain)
    result = compiler.compile(dsl, snapshot)
    return result, engine.run(result.sql, result.params)


def test_golden_sales_east_july(compiler, engine, hq):
    expected = engine.run(
        "SELECT SUM(pay_amount) FROM dwd_order_detail "
        "WHERE order_status='paid' AND is_refund=0 AND region=? "
        "AND pay_date BETWEEN ? AND ?", ("华东", *JULY))[0][0]
    result, rows = _run(engine, compiler, {
        "intent": "metric_query", "metrics": ["sales_amount"],
        "filters": [{"dim": "region", "op": "=", "value": "华东"},
                    {"dim": "pay_date", "op": "range", "value": JULY}],
    }, hq)
    assert rows[0][0] == pytest.approx(expected)
    assert "1=1" in result.sql  # hq 无行级收窄，但结构完整
    assert result.lineage["semantic_version"]


def test_group_by_category_additive(compiler, engine, hq):
    result, rows = _run(engine, compiler, {
        "metrics": ["sales_amount"], "group_by": ["category"],
        "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
    }, hq)
    total = sum(r[1] for r in rows)
    grand = engine.run(
        "SELECT SUM(pay_amount) FROM dwd_order_detail "
        "WHERE order_status='paid' AND is_refund=0 AND pay_date BETWEEN ? AND ?",
        tuple(JULY))[0][0]
    assert total == pytest.approx(grand)
    assert len(rows) == 3


def test_rls_injected_result_scope(compiler, engine, east, hq):
    raw = {"metrics": ["sales_amount"], "group_by": ["region"],
           "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]}
    _, rows_east = _run(engine, compiler, raw, east)
    assert [r[0] for r in rows_east] == ["华东"]  # 华东经理只见华东
    _, rows_hq = _run(engine, compiler, raw, hq)
    assert len(rows_hq) == 4


def test_active_customer_distinct_from_detail(compiler, engine, hq):
    """去重指标必须回明细重算（第一轮 #5）。"""
    expected = engine.run(
        "SELECT COUNT(DISTINCT customer_id) FROM dwd_order_detail "
        "WHERE order_status='paid' AND is_refund=0 AND pay_date BETWEEN ? AND ?",
        tuple(JULY))[0][0]
    _, rows = _run(engine, compiler, {
        "metrics": ["active_customer_cnt"],
        "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
    }, hq)
    assert rows[0][0] == expected


def test_composite_gross_margin(compiler, engine, finance):
    """复合指标：先汇总分子分母再相除，禁止比率直接平均。"""
    rev, cost = engine.run(
        "SELECT SUM(CASE WHEN order_status='paid' AND is_refund=0 THEN pay_amount END), "
        "SUM(CASE WHEN order_status='paid' AND is_refund=0 THEN cost_amount END) "
        "FROM dwd_order_detail WHERE pay_date BETWEEN ? AND ?", tuple(JULY))[0]
    expected = (rev - cost) / rev
    result, rows = _run(engine, compiler, {
        "metrics": ["gross_margin_rate"],
        "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
    }, finance)
    assert "WITH base AS" in result.sql
    assert rows[0][0] == pytest.approx(expected)


def test_yoy_two_period(compiler, engine, hq):
    result, rows = _run(engine, compiler, {
        "metrics": ["sales_amount"], "calc": [{"template": "yoy", "on": "sales_amount"}],
        "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
    }, hq)
    cur, prev, yoy = rows[0]
    expected_cur = engine.run(
        "SELECT SUM(pay_amount) FROM dwd_order_detail "
        "WHERE order_status='paid' AND is_refund=0 AND pay_date BETWEEN ? AND ?",
        tuple(JULY))[0][0]
    expected_prev = engine.run(
        "SELECT SUM(pay_amount) FROM dwd_order_detail "
        "WHERE order_status='paid' AND is_refund=0 AND pay_date BETWEEN ? AND ?",
        ("2025-07-01", "2025-07-31"))[0][0]
    assert cur == pytest.approx(expected_cur)
    assert prev == pytest.approx(expected_prev)
    assert yoy == pytest.approx((cur - prev) / abs(prev))


def test_fanout_rejected(compiler, hq):
    with pytest.raises(GateError) as e:
        parse = parse_dsl({"metrics": ["sales_amount"], "group_by": ["promo_name"],
                           "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]},
                          compiler.domain)
        compiler.compile(parse, hq)
    assert e.value.code == "fan_out"


def test_non_additive_calc_rejected(compiler, hq):
    with pytest.raises(GateError) as e:
        parse = parse_dsl({"metrics": ["active_customer_cnt"],
                           "calc": [{"template": "yoy", "on": "active_customer_cnt"}],
                           "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]},
                          compiler.domain)
        compiler.compile(parse, hq)
    assert e.value.code == "non_additive_calc"


def test_no_time_filter_rejected(compiler, hq):
    with pytest.raises(GateError) as e:
        parse = parse_dsl({"metrics": ["sales_amount"]}, compiler.domain)
        compiler.compile(parse, hq)
    assert e.value.code == "no_time_filter"


def test_cost_gate_multi_dim_limit(compiler, hq):
    with pytest.raises(GateError) as e:
        parse = parse_dsl({"metrics": ["sales_amount"], "group_by": ["region", "category"],
                           "filters": [{"dim": "pay_date", "op": "range", "value": JULY}],
                           "limit": 500}, compiler.domain)
        compiler.compile(parse, hq)
    assert e.value.code == "high_cardinality"


def test_unknown_metric_rejected_at_schema(compiler, hq):
    with pytest.raises(GateError) as e:
        parse_dsl({"metrics": ["profit_xxx"],
                   "filters": [{"dim": "pay_date", "op": "range", "value": JULY}]},
                  compiler.domain)
    assert e.value.code == "unknown_metric"


def test_value_clarification(compiler, engine, hq):
    with pytest.raises(ClarificationNeeded):
        parse = parse_dsl({"metrics": ["sales_amount"],
                           "filters": [{"dim": "region", "op": "=", "value": "华东区"},
                                       {"dim": "pay_date", "op": "range", "value": JULY}]},
                          compiler.domain)
        compiler.compile(parse, hq)
