"""第二阶段：编排层端到端（门控 / 权限 / 承接 / 独立 SQL 交叉验证）。"""
from datetime import date
from pathlib import Path

import pytest

from chatbi.dialogue import DialogueState
from chatbi.orchestrator import Orchestrator
from chatbi.permissions import Principal

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 8, 25)
HQ = Principal("u_hq", roles=("hq_analyst",), clearance="internal")
EAST = Principal("u_east", roles=("regional_manager",),
                 attributes={"regions": ("华东",)}, clearance="internal")


@pytest.fixture(scope="module")
def orch(domain):
    return Orchestrator(domain, ROOT / "data" / "sales.db")


def test_direct_path_cross_checked_by_sql(orch, engine):
    """直通链路结果与独立 SQL 现算一致（期望值不取自被测代码）。"""
    ans = orch.ask("7月销售额按区域拆一下", HQ, DialogueState(), today=TODAY)
    assert ans.ok and ans.gate == "direct"
    expected = engine.run(
        "SELECT region, SUM(pay_amount) FROM dwd_order_detail "
        "WHERE order_status = 'paid' AND is_refund = 0 "
        "AND pay_date BETWEEN '2026-07-01' AND '2026-07-31' "
        "GROUP BY region ORDER BY 2 DESC")
    assert [(r[0], round(float(r[1]), 2)) for r in expected] == ans.table


def test_multi_metric_query_cross_checked(orch, engine):
    """多指标查询（原子+复合混查）：三指标齐全，数值与独立 SQL 一致。"""
    ans = orch.ask("华北上个月的订单量、销售额及单均价", HQ, DialogueState(), today=TODAY)
    assert ans.ok and ans.columns == ["order_cnt", "sales_amount", "aov"]
    row = engine.run(
        "SELECT COUNT(order_id), SUM(pay_amount) FROM dwd_order_detail "
        "WHERE order_status = 'paid' AND is_refund = 0 AND region = '华北' "
        "AND pay_date BETWEEN '2026-07-01' AND '2026-07-31'")[0]
    cnt, amount = int(row[0]), round(float(row[1]), 2)
    assert int(ans.table[0][0]) == cnt
    assert round(float(ans.table[0][1]), 2) == amount
    assert round(float(ans.table[0][2]), 2) == round(amount / cnt, 2)
    assert "订单量" in ans.reply and "销售额" in ans.reply and "单均价" in ans.reply


def test_group_query_shows_window_display_cols_and_sql(orch):
    """分组查询：回复带时间窗口、表头为显示名、溯源含执行 SQL。"""
    ans = orch.ask("销售额按区域拆一下", HQ, DialogueState(), today=TODAY)
    assert ans.ok
    assert ans.columns_display == ["区域", "销售额"]
    assert " ~ " in ans.reply                      # 时间窗口标注
    assert "SELECT" in ans.lineage["sql"].upper()
    assert ans.lineage["params"]


def test_detail_query_drills_to_city(orch):
    """“华东销售额明细”→ 下探到城市级。"""
    ans = orch.ask("华东销售额明细", HQ, DialogueState(), today=TODAY)
    assert ans.ok and ans.columns_display[0] == "城市"
    assert "城市" in ans.reply


def test_dim_list_query(orch):
    """“华东含哪些城市”→ 列出城市清单。"""
    ans = orch.ask("华东含哪些城市？", HQ, DialogueState(), today=TODAY)
    assert ans.ok and ans.intent == "dim_list"
    assert "上海" in ans.reply and "包含" in ans.reply
    assert ans.table and ans.columns_display[0] == "城市"


def test_rls_invisible_value_unified_wording(orch):
    """越权值统一话术，不泄露存在性（第三轮 #21）。"""
    ans = orch.ask("7月华北销售额", EAST, DialogueState(), today=TODAY)
    assert not ans.ok
    assert "在您的权限范围内无匹配值" in ans.reply


def test_asset_acl_denied_for_confidential_metric(orch):
    ans = orch.ask("7月毛利率", HQ, DialogueState(), today=TODAY)
    assert not ans.ok and ans.gate == "denied"
    assert "权限不足" in ans.reply


def test_drill_carryover_region_to_province(orch):
    state = DialogueState()
    orch.ask("7月销售额按区域拆一下", HQ, state, today=TODAY)
    ans = orch.ask("再往下看", HQ, state, today=TODAY)
    assert ans.ok and ans.plan["group_by"] == ["province"]
    assert ans.table  # 有省份明细


def test_long_window_monthly_split_with_total(orch, engine):
    """上半年销售额 → 2026-01-01~06-30，合计 + 按月明细（第五轮 #1）。"""
    ans = orch.ask("上半年销售额", HQ, DialogueState(), today=TODAY)
    assert ans.ok
    assert "2026-01-01 ~ 2026-06-30" in ans.reply and "合计" in ans.reply
    assert ans.columns_display == ["支付日期（月）", "销售额"]
    assert len(ans.table) == 6
    total_sql = ("SELECT SUM(pay_amount) FROM dwd_order_detail "
                 "WHERE order_status = 'paid' AND is_refund = 0 "
                 "AND pay_date BETWEEN '2026-01-01' AND '2026-06-30'")
    assert sum(float(r[1]) for r in ans.table) == pytest.approx(
        float(engine.scalar(total_sql)), abs=0.1)


def test_drill_carryover_explicit_dim_keeps_window(orch):
    """Q1 上半年销售额，Q2 按区域拆 → 同窗口按区域拆分（第五轮 #2）。"""
    state = DialogueState()
    orch.ask("上半年销售额", HQ, state, today=TODAY)
    ans = orch.ask("按区域拆一下", HQ, state, today=TODAY)
    assert ans.ok and ans.plan["group_by"] == ["region"]
    assert ans.columns_display == ["区域", "销售额"]
    assert "2026-01-01 ~ 2026-06-30" in ans.reply
    assert ans.table


def test_carryover_metric_swap(orch):
    """追问只换指标：沿用上一轮窗口（举一反三）。"""
    state = DialogueState()
    orch.ask("7月销售额", HQ, state, today=TODAY)
    ans = orch.ask("那订单量呢？", HQ, state, today=TODAY)
    assert ans.ok and ans.plan["metrics"] == ["order_cnt"]
    assert "订单量" in ans.reply and "2026-07-01 ~ 2026-07-31" in ans.reply


def test_carryover_dim_swap(orch):
    """追问只换拆分维度：沿用指标与窗口（举一反三）。"""
    state = DialogueState()
    orch.ask("7月销售额按区域拆一下", HQ, state, today=TODAY)
    ans = orch.ask("那按渠道呢？", HQ, state, today=TODAY)
    assert ans.ok and ans.plan["group_by"] == ["channel"]
    assert "销售额" in ans.reply and "2026-07-01 ~ 2026-07-31" in ans.reply


def test_first_turn_drill_down_without_metric_clarifies(orch):
    """首轮 drill_down 且无指标（LLM 误判场景）→ 确定性澄清，非“缺少上一轮查询”。"""
    from chatbi.nlu import NluResult

    class _StubNlu:
        def parse(self, text, today, context=""):
            return NluResult(intent="drill_down", raw_confidence=0.9)

        def metric_clarification_candidates(self, text, top_k=4):
            return []

    stubbed = orch.nlu
    orch.nlu = _StubNlu()
    try:
        ans = orch.ask("按区域拆一下", HQ, DialogueState(), today=TODAY)
    finally:
        orch.nlu = stubbed
    assert not ans.ok and ans.gate == "clarify"
    assert "7月销售额" in ans.reply


def test_low_confidence_triggers_clarification(orch):
    state = DialogueState()
    ans = orch.ask("那个啥数据给我看看", HQ, state, today=TODAY)
    assert ans.gate == "clarify" and not ans.ok
    assert "您是指" in ans.reply
    assert state.pending_clarification["candidates"]


def test_empty_period_returns_no_data(orch):
    """未来时间窗（双十一 2026-11）聚合返回单行 NULL → 按无数据处理。"""
    ans = orch.ask("双十一销售额", HQ, DialogueState(), today=TODAY)
    assert not ans.ok
    assert "未查询到匹配数据" in ans.reply


def test_yoy_cross_checked(orch, engine):
    ans = orch.ask("7月销售额同比怎么样", HQ, DialogueState(), today=TODAY)
    assert ans.ok
    cur_sql = ("SELECT SUM(pay_amount) FROM dwd_order_detail "
               "WHERE order_status = 'paid' AND is_refund = 0 AND pay_date BETWEEN ? AND ?")
    cur = float(engine.scalar(cur_sql, ("2026-07-01", "2026-07-31")))
    prev = float(engine.scalar(cur_sql, ("2025-07-01", "2025-07-31")))
    row = ans.table[0]
    assert row[ans.columns.index("current_value")] == pytest.approx(cur)
    assert row[ans.columns.index("prev_value")] == pytest.approx(prev)
