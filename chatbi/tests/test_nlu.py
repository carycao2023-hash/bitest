"""第二阶段：NLU 规则快筛与槽位抽取。"""
from datetime import date

from chatbi.nlu import RuleNlu

TODAY = date(2026, 8, 25)


def test_metric_slot_and_time(domain):
    nlu = RuleNlu(domain)
    r = nlu.parse("上个月销售额", TODAY)
    assert r.metrics == ["sales_amount"]
    assert r.time_range is not None
    assert (str(r.time_range.start), str(r.time_range.end)) == ("2026-07-01", "2026-07-31")


def test_intent_classification(domain):
    nlu = RuleNlu(domain)
    assert nlu.classify_intent("为什么销售额跌了")[0] == "root_cause"
    assert nlu.classify_intent("华东和华北哪个好")[0] == "compare"
    assert nlu.classify_intent("下个月能完成目标吗")[0] == "forecast"
    assert nlu.classify_intent("GMV是什么口径")[0] == "open_qa"
    assert nlu.classify_intent("帮我写个周报")[0] == "out_of_scope"
    assert nlu.classify_intent("销售额近半年走势")[0] == "trend"


def test_help_intent_classification(domain):
    """帮助类问题（能力/追问方式/建议）→ help 意图。"""
    nlu = RuleNlu(domain)
    for text in ("你可以做什么？", "你能回答什么问题？", "我还可以怎么追问？", "你有什么建议？",
                 "我可以问哪些范围的问题？", "你们都支持什么问题？"):
        assert nlu.classify_intent(text)[0] == "help"


def test_multi_metric_extraction(domain):
    """多指标按提问顺序抽取；单均价命中复合指标 aov。"""
    nlu = RuleNlu(domain)
    r = nlu.parse("华北上个月的订单量、销售额及单均价", TODAY)
    assert r.metrics == ["order_cnt", "sales_amount", "aov"]
    assert {"dim": "region", "op": "=", "value": "华北"} in r.filters


def test_detail_keyword_drills_to_leaf_dim(domain):
    """“明细”→ 沿过滤维度层级链下探到最末级（区域→城市）。"""
    nlu = RuleNlu(domain)
    r = nlu.parse("华东销售额明细", TODAY)
    assert r.metrics == ["sales_amount"]
    assert {"dim": "region", "op": "=", "value": "华东"} in r.filters
    assert r.group_by == ["city"]


def test_dim_list_intent_and_target_dim(domain):
    """成员列举问句 → dim_list 意图，目标维度进 group_by。"""
    nlu = RuleNlu(domain)
    r = nlu.parse("华东含哪些城市？", TODAY)
    assert r.intent == "dim_list"
    assert r.group_by == ["city"]
    assert {"dim": "region", "op": "=", "value": "华东"} in r.filters


def test_bare_month_time(domain):
    nlu = RuleNlu(domain)
    r = nlu.parse("7月销售额", TODAY)
    assert (str(r.time_range.start), str(r.time_range.end)) == ("2026-07-01", "2026-07-31")
    # 未来月份 → 回退上一年（确定性约定）
    r = nlu.parse("12月销售额", TODAY)
    assert r.time_range.start.year == 2025 and r.time_range.start.month == 12


def test_half_year_time_range(domain):
    """上/下半年 → 当年整半年区间（非滚动近六个月）。"""
    nlu = RuleNlu(domain)
    r = nlu.parse("上半年销售额", TODAY)
    assert r.metrics == ["sales_amount"]
    assert (str(r.time_range.start), str(r.time_range.end)) == ("2026-01-01", "2026-06-30")
    r = nlu.parse("下半年订单量", TODAY)
    assert (str(r.time_range.start), str(r.time_range.end)) == ("2026-07-01", "2026-12-31")


def test_confidence_ordering(domain):
    nlu = RuleNlu(domain)
    clear = nlu.parse("上个月销售额", TODAY)
    vague = nlu.parse("那个啥数据", TODAY)
    assert clear.raw_confidence >= 0.6
    assert vague.raw_confidence < 0.6


def test_clarification_candidates_from_assets(domain):
    nlu = RuleNlu(domain)
    candidates = nlu.metric_clarification_candidates("销售")
    display_names = {m.display_name for m in domain.metrics.values()}
    assert candidates
    for c in candidates:
        surface = c.split("（")[0]
        assert surface in display_names
