"""第二阶段：对话状态（槽位替换 / 下钻承接 / 版本钉住）。"""
from chatbi.dialogue import DialogueState, apply_slot_replacement, next_drill_dim


def _plan():
    return {"metrics": ["sales_amount"],
            "filters": [{"dim": "pay_date", "op": "range", "value": ["2026-07-01", "2026-07-31"]},
                        {"dim": "region", "op": "=", "value": "华东"}],
            "group_by": ["pay_date@month"]}


def test_slot_replacement_keeps_other_slots(domain):
    state = DialogueState(last_plan=_plan())
    plan = apply_slot_replacement(state, "华南", {"华南": ("region", "华南"),
                                                 "华东": ("region", "华东")})
    assert plan is not None
    region_f = [f for f in plan["filters"] if f["dim"] == "region"]
    assert region_f == [{"dim": "region", "op": "=", "value": "华南"}]
    # 时间过滤与分组不受影响
    assert any(f["dim"] == "pay_date" for f in plan["filters"])
    assert plan["group_by"] == ["pay_date@month"]


def test_slot_replacement_unknown_value(domain):
    state = DialogueState(last_plan=_plan())
    assert apply_slot_replacement(state, "不存在的值", {}) is None


def test_next_drill_dim_hierarchy(domain):
    assert next_drill_dim(domain, ["region"]) == "province"
    assert next_drill_dim(domain, ["region", "province"]) == "city"
    assert next_drill_dim(domain, ["region", "province", "city"]) is None
    assert next_drill_dim(domain, []) is None


def test_version_pinning(domain):
    state = DialogueState()
    state.pin_version(domain)
    assert state.pinned_semantic_version == domain.version_tag
    assert not state.version_drift(domain)
    domain.version_tag = "sl-2026-09"
    try:
        assert state.version_drift(domain)
    finally:
        domain.version_tag = "sl-2026-08"
