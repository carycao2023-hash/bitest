"""第二阶段：技能后处理（趋势异常检测 / TopN+其他）。"""
from chatbi.skills import TOPN, ma3sigma, topn_other


def test_ma3sigma_detects_single_spike():
    rows = [(f"2026-{m:02d}", 100.0) for m in range(1, 12)] + [("2026-12", 5000.0)]
    out, findings = ma3sigma(rows)
    assert len(out) == 12
    assert [a["month"] for a in findings["anomalies"]] == ["2026-12"]
    assert findings["points"] == 12
    assert len(findings["moving_average"]) == 12


def test_ma3sigma_no_anomaly_on_smooth_series():
    rows = [(f"m{i}", 100.0 + i * 2) for i in range(12)]
    _, findings = ma3sigma(rows)
    assert findings["anomalies"] == []


def test_topn_other_merges_tail():
    rows = [(f"v{i}", float(100 - i)) for i in range(25)]
    out, findings = topn_other(rows)
    assert len(out) == TOPN + 1
    assert out[-1][0] == "其他"
    assert out[-1][1] == sum(float(r[1]) for r in rows[TOPN:])
    assert findings["kept"] == TOPN


def test_topn_other_passthrough_small():
    rows = [("a", 1.0), ("b", 2.0)]
    out, findings = topn_other(rows)
    assert out == rows
    assert findings["other"] is None
