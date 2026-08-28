"""语义层编辑台（T0.7）：upsert 校验 / 版本升级 / 备份 / 失败不落盘。"""
import shutil
from pathlib import Path

import pytest

from chatbi.domain_editor import EditorError, load_raw, save_with_backup, upsert_metric
from chatbi.metamodel import load_domain


@pytest.fixture()
def yaml_copy(scratch):
    src = Path(__file__).resolve().parent.parent / "semantic" / "sales_domain.yaml"
    # 保持 semantic/ 层级，让备份目录落在 scratch 内
    target = scratch / "semantic" / "sales_domain.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    return target


def test_upsert_existing_metric_bumps_version(yaml_copy):
    raw = upsert_metric(yaml_copy, {
        "name": "sales_amount", "display_name": "销售额",
        "expr": "SUM(pay_amount)", "model": "dwd_order_detail",
        "filters": ["order_status = 'paid'", "is_refund = 0"],
        "synonyms": "销售金额,营收,销售收入", "sensitivity": "internal",
        "status": "published", "owner": "growth-team"})
    entry = next(m for m in raw["metrics"] if m["name"] == "sales_amount")
    assert entry["version"] == 2
    assert entry["synonyms"] == ["销售金额", "营收", "销售收入"]
    assert raw["version_tag"].startswith("sl-")
    domain2 = load_domain(yaml_copy)   # 原文件未动
    assert domain2.metrics["sales_amount"].version == 1


def test_upsert_new_metric(yaml_copy):
    raw = upsert_metric(yaml_copy, {
        "name": "refund_amount", "display_name": "退款金额",
        "expr": "SUM(pay_amount)", "model": "dwd_order_detail",
        "filters": ["is_refund = 1"], "sensitivity": "internal"})
    assert any(m["name"] == "refund_amount" for m in raw["metrics"])
    save_with_backup(yaml_copy, raw)
    domain2 = load_domain(yaml_copy)
    assert "refund_amount" in domain2.metrics
    assert domain2.metrics["refund_amount"].version == 1
    assert domain2.version_tag == raw["version_tag"]


def test_invalid_expr_rejected_and_file_untouched(yaml_copy):
    before = yaml_copy.read_text(encoding="utf-8")
    with pytest.raises(EditorError, match="聚合表达式"):
        upsert_metric(yaml_copy, {"name": "bad_m", "display_name": "坏指标",
                                  "expr": "pay_amount + 1", "model": "dwd_order_detail"})
    assert yaml_copy.read_text(encoding="utf-8") == before


def test_invalid_name_and_model_rejected(yaml_copy):
    with pytest.raises(EditorError, match="蛇形命名"):
        upsert_metric(yaml_copy, {"name": "Bad-Name", "display_name": "x",
                                  "expr": "SUM(pay_amount)", "model": "dwd_order_detail"})
    with pytest.raises(EditorError, match="模型不存在"):
        upsert_metric(yaml_copy, {"name": "ok_name", "display_name": "x",
                                  "expr": "SUM(pay_amount)", "model": "no_such_model"})


def test_probe_fn_catches_bad_column(yaml_copy):
    def probe(sql, params=()):
        if "nonexistent_col" in sql:
            raise RuntimeError("no such column: nonexistent_col")
    with pytest.raises(EditorError, match="表达式探测失败"):
        upsert_metric(yaml_copy, {"name": "bad_col", "display_name": "坏列",
                                  "expr": "SUM(nonexistent_col)",
                                  "model": "dwd_order_detail"}, probe_fn=probe)


def test_save_creates_backup_and_stamps_version(yaml_copy):
    raw = load_raw(yaml_copy)
    backup, tag = save_with_backup(yaml_copy, raw)
    assert backup.exists()
    assert tag.startswith("sl-")
    assert load_raw(yaml_copy)["version_tag"] == tag
