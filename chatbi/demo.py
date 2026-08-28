"""端到端演示：语义层 → 闸门 → 编译 → 只读执行 → 溯源卡片。

运行：python demo.py（先生成数据：python data/gen_synthetic.py）
P0 阶段 LLM 链路未接入，DSL 直接给定（生产中由 LLM function calling 产出）。
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from chatbi.compiler import ClarificationNeeded, Compiler
from chatbi.dsl import GateError, parse_dsl
from chatbi.engine import ReadOnlyEngine
from chatbi.metamodel import load_domain
from chatbi.permissions import PermissionDenied, PermissionService, Principal
from chatbi.timeparser import parse_time_expr

ROOT = Path(__file__).resolve().parent
TODAY = date(2026, 8, 25)


def ask(title: str, dsl_raw: dict, snapshot, compiler: Compiler, engine: ReadOnlyEngine) -> None:
    print(f"\n=== {title} ===")
    try:
        # 时间表达式确定性解析（第二轮 #4）：此处演示"上个月"
        dsl = parse_dsl(dsl_raw, compiler.domain)
        result = compiler.compile(dsl, snapshot)
        rows = engine.run(result.sql, result.params)
        print(f"SQL: {result.sql}")
        print(f"参数: {result.params}")
        for row in rows[:8]:
            print("  ", row)
        card = result.lineage
        print(f"[溯源] 语义层版本={card['semantic_version']} 模型={card['model']} "
              f"指标={[(m['name'], 'v' + str(m['version']), m['sensitivity']) for m in card['metrics']]} "
              f"权限指纹={card['rls_fingerprint']}")
        for note in result.notes:
            print(f"[注] {note}")
    except ClarificationNeeded as e:
        print(f"[澄清] {e}")
    except (GateError, PermissionDenied) as e:
        print(f"[拒绝] {e}")


def main() -> None:
    domain = load_domain(ROOT / "semantic" / "sales_domain.yaml")
    engine = ReadOnlyEngine(ROOT / "data" / "sales.db")
    perms = PermissionService(domain, query_fn=engine.run)
    compiler = Compiler(domain, perms)

    hq = perms.take_snapshot(Principal("u_hq", roles=("hq_analyst",), clearance="internal"))
    finance = perms.take_snapshot(Principal("u_fin", roles=("hq_analyst", "finance"), clearance="confidential"))
    east = perms.take_snapshot(Principal("u_east", roles=("regional_manager",),
                                         attributes={"regions": ("华东",)}, clearance="internal"))

    tr = parse_time_expr("上个月", today=TODAY, defaults=domain.defaults)
    print(f"时间解析：{tr.assumption}")
    july = [tr.start_iso, tr.end_iso]

    ask("Q1 总部分析师：上个月华东销售额", {
        "intent": "metric_query", "metrics": ["sales_amount"],
        "filters": [{"dim": "region", "op": "=", "value": "华东"},
                    {"dim": "pay_date", "op": "range", "value": july}],
        "assumptions": [tr.assumption, "用户未指定渠道，默认全渠道"],
    }, hq, compiler, engine)

    ask("Q2 总部分析师：上个月销售额按品类拆解", {
        "metrics": ["sales_amount"], "group_by": ["category"],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
        "order_by": [{"field": "sales_amount", "dir": "desc"}],
    }, hq, compiler, engine)

    ask("Q3 华东经理：上个月销售额按区域分组（应只见华东）", {
        "metrics": ["sales_amount"], "group_by": ["region"],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
    }, east, compiler, engine)

    ask("Q4 华东经理：查询华南销售额（越权值，应统一话术拒绝）", {
        "metrics": ["sales_amount"],
        "filters": [{"dim": "region", "op": "=", "value": "华南"},
                    {"dim": "pay_date", "op": "range", "value": july}],
    }, east, compiler, engine)

    ask("Q5 总部分析师：毛利率按品类（复合指标，需 finance 权限）", {
        "metrics": ["gross_margin_rate"], "group_by": ["category"],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
    }, finance, compiler, engine)

    ask("Q5b 总部分析师（无 confidential 权限）：毛利率（应被资产权限拒绝）", {
        "metrics": ["gross_margin_rate"],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
    }, hq, compiler, engine)

    ask("Q6 总部分析师：上个月销售额同比", {
        "metrics": ["sales_amount"], "calc": [{"template": "yoy", "on": "sales_amount"}],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
    }, hq, compiler, engine)

    ask("Q7 总部分析师：按促销活动看销售额（N:M fan-out，应拒绝）", {
        "metrics": ["sales_amount"], "group_by": ["promo_name"],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
    }, hq, compiler, engine)

    ask("Q8 总部分析师：活跃客户数（去重指标回明细重算）", {
        "metrics": ["active_customer_cnt"],
        "filters": [{"dim": "pay_date", "op": "range", "value": july}],
    }, hq, compiler, engine)


if __name__ == "__main__":
    main()
