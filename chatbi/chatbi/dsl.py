"""Query DSL：LLM 的唯一出口（方案 §4.1）+ 闸门 1 Schema 校验（§4.2）。

生产实现中 metrics/group_by 等字段用 JSON Schema 枚举限死为
"本次召回且用户有权的资产 ID"；MVP 在 schema 闸门做全量已发布资产枚举校验，
权限收窄在 permissions 闸门（纵深防御第二道，§4.2 闸门 3）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .metamodel import SemanticDomain

VALID_OPS = {"=", "in", "range"}
VALID_INTENTS = {"metric_query", "trend", "drill_down", "compare", "root_cause",
                 "forecast", "open_qa", "out_of_scope"}


class GateError(Exception):
    """校验闸门错误：gate 标注属于哪道闸门（§4.2 四道闸门）。"""

    def __init__(self, gate: str, code: str, message: str):
        super().__init__(f"[{gate}/{code}] {message}")
        self.gate = gate
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Filter:
    dim: str
    op: str
    value: object  # str / list[str] / [start, end]


@dataclass
class QueryDSL:
    intent: str = "metric_query"
    metrics: list[str] = field(default_factory=list)
    calc: list[dict] = field(default_factory=list)
    group_by: list[str] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)
    order_by: list[dict] = field(default_factory=list)
    limit: int = 50
    confidence: float | None = None      # 模型自报原始分，仅作特征（第二轮 #5）
    assumptions: list[str] = field(default_factory=list)


def parse_dsl(raw: dict, domain: SemanticDomain) -> QueryDSL:
    """闸门 1：Schema 校验——结构、类型、枚举合法性（资产枚举限死）。"""
    if not isinstance(raw, dict):
        raise GateError("schema", "not_object", "DSL 必须是 JSON 对象")

    intent = raw.get("intent", "metric_query")
    if intent not in VALID_INTENTS:
        raise GateError("schema", "bad_intent", f"未知意图: {intent!r}")

    metrics = raw.get("metrics", [])
    if not isinstance(metrics, list) or not metrics:
        raise GateError("schema", "no_metrics", "metrics 不能为空")
    for name in metrics:
        if name not in domain.metrics:
            raise GateError("schema", "unknown_metric", f"指标不存在（疑似编造）: {name!r}")
        if domain.metrics[name].status != "published":
            raise GateError("schema", "unpublished_metric", f"指标未发布: {name!r}")

    calc = raw.get("calc", [])
    for c in calc:
        if not isinstance(c, dict) or c.get("template") not in domain.calc_templates:
            raise GateError("schema", "unknown_calc", f"未知计算模板: {c!r}")
        if c.get("on") not in metrics:
            raise GateError("schema", "calc_on_missing", f"calc 引用的指标不在 metrics 中: {c!r}")

    group_by = raw.get("group_by", [])
    for name in group_by:
        base, _, grain = name.partition("@")
        if base not in domain.dimensions:
            raise GateError("schema", "unknown_dim", f"维度不存在（疑似编造）: {name!r}")
        if grain:
            dim = domain.dimensions[base]
            if dim.type != "time" or grain not in dim.grains:
                raise GateError("schema", "bad_grain", f"时间粒度不合法: {name!r}")

    filters: list[Filter] = []
    for f in raw.get("filters", []):
        if not isinstance(f, dict) or f.get("dim") not in domain.dimensions:
            raise GateError("schema", "bad_filter_dim", f"过滤维度不合法: {f!r}")
        if f.get("op") not in VALID_OPS:
            raise GateError("schema", "bad_filter_op", f"过滤操作符不合法: {f!r}")
        if f.get("value") is None:
            raise GateError("schema", "bad_filter_value", f"过滤值缺失: {f!r}")
        filters.append(Filter(dim=f["dim"], op=f["op"], value=f["value"]))

    order_by = raw.get("order_by", [])
    for o in order_by:
        if not isinstance(o, dict) or o.get("dir") not in {"asc", "desc"}:
            raise GateError("schema", "bad_order", f"order_by 不合法: {o!r}")

    limit = int(raw.get("limit", 50))
    if not 1 <= limit <= 1000:
        raise GateError("schema", "bad_limit", f"limit 超出范围: {limit}")

    return QueryDSL(
        intent=intent, metrics=list(metrics), calc=list(calc), group_by=list(group_by),
        filters=filters, order_by=list(order_by), limit=limit,
        confidence=raw.get("confidence"), assumptions=list(raw.get("assumptions", [])),
    )
