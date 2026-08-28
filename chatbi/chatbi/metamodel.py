"""语义层元模型与 YAML 加载器（方案 §3.1/§3.2）。

实现要点：
- Join 声明强制带关系类型（1:1 / N:1 / N:M），供编译器 fan-out 检测（第二轮 #3）。
- 复合指标敏感度 = 依赖指标敏感度的上确界，加载期计算（第二轮 #7）。
- 指标带 non_additive / reaggregation 声明，编译器强制拦截错误汇总（第一轮 #5）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SENSITIVITY_ORDER = {"internal": 0, "confidential": 1}
_METRIC_REF = re.compile(r"\{(\w+)\}")


class SemanticError(Exception):
    """语义层定义错误（建模期）。"""


@dataclass(frozen=True)
class Defaults:
    timezone: str = "Asia/Shanghai"
    calendar: str = "natural"
    week_start: str = "monday"
    default_time_range: str = "last_3_months"
    number_format: str = "#,##0.00"


@dataclass(frozen=True)
class Join:
    target: str
    left: str
    right: str
    relation: str  # 1:1 / N:1 / N:M

    def __post_init__(self) -> None:
        if self.relation not in {"1:1", "N:1", "N:M"}:
            raise SemanticError(f"Join {self.target} 缺少合法关系类型: {self.relation!r}（第二轮 #3）")


@dataclass(frozen=True)
class Model:
    name: str
    display_name: str
    table: str
    primary_key: tuple[str, ...]
    time_column: str | None
    joins: tuple[Join, ...] = ()
    row_count: int = 0


@dataclass(frozen=True)
class Dimension:
    name: str
    display_name: str
    model: str
    column: str
    type: str = "enum"
    synonyms: tuple[str, ...] = ()
    hierarchy: tuple[str, ...] = ()
    level_of: str | None = None
    sample_values: tuple[str, ...] = ()
    value_mapping: dict[str, tuple[str, ...]] = field(default_factory=dict)
    grains: tuple[str, ...] = ()
    attributable: bool = False
    status: str = "published"


@dataclass(frozen=True)
class Metric:
    name: str
    display_name: str
    type: str  # atomic / composite
    model: str
    expr: str
    filters: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    description: str = ""
    llm_hint: str = ""
    unit: str = ""
    format: str = ""
    default_time_dim: str | None = None
    non_additive: bool = False
    reaggregation: str | None = None
    owner: str = ""
    version: int = 1
    status: str = "published"
    certified: bool = False
    sensitivity: str = "internal"
    refs: tuple[str, ...] = ()  # composite 引用的指标名


@dataclass(frozen=True)
class CalcTemplate:
    name: str
    display_name: str
    shift: str  # 如 -1y
    format: str = ""
    synonyms: tuple[str, ...] = ()


@dataclass(frozen=True)
class GlossaryTerm:
    term: str
    resolve_type: str
    value: tuple[str, ...]


@dataclass(frozen=True)
class RlsRule:
    principal: str
    predicate: object  # str（如 "1=1"）或结构化 {column, op, var}


@dataclass(frozen=True)
class RlsPolicy:
    model: str
    rules: tuple[RlsRule, ...]
    default: str = "deny"


@dataclass(frozen=True)
class AssetAcl:
    clearance_levels: tuple[str, ...]
    rules: dict[str, str]  # principal -> clearance
    default_clearance: str


@dataclass
class SemanticDomain:
    name: str
    display_name: str
    defaults: Defaults
    models: dict[str, Model]
    dimensions: dict[str, Dimension]
    metrics: dict[str, Metric]
    calc_templates: dict[str, CalcTemplate]
    glossary: dict[str, GlossaryTerm]
    rls: RlsPolicy | None
    asset_acl: AssetAcl
    version_tag: str = "sl-2026-08"  # 会话钉住用（第二轮 #11）

    def metric_refs(self, metric: Metric) -> list[Metric]:
        return [self.metrics[name] for name in metric.refs]

    def effective_sensitivity(self, metric: Metric) -> str:
        """表达式敏感度 = 依赖列/依赖指标敏感度的上确界（第二轮 #7）。"""
        level = SENSITIVITY_ORDER.get(metric.sensitivity, 0)
        for ref in self.metric_refs(metric):
            level = max(level, SENSITIVITY_ORDER.get(self.effective_sensitivity(ref), 0))
        for name, order in SENSITIVITY_ORDER.items():
            if order == level:
                return name
        return "internal"


def load_domain(path: str | Path) -> SemanticDomain:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    defaults = Defaults(**raw.get("defaults", {}))

    models: dict[str, Model] = {}
    for m in raw.get("models", []):
        pk = m.get("primary_key")
        joins = tuple(
            Join(target=j["target"], left=j["on"]["left"], right=j["on"]["right"], relation=j["relation"])
            for j in m.get("joins", [])
        )
        models[m["name"]] = Model(
            name=m["name"], display_name=m.get("display_name", m["name"]), table=m["table"],
            primary_key=(pk,) if isinstance(pk, str) else tuple(pk),
            time_column=m.get("time_column"), joins=joins,
            row_count=int(m.get("stats", {}).get("row_count", 0)),
        )

    dimensions: dict[str, Dimension] = {}
    for d in raw.get("dimensions", []):
        dimensions[d["name"]] = Dimension(
            name=d["name"], display_name=d.get("display_name", d["name"]), model=d["model"],
            column=d["column"], type=d.get("type", "enum"),
            synonyms=tuple(d.get("synonyms", [])), hierarchy=tuple(d.get("hierarchy", [])),
            level_of=d.get("level_of"), sample_values=tuple(d.get("sample_values", [])),
            value_mapping={k: tuple(v) for k, v in d.get("value_mapping", {}).items()},
            grains=tuple(d.get("grains", [])), attributable=bool(d.get("attributable", False)),
            status=d.get("status", "published"),
        )

    metrics: dict[str, Metric] = {}
    for m in raw.get("metrics", []):
        expr = m["expr"]
        metrics[m["name"]] = Metric(
            name=m["name"], display_name=m.get("display_name", m["name"]), type=m.get("type", "atomic"),
            model=m["model"], expr=expr, filters=tuple(m.get("filters", [])),
            synonyms=tuple(m.get("synonyms", [])), description=m.get("description", ""),
            llm_hint=m.get("llm_hint", ""), unit=m.get("unit", ""), format=m.get("format", ""),
            default_time_dim=m.get("default_time_dim"), non_additive=bool(m.get("non_additive", False)),
            reaggregation=m.get("reaggregation"), owner=m.get("owner", ""),
            version=int(m.get("version", 1)), status=m.get("status", "published"),
            certified=bool(m.get("certified", False)), sensitivity=m.get("sensitivity", "internal"),
            refs=tuple(_METRIC_REF.findall(expr)) if m.get("type") == "composite" else (),
        )

    calc_templates = {
        t["name"]: CalcTemplate(name=t["name"], display_name=t.get("display_name", t["name"]),
                                shift=t["shift"], format=t.get("format", ""),
                                synonyms=tuple(t.get("synonyms", [])))
        for t in raw.get("calc_templates", [])
    }

    glossary = {
        g["term"]: GlossaryTerm(term=g["term"], resolve_type=g["resolve_to"]["type"],
                                value=tuple(g["resolve_to"]["value"]))
        for g in raw.get("glossary", [])
    }

    rls = None
    if raw.get("rls_policies"):
        r = raw["rls_policies"]
        rls = RlsPolicy(model=r["model"],
                        rules=tuple(RlsRule(principal=x["principal"], predicate=x["predicate"]) for x in r["rules"]),
                        default=r.get("default", "deny"))

    acl_raw = raw.get("asset_acl", {})
    asset_acl = AssetAcl(
        clearance_levels=tuple(acl_raw.get("clearance_levels", ["internal"])),
        rules={r["principal"]: r["clearance"] for r in acl_raw.get("rules", [])},
        default_clearance=acl_raw.get("default_clearance", "internal"),
    )

    domain = SemanticDomain(
        name=raw["domain"], display_name=raw.get("display_name", raw["domain"]), defaults=defaults,
        models=models, dimensions=dimensions, metrics=metrics, calc_templates=calc_templates,
        glossary=glossary, rls=rls, asset_acl=asset_acl,
        version_tag=str(raw.get("version_tag", "sl-2026-08")),
    )
    _validate(domain)
    return domain


def _validate(domain: SemanticDomain) -> None:
    """加载期一致性校验。"""
    for dim in domain.dimensions.values():
        if dim.model not in domain.models:
            raise SemanticError(f"维度 {dim.name} 引用的模型不存在: {dim.model}")
    for metric in domain.metrics.values():
        if metric.model not in domain.models:
            raise SemanticError(f"指标 {metric.name} 引用的模型不存在: {metric.model}")
        for ref in metric.refs:
            if ref not in domain.metrics:
                raise SemanticError(f"复合指标 {metric.name} 引用了未定义指标: {ref}")
