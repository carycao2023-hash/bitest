"""DSL→SQL 编译器与四道确定性校验闸门（方案 §4.2/§4.3）。

闸门顺序：schema（dsl.parse_dsl）→ 语义 → 权限 → 成本。
实现要点：
- Join 关系类型 fan-out 检测：经 N:M 关联的维度拒绝编译（第二轮 #3）。
- non_additive 指标禁止被计算模板二次汇总（第一轮 #5）。
- RLS 谓词编译期参数化注入（第二轮 #2）；值校验按可见值域收窄（第三轮 #21）。
- 同比（yoy）模板：双期 CTE + 月末对齐（第二轮 #4）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .dsl import Filter, GateError, QueryDSL
from .metamodel import Metric, SemanticDomain
from .permissions import PermissionService, PermissionSnapshot, PermissionDenied
from .timeparser import _add_months, _month_end, _month_start

MAX_SCAN_ROWS = 2_000_000_000
MAX_GROUP_LIMIT_MULTI_DIM = 100
_AGG_RE = re.compile(r"^(SUM|COUNT|AVG|MAX|MIN)\((.+)\)$", re.IGNORECASE)


class ClarificationNeeded(Exception):
    """需要向用户澄清（值确认等），由编排层转为澄清卡片（§2.2）。"""


@dataclass
class CompileResult:
    sql: str
    params: tuple
    notes: list[str] = field(default_factory=list)
    lineage: dict = field(default_factory=dict)


def _shift_year(d: date, years: int) -> date:
    """时间平移的月末对齐（第二轮 #4）：月末对月末。"""
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 2/29 → 2/28
        return d.replace(year=d.year + years, day=28)


def _shift_range(start: date, end: date, shift: str) -> tuple[date, date]:
    m = re.fullmatch(r"([+-]?\d+)y", shift)
    if not m:
        raise GateError("semantic", "bad_shift", f"不支持的时间平移: {shift!r}")
    years = int(m.group(1))
    ns, ne = _shift_year(start, years), _shift_year(end, years)
    # 月末对月末：原区间以月末结尾则平移后对齐到月末
    if end == _month_end(end):
        ne = _month_end(ne)
    if start.day == 1:
        ns = _month_start(ns)
    return ns, ne


class Compiler:
    def __init__(self, domain: SemanticDomain, perms: PermissionService):
        self.domain = domain
        self.perms = perms

    # ============ 闸门 2：语义校验 ============
    def _semantic_gate(self, dsl: QueryDSL) -> None:
        models = {self.domain.metrics[m].model for m in dsl.metrics}
        if len(models) > 1:
            raise GateError("semantic", "cross_model", f"P0 不支持跨模型查询: {sorted(models)}（转人工，§11 遗留风险 1）")
        fact_model = models.pop()

        for dim_name in dsl.group_by:
            dim = self.domain.dimensions[dim_name.partition("@")[0]]
            self._check_join_safety(fact_model, dim.model, dim_name)
        for f in dsl.filters:
            dim = self.domain.dimensions[f.dim]
            self._check_join_safety(fact_model, dim.model, f.dim)

        for mname in dsl.metrics:
            metric = self.domain.metrics[mname]
            if metric.non_additive and dsl.calc:
                raise GateError("semantic", "non_additive_calc",
                                f"指标 {metric.display_name} 为不可加指标（{metric.reaggregation or 'non_additive'}），"
                                f"禁止参与 {', '.join(c['template'] for c in dsl.calc)} 等二次汇总（第一轮 #5）")

        time_dims = [f for f in dsl.filters if self.domain.dimensions[f.dim].type == "time"]
        if not time_dims:
            raise GateError("semantic", "no_time_filter",
                            "查询未指定时间范围，请收窄时间条件（成本与口径要求）")

    def _check_join_safety(self, fact_model: str, dim_model: str, dim_name: str) -> None:
        """fan-out / chasm trap 检测（第二轮 #3）：经 N:M 关联可达的维度拒绝编译。"""
        if dim_model == fact_model:
            return
        model = self.domain.models[fact_model]
        for join in model.joins:
            if join.target == dim_model:
                if join.relation == "N:M":
                    raise GateError("semantic", "fan_out",
                                    f"维度 {dim_name} 经 N:M 关联（{fact_model}→{dim_model}），"
                                    f"聚合将重复计数（fan-out）。请先在 {dim_model} 侧聚合再关联，或改用其他维度")
                return
        raise GateError("semantic", "join_unreachable", f"维度 {dim_name} 与模型 {fact_model} 不可达")

    # ============ 闸门 3：权限校验 + 值解析 ============
    def _permission_gate(self, dsl: QueryDSL, snapshot: PermissionSnapshot) -> list[Filter]:
        for mname in dsl.metrics:
            self.perms.check_asset(mname, snapshot)

        resolved: list[Filter] = []
        for f in dsl.filters:
            dim = self.domain.dimensions[f.dim]
            if dim.type == "time":
                resolved.append(f)
                continue
            if f.op == "=":
                value = self._resolve_enum_value(dim, str(f.value), snapshot)
                if isinstance(value, list):
                    resolved.append(Filter(dim=f.dim, op="in", value=value))
                else:
                    resolved.append(Filter(dim=f.dim, op="=", value=value))
            elif f.op == "in":
                values = []
                for v in f.value:
                    rv = self._resolve_enum_value(dim, str(v), snapshot)
                    values.extend(rv if isinstance(rv, list) else [rv])
                resolved.append(Filter(dim=f.dim, op="in", value=values))
            else:
                resolved.append(f)
        return resolved

    def _resolve_enum_value(self, dim, value: str, snapshot):
        if value in dim.value_mapping:
            return self.perms.expand_value_mapping(dim, value, snapshot)
        result = self.perms.resolve_filter_value(dim, value, snapshot)
        if isinstance(result, str) and result.startswith("CONFIRM:"):
            candidate = result.split(":", 1)[1]
            raise ClarificationNeeded(f"您说的“{value}”是否指【{candidate}】？")
        return result

    # ============ 闸门 4：成本校验 ============
    def _cost_gate(self, dsl: QueryDSL, model_name: str) -> None:
        model = self.domain.models[model_name]
        if model.row_count > MAX_SCAN_ROWS:
            raise GateError("cost", "scan_too_large",
                            f"该查询将扫描约 {model.row_count} 行，请缩小时间范围或维度（§4.2 闸门 4）")
        if len(dsl.group_by) >= 2 and dsl.limit > MAX_GROUP_LIMIT_MULTI_DIM:
            raise GateError("cost", "high_cardinality",
                            f"多维交叉下钻请收窄至 TopN（≤{MAX_GROUP_LIMIT_MULTI_DIM}）+ 其他")

    # ============ SQL 生成 ============
    def compile(self, dsl: QueryDSL, snapshot: PermissionSnapshot) -> CompileResult:
        self.perms.require_fresh(snapshot)
        self._semantic_gate(dsl)
        filters = self._permission_gate(dsl, snapshot)
        fact_model = self.domain.metrics[dsl.metrics[0]].model
        self._cost_gate(dsl, fact_model)

        if dsl.calc:
            return self._compile_with_calc(dsl, filters, snapshot, fact_model)
        return self._compile_simple(dsl, filters, snapshot, fact_model)

    def _where(self, filters: list[Filter], snapshot: PermissionSnapshot,
               model_name: str) -> tuple[list[str], list]:
        clauses: list[str] = []
        params: list = []
        for f in filters:
            dim = self.domain.dimensions[f.dim]
            col = dim.column
            if dim.type == "time":
                if f.op == "range":
                    start, end = f.value
                    clauses.append(f"{col} BETWEEN ? AND ?")
                    params.extend([str(start), str(end)])
                else:
                    clauses.append(f"{col} = ?")
                    params.append(str(f.value))
            elif f.op == "=":
                clauses.append(f"{col} = ?")
                params.append(f.value)
            elif f.op == "in":
                placeholders = ",".join("?" for _ in f.value)
                clauses.append(f"{col} IN ({placeholders})")
                params.extend(list(f.value))
        rls = self.perms.resolve_rls(model_name, snapshot)
        clauses.append(rls.sql)
        params.extend(rls.params)
        return clauses, params

    def _select_dim_expr(self, dim_name: str) -> tuple[str, str]:
        """返回 (select 表达式, 别名)；支持时间维 @month/@day 粒度。"""
        if "@" in dim_name:
            base, grain = dim_name.split("@", 1)
            dim = self.domain.dimensions[base]
            if grain == "month":
                return f"strftime('%Y-%m', {dim.column})", base + "_month"
            return dim.column, base
        dim = self.domain.dimensions[dim_name]
        return dim.column, dim_name

    def _metric_select(self, metric: Metric, alias: str) -> str:
        m = _AGG_RE.match(metric.expr.strip())
        if metric.type != "atomic" or not m:
            raise GateError("semantic", "bad_expr", f"指标表达式不支持: {metric.expr!r}")
        func, inner = m.group(1).upper(), m.group(2).strip()
        cond = " AND ".join(metric.filters) if metric.filters else None
        distinct = inner.upper().startswith("DISTINCT ")
        col = inner[9:].strip() if distinct else inner
        if func == "COUNT" and not distinct:
            expr = f"SUM(CASE WHEN {cond} THEN 1 ELSE 0 END)" if cond else "COUNT(*)"
        elif func == "COUNT":
            expr = (f"COUNT(DISTINCT CASE WHEN {cond} THEN {col} END)" if cond
                    else f"COUNT(DISTINCT {col})")
        elif func in {"SUM", "MAX", "MIN"}:
            expr = f"{func}(CASE WHEN {cond} THEN {col} END)" if cond else f"{func}({col})"
        else:  # AVG：ELSE NULL 保证分母正确
            expr = f"AVG(CASE WHEN {cond} THEN {col} END)" if cond else f"AVG({col})"
        return f"{expr} AS {alias}"

    def _compile_simple(self, dsl: QueryDSL, filters: list[Filter],
                        snapshot: PermissionSnapshot, model_name: str) -> CompileResult:
        model = self.domain.models[model_name]
        clauses, params = self._where(filters, snapshot, model_name)

        select_parts: list[str] = []
        group_parts: list[str] = []
        for dim_name in dsl.group_by:
            expr, alias = self._select_dim_expr(dim_name)
            select_parts.append(f"{expr} AS {alias}")
            group_parts.append(expr)
        for mname in dsl.metrics:
            metric = self.domain.metrics[mname]
            if metric.type == "composite":
                return self._compile_composite(dsl, filters, snapshot, model_name)
            select_parts.append(self._metric_select(metric, mname))

        sql = f"SELECT {', '.join(select_parts)} FROM {model.table} WHERE {' AND '.join(clauses)}"
        if group_parts:
            sql += f" GROUP BY {', '.join(group_parts)}"
        sql += " " + self._order_by(dsl)
        sql += f" LIMIT {dsl.limit}"
        return self._result(dsl, sql, tuple(params), snapshot, model_name,
                            extra_notes=["单模型直查"])

    def _compile_composite(self, dsl: QueryDSL, filters: list[Filter],
                           snapshot: PermissionSnapshot, model_name: str) -> CompileResult:
        """复合指标：先聚合分子分母（CTE），再按表达式计算（§3.2）。"""
        model = self.domain.models[model_name]
        clauses, params = self._where(filters, snapshot, model_name)
        dim_selects, dim_groups, dim_aliases = [], [], []
        for dim_name in dsl.group_by:
            expr, alias = self._select_dim_expr(dim_name)
            dim_selects.append(f"{expr} AS {alias}")
            dim_groups.append(expr)
            dim_aliases.append(alias)

        needed: list[Metric] = []
        for mname in dsl.metrics:
            metric = self.domain.metrics[mname]
            if metric.type == "atomic" and metric not in needed:
                needed.append(metric)      # 多指标混查：原子指标也要在 base 预聚合
            for ref in self.domain.metric_refs(metric):
                if ref not in needed:
                    needed.append(ref)

        parts = ", ".join(dim_selects + [self._metric_select(m, m.name) for m in needed])
        groups = f" GROUP BY {', '.join(dim_groups)}" if dim_groups else ""
        cte = f"WITH base AS (SELECT {parts} FROM {model.table} WHERE {' AND '.join(clauses)}{groups})"

        outer_parts = [f"{a} AS {a}" for a in dim_aliases]
        for mname in dsl.metrics:
            metric = self.domain.metrics[mname]
            if metric.type == "atomic":    # base 中已预聚合，直接取别名
                outer_parts.append(f"{mname} AS {mname}")
                continue
            expr = metric.expr
            for ref in metric.refs:
                expr = expr.replace("{" + ref + "}", ref)
            expr = re.sub(r"SAFE_DIVIDE\((.+?),(.+?)\)",
                          r"CASE WHEN (\2) IS NULL OR (\2) = 0 THEN NULL ELSE (\1) * 1.0 / (\2) END",
                          expr)
            outer_parts.append(f"{expr} AS {mname}")
        sql = f"{cte} SELECT {', '.join(outer_parts)} FROM base"
        sql += " " + self._order_by(dsl)
        sql += f" LIMIT {dsl.limit}"
        return self._result(dsl, sql, tuple(params), snapshot, model_name,
                            extra_notes=["复合指标：分子分母先汇总再相除（non_additive 保护）"])

    def _compile_with_calc(self, dsl: QueryDSL, filters: list[Filter],
                           snapshot: PermissionSnapshot, model_name: str) -> CompileResult:
        """计算模板（yoy）：双期 CTE 对比（§3.2 calc_template）。"""
        calc = dsl.calc[0]
        template = self.domain.calc_templates[calc["template"]]
        time_filters = [f for f in filters if self.domain.dimensions[f.dim].type == "time"]
        tf = time_filters[0]
        start, end = date.fromisoformat(str(tf.value[0])), date.fromisoformat(str(tf.value[1]))
        p_start, p_end = _shift_range(start, end, template.shift)

        def period_sql(pstart: date, pend: date) -> tuple[str, list]:
            period_filters = [Filter(dim=tf.dim, op="range", value=[pstart.isoformat(), pend.isoformat()])]
            period_filters += [f for f in filters if self.domain.dimensions[f.dim].type != "time"]
            clauses, params = self._where(period_filters, snapshot, model_name)
            dim_selects, dim_groups = [], []
            for dim_name in dsl.group_by:
                expr, alias = self._select_dim_expr(dim_name)
                dim_selects.append(f"{expr} AS {alias}")
                dim_groups.append(expr)
            metric = self.domain.metrics[calc["on"]]
            metric_sql = self._metric_select(metric, "v")
            groups = f" GROUP BY {', '.join(dim_groups)}" if dim_groups else ""
            return f"SELECT {', '.join(dim_selects + [metric_sql])} FROM {self.domain.models[model_name].table} WHERE {' AND '.join(clauses)}{groups}", params

        cur_sql, cur_params = period_sql(start, end)
        prev_sql, prev_params = period_sql(p_start, p_end)
        dim_aliases = [self._select_dim_expr(d)[1] for d in dsl.group_by]
        join_on = " AND ".join(f"cur.{a} = prev.{a}" for a in dim_aliases) or "1=1"
        select_dims = ", ".join(f"cur.{a} AS {a}" for a in dim_aliases)
        prefix = f"{select_dims}, " if dim_aliases else ""
        sql = (f"WITH cur AS ({cur_sql}), prev AS ({prev_sql}) "
               f"SELECT {prefix}cur.v AS current_value, prev.v AS prev_value, "
               f"CASE WHEN prev.v IS NULL OR prev.v = 0 THEN NULL "
               f"ELSE (cur.v - prev.v) * 1.0 / ABS(prev.v) END AS yoy "
               f"FROM cur LEFT JOIN prev ON {join_on}")
        sql += " " + self._order_by(dsl, fallback="yoy DESC")
        sql += f" LIMIT {dsl.limit}"
        notes = [f"同比：对比期 {start}~{end} vs 基期 {p_start}~{p_end}（月末对齐，第二轮 #4）"]
        return self._result(dsl, sql, tuple(cur_params + prev_params), snapshot, model_name,
                            extra_notes=notes)

    def _order_by(self, dsl: QueryDSL, fallback: str | None = None) -> str:
        if not dsl.order_by:
            if fallback:
                return f"ORDER BY {fallback}"
            first = dsl.metrics[0]
            return f"ORDER BY {first} DESC" if not dsl.group_by or True else ""
        parts = []
        for o in dsl.order_by:
            field_name = o["field"]
            if field_name in dsl.metrics:
                parts.append(f"{field_name} {o['dir'].upper()}")
            elif field_name in self.domain.dimensions:
                parts.append(f"{self.domain.dimensions[field_name].column} {o['dir'].upper()}")
            else:
                parts.append(f"{field_name} {o['dir'].upper()}")
        return "ORDER BY " + ", ".join(parts)

    def _result(self, dsl: QueryDSL, sql: str, params: tuple, snapshot: PermissionSnapshot,
                model_name: str, extra_notes: list[str]) -> CompileResult:
        lineage = {
            "semantic_version": self.domain.version_tag,       # 溯源卡片（§5）
            "domain": self.domain.name,
            "model": model_name,
            "metrics": [
                {"name": m, "version": self.domain.metrics[m].version,
                 "sensitivity": self.domain.effective_sensitivity(self.domain.metrics[m])}
                for m in dsl.metrics
            ],
            "rls_fingerprint": snapshot.fingerprint,           # 权限指纹（第一轮 #6）
            "sql": sql,                                        # 开发阶段透明：人工核对查询正确性
            "params": [str(p) for p in params],
            "assumptions": list(dsl.assumptions),
        }
        notes = [f"RLS 已注入（快照 {snapshot.fingerprint}）"] + extra_notes
        return CompileResult(sql=sql, params=params, notes=notes, lineage=lineage)
