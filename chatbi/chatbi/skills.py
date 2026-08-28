"""Skill 契约（方案 §5）：plan（出 DSL）→ execute（编译+执行，编排层统一走闸门）
→ explain（解读，数字仅可取自结果集 ∪ 算法输出，§4.4 后置校验）。

MVP 实现三个技能：指标查询 / 趋势 / 下钻；
不支持意图（归因/对比/预测/开放问答）统一诚实引导，不冒充能力（§6.3）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

from .dialogue import DialogueState, next_drill_dim
from .metamodel import SemanticDomain
from .nlu import NluResult
from .timeparser import parse_time_expr

TOPN = 20          # 下钻 TopN + 其他（§7.2）
MA_WINDOW = 3      # 趋势移动平均窗口
SIGMA_K = 3.0      # 异常判定 3σ
LONG_WINDOW_DAYS = 62   # 超过两个月的窗口自动按月拆分并给合计

UNSUPPORTED_INTENTS = {
    "root_cause": "归因分析暂不支持（P1 规划中）。可以先按维度看指标定位变化范围，例如问“销售额按区域拆一下”。",
    "compare": "跨对象对比暂不支持（P1 规划中），可以分别提问两个对象的数据。",
    "forecast": "预测/目标达成测算暂不支持（P1 规划中），当前可提供历史趋势作为参考。",
    "open_qa": "这个问题暂时超出数据问答范围。可以问我语义层内的经营数据，例如“上个月各区域销售额”。",
    "out_of_scope": "我只负责语义层内的数据问答，写代码/翻译等请求不在服务范围内。",
}


def build_help_reply(domain: SemanticDomain) -> str:
    """帮助类问题（你可以做什么/怎么追问/有什么建议）：基于语义层资产生成能力说明。"""
    published = [m.display_name for m in domain.metrics.values()
                 if m.status == "published"]
    name = published[0] if published else "销售额"
    return ("我可以回答语义层内的经营数据问题："
            f"① 指标查询，如“上个月{name}”；"
            f"② 拆分下钻，如“{name}按区域拆一下”；"
            f"③ 趋势，如“{name}近6个月走势”；"
            "④ 同比，如“本月同比”。"
            "追问技巧：出数后可以继续问“那华南呢？”“按渠道拆”，我会承接上一轮的查询上下文。"
            "归因/对比/预测类问题暂不支持；顶部开关可切换 规则/LLM 解析。")


@dataclass
class SkillPlan:
    skill: str
    dsl_raw: dict
    notes: list[str] = field(default_factory=list)
    post: str | None = None          # 后处理：ma3sigma / topn_other


class BaseSkill:
    name = "base"

    def __init__(self, domain: SemanticDomain):
        self.domain = domain

    # 公共：时间过滤（无显式时间 → 域默认窗口，并记录假设）
    def _time_filter(self, metric_name: str, nlu: NluResult, today: date) -> tuple[dict, str | None]:
        dim = self.domain.metrics[metric_name].default_time_dim or "pay_date"
        if nlu.time_range:
            rng = nlu.time_range
            note = None
        else:
            rng = parse_time_expr("近3个月", today=today,
                                  defaults=self.domain.defaults, glossary=self.domain.glossary)
            note = f"未指定时间范围，按域默认口径取近3个月（{rng.start} ~ {rng.end}）"
        return {"dim": dim, "op": "range", "value": [str(rng.start), str(rng.end)]}, note

    def plan(self, nlu: NluResult, state: DialogueState, today: date) -> SkillPlan:
        raise NotImplementedError


class MetricQuerySkill(BaseSkill):
    name = "metric_query"

    def plan(self, nlu, state, today):
        metrics = list(nlu.metrics)
        if not metrics:
            raise LookupError("未识别到指标，请说出完整指标名")
        if nlu.calc and len(metrics) > 1:
            raise LookupError("暂不支持对多个指标同时做同比，请一次查询一个指标")
        time_f, note = self._time_filter(metrics[0], nlu, today)
        filters = [time_f] + [dict(f) for f in nlu.filters]
        dsl = {"intent": "metric_query", "metrics": metrics, "filters": filters}
        if nlu.calc:
            dsl["calc"] = [{"template": c, "on": metrics[0]} for c in nlu.calc]
        notes = [note] if note else []
        if nlu.group_by:
            dsl["group_by"] = list(nlu.group_by)
            dsl["order_by"] = [{"field": metrics[0], "dir": "desc"}]
            dsl["limit"] = 50
        elif not nlu.calc and self._is_long_window(time_f):
            # 长窗口（如“上半年”）：按月拆分明细；可加指标给出合计
            tdim = self.domain.metrics[metrics[0]].default_time_dim or "pay_date"
            dsl["group_by"] = [f"{tdim}@month"]
            dsl["order_by"] = [{"field": f"{tdim}_month", "dir": "asc"}]
            dsl["limit"] = 50
            additive = all(not self.domain.metrics[m].non_additive for m in metrics)
            if additive:
                return SkillPlan(skill=self.name, dsl_raw=dsl, notes=notes,
                                 post="period_total")
            notes.append("指标不可加，仅给出按月明细，不提供合计")
        return SkillPlan(skill=self.name, dsl_raw=dsl, notes=notes)

    def _is_long_window(self, time_f: dict) -> bool:
        start, end = time_f["value"]
        span = (date.fromisoformat(str(end)) - date.fromisoformat(str(start))).days + 1
        return span > LONG_WINDOW_DAYS


class TrendSkill(BaseSkill):
    name = "trend"

    def plan(self, nlu, state, today):
        if len(nlu.metrics) > 1:
            raise LookupError("趋势查询暂不支持多个指标，请一次查询一个指标")
        metric = nlu.metrics[0]
        time_f, note = self._time_filter(metric, nlu, today)
        tdim = self.domain.metrics[metric].default_time_dim or "pay_date"
        dsl = {"intent": "metric_query", "metrics": [metric],
               "filters": [time_f] + [dict(f) for f in nlu.filters],
               "group_by": [f"{tdim}@month"],
               "order_by": [{"field": f"{tdim}_month", "dir": "asc"}],
               "limit": 50}
        notes = [note] if note else []
        return SkillPlan(skill=self.name, dsl_raw=dsl, notes=notes, post="ma3sigma")


class DrillDownSkill(BaseSkill):
    name = "drill_down"

    def plan(self, nlu, state, today):
        if not state.last_plan:
            raise LookupError("缺少上一轮查询，无法承接下钻")
        base = state.last_plan
        if nlu.group_by:   # 显式指定目标维度（“按区域拆一下”）优先于层级自动下探
            next_dim = nlu.group_by[0]
            dim_obj = self.domain.dimensions.get(next_dim)
            note = f"承接上一轮查询，按{dim_obj.display_name if dim_obj else next_dim}拆分"
        else:
            next_dim = next_drill_dim(self.domain, base.get("group_by", []))
            if not next_dim:
                raise LookupError("当前维度没有更细层级，可换一个维度下钻")
            note = f"沿层级下钻：{base.get('group_by', ['?'])[-1]} → {next_dim}"
        dsl = {k: v for k, v in base.items() if k in
               ("intent", "metrics", "calc", "filters", "group_by")}
        dsl["group_by"] = [next_dim]
        dsl["order_by"] = [{"field": dsl["metrics"][0], "dir": "desc"}]
        dsl["limit"] = 100
        return SkillPlan(skill=self.name, dsl_raw=dsl, notes=[note], post="topn_other")


SKILLS: dict[str, type[BaseSkill]] = {
    "metric_query": MetricQuerySkill,
    "trend": TrendSkill,
    "drill_down": DrillDownSkill,
}


class MemberListSkill(BaseSkill):
    name = "dim_list"

    def plan(self, nlu, state, today):
        """维度成员列举：锚点指标只为满足 DSL 门控，回复仅使用维度列。"""
        if not nlu.group_by:
            raise LookupError("未识别到您想列举哪个维度，请说出维度名（如 城市/品类）")
        anchor = nlu.metrics[0] if nlu.metrics else self._anchor_metric()
        time_f, note = self._time_filter(anchor, nlu, today)
        dsl = {"intent": "metric_query", "metrics": [anchor],
               "filters": [time_f] + [dict(f) for f in nlu.filters],
               "group_by": [nlu.group_by[0]],
               "order_by": [{"field": nlu.group_by[0], "dir": "asc"}],
               "limit": 100}
        return SkillPlan(skill=self.name, dsl_raw=dsl,
                         notes=[note] if note else [], post="member_list")

    def _anchor_metric(self) -> str:
        for name in ("order_cnt", "sales_amount"):
            metric = self.domain.metrics.get(name)
            if metric and metric.status == "published":
                return name
        return next(m.name for m in self.domain.metrics.values()
                    if m.status == "published" and m.type == "atomic")


SKILLS["dim_list"] = MemberListSkill


# ============ 后处理（算法输出同样进入解读来源集，§4.4） ============

def ma3sigma(rows: list[tuple]) -> tuple[list[tuple], dict]:
    """趋势后处理：移动平均 + 3σ 异常点标记（纯 Python）。

    移动平均取当前点之前的 MA_WINDOW 期（不含当前点），σ 取残差序列标准差，
    保证孤立尖峰不会被自身稀释（尖峰残差 ≈ d，σ ≈ d/√n，n≥9 时可被 3σ 捕获）。
    """
    values = [float(r[1]) for r in rows]
    n = len(values)
    findings: dict = {"points": n}
    if n == 0:
        return rows, findings
    mas: list[float] = []
    residuals: list[float] = []
    for i, v in enumerate(values):
        window = values[max(0, i - MA_WINDOW):i]
        ma = sum(window) / len(window) if window else v
        mas.append(round(ma, 2))
        residuals.append(v - ma)
    sigma = math.sqrt(sum(r * r for r in residuals) / n)
    anomalies = []
    for i, v in enumerate(values):
        if sigma > 0 and abs(residuals[i]) > SIGMA_K * sigma:
            anomalies.append({"month": rows[i][0], "value": v, "ma": mas[i]})
    findings.update({"mean": round(sum(values) / n, 2), "sigma": round(sigma, 2),
                     "moving_average": mas, "anomalies": anomalies,
                     "first": rows[0], "last": rows[-1]})
    return rows, findings


def topn_other(rows: list[tuple], n: int = TOPN) -> tuple[list[tuple], dict]:
    """下钻后处理：TopN 保留，其余合并为“其他”（保证占比可加）。"""
    if len(rows) <= n:
        return rows, {"kept": len(rows), "other": None}
    kept, rest = rows[:n], rows[n:]
    other_val = sum(float(r[1]) for r in rest)
    other_row = ("其他", round(other_val, 2)) + tuple(None for _ in rows[0][2:])
    return kept + [other_row], {"kept": n, "other": other_row}


def member_list(rows: list[tuple]) -> tuple[list[tuple], dict]:
    """成员列举后处理：收集首列维度值；计数进入 findings 供解读引用。"""
    values = [r[0] for r in rows if r[0] is not None]
    return rows, {"member_values": values, "member_count": len(values)}


def period_total(rows: list[tuple]) -> tuple[list[tuple], dict]:
    """长窗口按月拆分：合计 = 各月数值之和（仅用于可加指标）。"""
    vals = [float(r[-1]) for r in rows if r[-1] is not None]
    return rows, {"period_total": round(sum(vals), 6), "months": len(rows)}


POST_PROCESSORS = {"ma3sigma": ma3sigma, "topn_other": topn_other,
                   "member_list": member_list, "period_total": period_total}
