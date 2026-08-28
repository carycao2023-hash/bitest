"""规则快筛 + 槽位抽取（方案 §2.2 级联第 1 级）。

生产链路：规则快筛 → LLM function calling（JSON Schema 约束）→ 门控。
MVP 无 LLM 接入，本模块提供确定性的规则实现与置信度启发式；
LLMClassifier 预留接口（接 API 后替换 raw_confidence 来源即可，门控不变）。

注意：此处槽位抽取基于全量样例值（演示用）；生产实现中召回与匹配
必须按用户权限裁剪（§3.4），最终值合法性仍由编译器权限闸门兜底（第三轮 #21）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .metamodel import SemanticDomain
from .timeparser import TimeParseError, TimeRange, parse_time_expr

INTENT_PATTERNS = [
    ("out_of_scope", re.compile(r"写(个)?周报|写代码|写诗|翻译|讲个笑话|订机票|天气")),
    ("help", re.compile(
        r"你可以做什么|你能做什么|你会做什么|你能回答|能回答什么|会回答哪些|能回答哪些"
        r"|可以问什么|可以问哪些|能问什么|能问哪些|可以查哪些|能查什么|能查哪些"
        r"|哪些范围|什么范围|哪些问题|哪类问题|什么类型的问题"
        r"|怎么追问|如何追问|怎么提问|该怎么问|怎么使用|怎么用这个|使用说明|帮助"
        r"|支持哪些|支持什么|都支持"
        r"|你有什么建议|有啥建议|给点建议|给些建议")),
    ("root_cause", re.compile(r"为什么|为啥|原因|归因|啥导致|怎么回事|跌了|涨了")),
    ("compare", re.compile(r"对比|比较|哪个好|差多少")),
    ("trend", re.compile(r"走势|趋势|变化|曲线|波动")),
    ("forecast", re.compile(r"预计|预测|能完成目标吗|下个月会")),
    ("dim_list", re.compile(
        r"含哪些|包含哪些|包括哪些|都有哪些|哪些城市|哪些省份|哪些区域|哪些渠道|哪些品类|哪些品牌")),
    ("open_qa", re.compile(r"什么是|口径|啥意思|怎么用|区别")),
]
DRILL_PATTERN = re.compile(r"按(.+?)(拆|看|分组|细分)|再往下(看)?(.+)?$|^各(.+)$")
REPLACE_PATTERN = re.compile(r"^那(.+?)呢[?？]?$")
_TIME_TOKENS = re.compile(
    r"上上个月|上个月|本月|上半年|下半年|近半年|近\d+个月|近\d+天|近\d+周|本季度|上季度|今年|去年|双十一"
    r"|\d{4}-\d{2}(-\d{2})?([~～.]{1,2}\d{4}-\d{2}(-\d{2})?)?"
    r"|\d{4}年\d{1,2}月|\d{1,2}月")

# 单次查询指标数上限：超出截断，门控回显会列出实际查询的指标供用户纠正
MAX_QUERY_METRICS = 3


@dataclass
class NluResult:
    intent: str
    raw_confidence: float          # 自报原始分，仅特征输入（第二轮 #5）
    metrics: list[str] = field(default_factory=list)
    metric_candidates: list[str] = field(default_factory=list)   # 歧义时候选
    group_by: list[str] = field(default_factory=list)
    filters: list[dict] = field(default_factory=list)            # {dim, op, value}
    time_expr: str | None = None
    time_range: TimeRange | None = None
    calc: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)


def build_value_index(domain: SemanticDomain) -> dict[str, tuple[str, str]]:
    """维度样例值/映射键 → (维度, 值)。规则 NLU 与承接式对话共用，
    避免编排层依赖具体 NLU 实现的私有属性。"""
    index: dict[str, tuple[str, str]] = {}
    for d in domain.dimensions.values():
        if d.type != "enum":
            continue
        for v in d.sample_values:
            index.setdefault(v, (d.name, v))
        for key in d.value_mapping:
            index.setdefault(key, (d.name, key))
    return index


def metric_candidates_from_domain(domain: SemanticDomain, text: str,
                                  top_k: int = 4) -> list[str]:
    """澄清候选：从语义资产集中确定性选取，不由生成式模型自由发挥（第三轮 #24 前置）。"""
    from difflib import SequenceMatcher
    scored = []
    for m in domain.metrics.values():
        if m.status != "published":
            continue
        for surface in (m.display_name, *m.synonyms):
            ratio = SequenceMatcher(None, text, surface).ratio()
            scored.append((ratio, m.name, surface))
    scored.sort(reverse=True)
    seen, out = set(), []
    for _, name, surface in scored:
        if name in seen:
            continue
        seen.add(name)
        out.append(f"{domain.metrics[name].display_name}（{surface}）")
        if len(out) >= top_k:
            break
    return out


class RuleNlu:
    def __init__(self, domain: SemanticDomain):
        self.domain = domain
        self._metric_index: dict[str, str] = {}
        for m in domain.metrics.values():
            if m.status != "published":
                continue
            self._metric_index[m.display_name] = m.name
            for syn in m.synonyms:
                self._metric_index[syn] = m.name
        self._calc_index: dict[str, str] = {}
        for t in domain.calc_templates.values():
            self._calc_index[t.display_name] = t.name
            for syn in t.synonyms:
                self._calc_index[syn] = t.name
        self._value_index = build_value_index(domain)  # 值 -> (维度, 值/映射键)
        self._dim_index: dict[str, str] = {}
        for d in domain.dimensions.values():
            self._dim_index[d.display_name] = d.name
            for syn in d.synonyms:
                self._dim_index[d.name if False else syn] = d.name

    # ---------- 意图 ----------
    def classify_intent(self, text: str) -> tuple[str, bool]:
        """返回 (意图, 是否显式命中模式)。"""
        for intent, pattern in INTENT_PATTERNS:
            if pattern.search(text):
                return intent, True
        if DRILL_PATTERN.search(text):
            return "drill_down", True
        return "metric_query", False

    def _detail_dim(self, dim_name: str) -> str | None:
        """明细查询：返回 dim 所在层级链的最末级维度（如 region→city）。"""
        for d in self.domain.dimensions.values():
            if d.hierarchy and dim_name in d.hierarchy and d.hierarchy[-1] != dim_name:
                return d.hierarchy[-1]
        return None

    # ---------- 槽位 ----------
    def parse(self, text: str, today: date, context: str = "") -> NluResult:
        intent, explicit_intent = self.classify_intent(text)
        result = NluResult(intent=intent, raw_confidence=0.0)

        # 指标（长词优先避免截断；多指标按提问中的出现顺序排列，上限 MAX_QUERY_METRICS）
        found: list[tuple[int, str]] = []
        seen: set[str] = set()
        for surface in sorted(self._metric_index, key=len, reverse=True):
            pos = text.find(surface)
            if pos < 0:
                continue
            name = self._metric_index[surface]
            if name in seen:
                continue
            seen.add(name)
            found.append((pos, name))
            result.matched.append(f"metric:{surface}")
        found.sort()
        found_metrics = [name for _, name in found]
        result.metrics = found_metrics[:MAX_QUERY_METRICS]
        result.metric_candidates = found_metrics

        # 计算模板（同比等）
        for surface, tname in self._calc_index.items():
            if surface in text:
                result.calc.append(tname)
                result.matched.append(f"calc:{surface}")

        # 时间表达式
        m = _TIME_TOKENS.search(text)
        if m:
            result.time_expr = m.group(0)
            try:
                result.time_range = parse_time_expr(
                    result.time_expr, today=today, defaults=self.domain.defaults,
                    glossary=self.domain.glossary)
                result.matched.append(f"time:{result.time_expr}")
            except TimeParseError:
                result.time_expr = None

        # 维度值（过滤）与"按X"分组
        drill = DRILL_PATTERN.search(text)
        drill_surface = None
        if drill:
            drill_surface = next((g for g in drill.groups() if g), None)
        for surface in sorted(self._value_index, key=len, reverse=True):
            if surface not in text:
                continue
            dim, value = self._value_index[surface]
            if drill_surface and surface in drill_surface:
                result.group_by.append(dim)
                result.matched.append(f"group:{surface}")
                continue
            if not any(f["dim"] == dim for f in result.filters):
                result.filters.append({"dim": dim, "op": "=", "value": value})
                result.matched.append(f"value:{surface}")

        # "按{维度}"分组
        if drill_surface:
            for surface, dim_name in sorted(self._dim_index.items(), key=lambda kv: len(kv[0]), reverse=True):
                if surface in drill_surface and dim_name not in result.group_by:
                    result.group_by.append(dim_name)
                    result.matched.append(f"group:{surface}")

        # "明细" → 沿过滤维度的层级链下探到最末级（如 区域=华东 → 按城市）
        if "明细" in text and not result.group_by:
            for f in result.filters:
                if f.get("op") != "=":
                    continue
                leaf = self._detail_dim(f["dim"])
                if leaf:
                    result.group_by = [leaf]
                    result.matched.append(f"detail:{leaf}")
                    break

        # 成员列举（"华东含哪些城市"）→ 把被列举的目标维度放进 group_by
        if result.intent == "dim_list" and not result.group_by:
            for surface in sorted(self._dim_index, key=len, reverse=True):
                if surface in text:
                    result.group_by = [self._dim_index[surface]]
                    result.matched.append(f"list_dim:{surface}")
                    break

        result.raw_confidence = self._heuristic_confidence(result, explicit_intent)
        return result

    def _heuristic_confidence(self, r: NluResult, explicit_intent: bool) -> float:
        """规则启发式原始分：门控使用前必须经校准（第二轮 #5，见 calibration.py）。"""
        score = 0.35
        if r.metrics:
            score += 0.25
        if len(r.metric_candidates) > 1:
            score = min(score, 0.78)  # 指标歧义 → 压入"标注理解"区间
        if r.time_range:
            score += 0.15
        if r.filters or r.group_by:
            score += 0.10
        if explicit_intent:
            score += 0.10
        if not r.metrics:
            score = min(score, 0.45)  # 无指标 → 澄清区间
        return round(min(score, 0.97), 3)

    def metric_clarification_candidates(self, text: str, top_k: int = 4) -> list[str]:
        """澄清候选：从语义资产集中确定性选取，不由生成式模型自由发挥（第三轮 #24 前置）。"""
        return metric_candidates_from_domain(self.domain, text, top_k)
