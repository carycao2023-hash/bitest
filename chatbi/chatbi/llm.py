"""LLM NLU（§2.2 级联第 2 级）：function calling 产槽位，JSON Schema 约束。

- 协议：OpenAI 兼容 /chat/completions（tools/tool_calls）
 - 失败处理双模式：配置 fallback → 回退规则 NLU（级联，评测对比用）；
   未配置 fallback（严格模式）→ 抛 NluFailure 显式失败，不静默回退规则
- 模型自报 confidence 仍是原始分，门控只消费校准后分数（第二轮 #5）
- 澄清候选仍从语义资产集确定性选取（第三轮 #24），不由生成模型自由发挥

配置（环境变量）：
  CHATBI_LLM_BASE_URL  如 https://api.openai.com/v1
  CHATBI_LLM_API_KEY
  CHATBI_LLM_MODEL     如 gpt-4o-mini
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

from .metamodel import SemanticDomain
from .nlu import MAX_QUERY_METRICS, NluResult, RuleNlu, metric_candidates_from_domain
from .timeparser import TimeParseError, parse_time_expr

TIMEOUT_SECONDS = 60.0   # 推理型模型（含 reasoning）首包较慢，过短易误判网络失败
DOTENV_PATH = Path(__file__).resolve().parent.parent / ".env"   # chatbi/.env


def _load_dotenv(path: Path = DOTENV_PATH) -> dict[str, str]:
    """极简 .env 解析（KEY=VALUE，# 注释）；不引入 python-dotenv 依赖。"""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip("'").strip('"')
    return out


def resolve_llm_config() -> dict[str, str]:
    """配置优先级：系统环境变量 > .env 文件。"""
    dotenv = _load_dotenv(DOTENV_PATH)
    keys = ("CHATBI_LLM_BASE_URL", "CHATBI_LLM_API_KEY", "CHATBI_LLM_MODEL",
            "CHATBI_LLM_EXTRA_JSON")   # 附加请求体（如 {"enable_thinking": false}）
    return {k: os.environ.get(k) or dotenv.get(k, "") for k in keys}
VALID_INTENTS = ("metric_query", "trend", "drill_down", "root_cause",
                 "compare", "forecast", "open_qa", "out_of_scope", "help",
                 "dim_list")

# 模型偶发输出的近义意图 → 确定性归一（非自由发挥，仅同义映射）
_INTENT_ALIASES = {
    "capability": "help", "capabilities": "help", "usage": "help",
    "meta": "help", "general": "help", "general_question": "help",
    "chitchat": "help", "greeting": "help", "onboarding": "help",
}


class NluFailure(Exception):
    """LLM NLU 显式失败。kind ∈ config / network / parse / asset。"""

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(f"[{kind}] {detail}")
        self.kind = kind
        self.detail = detail


def _normalize_arguments(raw: object) -> dict:
    """参数容错：部分网关直接返回对象；个别模型会包 ```json 代码块。"""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise NluFailure("parse", f"arguments 类型异常: {type(raw).__name__}")
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text)


class LLMNlu:
    """与 RuleNlu 同接口（parse / metric_clarification_candidates），可注入编排层。

    fallback 为 None 时是严格模式：任何失败抛 NluFailure，不静默回退规则；
    传入 fallback（如 RuleNlu）时保留级联回退行为（评测对比/灰度场景）。
    """

    def __init__(self, domain: SemanticDomain, fallback: RuleNlu | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None):
        self.domain = domain
        self.fallback = fallback
        cfg = resolve_llm_config()
        self.base_url = (base_url or cfg["CHATBI_LLM_BASE_URL"]).rstrip("/")
        self.api_key = api_key or cfg["CHATBI_LLM_API_KEY"]
        self.model = model or cfg["CHATBI_LLM_MODEL"] or "gpt-4o-mini"
        self.extra_body = {}
        if cfg["CHATBI_LLM_EXTRA_JSON"]:
            try:
                self.extra_body = json.loads(cfg["CHATBI_LLM_EXTRA_JSON"])
            except json.JSONDecodeError:
                pass   # 附加配置非法时忽略，不影响主链路
        self.last_error = ""
        self._metrics = [m.name for m in domain.metrics.values() if m.status == "published"]
        self._dims = list(domain.dimensions)

    # ---------- 对外接口 ----------
    def parse(self, text: str, today: date, context: str = "") -> NluResult:
        try:
            args = self._call_llm(text, context)
            result = self._map_slots(args, text, today)
        except Exception as e:  # noqa: BLE001 网络/格式/资产校验等一切失败
            failure = e if isinstance(e, NluFailure) else \
                NluFailure("parse", f"{type(e).__name__}: {e}")
            self.last_error = str(failure)
            if self.fallback is None:      # 严格模式：显式失败，不回退规则
                raise failure from e
            result = self.fallback.parse(text, today, context)
            result.matched.append("source:fallback_rule")
            return result
        result.matched.append("source:llm")
        self.last_error = ""
        return result

    def metric_clarification_candidates(self, text: str, top_k: int = 4) -> list[str]:
        return metric_candidates_from_domain(self.domain, text, top_k)

    # ---------- function calling ----------
    def tool_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "query_slots",
                "description": "把用户的问数请求解析为结构化槽位；只允许使用给定枚举。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "intent": {"type": "string", "enum": list(VALID_INTENTS)},
                        "metric": {"type": "string", "enum": self._metrics,
                                   "description": "intent=help 时可省略"},
                        "metrics": {"type": "array",
                                    "items": {"type": "string", "enum": self._metrics},
                                    "description": "同时问多个指标时按提问顺序给出（最多3个），优先用本字段"},
                        "group_by": {"type": "array",
                                    "items": {"type": "string", "enum": self._dims},
                                    "description": "拆分/下钻维度；用户要“明细/详细”时，"
                                                   "必须选过滤维度层级链的最末级（如过滤区域时选 city）"},
                        "filters": {"type": "array", "items": {
                            "type": "object",
                            "properties": {
                                "dim": {"type": "string", "enum": self._dims},
                                "op": {"type": "string", "enum": ["="]},
                                "value": {"type": "string"}},
                            "required": ["dim", "op", "value"]}},
                        "time_expr": {"type": "string",
                                      "description": "只抽相对表达式或显式日期，如 上个月/近3个月/2026-07"},
                        "calc": {"type": "array", "items": {"enum": ["yoy"]}},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                    "required": ["intent", "confidence"],
                },
            },
        }

    def _system_prompt(self) -> str:
        metric_desc = "、".join(
            f"{m.name}（{m.display_name}"
            + (f"，又称{"/".join(m.synonyms[:3])}" if m.synonyms else "")
            + "）"
            for m in self.domain.metrics.values() if m.status == "published")
        dim_desc = "、".join(f"{n}（{d.display_name}）"
                             for n, d in self.domain.dimensions.items())
        return ("你是企业问数系统的语义解析器。只能从以下资产中选择："
                f"指标[{metric_desc}]；维度[{dim_desc}]。"
                f"用户同时问多个指标（如“订单量、销售额及单均价”）时，"
                f"在 metrics 数组中按提问顺序给出，最多 {MAX_QUERY_METRICS} 个。"
                "用户说“明细/详细数据”时必须分组到过滤维度的最末级："
                "例如“华东销售额明细”→ filters 区域=华东 且 group_by=[city]，不得省略 group_by。"
                "若用户问某范围包含哪些成员（如“华东含哪些城市”），"
                "intent=dim_list，group_by 填目标维度，filters 填上级过滤，"
                "metric 任选一个原子指标（如 order_cnt）作锚点。"
                "仅当会话上下文包含上一轮查询、用户要求换维度拆分或继续下钻"
                "（“按区域拆一下”“再往下看”等）：intent=drill_down，group_by 给目标维度，"
                "可省略 metric，由系统沿用上一轮查询。"
                "会话上下文没有上一轮查询时不得选 drill_down；"
                "句中凡出现指标名，必须 intent=metric_query 并完整填写 metrics、group_by、time_expr。"
                "时间表达式只抽取相对说法（上个月/近3个月/2026-07/上半年 等），不得臆造。"
                "若用户在询问系统能力、能回答的问题、追问方式或建议"
                "（如“你可以做什么？”“我还可以怎么追问？”“我可以问哪些范围的问题？”），"
                "intent 选 help，可省略 metric。"
                "无法确定时 confidence 给低分。")

    def _call_llm(self, text: str, context: str = "") -> dict:
        if not self.base_url or not self.api_key:
            raise NluFailure("config", "缺少 CHATBI_LLM_BASE_URL / CHATBI_LLM_API_KEY")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": self._system_prompt()},
                         {"role": "user",
                          "content": (f"会话上下文：{context}\n用户问题：{text}"
                                      if context else text)}],
            "tools": [self.tool_schema()],
            "tool_choice": {"type": "function", "function": {"name": "query_slots"}},
            "temperature": 0,
        }
        payload.update(self.extra_body)
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise NluFailure("network", f"HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise NluFailure("network", str(getattr(e, "reason", e))) from e
        try:
            raw = body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            return _normalize_arguments(raw)
        except NluFailure:
            raise
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
            raise NluFailure("parse", f"LLM 输出结构异常: {type(e).__name__}") from e

    # ---------- 槽位映射（资产校验兜底） ----------
    def _map_slots(self, args: dict, text: str, today: date) -> NluResult:
        result = NluResult(intent="", raw_confidence=0.0)
        intent = _INTENT_ALIASES.get(args.get("intent"), args.get("intent"))
        if intent not in VALID_INTENTS:
            raise NluFailure("parse", f"非法意图: {intent!r}")
        result.intent = intent

        try:
            result.raw_confidence = max(0.0, min(1.0, float(args.get("confidence", 0.0))))
        except (TypeError, ValueError):
            result.raw_confidence = 0.0
        if intent == "help":        # 帮助类问题：无指标槽位，直接返回
            return result

        raw_metrics = args.get("metrics")
        if not isinstance(raw_metrics, list) or not raw_metrics:
            metric = args.get("metric")       # 兼容单指标字段
            raw_metrics = [metric] if metric else []
        if not raw_metrics:
            if intent == "drill_down":
                # 追问下钻（“按区域拆一下”）可省略指标，承接上一轮查询；仅校验目标维度
                for g in args.get("group_by", []):
                    if g in self._dims and g not in result.group_by:
                        result.group_by.append(g)
                return result
            raise NluFailure("asset", "缺少指标")
        metrics: list[str] = []
        for m in raw_metrics[:MAX_QUERY_METRICS]:
            if m not in self._metrics:
                raise NluFailure("asset", f"指标不在资产集: {m!r}")
            if m not in metrics:
                metrics.append(m)
        result.metrics = metrics
        result.metric_candidates = metrics

        for g in args.get("group_by", []):
            if g in self._dims and g not in result.group_by:
                result.group_by.append(g)

        for f in args.get("filters", []):
            dim = self.domain.dimensions.get(f.get("dim"))
            value = str(f.get("value", ""))
            if not dim or dim.type != "enum":
                raise NluFailure("asset", f"非法过滤维度: {f!r}")
            known = set(dim.sample_values) | set(dim.value_mapping)
            if value not in known:
                raise NluFailure("asset", f"过滤值不在资产样例/映射中: {value!r}")
            if not any(x["dim"] == dim.name for x in result.filters):
                result.filters.append({"dim": dim.name, "op": "=", "value": value})

        expr = args.get("time_expr")
        if expr:
            try:
                result.time_range = parse_time_expr(
                    expr, today=today, defaults=self.domain.defaults,
                    glossary=self.domain.glossary)
            except TimeParseError as e:
                raise NluFailure("parse", f"时间表达式不可解析: {expr!r}") from e
            result.time_expr = expr

        for c in args.get("calc", []):
            if c in self.domain.calc_templates:
                result.calc.append(c)

        return result
