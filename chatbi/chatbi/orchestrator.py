"""编排层（方案 §2）：ask() 串联 快照 → NLU → 校准 → 三段门控 → Skill
→ 四闸门编译 → 只读执行 → 后处理 → 解读（§4.4 数字后置校验）→ 溯源卡片。

门控使用校准后分数（第二轮 #5）：≥0.85 直通；0.6~0.85 标注理解；<0.6 澄清。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .calibration import CalibrationService
from .compiler import ClarificationNeeded, Compiler
from .dialogue import DialogueState, apply_slot_replacement, echo_understanding
from .dsl import GateError, parse_dsl
from .engine import ReadOnlyEngine
from .llm import NluFailure
from .metamodel import SemanticDomain
from .nlu import REPLACE_PATTERN, RuleNlu, build_value_index
from .audit import AuditLog, AuditRecord
from .observability import TraceEvent, Tracer
from .permissions import PermissionDenied, PermissionService, Principal
from .skills import POST_PROCESSORS, SKILLS, UNSUPPORTED_INTENTS, build_help_reply

GATE_DIRECT = 0.85
GATE_ANNOTATE = 0.60
NO_MATCH_TEXT = "在您的权限范围内无匹配值。"

# LLM 严格模式失败话术：显式告知原因并引导切回规则，不静默回退（fail-fast）
NLU_FAILURE_REPLIES = {
    "config": "LLM 未配置，请切回规则 NLU，或先配置 CHATBI_LLM_BASE_URL / CHATBI_LLM_API_KEY。",
    "network": "LLM 服务暂时不可达（网络/超时），请稍后重试或切回规则 NLU。",
    "parse": "LLM 未能把问题解析为有效查询，请换种说法重试，或切回规则 NLU。",
    "asset": "LLM 未能把问题映射到语义层资产（指标/维度），请换种说法，或切回规则 NLU。",
}


@dataclass
class Answer:
    ok: bool
    reply: str
    gate: str = ""                     # direct/annotate/clarify/unsupported/denied/error
    intent: str = ""
    calibrated: float = 0.0
    raw_confidence: float = 0.0
    columns: list[str] = field(default_factory=list)
    columns_display: list[str] = field(default_factory=list)
    table: list[tuple] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    lineage: dict = field(default_factory=dict)
    plan: dict | None = None
    stages: dict = field(default_factory=dict)
    trace_id: str = ""


def fmt_number(value: object, fmt: str = "") -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if "%" in fmt:
        return f"{v * 100:.2f}%"
    if fmt and "." not in fmt:     # 如 "#,##0"：计数类指标按整数渲染
        return f"{v:,.0f}"
    return f"{v:,.2f}"


class Orchestrator:
    def __init__(self, domain: SemanticDomain, db_path: str | Path,
                 calibration: CalibrationService | None = None,
                 nlu: RuleNlu | None = None, tracer: Tracer | None = None,
                 audit: AuditLog | None = None):
        self.domain = domain
        self.engine = ReadOnlyEngine(db_path)
        self.perms = PermissionService(domain, query_fn=self.engine.run)
        self.compiler = Compiler(domain, self.perms)
        # NLU 可注入：接 LLM 后替换实现即可，校准与门控链路不变（§2.2）
        self.nlu = nlu or RuleNlu(domain)
        # 承接式对话值索引：取自语义层，不依赖具体 NLU 实现的私有属性
        self._value_index = build_value_index(domain)
        # 承接式互换表面索引：指标/维度的显示名与同义词（“那订单量呢”/“那按渠道呢”）
        self._metric_surface_index: dict[str, str] = {}
        for m in domain.metrics.values():
            if m.status != "published":
                continue
            self._metric_surface_index[m.display_name] = m.name
            for syn in m.synonyms:
                self._metric_surface_index.setdefault(syn, m.name)
        self._dim_surface_index: dict[str, str] = {}
        for d in domain.dimensions.values():
            self._dim_surface_index[d.display_name] = d.name
            for syn in d.synonyms:
                self._dim_surface_index.setdefault(syn, d.name)
        self.calibration = calibration or CalibrationService()
        self.tracer = tracer
        self.audit = audit

    # ---------- 主入口 ----------
    def ask(self, text: str, principal: Principal,
            state: DialogueState | None = None,
            today: date | None = None) -> Answer:
        """计时外壳：内部逻辑在 _ask_inner，trace 事件结构见 §9。"""
        if self.tracer is None and self.audit is None:
            return self._ask_inner(text, principal, state, today)
        t0 = time.perf_counter()
        trace_id = Tracer.new_trace_id()
        event = TraceEvent(trace_id=trace_id, ts=time.time(),
                           principal=principal.user_id, text=text)
        try:
            ans = self._ask_inner(text, principal, state, today)
        except Exception as e:  # noqa: BLE001 crash 也要留痕
            event.gate, event.error = "crash", repr(e)
            event.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            if self.tracer:
                self.tracer.record(event)
            self._audit(trace_id, principal, text, "crash", False, note=repr(e))
            raise
        ans.trace_id = trace_id
        event.intent, event.gate, event.ok = ans.intent, ans.gate, ans.ok
        event.raw_confidence, event.calibrated = ans.raw_confidence, ans.calibrated
        event.stages = ans.stages
        event.semantic_version = ans.lineage.get("semantic_version", "")
        event.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        if self.tracer:
            self.tracer.record(event)
        self._audit(trace_id, principal, text, ans.gate, ans.ok,
                    intent=ans.intent, metrics=list(ans.plan.get("metrics", []))
                    if ans.plan else [],
                    fingerprint=ans.lineage.get("rls_fingerprint", ""),
                    note=ans.reply if ans.gate in ("denied", "clarify") else "")
        return ans

    def _audit(self, trace_id: str, principal: Principal, text: str, gate: str,
               ok: bool, intent: str = "", metrics: list | None = None,
               fingerprint: str = "", note: str = "") -> None:
        if self.audit is None:
            return
        self.audit.record(AuditRecord(
            ts=time.time(), trace_id=trace_id, principal=principal.user_id,
            roles=list(principal.roles), clearance=principal.clearance, text=text,
            intent=intent, gate=gate, ok=ok, metrics=metrics or [],
            rls_fingerprint=str(fingerprint), note=note[:200]))

    def _ask_inner(self, text: str, principal: Principal,
                   state: DialogueState | None = None,
                   today: date | None = None) -> Answer:
        state = state or DialogueState()
        today = today or date.today()
        state.turns += 1
        state.pin_version(self.domain)
        version_note = ("（提示：语义层版本已更新，本轮仍按会话钉住版本理解）"
                        if state.version_drift(self.domain) else "")

        # 1) 承接式槽位替换：“那华南呢？”；承接式互换：“那订单量呢？”/“那按渠道呢？”
        m = REPLACE_PATTERN.match(text.strip())
        if m and state.last_plan:
            plan = apply_slot_replacement(state, m.group(1), self._value_index)
            if not plan:
                plan = self._carryover_swap(m.group(1), state)
            if plan:
                return self._execute(plan, principal, state, gate="direct",
                                     intent="metric_query", calibrated=1.0, raw=1.0,
                                     version_note=version_note, stages={},
                                     post=self._carryover_post(plan),
                                     prefix=echo_understanding(plan, self.domain))

        # 2) NLU + 校准 + 三段门控（附上一轮上下文，供 LLM 区分首轮与追问）
        stages: dict = {}
        context = self._turn_context(state)
        t0 = time.perf_counter()
        try:
            nlu_res = self.nlu.parse(text, today, context)
        except NluFailure as e:   # LLM 严格模式失败：显式报错，不静默回退规则
            stages["nlu_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            stages["nlu_error"] = str(e)
            return Answer(ok=False, gate="error", intent="nlu_failure",
                          reply=NLU_FAILURE_REPLIES.get(e.kind, str(e)),
                          stages=stages)
        stages["nlu_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        raw = nlu_res.raw_confidence
        calibrated = self.calibration.calibrate(raw)

        if nlu_res.intent in UNSUPPORTED_INTENTS:
            return Answer(ok=False, reply=UNSUPPORTED_INTENTS[nlu_res.intent],
                          gate="unsupported", intent=nlu_res.intent,
                          calibrated=calibrated, raw_confidence=raw, stages=stages)

        if nlu_res.intent == "help":   # 能力说明/追问建议：确定性话术，不走门控
            return Answer(ok=True, reply=build_help_reply(self.domain), gate="help",
                          intent="help", calibrated=calibrated, raw_confidence=raw,
                          stages=stages)

        if nlu_res.intent == "dim_list":   # 维度成员列举：确定性查询，不走置信度门控
            skill = SKILLS["dim_list"](self.domain)
            try:
                plan = skill.plan(nlu_res, state, today)
            except LookupError as e:
                return Answer(ok=False, reply=str(e), gate="clarify", intent="dim_list",
                              calibrated=calibrated, raw_confidence=raw, stages=stages)
            plan.dsl_raw["confidence"] = raw
            return self._execute(plan.dsl_raw, principal, state, gate="direct",
                                 intent="dim_list", calibrated=calibrated, raw=raw,
                                 version_note=version_note, post=plan.post,
                                 plan_notes=plan.notes, stages=stages)

        drill_carryover = nlu_res.intent == "drill_down" and bool(state.last_plan)
        if calibrated < GATE_ANNOTATE and not drill_carryover:
            candidates = self.nlu.metric_clarification_candidates(text)
            state.pending_clarification = {"text": text, "candidates": candidates}
            hint = "、".join(candidates) if candidates else "完整指标名"
            return Answer(ok=False, intent=nlu_res.intent, gate="clarify",
                          calibrated=calibrated, raw_confidence=raw, stages=stages,
                          reply=f"我还不确定您想查哪个指标。您是指：{hint}？也可以直接说出完整指标名。")

        gate = "direct" if calibrated >= GATE_DIRECT else "annotate"

        # 3) Skill 规划：首轮“按X拆”是带分组的指标查询，不是承接式下钻
        intent = nlu_res.intent
        if intent == "drill_down" and not state.last_plan:
            if nlu_res.metrics:
                intent = "metric_query"
            else:   # 首轮下钻且无指标（LLM 误判场景）：确定性澄清，不报“缺少上一轮查询”
                return Answer(ok=False, intent=intent, gate="clarify",
                              calibrated=calibrated, raw_confidence=raw, stages=stages,
                              reply="请先说出要查询的指标与时间（如：7月销售额），再按维度拆分。")
        skill = SKILLS[intent](self.domain) if intent in SKILLS else None
        if skill is None:
            return Answer(ok=False, intent=intent, gate="clarify",
                          calibrated=calibrated, raw_confidence=raw, stages=stages,
                          reply="该问题类型暂未接入技能，请换个方式提问。")
        try:
            plan = skill.plan(nlu_res, state, today)
        except LookupError as e:
            return Answer(ok=False, reply=str(e), gate="clarify", intent=intent,
                          calibrated=calibrated, raw_confidence=raw, stages=stages)
        plan.dsl_raw["confidence"] = raw
        prefix = ""
        if gate == "annotate":
            prefix = f"我的理解：{self._echo_plan(plan.dsl_raw)} 若有偏差请纠正。"

        return self._execute(plan.dsl_raw, principal, state, gate=gate, intent=intent,
                             calibrated=calibrated, raw=raw, version_note=version_note,
                             prefix=prefix, post=plan.post, plan_notes=plan.notes,
                             stages=stages)

    def _carryover_swap(self, surface: str, state: DialogueState) -> dict | None:
        """承接式互换：上一轮计划上换指标（“那订单量呢？”）或换拆分维度（“那按渠道呢？”）。"""
        base = state.last_plan
        if surface in self._metric_surface_index:
            name = self._metric_surface_index[surface]
            plan = {**base, "metrics": [name]}
            if plan.get("calc"):
                plan["calc"] = [{**c, "on": name} for c in plan["calc"]]
            return plan
        dim_surface = surface[1:] if surface.startswith("按") else surface
        if dim_surface in self._dim_surface_index:
            return {**base, "group_by": [self._dim_surface_index[dim_surface]]}
        return None

    def _carryover_post(self, plan: dict) -> str | None:
        """承接查询沿用上一轮按月拆分时：可加指标仍给合计（与 MetricQuerySkill 口径一致）。"""
        group_by = plan.get("group_by", [])
        if not group_by or not group_by[0].endswith("@month") or plan.get("calc"):
            return None
        metrics = [self.domain.metrics[name] for name in plan.get("metrics", [])
                   if name in self.domain.metrics]
        if metrics and all(not m.non_additive for m in metrics):
            return "period_total"
        return None

    def _turn_context(self, state: DialogueState) -> str:
        """上一轮查询简述（指标/窗口/过滤/分组）：供 LLM NLU 区分首轮与追问。"""
        plan = state.last_plan
        if not plan:
            return ""
        parts: list[str] = []
        names = [self.domain.metrics[m].display_name for m in plan.get("metrics", [])
                 if m in self.domain.metrics]
        if names:
            parts.append("指标=" + "、".join(names))
        for f in plan.get("filters", []):
            dim = self.domain.dimensions.get(f.get("dim", ""))
            if dim and dim.type == "time" and f.get("op") == "range":
                parts.append(f"时间={f['value'][0]} ~ {f['value'][1]}")
            elif dim and f.get("op") == "=":
                parts.append(f"{dim.display_name}={f.get('value')}")
        for g in plan.get("group_by", []):
            dim = self.domain.dimensions.get(g.partition("@")[0])
            parts.append(f"按{dim.display_name if dim else g}拆分")
        return "上一轮查询：" + "，".join(parts) if parts else ""

    # ---------- 执行：四闸门 → 引擎 → 后处理 → 解读 ----------
    def _execute(self, dsl_raw: dict, principal: Principal, state: DialogueState, gate: str,
                 intent: str, calibrated: float, raw: float, version_note: str = "",
                 prefix: str = "", post: str | None = None,
                 plan_notes: list[str] | None = None,
                 stages: dict | None = None) -> Answer:
        stages = stages if stages is not None else {}
        notes: list[str] = [version_note] if version_note else []
        notes += plan_notes or []
        base = dict(ok=False, intent=intent, calibrated=calibrated,
                    raw_confidence=raw)
        cols_disp = self._columns_display(dsl_raw)
        window = self._time_window(dsl_raw)
        try:
            snapshot = self.perms.take_snapshot(principal)   # 每查询取快照（TTL 60s）
            t0 = time.perf_counter()
            dsl = parse_dsl(dsl_raw, self.domain)            # 闸门 1：schema
            cr = self.compiler.compile(dsl, snapshot)        # 闸门 2-4：语义/权限/成本
            stages["compile_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            t0 = time.perf_counter()
            rows = self.engine.run(cr.sql, cr.params)
            stages["exec_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        except ClarificationNeeded as e:
            return Answer(reply=f"需要您确认：{e}", gate="clarify", stages=stages, **base)
        except PermissionDenied as e:
            return Answer(reply=e.message, gate="denied", stages=stages, **base)
        except GateError as e:
            return Answer(reply=f"查询未通过 {e.gate} 闸门（{e.code}）：{e.message}",
                          gate="error", stages=stages, **base)

        # 无 GROUP BY 的聚合查询在空窗口上会返回单行全 NULL，按无数据处理
        if rows and not dsl_raw.get("group_by") and all(v is None for v in rows[0]):
            rows = []
        if not rows:
            reply = NO_MATCH_TEXT if self._has_invisible_filter(dsl_raw, snapshot) \
                else "未查询到匹配数据。"
            return Answer(ok=False, reply=reply, gate=gate, intent=intent,
                          calibrated=calibrated, raw_confidence=raw,
                          lineage=cr.lineage, notes=notes, stages=stages,
                          columns_display=cols_disp)

        findings: dict = {}
        if post and post in POST_PROCESSORS:
            rows, findings = POST_PROCESSORS[post](rows)

        if intent == "dim_list":   # 成员列举：回复只引 member_count，明细见表
            columns = self._columns(dsl_raw)
            lineage = dict(cr.lineage)
            lineage.update({"skill": intent, "gate": gate,
                            "calibrated_confidence": calibrated})
            state.last_plan = {k: v for k, v in dsl_raw.items() if k != "confidence"}
            return Answer(ok=True, reply=self._member_list_reply(dsl_raw, findings, window),
                          gate=gate, intent=intent, calibrated=calibrated,
                          raw_confidence=raw, columns=columns, columns_display=cols_disp,
                          table=rows, notes=notes + cr.notes, lineage=lineage,
                          plan=state.last_plan, stages=stages)

        group_by = dsl_raw.get("group_by", [])
        if group_by and not group_by[0].endswith("@month"):
            vals = [float(r[-1]) for r in rows if r[-1] is not None]
            if vals:
                findings["group_total"] = round(sum(vals), 6)
                findings["top_share"] = round(max(vals) / sum(vals), 6)

        columns = self._columns(dsl_raw)
        metric = self.domain.metrics[dsl_raw["metrics"][0]]
        interpret, used = self._interpret(dsl_raw, columns, rows, findings, metric, window)
        allowed = self._allowed_numbers(rows, findings)
        if all(v in allowed for v in used):
            reply = interpret
        else:
            reply = "查询已完成，但解读数字未通过来源校验，已抑制解读。"
            notes.append("§4.4 解读后置校验失败：存在非来源数字")

        parts = [p for p in (prefix, reply) if p]
        state.last_plan = {k: v for k, v in dsl_raw.items() if k != "confidence"}
        lineage = dict(cr.lineage)
        lineage.update({"skill": intent, "gate": gate,
                        "calibrated_confidence": calibrated})
        return Answer(ok=True, reply=" ".join(parts), gate=gate, intent=intent,
                      calibrated=calibrated, raw_confidence=raw, columns=columns,
                      columns_display=cols_disp,
                      table=rows, notes=notes + cr.notes, lineage=lineage,
                      plan=state.last_plan, stages=stages)

    # ---------- 辅助 ----------
    def _has_invisible_filter(self, dsl_raw: dict, snapshot) -> bool:
        """过滤值落在用户不可见值域 → 越权，用统一话术（第三轮 #21）。"""
        for f in dsl_raw.get("filters", []):
            dim = self.domain.dimensions.get(f["dim"])
            if not dim or dim.type != "enum" or f.get("op") != "=":
                continue
            if str(f["value"]) not in self.perms.visible_values(dim, snapshot):
                return True
        return False

    def _columns(self, dsl_raw: dict) -> list[str]:
        cols = []
        for d in dsl_raw.get("group_by", []):
            base, _, grain = d.partition("@")
            cols.append(f"{base}_{grain}" if grain else base)
        if dsl_raw.get("calc"):
            cols += ["current_value", "prev_value", "yoy"]
        else:
            cols += list(dsl_raw.get("metrics", []))
        return cols

    _GRAIN_LABELS = {"month": "月", "day": "日", "week": "周"}

    def _columns_display(self, dsl_raw: dict) -> list[str]:
        """表头显示名：维度/指标用中文展示名（前端渲染用）。"""
        cols = []
        for d in dsl_raw.get("group_by", []):
            base, _, grain = d.partition("@")
            dim = self.domain.dimensions.get(base)
            label = dim.display_name if dim else base
            if grain:
                label += f"（{self._GRAIN_LABELS.get(grain, grain)}）"
            cols.append(label)
        if dsl_raw.get("calc"):
            cols += ["本期值", "上期值", "同比"]
        else:
            for m in dsl_raw.get("metrics", []):
                metric = self.domain.metrics.get(m)
                cols.append(metric.display_name if metric else m)
        return cols

    def _time_window(self, dsl_raw: dict) -> str:
        """取 DSL 中的时间过滤窗口（解读/列举回复的时间标注）。"""
        for f in dsl_raw.get("filters", []):
            dim = self.domain.dimensions.get(f.get("dim", ""))
            if dim and dim.type == "time" and f.get("op") == "range":
                value = f.get("value") or ["?", "?"]
                return f"{value[0]} ~ {value[1]}"
        return ""

    def _member_list_reply(self, dsl_raw: dict, findings: dict, window: str) -> str:
        """维度成员列举回复：仅引用 member_count（算法输出，符合 §4.4）。"""
        dim_name = dsl_raw["group_by"][0].partition("@")[0]
        dim_obj = self.domain.dimensions.get(dim_name)
        dim_label = dim_obj.display_name if dim_obj else dim_name
        scope = "、".join(str(f["value"]) for f in dsl_raw.get("filters", [])
                          if f.get("op") == "="
                          and self.domain.dimensions.get(f.get("dim", ""))
                          and self.domain.dimensions[f["dim"]].type != "time")
        values = findings.get("member_values", [])
        if not values:
            return f"未查询到{scope or '全部'}范围内的{dim_label}（{window}）。"
        count = findings.get("member_count", len(values))
        lead = f"{scope}共包含 {count} 个{dim_label}" if scope else f"共包含 {count} 个{dim_label}"
        return f"{lead}（{window}内有数据）：" + "、".join(str(v) for v in values)

    def _echo_plan(self, dsl_raw: dict) -> str:
        names = "、".join(self.domain.metrics[m].display_name
                          for m in dsl_raw["metrics"])
        return f"查询「{names}」" + echo_understanding(dsl_raw, self.domain)

    @staticmethod
    def _allowed_numbers(rows: list[tuple], findings: dict) -> set[float]:
        """解读来源集 = 结果集数值 ∪ 算法输出数值（§4.4）。"""
        out: set[float] = set()
        for row in rows:
            for v in row:
                try:
                    out.add(round(float(v), 6))
                except (TypeError, ValueError):
                    pass
        def walk(node):
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                out.add(round(float(node), 6))
            elif isinstance(node, dict):
                for v in node.values():
                    walk(v)
            elif isinstance(node, (list, tuple)):
                for v in node:
                    walk(v)
        walk(findings)
        return out

    def _interpret(self, dsl_raw: dict, columns: list[str], rows: list[tuple],
                   findings: dict, metric, window: str = "") -> tuple[str, list[float]]:
        """解读文本只从结果集/算法输出取数，返回 (文本, 实际使用的数字)。"""
        scope = f"（{window}）" if window else ""
        used: list[float] = []
        fmt = metric.format
        unit = f" {metric.unit}" if metric.unit else ""
        name = metric.display_name

        if dsl_raw.get("calc"):
            row = rows[0]
            cur, yoy = row[columns.index("current_value")], row[columns.index("yoy")]
            if cur is None:
                return f"{name}{scope}本期无数据，同比不可计算", used
            used += [float(cur)]
            text = f"{name}{scope}本期 {fmt_number(cur, fmt)}{unit}"
            if yoy is not None:
                used.append(round(float(yoy), 6))
                arrow = "增长" if float(yoy) >= 0 else "下降"
                text += f"，同比{arrow} {abs(float(yoy)) * 100:.2f}%"
            else:
                text += "，基期无数据，同比不可计算"
            return text, used

        if len(dsl_raw.get("metrics", [])) > 1:
            return self._interpret_multi(dsl_raw, columns, rows, window)

        group_by = dsl_raw.get("group_by", [])
        val_idx = len(columns) - 1
        if group_by and group_by[0].endswith("@month"):
            if "period_total" in findings:   # 长窗口按月拆分：合计 + 明细见表
                total = findings["period_total"]
                used.append(float(total))
                return (f"{name}{scope}合计 {fmt_number(total, fmt)}{unit}"
                        f"（共 {findings.get('months', len(rows))} 个月，按月明细见下表）"), used
            mean = findings.get("mean")
            anomalies = findings.get("anomalies", [])
            first, last = rows[0], rows[-1]
            if mean is None and not anomalies:   # 非趋势的按月拆分：只引首末月值，不冒充合计
                used += [float(first[val_idx]), float(last[val_idx])]
                return (f"{name}{scope}从 {first[0]} 的 {fmt_number(first[val_idx], fmt)}{unit}"
                        f"至 {last[0]} 的 {fmt_number(last[val_idx], fmt)}{unit}"
                        "，按月明细见下表"), used
            used += [float(first[val_idx]), float(last[val_idx])]
            text = (f"{name}{scope}从 {first[0]} 的 {fmt_number(first[val_idx], fmt)}{unit}"
                    f"变化至 {last[0]} 的 {fmt_number(last[val_idx], fmt)}{unit}")
            if mean is not None:
                used.append(float(mean))
                text += f"，期间均值 {fmt_number(mean, fmt)}{unit}"
            text += ("；检出异常点：" + "、".join(
                f"{a['month']}（{fmt_number(a['value'], fmt)}）" for a in anomalies)
                if anomalies else "；未检出 3σ 异常点")
            return text, used

        if group_by:
            total = findings.get("group_total", 0.0)
            top = rows[0]
            used.append(float(top[val_idx]))
            dim_obj = self.domain.dimensions.get(group_by[0].partition("@")[0])
            dim_label = dim_obj.display_name if dim_obj else group_by[0]
            text = f"{name}按{dim_label}拆分{scope}，最高为 {top[0]}：{fmt_number(top[val_idx], fmt)}{unit}"
            if total > 0:
                share = findings.get("top_share", 0.0)
                used.append(share)
                text += f"，占合计 {share * 100:.2f}%（合计 {fmt_number(total, fmt)}{unit}）"
            if findings.get("other") is not None:
                text += f"；Top{findings['kept']} 之外合并为“其他”"
            return text, used

        row = rows[0]
        used.append(float(row[val_idx]))
        return f"{name}{scope}：{fmt_number(row[val_idx], fmt)}{unit}", used

    def _interpret_multi(self, dsl_raw: dict, columns: list[str],
                         rows: list[tuple], window: str = "") -> tuple[str, list[float]]:
        """多指标解读：无分组逐指标取值；有分组时表格承载明细，文本不引数。"""
        used: list[float] = []
        scope = f"（{window}）" if window else ""
        names = "、".join(self.domain.metrics[m].display_name
                          for m in dsl_raw["metrics"])
        if dsl_raw.get("group_by"):
            return f"{names}按维度拆分{scope}，明细见下表。", used
        row = rows[0]
        parts: list[str] = []
        for mname in dsl_raw["metrics"]:
            metric = self.domain.metrics[mname]
            value = row[columns.index(mname)]
            if value is None:
                parts.append(f"{metric.display_name}：无数据")
                continue
            used.append(round(float(value), 6))   # 与来源集同精度（_allowed_numbers 舍入 6 位）
            unit = f" {metric.unit}" if metric.unit else ""
            parts.append(f"{metric.display_name}：{fmt_number(value, metric.format)}{unit}")
        return scope + "；".join(parts), used
