"""权限引擎（方案 §6）：资产权限、RLS、权限快照、值域收窄。

实现第二轮 #2：谓词变量参数化绑定 + 类型白名单；解析失败一律 fail-closed。
实现第二轮 #23：权限快照 = hash(策略集合+属性值)，按查询生效（TTL），
召回/编译/执行取同一快照；禁止会话级缓存权限。
实现第三轮 #21：值域可见性 = 用户谓词允许的范围，越权值统一话术、无模糊提示。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from difflib import get_close_matches

from .dsl import GateError
from .metamodel import Dimension, SemanticDomain

SNAPSHOT_TTL_SECONDS = 60.0
_SAFE_VALUE = re.compile(r"^[\w\u4e00-\u9fff\- ]{1,64}$")  # 属性值类型白名单（#2）


class PermissionDenied(GateError):
    def __init__(self, code: str, message: str):
        super().__init__("permission", code, message)


@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: tuple[str, ...] = ()
    attributes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    clearance: str = "internal"


@dataclass(frozen=True)
class RlsBinding:
    """编译期注入的行级谓词：SQL 片段 + 绑定参数（参数化，防注入）。"""
    sql: str
    params: tuple = ()


@dataclass(frozen=True)
class PermissionSnapshot:
    fingerprint: str
    principal: Principal
    issued_at: float

    def expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.time()) - self.issued_at > SNAPSHOT_TTL_SECONDS


class PermissionService:
    def __init__(self, domain: SemanticDomain, query_fn=None):
        self.domain = domain
        # query_fn(sql, params) -> rows；值域收窄用（SELECT DISTINCT 走 RLS）
        self._query_fn = query_fn

    # ---------- 快照（#23） ----------
    def take_snapshot(self, principal: Principal) -> PermissionSnapshot:
        payload = json.dumps({
            "roles": sorted(principal.roles),
            "attributes": {k: sorted(v) for k, v in principal.attributes.items()},
            "clearance": principal.clearance,
            "policy_model": self._policy_digest(),
        }, ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        return PermissionSnapshot(fingerprint=fingerprint, principal=principal, issued_at=time.time())

    def _policy_digest(self) -> str:
        rls = self.domain.rls
        raw = json.dumps(
            [(r.principal, r.predicate) for r in rls.rules] if rls else [],
            ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:8]

    def require_fresh(self, snapshot: PermissionSnapshot) -> None:
        if snapshot.expired():
            raise PermissionDenied("snapshot_expired", "权限快照已过期（>60s），须按查询重新取快照")

    # ---------- fail-closed 策略解析（#2） ----------
    def resolve_rls(self, model: str, snapshot: PermissionSnapshot) -> RlsBinding:
        self.require_fresh(snapshot)
        rls = self.domain.rls
        principal = snapshot.principal
        if rls is None or rls.model != model:
            return RlsBinding(sql="1=1")  # 该模型未配置 RLS（如促销明细随主表权限）
        for rule in rls.rules:
            role = rule.principal.removeprefix("role:")
            if role not in principal.roles:
                continue
            pred = rule.predicate
            if isinstance(pred, str):
                if pred.strip() in {"1=1", ""}:
                    return RlsBinding(sql="1=1")
                raise PermissionDenied("unsupported_predicate", f"不支持的文本谓词（拒绝执行）: {pred!r}")
            if isinstance(pred, dict):
                column, op, var = pred["column"], pred["op"], pred.get("var", "")
                if op != "IN" or not var.startswith("user."):
                    raise PermissionDenied("unsupported_predicate", f"不支持的结构化谓词: {pred!r}")
                attr = var.split(".", 1)[1]
                values = principal.attributes.get(attr, ())
                if not values:
                    # fail-closed：属性缺失不降级为全量
                    raise PermissionDenied("missing_attribute",
                                           f"用户属性 {attr} 缺失，拒绝查询（fail-closed）")
                for v in values:
                    if not _SAFE_VALUE.match(v):
                        raise PermissionDenied("predicate_injection",
                                               f"属性值未过类型白名单（拒绝执行）: {v!r}")
                placeholders = ",".join("?" for _ in values)
                return RlsBinding(sql=f"{column} IN ({placeholders})", params=tuple(values))
        if rls.default == "deny":
            raise PermissionDenied("no_policy", f"用户 {principal.user_id} 无模型 {model} 的 RLS 策略（默认拒绝，fail-closed）")
        return RlsBinding(sql="1=1")

    # ---------- 资产权限 + 敏感度（§6.1、第二轮 #7） ----------
    def check_asset(self, metric_name: str, snapshot: PermissionSnapshot) -> None:
        self.require_fresh(snapshot)
        metric = self.domain.metrics.get(metric_name)
        if metric is None:
            raise PermissionDenied("unknown_asset", f"资产不存在: {metric_name!r}")
        need = self.domain.effective_sensitivity(metric)
        levels = self.domain.asset_acl.clearance_levels
        if levels.index(snapshot.principal.clearance) < levels.index(need):
            raise PermissionDenied("clearance", f"指标 {metric.display_name} 敏感度为 {need}，当前权限不足")

    # ---------- 值域收窄（#21） ----------
    def visible_values(self, dim: Dimension, snapshot: PermissionSnapshot) -> list[str]:
        """值域可见性 = 用户谓词允许的范围。优先走带 RLS 的 DISTINCT 查询；
        无查询通道时退化为样例值按谓词成员过滤（仅同列谓词有效）。"""
        self.require_fresh(snapshot)
        model = self.domain.models[dim.model]
        if self._query_fn is not None:
            binding = self.resolve_rls(model.name, snapshot)
            sql = f"SELECT DISTINCT {dim.column} FROM {model.table} WHERE {binding.sql} ORDER BY 1 LIMIT 1000"
            rows = self._query_fn(sql, binding.params)
            return [r[0] for r in rows if r[0] is not None]
        binding = self.resolve_rls(model.name, snapshot)
        values = list(dim.sample_values)
        if binding.sql != "1=1":
            column = binding.sql.split()[0]
            if column == dim.column:
                values = [v for v in values if v in set(binding.params)]
        return values

    def resolve_filter_value(self, dim: Dimension, value: str, snapshot: PermissionSnapshot) -> str:
        """过滤值解析：只认可见值域内的值；越权值统一话术，不做模糊提示（#21）。
        可见值域内的拼写错误允许模糊匹配并回显确认。"""
        visible = self.visible_values(dim, snapshot)
        if value in visible:
            return value
        # 判断是否"存在但越权"：不可见即统一话术，不泄露存在性
        matches = get_close_matches(value, visible, n=1, cutoff=0.6)
        if matches:
            return f"CONFIRM:{matches[0]}"
        raise PermissionDenied("value_not_visible", "在您的权限范围内无匹配值")

    def expand_value_mapping(self, dim: Dimension, term: str, snapshot: PermissionSnapshot) -> list[str]:
        """业务黑话→值集合：展开结果按可见值域收窄（#21）。"""
        mapping = dim.value_mapping.get(term)
        if not mapping:
            raise PermissionDenied("value_not_visible", "在您的权限范围内无匹配值")
        visible = set(self.visible_values(dim, snapshot))
        kept = [v for v in mapping if v in visible]
        if not kept:
            raise PermissionDenied("value_not_visible", "在您的权限范围内无匹配值")
        return kept
