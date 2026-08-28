"""多轮对话状态机（方案 §2.3）：槽位继承、下钻承接、版本钉住（第二轮 #11）。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .metamodel import SemanticDomain
from .nlu import REPLACE_PATTERN


@dataclass
class DialogueState:
    last_plan: dict | None = None
    pinned_semantic_version: str = ""
    entity_memory: dict[str, str] = field(default_factory=dict)
    pending_clarification: dict | None = None
    turns: int = 0

    def pin_version(self, domain: SemanticDomain) -> None:
        if not self.pinned_semantic_version:
            self.pinned_semantic_version = domain.version_tag

    def version_drift(self, domain: SemanticDomain) -> bool:
        return bool(self.pinned_semantic_version) and self.pinned_semantic_version != domain.version_tag


def next_drill_dim(domain: SemanticDomain, group_by: list[str]) -> str | None:
    """承接式下钻："再往下看" → 当前维度层级的下一级（§7.2）。"""
    if not group_by:
        return None
    current = group_by[-1]
    dim = domain.dimensions.get(current)
    if dim and dim.hierarchy:
        idx = dim.hierarchy.index(current) if current in dim.hierarchy else -1
        if 0 <= idx < len(dim.hierarchy) - 1:
            return dim.hierarchy[idx + 1]
    # 层级链常锚定在顶层维度上：在其他维度的 hierarchy 中定位 current 的下一级
    for d in domain.dimensions.values():
        if current in d.hierarchy:
            idx = d.hierarchy.index(current)
            if idx < len(d.hierarchy) - 1:
                return d.hierarchy[idx + 1]
    children = [d.name for d in domain.dimensions.values() if d.level_of == current]
    return children[0] if children else None


def apply_slot_replacement(state: DialogueState, value_surface: str,
                           value_index: dict[str, tuple[str, str]]) -> dict | None:
    """"那华南呢？" → 复制 last_plan，仅替换对应维度的过滤值。"""
    if not state.last_plan or value_surface not in value_index:
        return None
    dim, value = value_index[value_surface]
    plan = {**state.last_plan,
            "filters": [f for f in state.last_plan.get("filters", []) if f["dim"] != dim]}
    plan["filters"] = plan["filters"] + [{"dim": dim, "op": "=", "value": value}]
    return plan


def echo_understanding(plan: dict, domain: SemanticDomain) -> str:
    """理解回显：让用户可即时纠错（§2.3）。"""
    parts = []
    for f in plan.get("filters", []):
        dim = domain.dimensions.get(f["dim"])
        if dim and dim.type == "time" and f["op"] == "range":
            parts.append(f"{f['value'][0]} ~ {f['value'][1]}")
        elif f["op"] == "=":
            parts.append(str(f["value"]))
    for g in plan.get("group_by", []):
        dim_obj = domain.dimensions.get(g.partition("@")[0])
        parts.append(f"按{dim_obj.display_name if dim_obj else g}")
    return "（继续看 " + "、".join(parts) + "）" if parts else ""
