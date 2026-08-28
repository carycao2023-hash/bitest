"""可观测（方案 §9）：trace 埋点 + SLO 统计 + 校准漂移钩子（T9.1/T9.2）。

MVP 形态：进程内收集 + JSONL 落盘，无外部依赖；
生产替换 exporter 为 OTel/消息队列（事件结构即服务边界契约，保持不变）。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TraceEvent:
    """单轮问答的 trace 事件（阶段耗时单位 ms）。"""
    trace_id: str
    ts: float
    principal: str
    text: str
    intent: str = ""
    gate: str = ""
    ok: bool = False
    raw_confidence: float = 0.0
    calibrated: float = 0.0
    latency_ms: float = 0.0
    stages: dict = field(default_factory=dict)
    semantic_version: str = ""
    error: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class Tracer:
    """收集器：内存环形缓冲（看板用）+ 可选 JSONL 落盘（回放用）。"""

    def __init__(self, sink: Path | None = None, memory_size: int = 500):
        self.sink = sink
        self.events: list[TraceEvent] = []
        self._memory_size = memory_size
        self._lock = threading.Lock()

    def record(self, event: TraceEvent) -> None:
        with self._lock:
            self.events.append(event)
            if len(self.events) > self._memory_size:
                del self.events[:len(self.events) - self._memory_size]
            if self.sink:
                with self.sink.open("a", encoding="utf-8") as f:
                    f.write(event.to_json() + "\n")

    @staticmethod
    def new_trace_id() -> str:
        return uuid.uuid4().hex[:16]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(len(ordered) * p), len(ordered) - 1)
    return round(ordered[idx], 2)


class SloBoard:
    """SLO 统计（T9.2）：时延分位、成功率、门控分布、拒绝/澄清率。"""

    def __init__(self, events: list[TraceEvent]):
        self.events = events

    def summarize(self) -> dict:
        n = len(self.events)
        if n == 0:
            return {"queries": 0}
        latencies = [e.latency_ms for e in self.events]
        gates: dict[str, int] = {}
        for e in self.events:
            gates[e.gate or "none"] = gates.get(e.gate or "none", 0) + 1
        ok = sum(1 for e in self.events if e.ok)
        return {
            "queries": n,
            "success_rate": round(ok / n, 4),
            "latency_p50_ms": _percentile(latencies, 0.50),
            "latency_p95_ms": _percentile(latencies, 0.95),
            "latency_max_ms": round(max(latencies), 2),
            "gates": gates,
            "clarify_rate": round(gates.get("clarify", 0) / n, 4),
            "denied_rate": round(gates.get("denied", 0) / n, 4),
        }
