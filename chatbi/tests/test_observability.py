"""第二阶段：可观测（Tracer 环形缓冲/落盘 + SLO 统计 + 编排层埋点）。"""
import json

from chatbi.observability import SloBoard, TraceEvent, Tracer
from chatbi.permissions import Principal


def _event(i, latency=10.0, gate="direct", ok=True):
    return TraceEvent(trace_id=f"t{i}", ts=float(i), principal="u", text=f"q{i}",
                      gate=gate, ok=ok, latency_ms=latency)


def test_tracer_ring_buffer(scratch):
    sink = scratch / "traces.jsonl"
    tracer = Tracer(sink=sink, memory_size=3)
    for i in range(5):
        tracer.record(_event(i))
    assert len(tracer.events) == 3
    assert [e.trace_id for e in tracer.events] == ["t2", "t3", "t4"]
    lines = sink.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    assert json.loads(lines[0])["trace_id"] == "t0"


def test_slo_summary_percentiles_and_rates():
    events = [_event(i, latency=float(i + 1)) for i in range(9)]
    events.append(_event(9, gate="clarify", ok=False))
    board = SloBoard(events)
    s = board.summarize()
    assert s["queries"] == 10
    assert s["latency_p50_ms"] == 6.0
    assert s["latency_p95_ms"] == 10.0
    assert s["success_rate"] == 0.9
    assert s["clarify_rate"] == 0.1
    assert s["gates"]["direct"] == 9


def test_slo_empty():
    assert SloBoard([]).summarize() == {"queries": 0}


def test_orchestrator_emits_trace(domain, scratch):
    from datetime import date
    from pathlib import Path

    from chatbi.orchestrator import Orchestrator

    orch = Orchestrator(domain, Path(__file__).resolve().parent.parent / "data" / "sales.db",
                        tracer=Tracer(sink=scratch / "t.jsonl"))
    principal = Principal("u_hq", roles=("hq_analyst",), clearance="internal")
    orch.ask("7月销售额", principal, today=date(2026, 8, 25))
    assert len(orch.tracer.events) == 1
    e = orch.tracer.events[0]
    assert e.ok and e.gate in {"direct", "annotate"}
    assert e.latency_ms > 0
    assert "nlu_ms" in e.stages and "compile_ms" in e.stages and "exec_ms" in e.stages
    assert e.semantic_version
