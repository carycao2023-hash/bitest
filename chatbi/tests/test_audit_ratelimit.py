"""第二阶段：审计日志 + 限流。"""
import json
import urllib.error
import urllib.request
from datetime import date
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from chatbi.audit import AuditLog
from chatbi.orchestrator import Orchestrator
from chatbi.permissions import Principal
from chatbi.ratelimit import TokenBucketLimiter

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 8, 25)
HQ = Principal("u_hq", roles=("hq_analyst",), clearance="internal")


def test_audit_records_denied_and_success(domain, scratch):
    audit = AuditLog(scratch / "audit.jsonl")
    orch = Orchestrator(domain, ROOT / "data" / "sales.db", audit=audit)
    orch.ask("7月毛利率", HQ, today=TODAY)          # 资产级拒绝
    orch.ask("7月销售额", HQ, today=TODAY)          # 成功
    records = audit.read_all()
    assert len(records) == 2
    denied = records[0]
    assert denied["gate"] == "denied" and denied["ok"] is False
    assert denied["principal"] == "u_hq" and denied["note"]
    ok_rec = records[1]
    assert ok_rec["ok"] is True and ok_rec["metrics"] == ["sales_amount"]
    assert ok_rec["rls_fingerprint"]


def test_token_bucket_capacity_and_refill():
    limiter = TokenBucketLimiter(capacity=3, refill_per_sec=1.0)
    t0 = 1000.0
    assert [limiter.allow("k", now=t0) for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("k", now=t0 + 1.5)      # 补充 1.5 令牌 → 允许 1 次
    assert not limiter.allow("k", now=t0 + 1.5)  # 立即再用 → 拒绝
    assert limiter.allow("other", now=t0)        # 键隔离


def test_web_rate_limit_returns_429():
    import sys
    sys.path.insert(0, str(ROOT))
    from web.server import AppState, Handler

    class _Server(ThreadingHTTPServer):
        request_queue_size = 50   # 突发连接防积压溢出

    Handler.app = AppState(trace_sink=None, rate_capacity=3)
    server = _Server(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/ask"
    payload = json.dumps({"session_id": "rl", "principal": "u_hq",
                          "text": "7月销售额"}).encode("utf-8")
    codes = []
    for _ in range(6):
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                codes.append(r.status)
        except urllib.error.HTTPError as e:
            codes.append(e.code)
            assert json.loads(e.read().decode("utf-8"))["error"] == "rate_limited"
        except ConnectionError:
            import time as _time
            _time.sleep(0.2)      # 偶发连接拥塞重试一次
            with urllib.request.urlopen(req, timeout=5) as r:
                codes.append(r.status)
    server.shutdown()
    assert codes.count(200) == 3
    assert codes.count(429) == 3
