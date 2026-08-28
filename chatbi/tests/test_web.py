"""第二阶段：Web API 端到端（真实 HTTP 端口，含多轮会话与权限路径）。"""
import json
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from web.server import AppState, Handler  # noqa: E402


@pytest.fixture(scope="module")
def base_url():
    Handler.app = AppState(trace_sink=None)   # 测试仅内存 trace，不落盘
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read().decode("utf-8")


def test_index_page(base_url):
    status, body = _get(base_url + "/")
    assert status == 200
    assert "ChatBI" in body


def test_ask_roundtrip(base_url):
    status, ans = _post(base_url + "/api/ask",
                        {"session_id": "s1", "principal": "u_hq", "text": "7月销售额"})
    assert status == 200 and ans["ok"]
    assert ans["columns"] == ["sales_amount"]
    assert ans["table"] and isinstance(ans["table"][0][0], float)
    assert ans["lineage"]["rls_fingerprint"]


def test_multi_turn_drill_in_session(base_url):
    _post(base_url + "/api/ask",
          {"session_id": "s2", "principal": "u_hq", "text": "7月销售额按区域拆一下"})
    status, ans = _post(base_url + "/api/ask",
                        {"session_id": "s2", "principal": "u_hq", "text": "再往下看"})
    assert status == 200 and ans["ok"]
    assert ans["columns"][0] == "province"


def test_permission_denied_via_api(base_url):
    status, ans = _post(base_url + "/api/ask",
                        {"session_id": "s3", "principal": "u_east", "text": "7月毛利率"})
    assert status == 200
    assert ans["ok"] is False and ans["gate"] == "denied"


def test_bad_request(base_url):
    status, body = _post(base_url + "/api/ask", {"session_id": "s4", "principal": "u_hq"})
    assert status == 400 and body["error"] == "missing_field"


def test_stats_endpoint(base_url):
    status, body = _get(base_url + "/api/stats")
    assert status == 200
    stats = json.loads(body)
    assert stats["queries"] >= 4
    assert "latency_p95_ms" in stats
