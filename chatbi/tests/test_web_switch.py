"""Web NLU 切换：默认规则；未配置时请求 LLM 直接报错；配置后 LLM 完全接管（失败不回退规则）。"""
import json
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import web.server as ws  # noqa: E402
from web.server import AppState, Handler  # noqa: E402
import chatbi.llm as llm_mod  # noqa: E402


class _MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        args = json.dumps({"intent": "metric_query", "metric": "sales_amount",
                           "time_expr": "7月", "confidence": 0.9})
        body = json.dumps({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "query_slots", "arguments": args}}]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # noqa: A002
        pass


@pytest.fixture(scope="module")
def mock_llm():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _serve(app):
    Handler.app = app
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode("utf-8"))


def _get(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read().decode("utf-8"))


def test_default_rule_and_unconfigured_error(scratch):
    server = _serve(AppState(trace_sink=None, enable_llm=False,
                             feedback_sink=scratch / "fb1.jsonl"))
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        info = _get(base + "/api/nlu")
        assert info["llm_available"] is False and info["default"] == "rule"

        ans = _post(base + "/api/ask", {"session_id": "s1", "principal": "u_hq",
                                        "text": "7月销售额"})
        assert ans["nlu"] == "rule"

        # 未配置仍请求 LLM → 直接报错，不静默回退规则
        ans = _post(base + "/api/ask", {"session_id": "s1", "principal": "u_hq",
                                        "text": "7月销售额", "nlu": "llm"})
        assert ans["nlu"] == "llm" and ans["ok"] is False
        assert ans["gate"] == "error" and "未配置" in ans["reply"]
    finally:
        server.shutdown()


def test_llm_mode_when_configured(scratch, mock_llm, monkeypatch):
    # 同时 patch chatbi.llm 的解析入口，保证 LLMNlu 也指向 mock（测试不依赖真实 API）
    cfg = {"CHATBI_LLM_BASE_URL": mock_llm, "CHATBI_LLM_API_KEY": "k",
           "CHATBI_LLM_MODEL": "mock-model", "CHATBI_LLM_EXTRA_JSON": ""}
    monkeypatch.setattr(ws, "resolve_llm_config", lambda: dict(cfg))
    monkeypatch.setattr(llm_mod, "resolve_llm_config", lambda: dict(cfg))
    server = _serve(AppState(trace_sink=None, feedback_sink=scratch / "fb2.jsonl"))
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        info = _get(base + "/api/nlu")
        assert info["llm_available"] is True and info["model"] == "mock-model"

        ans = _post(base + "/api/ask", {"session_id": "s2", "principal": "u_hq",
                                        "text": "7月销售额", "nlu": "llm"})
        assert ans["nlu"] == "llm" and ans["ok"] is True and ans["table"]
        assert ans["nlu_note"] == ""

        ans = _post(base + "/api/ask", {"session_id": "s2", "principal": "u_hq",
                                        "text": "7月销售额", "nlu": "rule"})
        assert ans["nlu"] == "rule" and ans["ok"] is True
    finally:
        server.shutdown()


class _FailHandler(BaseHTTPRequestHandler):
    """模拟 LLM 服务：一律返回 500。"""

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(500)
        self.end_headers()

    def log_message(self, fmt, *args):  # noqa: A002
        pass


def test_llm_failure_not_taken_over_by_rule(scratch, monkeypatch):
    """严格模式：LLM 返回 500 → 显式报错，不静默回退规则。"""
    fail = ThreadingHTTPServer(("127.0.0.1", 0), _FailHandler)
    Thread(target=fail.serve_forever, daemon=True).start()
    cfg = {"CHATBI_LLM_BASE_URL": f"http://127.0.0.1:{fail.server_address[1]}",
           "CHATBI_LLM_API_KEY": "k", "CHATBI_LLM_MODEL": "mock-model",
           "CHATBI_LLM_EXTRA_JSON": ""}
    monkeypatch.setattr(ws, "resolve_llm_config", lambda: dict(cfg))
    monkeypatch.setattr(llm_mod, "resolve_llm_config", lambda: dict(cfg))
    server = _serve(AppState(trace_sink=None, feedback_sink=scratch / "fb3.jsonl"))
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        ans = _post(base + "/api/ask", {"session_id": "s3", "principal": "u_hq",
                                        "text": "7月销售额", "nlu": "llm"})
        assert ans["nlu"] == "llm" and ans["ok"] is False
        assert ans["gate"] == "error" and "切回规则 NLU" in ans["reply"]
    finally:
        server.shutdown()
        fail.shutdown()


def test_help_question_rule_mode(scratch):
    """帮助类问题（你可以做什么/怎么追问）：直接返回能力说明，不走门控。"""
    server = _serve(AppState(trace_sink=None, enable_llm=False,
                             feedback_sink=scratch / "fb4.jsonl"))
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for text in ("你可以做什么？", "我还可以怎么追问？"):
            ans = _post(base + "/api/ask", {"session_id": "s4", "principal": "u_hq",
                                            "text": text})
            assert ans["ok"] is True and ans["intent"] == "help"
            assert ans["gate"] == "help" and ans["reply"]
    finally:
        server.shutdown()
