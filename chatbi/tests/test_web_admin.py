"""Web 反馈闭环 + 语义层管理台端点（独立域文件副本，不污染真实语义层）。"""
import json
import shutil
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from web.server import AppState, Handler  # noqa: E402


@pytest.fixture(scope="module")
def workdir():
    d = ROOT / ".test_tmp_web"
    shutil.rmtree(d, ignore_errors=True)
    (d / "semantic").mkdir(parents=True)
    shutil.copy2(ROOT / "semantic" / "sales_domain.yaml",
                 d / "semantic" / "sales_domain.yaml")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def base_url(workdir):
    Handler.app = AppState(trace_sink=None, rate_capacity=200,
                           domain_path=workdir / "semantic" / "sales_domain.yaml",
                           admin_token="t0p",
                           feedback_sink=workdir / "feedback.jsonl")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _post(url, payload, headers=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json",
                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read().decode("utf-8")


def test_ask_returns_trace_id_and_feedback_roundtrip(base_url):
    status, ans = _post(base_url + "/api/ask",
                        {"session_id": "fb1", "principal": "u_hq", "text": "7月销售额"})
    assert status == 200 and ans["trace_id"]

    status, out = _post(base_url + "/api/feedback", {
        "trace_id": ans["trace_id"], "session_id": "fb1", "principal": "u_hq",
        "text": "7月销售额", "verdict": "up",
        "raw_confidence": ans["raw_confidence"], "calibrated": ans["calibrated"]})
    assert status == 200 and out["ok"]
    assert out["summary"]["total"] == 1 and out["summary"]["up"] == 1

    status, body = _get(base_url + "/api/feedback")
    assert status == 200 and json.loads(body)["total"] == 1

    pairs = Handler.app.feedback.pairs_for_calibration()
    assert pairs == [(ans["raw_confidence"], True)]


def test_feedback_rejects_bad_verdict(base_url):
    status, body = _post(base_url + "/api/feedback",
                         {"trace_id": "x", "verdict": "maybe"})
    assert status == 400 and body["error"] == "bad_verdict"


def test_admin_page_and_domain_get(base_url):
    status, body = _get(base_url + "/admin")
    assert status == 200 and "语义层管理台" in body
    status, body = _get(base_url + "/api/domain")
    domain = json.loads(body)
    assert domain["version_tag"]
    assert any(m["name"] == "sales_amount" for m in domain["metrics"])


def test_metric_upsert_requires_token(base_url):
    status, body = _post(base_url + "/api/domain/metric",
                         {"name": "x1", "display_name": "x", "expr": "SUM(pay_amount)",
                          "model": "dwd_order_detail"})
    assert status == 403 and body["error"] == "admin_token_required"


def test_metric_upsert_invalid_expr_rejected(base_url):
    status, body = _post(base_url + "/api/domain/metric",
                         {"name": "bad_m", "display_name": "坏", "expr": "pay_amount + 1",
                          "model": "dwd_order_detail"},
                         headers={"X-Admin-Token": "t0p"})
    assert status == 400 and "聚合表达式" in body["message"]


def test_metric_upsert_success_and_hot_reload(base_url):
    status, body = _post(base_url + "/api/domain/metric",
                         {"name": "refund_amount", "display_name": "退款金额",
                          "expr": "SUM(pay_amount)", "model": "dwd_order_detail",
                          "filters": ["is_refund = 1"]},
                         headers={"X-Admin-Token": "t0p"})
    assert status == 200 and body["ok"] and body["version_tag"].startswith("sl-")
    assert Path(body["backup"]).exists()

    status, body = _get(base_url + "/api/domain")
    domain = json.loads(body)
    assert any(m["name"] == "refund_amount" for m in domain["metrics"])
    assert domain["version_tag"].startswith("sl-")

    # 热更新：新指标立即可问
    status, ans = _post(base_url + "/api/ask",
                        {"session_id": "fb2", "principal": "u_hq", "text": "7月退款金额"})
    assert status == 200 and ans["ok"] is True
    assert ans["table"][0][0] >= 0
