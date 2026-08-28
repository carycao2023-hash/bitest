"""第二阶段：LLM NLU（mock OpenAI 兼容服务验证契约，无需真实密钥）。"""
import json
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from chatbi.llm import LLMNlu, NluFailure
from chatbi.nlu import RuleNlu

TODAY = date(2026, 8, 25)


class _MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.server.last_request = json.loads(
            self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
        body = json.dumps({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "query_slots",
                          "arguments": self.server.response_args}}]}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # noqa: A002
        pass


@pytest.fixture()
def mock_llm():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def _nlu(domain, server):
    return LLMNlu(domain, base_url=f"http://127.0.0.1:{server.server_address[1]}",
                  api_key="test-key", model="mock-model")


def test_llm_slot_mapping(domain, mock_llm):
    mock_llm.response_args = json.dumps({
        "intent": "metric_query", "metric": "sales_amount", "group_by": ["region"],
        "filters": [{"dim": "region", "op": "=", "value": "华东"}],
        "time_expr": "上个月", "confidence": 0.9})
    result = _nlu(domain, mock_llm).parse("帮我看看", TODAY)
    assert result.intent == "metric_query"
    assert result.metrics == ["sales_amount"]
    assert result.group_by == ["region"]
    assert result.filters == [{"dim": "region", "op": "=", "value": "华东"}]
    assert (str(result.time_range.start), str(result.time_range.end)) == \
        ("2026-07-01", "2026-07-31")
    assert result.raw_confidence == 0.9
    assert "source:llm" in result.matched


def test_llm_multi_metric_mapping(domain, mock_llm):
    """metrics 数组：多指标问法保留提问顺序。"""
    mock_llm.response_args = json.dumps({
        "intent": "metric_query",
        "metrics": ["order_cnt", "sales_amount", "aov"],
        "filters": [{"dim": "region", "op": "=", "value": "华北"}],
        "time_expr": "上个月", "confidence": 0.9})
    result = _nlu(domain, mock_llm).parse("华北上个月的订单量、销售额及单均价", TODAY)
    assert result.metrics == ["order_cnt", "sales_amount", "aov"]
    assert "source:llm" in result.matched


def test_llm_rejects_illegal_asset_strict(domain, mock_llm):
    """严格模式：编造指标 → 资产校验失败 → NluFailure，不回退规则。"""
    mock_llm.response_args = json.dumps(
        {"intent": "metric_query", "metric": "nonexistent_metric", "confidence": 0.9})
    with pytest.raises(NluFailure) as ei:
        _nlu(domain, mock_llm).parse("上个月销售额", TODAY)
    assert ei.value.kind == "asset"


def test_llm_illegal_asset_falls_back_in_cascade(domain, mock_llm):
    """级联模式（配置 fallback，评测对比用）：失败回退规则。"""
    mock_llm.response_args = json.dumps(
        {"intent": "metric_query", "metric": "nonexistent_metric", "confidence": 0.9})
    nlu = _nlu(domain, mock_llm)
    nlu.fallback = RuleNlu(domain)
    result = nlu.parse("上个月销售额", TODAY)
    assert result.metrics == ["sales_amount"]           # 规则结果
    assert "source:fallback_rule" in result.matched


def test_llm_network_failure_strict(domain):
    """严格模式：网络不可达 → NluFailure(network)，不回退规则。"""
    nlu = LLMNlu(domain, base_url="http://127.0.0.1:1", api_key="x")
    with pytest.raises(NluFailure) as ei:
        nlu.parse("上个月销售额", TODAY)
    assert ei.value.kind == "network"


def test_unconfigured_strict_raises_config(domain, monkeypatch):
    """严格模式：未配置 → NluFailure(config)，不产生网络调用。"""
    import os
    from pathlib import Path as _Path

    import chatbi.llm as llm_mod
    for var in ("CHATBI_LLM_BASE_URL", "CHATBI_LLM_API_KEY", "CHATBI_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm_mod, "DOTENV_PATH", _Path("nonexistent/.env"))
    with pytest.raises(NluFailure) as ei:
        LLMNlu(domain).parse("上个月销售额", TODAY)
    assert ei.value.kind == "config"


def test_llm_help_intent_without_metric(domain, mock_llm):
    """帮助类问题：intent=help 且无指标槽位，不触发资产校验。"""
    mock_llm.response_args = json.dumps({"intent": "help", "confidence": 0.9})
    result = _nlu(domain, mock_llm).parse("你可以做什么？", TODAY)
    assert result.intent == "help" and result.metrics == []
    assert "source:llm" in result.matched


def test_llm_dim_list_mapping(domain, mock_llm):
    """成员列举：intent=dim_list，目标维度在 group_by。"""
    mock_llm.response_args = json.dumps({
        "intent": "dim_list", "metric": "order_cnt", "group_by": ["city"],
        "filters": [{"dim": "region", "op": "=", "value": "华东"}],
        "confidence": 0.9})
    result = _nlu(domain, mock_llm).parse("华东含哪些城市？", TODAY)
    assert result.intent == "dim_list" and result.group_by == ["city"]


def test_candidates_stay_asset_bound(domain, mock_llm):
    """澄清候选始终来自语义资产集（第三轮 #24），与 LLM 无关。"""
    llm, rule = _nlu(domain, mock_llm), RuleNlu(domain)
    assert llm.metric_clarification_candidates("销售") == \
        rule.metric_clarification_candidates("销售")


def test_llm_intent_alias_normalized(domain):
    """模型偶发输出的近义意图（capability 等）→ 确定性归一为 help。"""
    nlu = LLMNlu(domain, base_url="http://127.0.0.1:1", api_key="x")
    result = nlu._map_slots({"intent": "capability", "confidence": 0.9},
                            "我可以问哪些范围的问题", TODAY)
    assert result.intent == "help"


def test_llm_drill_down_without_metric(domain, mock_llm):
    """追问下钻可省略指标：drill_down + 目标维度，承接上一轮。"""
    mock_llm.response_args = json.dumps(
        {"intent": "drill_down", "group_by": ["region"], "confidence": 0.85})
    result = _nlu(domain, mock_llm).parse("按区域拆一下", TODAY)
    assert result.intent == "drill_down"
    assert result.metrics == [] and result.group_by == ["region"]
    assert result.raw_confidence == 0.85
    assert "source:llm" in result.matched


def test_llm_parse_sends_dialogue_context(domain, mock_llm):
    """上一轮上下文注入 user 消息；无上下文时保持原文（区分首轮与追问）。"""
    mock_llm.response_args = json.dumps(
        {"intent": "drill_down", "group_by": ["channel"], "confidence": 0.9})
    ctx = "上一轮查询：指标=销售额，时间=2026-07-01 ~ 2026-07-31，按区域拆分"
    result = _nlu(domain, mock_llm).parse("按渠道拆", TODAY, ctx)
    assert result.intent == "drill_down" and result.group_by == ["channel"]
    user_msg = mock_llm.last_request["messages"][-1]["content"]
    assert "会话上下文" in user_msg and "指标=销售额" in user_msg
    _nlu(domain, mock_llm).parse("上半年销售额", TODAY)
    assert mock_llm.last_request["messages"][-1]["content"] == "上半年销售额"


def test_normalize_arguments_tolerant():
    """arguments 容错：dict 直返；```json 代码块剥离后解析。"""
    from chatbi.llm import _normalize_arguments
    assert _normalize_arguments({"intent": "help"}) == {"intent": "help"}
    assert _normalize_arguments('{"intent": "help"}') == {"intent": "help"}
    assert _normalize_arguments('```json\n{"intent": "help"}\n```') == {"intent": "help"}
