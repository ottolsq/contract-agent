"""界面与 API 之间的薄客户端：SSE 解析、错误映射。不需要 Streamlit。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui import api  # noqa: E402

REPORT = {"clauses": [{"clause_no": "第一条", "status": "ok", "risk_level": "high"}], "failures": []}


def test_import_normalizes_bracketed_ipv6_in_no_proxy():
    """Streamlit 进程不调用 get_settings()，导入客户端时也要规范化 NO_PROXY。"""
    env = os.environ | {"NO_PROXY": "localhost,[::1]", "no_proxy": "localhost,[::1]"}
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import os, ui.api; print(os.environ['NO_PROXY']); print(os.environ['no_proxy'])",
        ],
        cwd=ROOT,
        env=env,
        text=True,
    )

    assert out.split() == ["localhost,::1", "localhost,::1"]


def _sse(*events: object) -> bytes:
    lines = [f"data: {json.dumps(event, ensure_ascii=False)}" for event in events]
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")


def test_parse_event_reads_data_line():
    assert api.parse_event('data: {"a": 1}') == {"a": 1}


@pytest.mark.parametrize("line", ["", "event: x", "data: ", "data: [DONE]", "data: 不是 JSON"])
def test_parse_event_ignores_noise(line):
    assert api.parse_event(line) is None


def test_iter_events_filters_and_keeps_order():
    lines = ['data: {"n": 1}', "garbage", 'data: {"n": 2}', "data: [DONE]"]
    assert [event["n"] for event in api.iter_events(lines)] == [1, 2]


def test_stream_review_yields_all_events():
    body = _sse(
        {"stage": {"name": "classify", "detail": "external"}},
        {"clause": {"index": 1, "total": 2, "clause_no": "第一条"}},
        {"report": REPORT},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/review/stream"
        assert json.loads(request.content)["contract_type"] == "auto"
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    events = list(api.stream_review("第一条 甲方付款。", client=_client(handler)))

    assert [list(event)[0] for event in events] == ["stage", "clause", "report"]
    assert events[-1]["report"]["clauses"][0]["clause_no"] == "第一条"


def test_stream_review_surfaces_error_event():
    body = _sse({"error": "审查失败，请稍后重试"})

    client = _client(lambda request: httpx.Response(200, content=body))
    with pytest.raises(api.ApiError, match="审查失败"):
        list(api.stream_review("合同", client=client))


@pytest.mark.parametrize(
    ("status", "hint"),
    [(422, "不合法"), (503, "LLM_API_KEY"), (500, "500")],
)
def test_stream_review_maps_status_codes(status, hint):
    client = _client(lambda request: httpx.Response(status))
    with pytest.raises(api.ApiError, match=hint):
        list(api.stream_review("合同", client=client))


def test_stream_review_wraps_connection_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(api.ApiError, match="连接审查服务失败"):
        list(api.stream_review("合同", client=_client(handler)))


def test_ask_followup_returns_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["question"] == "第一条为什么高风险？"
        assert payload["report"]["clauses"]
        return httpx.Response(200, json={"answer": "  因为试用期超限。  "})

    answer = api.ask_followup("第一条为什么高风险？", REPORT, client=_client(handler))

    assert answer == "因为试用期超限。"


def test_ask_followup_strips_clause_text():
    """追问只发结构化字段：条款原文不随请求重传。"""
    report = {
        "clauses": [
            {
                "clause_no": "第一条",
                "text": "RAW-CLAUSE-MARKER",
                "status": "ok",
                "risk_level": "high",
            }
        ],
        "failures": [],
    }
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"answer": "ok"})

    api.ask_followup("为什么？", report, client=_client(handler))

    body = json.dumps(captured, ensure_ascii=False)
    assert "RAW-CLAUSE-MARKER" not in body
    assert "text" not in captured["report"]["clauses"][0]
    assert captured["report"]["clauses"][0]["clause_no"] == "第一条"


@pytest.mark.parametrize(("status", "hint"), [(422, "不合法"), (503, "模型 Key"), (502, "502")])
def test_ask_followup_maps_errors(status, hint):
    client = _client(lambda request: httpx.Response(status))
    with pytest.raises(api.ApiError, match=hint):
        api.ask_followup("问", REPORT, client=client)


def test_health_reports_false_when_unreachable(monkeypatch):
    def boom(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(api.httpx, "get", boom)
    assert api.health("http://127.0.0.1:1") is False


def test_ask_followup_sends_only_recent_history():
    """HTTP 请求体只带最近 6 条历史，长对话不会越滚越大。"""
    history = []
    for index in range(20):
        history.append({"role": "user", "content": f"问题{index}"})
        history.append({"role": "assistant", "content": f"答{index}"})
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"answer": "ok"})

    api.ask_followup("继续", REPORT, history=history, client=_client(handler))

    assert len(captured["history"]) == 6
    assert captured["history"][-1]["content"] == "答19"
