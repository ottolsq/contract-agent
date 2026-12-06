"""/api/ask/stream：事件顺序、引用负载、失败处理、参数校验、检索日志。"""

from __future__ import annotations

import json
import logging

import pytest
from httpx import ASGITransport, AsyncClient

from contract_agent import config, main
from contract_agent.vectorstore import Hit

# 默认 fixture 会把 _citation_report 替换掉，这里先存下真实实现供引用用例使用
_REAL_CITATION_REPORT = main._citation_report

PAYLOAD = {"question": "试用期能设多长？", "contract_type": "internal", "top_k": 2}


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    test_settings = config.Settings(
        _env_file=None, llm_api_key="test-key", warmup_on_startup=False
    )
    monkeypatch.setattr(config, "get_settings", lambda: test_settings)
    monkeypatch.setattr(main, "get_settings", lambda: test_settings)
    # 默认不碰真实索引；需要空索引的用例自行覆盖
    monkeypatch.setattr(main.vectorstore, "count", lambda *args, **kwargs: 1907)
    # 默认不读真实语料；引用相关用例自行覆盖
    monkeypatch.setattr(main, "_citation_report", lambda answer, settings: None)
    yield test_settings


def make_hit(**overrides) -> Hit:
    data = {
        "law": "中华人民共和国劳动合同法",
        "article": "第十九条",
        "article_no": 19,
        "chapter": "第二章",
        "text": "劳动合同期限三个月以上不满一年的，试用期不得超过一个月。",
        "domain": "labor",
        "source": "flk",
        "similarity": 0.8123,
    }
    data.update(overrides)
    return Hit(**data)


def _events(body: str) -> list[object]:
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


async def _post(monkeypatch, *, hits=None, retrieve_error=None, stream=None, payload=None):
    if retrieve_error is not None:

        async def fake_retrieve(*args, **kwargs):
            raise retrieve_error

    else:
        hits = hits if hits is not None else [make_hit()]

        async def fake_retrieve(*args, **kwargs):
            return hits

    monkeypatch.setattr(main, "aretrieve", fake_retrieve)

    if stream is not None:
        monkeypatch.setattr(main, "stream_chat", stream)

    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/api/ask/stream", json=payload or PAYLOAD)


async def test_references_are_emitted_before_tokens(monkeypatch):
    async def fake_stream(settings, messages, **kwargs):
        yield "试用期"
        yield "不得超过六个月"

    response = await _post(monkeypatch, stream=fake_stream)

    assert response.status_code == 200
    events = _events(response.text)
    assert "references" in events[0]
    assert events[1] == {"delta": "试用期"}
    assert events[2] == {"delta": "不得超过六个月"}
    assert events[-1] == "[DONE]"


async def test_references_payload_has_citation_fields(monkeypatch):
    async def fake_stream(settings, messages, **kwargs):
        yield "ok"

    response = await _post(monkeypatch, stream=fake_stream)

    reference = _events(response.text)[0]["references"][0]
    assert reference["law"] == "中华人民共和国劳动合同法"
    assert reference["article"] == "第十九条"
    assert reference["article_no"] == 19
    assert reference["domain"] == "labor"
    assert reference["similarity"] == 0.8123
    assert "试用期不得超过" in reference["text"]


async def test_empty_hits_still_return_references_event(monkeypatch):
    async def fake_stream(settings, messages, **kwargs):
        yield "依据现有法条无法确定"

    response = await _post(monkeypatch, hits=[], stream=fake_stream)

    events = _events(response.text)
    assert events[0] == {"references": []}
    assert events[-1] == "[DONE]"


async def test_empty_index_reports_operational_error(monkeypatch):
    """索引为空和"确实没匹配到"必须区分，否则会被误判成法条不覆盖。"""

    async def fake_stream(settings, messages, **kwargs):
        yield "不应被调用"

    monkeypatch.setattr(main.vectorstore, "count", lambda *args, **kwargs: 0)

    response = await _post(monkeypatch, hits=[], stream=fake_stream)

    assert _events(response.text) == [
        {"error": "知识库索引为空，请先运行 scripts/build_index.py --rebuild"}
    ]


async def test_retrieval_failure_returns_error_without_references(monkeypatch):
    response = await _post(monkeypatch, retrieve_error=RuntimeError("chroma down"))

    events = _events(response.text)
    assert events == [{"error": "检索失败，请稍后重试"}]
    assert "[DONE]" not in response.text


async def test_stream_failure_keeps_partial_output(monkeypatch):
    async def broken_stream(settings, messages, **kwargs):
        yield "试用期"
        raise ConnectionError("upstream closed")

    response = await _post(monkeypatch, stream=broken_stream)

    events = _events(response.text)
    assert "references" in events[0]
    assert events[1] == {"delta": "试用期"}
    assert events[-1] == {"error": "模型服务调用失败，请稍后重试"}
    assert "[DONE]" not in response.text


async def test_missing_api_key_returns_503(monkeypatch):
    from contract_agent import config as config_module

    no_key = config_module.Settings(_env_file=None, llm_api_key="", warmup_on_startup=False)
    monkeypatch.setattr(main, "get_settings", lambda: no_key)

    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/ask/stream", json=PAYLOAD)

    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "问", "contract_type": "unknown"},
        {"question": "问", "top_k": 0},
        {"question": "问", "top_k": 100},
        {"question": ""},
        {"question": "   "},
        {"question": "\n\t "},
    ],
)
async def test_invalid_payload_is_rejected(monkeypatch, payload):
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/ask/stream", json=payload)

    assert response.status_code == 422


async def test_retrieval_is_logged_with_trace_id(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="contract_agent")

    async def fake_stream(settings, messages, **kwargs):
        yield "ok"

    await _post(monkeypatch, stream=fake_stream)

    records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "contract_agent"
    ]
    retrieve = next(r for r in records if r["event"] == "retrieve")

    assert retrieve["contract_type"] == "internal"
    assert retrieve["top_k"] == 2
    assert retrieve["hits"] == ["中华人民共和国劳动合同法#19"]
    assert retrieve["top_similarity"] == 0.8123
    assert retrieve["trace_id"]


def _citations_payload(events: list[object]) -> dict | None:
    for event in events:
        if isinstance(event, dict) and "citations" in event:
            return event["citations"]
    return None


async def test_citations_event_reports_valid_reference(monkeypatch):
    monkeypatch.setattr(main, "_citation_report", _REAL_CITATION_REPORT)

    async def fake_stream(settings, messages, **kwargs):
        yield "依据《中华人民共和国劳动合同法》第十九条，试用期不得超过六个月。"

    response = await _post(monkeypatch, stream=fake_stream)
    events = _events(response.text)

    payload = _citations_payload(events)
    assert payload is not None
    assert payload["total"] == 1
    assert payload["valid"] == 1
    assert payload["invalid"] == 0
    assert payload["accuracy"] == 1.0
    assert payload["has_valid"] is True
    assert "invalid_refs" not in payload
    # 引用校验必须在正文之后、[DONE] 之前
    assert events[-1] == "[DONE]"
    citation_event = next(e for e in events if isinstance(e, dict) and "citations" in e)
    assert events.index(citation_event) == len(events) - 2


async def test_citations_event_lists_invalid_reference(monkeypatch):
    monkeypatch.setattr(main, "_citation_report", _REAL_CITATION_REPORT)

    async def fake_stream(settings, messages, **kwargs):
        yield "依据《中华人民共和国劳动合同法》第九百九十九条。"

    response = await _post(monkeypatch, stream=fake_stream)

    payload = _citations_payload(_events(response.text))
    assert payload["invalid"] == 1
    assert payload["accuracy"] == 0.0
    assert payload["has_valid"] is False
    assert payload["invalid_refs"] == [
        {"law": "中华人民共和国劳动合同法", "article_no": 999}
    ]


async def test_answer_without_citations_reports_zero(monkeypatch):
    monkeypatch.setattr(main, "_citation_report", _REAL_CITATION_REPORT)

    async def fake_stream(settings, messages, **kwargs):
        yield "依据现有法条无法确定。"

    response = await _post(monkeypatch, stream=fake_stream, hits=[])

    payload = _citations_payload(_events(response.text))
    assert payload["total"] == 0
    assert payload["accuracy"] is None
    assert payload["has_valid"] is False


async def test_citation_failure_degrades_without_breaking_stream(monkeypatch):
    def boom(answer, settings):
        raise RuntimeError("corpus unreadable")

    monkeypatch.setattr(main, "_citation_report", boom)

    async def fake_stream(settings, messages, **kwargs):
        yield "试用期"

    response = await _post(monkeypatch, stream=fake_stream)
    events = _events(response.text)

    assert _citations_payload(events) is None
    assert events[-1] == "[DONE]"


async def test_citations_are_logged(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="contract_agent")
    monkeypatch.setattr(main, "_citation_report", _REAL_CITATION_REPORT)

    async def fake_stream(settings, messages, **kwargs):
        yield "《中华人民共和国劳动合同法》第十九条"

    await _post(monkeypatch, stream=fake_stream)

    records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "contract_agent"
    ]
    citation_log = next(r for r in records if r["event"] == "citations")
    assert citation_log["total"] == 1
    assert citation_log["valid"] == 1
    assert citation_log["accuracy"] == 1.0

    done_log = next(r for r in records if r["event"] == "ask_done")
    assert done_log["citations"] == 1
