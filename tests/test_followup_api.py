"""/api/followup：请求校验、缺 Key、模型故障映射。"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from contract_agent import config, main

REPORT = {
    "clauses": [
        {
            "clause_no": "第一条",
            "status": "ok",
            "risk_level": "high",
            "basis": [{"law": "中华人民共和国劳动合同法", "article_no": 19}],
            "reasoning": "理由",
            "suggestion": "建议",
        }
    ],
    "summary": {"text": "整体结论", "counts": {"high": 1}},
    "failures": [],
}
PAYLOAD = {"question": "第一条为什么高风险？", "report": REPORT}


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    test_settings = config.Settings(
        _env_file=None, llm_api_key="test-key", warmup_on_startup=False
    )
    monkeypatch.setattr(config, "get_settings", lambda: test_settings)
    monkeypatch.setattr(main, "get_settings", lambda: test_settings)
    yield test_settings


async def _post(payload=None):
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/api/followup", json=payload or PAYLOAD)


async def test_returns_answer(monkeypatch):
    async def fake_answer(question, report, settings, **kwargs):
        return "第一条为高风险，依据《劳动合同法》第十九条。"

    monkeypatch.setattr(main, "answer_followup", fake_answer)

    response = await _post()

    assert response.status_code == 200
    assert "第十九条" in response.json()["answer"]


async def test_model_failure_maps_to_502(monkeypatch):
    async def boom(question, report, settings, **kwargs):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(main, "answer_followup", boom)

    response = await _post()

    assert response.status_code == 502


async def test_value_error_maps_to_422(monkeypatch):
    async def reject(question, report, settings, **kwargs):
        raise ValueError("审查结果为空，无法回答追问")

    monkeypatch.setattr(main, "answer_followup", reject)

    response = await _post()

    assert response.status_code == 422
    assert "审查结果为空" in response.json()["detail"]


async def test_missing_key_returns_503(monkeypatch):
    no_key = config.Settings(_env_file=None, llm_api_key="", warmup_on_startup=False)
    monkeypatch.setattr(main, "get_settings", lambda: no_key)

    response = await _post()

    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "", "report": REPORT},
        {"question": "   ", "report": REPORT},
        {"question": "问", "report": {"clauses": []}},
        {"question": "问"},
        {"report": REPORT},
    ],
)
async def test_invalid_payload_is_rejected(payload):
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/followup", json=payload)

    assert response.status_code == 422


async def test_server_strips_clause_text(monkeypatch):
    """服务端自己丢弃条款原文：调用方照抄整份报告也进不了追问流程。"""
    import json as jsonlib

    captured = {}

    async def capture(question, report, settings, **kwargs):
        captured["report"] = report
        return "ok"

    monkeypatch.setattr(main, "answer_followup", capture)
    report = {
        "clauses": [
            {"clause_no": "第一条", "text": "RAW-MARKER", "status": "ok", "risk_level": "high"}
        ],
        "failures": [],
    }

    response = await _post({"question": "为什么？", "report": report})

    assert response.status_code == 200
    assert "RAW-MARKER" not in jsonlib.dumps(captured["report"], ensure_ascii=False)
    assert "text" not in captured["report"]["clauses"][0]


async def test_history_is_passed_to_handler(monkeypatch):
    captured = {}

    async def capture(question, report, settings, **kwargs):
        captured["history"] = kwargs.get("history")
        return "ok"

    monkeypatch.setattr(main, "answer_followup", capture)
    payload = {
        "question": "那第二点呢？",
        "report": REPORT,
        "history": [
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
        ],
    }

    response = await _post(payload)

    assert response.status_code == 200
    assert [item["content"] for item in captured["history"]] == ["第一问", "第一答"]


async def test_long_history_is_accepted_and_trimmed(monkeypatch):
    """历史超过上限也不该 422：服务端裁到最近 6 条，长对话能继续。"""
    captured = {}

    async def capture(question, report, settings, **kwargs):
        captured["history"] = kwargs.get("history")
        return "ok"

    monkeypatch.setattr(main, "answer_followup", capture)
    history = [{"role": "user", "content": f"问题{i}"} for i in range(16)]
    payload = {"question": "继续", "report": REPORT, "history": history}

    response = await _post(payload)

    assert response.status_code == 200
    assert len(captured["history"]) == 6
    assert captured["history"][-1]["content"] == "问题15"
