"""/api/retrieve：追踪字段、参数校验、默认模式与空结果 / 失败映射。"""

from __future__ import annotations

import json
import logging

import pytest
from httpx import ASGITransport, AsyncClient

from contract_agent import config, main
from contract_agent.retriever import TracedHit
from contract_agent.vectorstore import Hit

PAYLOAD = {
    "query": "试用期最长多久",
    "contract_type": "internal",
    "top_k": 5,
    "mode": "hybrid",
}


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    """不读 .env、不碰真实索引；需要空索引的用例自行覆盖 count。"""
    test_settings = config.Settings(
        _env_file=None,
        warmup_on_startup=False,
        retrieval_mode="hybrid",
    )
    monkeypatch.setattr(config, "get_settings", lambda: test_settings)
    monkeypatch.setattr(main, "get_settings", lambda: test_settings)
    monkeypatch.setattr(main.vectorstore, "count", lambda *args, **kwargs: 1907)
    return test_settings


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


def make_traced(*, dense=None, lexical=None, **overrides) -> TracedHit:
    return TracedHit(hit=make_hit(**overrides), dense=dense, lexical=lexical)


def _stub(monkeypatch, *, traced=None, error=None, capture=None):
    async def fake_retrieve(query, contract_type="all", top_k=5, settings=None, mode=None):
        if capture is not None:
            capture.update(
                query=query,
                contract_type=contract_type,
                top_k=top_k,
                mode=mode,
                settings=settings,
            )
        if error is not None:
            raise error
        return list(traced or [])

    monkeypatch.setattr(main, "aretrieve_traced", fake_retrieve)
    return capture


async def _post(payload=None):
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/api/retrieve", json=PAYLOAD if payload is None else payload
        )


async def test_hits_carry_rank_and_both_signal_components(monkeypatch):
    _stub(
        monkeypatch,
        traced=[
            make_traced(dense=1.0, lexical=1.0),
            make_traced(
                dense=None,
                lexical=0.5,
                law="中华人民共和国劳动法",
                article="第二十一条",
                article_no=21,
                chapter="第四章",
                text="劳动合同可以约定试用期。试用期最长不得超过六个月。",
            ),
            make_traced(
                dense=0.37,
                lexical=None,
                law="中华人民共和国民法典",
                article="第五百零九条",
                article_no=509,
                chapter="第三编",
                domain="civil",
            ),
        ],
    )

    response = await _post()

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "试用期最长多久"
    assert body["contract_type"] == "internal"
    assert body["mode"] == "hybrid"
    assert body["top_k"] == 5
    assert body["domains"] == ["labor", "tech"]
    assert isinstance(body["elapsed_ms"], int)
    assert body["elapsed_ms"] >= 0

    assert body["hits"][0] == {
        "rank": 1,
        "law": "中华人民共和国劳动合同法",
        "article": "第十九条",
        "article_no": 19,
        "chapter": "第二章",
        "domain": "labor",
        "similarity": 0.8123,
        "dense": 1.0,
        "lexical": 1.0,
        "text": "劳动合同期限三个月以上不满一年的，试用期不得超过一个月。",
    }
    # 只出现在一路时另一路是 null，不是 0：前端据此显示"—"
    assert body["hits"][1]["rank"] == 2
    assert body["hits"][1]["dense"] is None
    assert body["hits"][1]["lexical"] == 0.5
    assert body["hits"][2]["rank"] == 3
    assert body["hits"][2]["dense"] == 0.37
    assert body["hits"][2]["lexical"] is None


async def test_defaults_use_all_domains_and_configured_mode(monkeypatch, isolate_settings):
    captured = _stub(monkeypatch, traced=[], capture={})

    response = await _post({"query": "竞业限制"})

    assert response.status_code == 200
    body = response.json()
    assert body["contract_type"] == "all"
    assert body["mode"] == isolate_settings.retrieval_mode
    assert body["top_k"] == 5
    assert body["domains"] == ["labor", "civil", "tech"]
    # mode 为空时把 None 交给 retriever，由配置决定实际模式，不在路由里复制一份默认值
    assert captured["query"] == "竞业限制"
    assert captured["mode"] is None
    assert captured["top_k"] == 5
    assert captured["contract_type"] == "all"


async def test_request_params_are_forwarded(monkeypatch):
    captured = _stub(monkeypatch, traced=[], capture={})

    response = await _post(
        {"query": "  竞业限制  ", "contract_type": "external", "top_k": 10, "mode": "dense"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "竞业限制"  # 首尾空白在 pydantic 层已裁掉
    assert body["contract_type"] == "external"
    assert body["mode"] == "dense"
    assert body["top_k"] == 10
    assert body["domains"] == ["civil", "tech"]
    assert captured["query"] == "竞业限制"
    assert captured["contract_type"] == "external"
    assert captured["top_k"] == 10
    assert captured["mode"] == "dense"


async def test_top_k_upper_bound_is_50(monkeypatch):
    _stub(monkeypatch, traced=[])

    response = await _post({**PAYLOAD, "top_k": 50})

    assert response.status_code == 200
    assert response.json()["top_k"] == 50


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": 123},
        {"query": "问", "contract_type": "unknown"},
        {"query": "问", "top_k": 0},
        {"query": "问", "top_k": 51},
        {"query": "问", "mode": "magic"},
    ],
)
async def test_invalid_payload_is_rejected(payload):
    response = await _post(payload)

    assert response.status_code == 422


async def test_value_error_from_retrieval_maps_to_422_detail(monkeypatch):
    _stub(monkeypatch, error=ValueError("未知检索模式 'magic'"))

    response = await _post()

    assert response.status_code == 422
    assert response.json()["detail"] == "未知检索模式 'magic'"


async def test_unexpected_error_maps_to_generic_500(monkeypatch):
    _stub(monkeypatch, error=RuntimeError("chroma failed at C:/secret/path"))

    response = await _post()

    assert response.status_code == 500
    assert response.json()["detail"] == "检索失败，请稍后重试"
    # 不把上游细节暴露给客户端
    assert "secret" not in response.text


async def test_empty_index_reports_existing_message(monkeypatch):
    _stub(monkeypatch, traced=[])
    monkeypatch.setattr(main.vectorstore, "count", lambda *args, **kwargs: 0)

    response = await _post()

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "知识库索引为空，请先运行 scripts/build_index.py --rebuild"
    )


async def test_empty_result_with_non_empty_index_is_200(monkeypatch):
    _stub(monkeypatch, traced=[])

    response = await _post()

    assert response.status_code == 200
    assert response.json()["hits"] == []


async def test_retrieval_is_logged(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="contract_agent")
    _stub(monkeypatch, traced=[make_traced(dense=1.0, lexical=0.5)])

    response = await _post()
    assert response.status_code == 200

    records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "contract_agent"
    ]
    event = next(record for record in records if record["event"] == "retrieve_traced")
    assert event["contract_type"] == "internal"
    assert event["mode"] == "hybrid"
    assert event["top_k"] == 5
    assert event["domains"] == ["labor", "tech"]
    assert event["hits"] == 1
