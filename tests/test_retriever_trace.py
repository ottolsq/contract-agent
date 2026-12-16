"""检索追踪：每条命中的向量 / 词面分量，以及它与 retrieve 的一致性。

全部用 fake 替换两路检索，不加载 embedding 模型、不读真实语料。
"""

import asyncio
from dataclasses import FrozenInstanceError, fields

import pytest

from contract_agent import retriever
from contract_agent.bm25 import Doc
from contract_agent.config import Settings
from contract_agent.vectorstore import Hit


def _settings(**kwargs):
    base = {
        "_env_file": None,
        "query_rewrite": "off",
        "retrieval_mode": "hybrid",
        "hybrid_bm25_weight": 0.7,
        "hybrid_candidates": 5,
        "laws_jsonl": "data/processed/laws.jsonl",
    }
    base.update(kwargs)
    return Settings(**base)


def _hit(law, no, sim):
    return Hit(
        law=law,
        article=f"第{no}条",
        article_no=no,
        chapter="",
        text=f"{law}{no} 正文",
        domain="labor",
        source="test",
        similarity=sim,
    )


def _doc(law, no, score):
    return (
        Doc(
            law=law,
            article=f"第{no}条",
            article_no=no,
            chapter="",
            text=f"{law}{no} 正文",
            domain="labor",
            source="test",
        ),
        score,
    )


def _stub_dense(monkeypatch, hits):
    monkeypatch.setattr(retriever.embeddings, "embed_query", lambda text: [0.0] * 3)
    monkeypatch.setattr(retriever.vectorstore, "search", lambda *args, **kwargs: list(hits))


def _stub_lexical(monkeypatch, ranked):
    monkeypatch.setattr(retriever.bm25, "rank", lambda *args, **kwargs: list(ranked))


def test_traced_hit_is_frozen_and_has_expected_fields():
    traced = retriever.TracedHit(hit=_hit("劳动合同法", 24, 0.5), dense=0.5, lexical=None)

    with pytest.raises(FrozenInstanceError):
        traced.dense = 0.9  # type: ignore[misc]

    assert [field.name for field in fields(retriever.TracedHit)] == [
        "hit",
        "dense",
        "lexical",
    ]


def test_dense_mode_traces_only_dense(monkeypatch):
    hits = [_hit("劳动合同法", 24, 0.9), _hit("劳动合同法", 47, 0.5)]
    _stub_dense(monkeypatch, hits)
    monkeypatch.setattr(
        retriever.bm25, "rank", lambda *args, **kwargs: pytest.fail("dense 模式不应走 BM25")
    )

    traced = retriever.retrieve_traced(
        "竞业限制", "internal", 3, settings=_settings(), mode="dense"
    )

    assert [(item.hit.article_no, item.dense, item.lexical) for item in traced] == [
        (24, 0.9, None),
        (47, 0.5, None),
    ]
    # hit.similarity 与 retrieve 一样，还是向量相似度本身
    assert [item.hit.similarity for item in traced] == [0.9, 0.5]


def test_bm25_mode_traces_only_lexical(monkeypatch):
    monkeypatch.setattr(
        retriever.embeddings, "embed_query", lambda text: pytest.fail("bm25 模式不应调用 embedding")
    )
    _stub_lexical(
        monkeypatch, [_doc("劳动合同法", 24, 1.0), _doc("劳动合同法", 87, 0.5)]
    )

    traced = retriever.retrieve_traced(
        "竞业限制", "internal", 3, settings=_settings(), mode="bm25"
    )

    assert [(item.hit.article_no, item.dense, item.lexical) for item in traced] == [
        (24, None, 1.0),
        (87, None, 0.5),
    ]
    assert [item.hit.similarity for item in traced] == [1.0, 0.5]


def test_hybrid_traces_normalized_components_and_none_for_absent_path(monkeypatch):
    _stub_dense(monkeypatch, [_hit("劳动合同法", 24, 0.9), _hit("劳动合同法", 47, 0.5)])
    _stub_lexical(monkeypatch, [_doc("劳动合同法", 24, 1.0), _doc("劳动合同法", 87, 0.5)])

    traced = retriever.retrieve_traced("竞业限制", "internal", 3, settings=_settings())
    by_article = {item.hit.article_no: item for item in traced}

    # 排序与融合分：24 = 0.7*1.0 + 0.3*1.0 = 1.0；87 = 0.7*0.5 = 0.35；47 = 0.3*0.0 = 0.0
    assert [item.hit.article_no for item in traced] == [24, 87, 47]
    assert [item.hit.similarity for item in traced] == [1.0, 0.35, 0.0]
    assert (by_article[24].dense, by_article[24].lexical) == (1.0, 1.0)
    # 只被词面捞到 / 只被向量捞到：另一路是 None，而不是 0
    assert (by_article[87].dense, by_article[87].lexical) == (None, 0.5)
    assert (by_article[47].dense, by_article[47].lexical) == (0.0, None)


def test_hybrid_components_are_within_unit_interval(monkeypatch):
    _stub_dense(
        monkeypatch,
        [_hit("劳动合同法", 24, 0.81), _hit("劳动合同法", 47, 0.66), _hit("劳动合同法", 87, 0.5)],
    )
    _stub_lexical(monkeypatch, [_doc("劳动合同法", 87, 0.8), _doc("劳动合同法", 24, 0.4)])

    traced = retriever.retrieve_traced("竞业限制", "internal", 5, settings=_settings())

    components = [value for item in traced for value in (item.dense, item.lexical) if value is not None]
    assert components
    assert all(0.0 <= value <= 1.0 for value in components)
    # lexical 直接是 BM25 分数（已在域内归一化），dense 是相似度经 min-max 后的值
    dense_norms = {
        item.hit.article_no: item.dense for item in traced if item.dense is not None
    }
    assert dense_norms[24] == pytest.approx(1.0)
    assert dense_norms[87] == pytest.approx(0.0)


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_traced_order_matches_retrieve(monkeypatch, mode):
    _stub_dense(monkeypatch, [_hit("劳动合同法", 24, 0.9), _hit("民法典", 509, 0.7)])
    _stub_lexical(monkeypatch, [_doc("劳动合同法", 87, 1.0), _doc("民法典", 509, 0.3)])
    settings = _settings()

    hits = retriever.retrieve("竞业限制", "internal", 3, settings=settings, mode=mode)
    traced = retriever.retrieve_traced("竞业限制", "internal", 3, settings=settings, mode=mode)

    assert [(item.hit.law, item.hit.article_no, item.hit.similarity) for item in traced] == [
        (hit.law, hit.article_no, hit.similarity) for hit in hits
    ]


def test_hybrid_without_lexical_keeps_vector_similarity(monkeypatch):
    # 空词面时 retrieve 历史上直接返回向量结果、不做归一化也不重新 round，
    # 追踪必须保持同样的值，否则同一个接口的数字会跟 retrieve 对不上。
    raw_similarity = 0.812345
    _stub_dense(monkeypatch, [_hit("劳动合同法", 24, raw_similarity)])
    _stub_lexical(monkeypatch, [])
    settings = _settings()

    hits = retriever.retrieve("竞业限制", "internal", 3, settings=settings)
    traced = retriever.retrieve_traced("竞业限制", "internal", 3, settings=settings)

    assert hits[0].similarity == raw_similarity
    assert traced[0].hit.similarity == raw_similarity
    assert (traced[0].dense, traced[0].lexical) == (raw_similarity, None)


def test_mode_defaults_to_settings(monkeypatch):
    monkeypatch.setattr(
        retriever.embeddings, "embed_query", lambda text: pytest.fail("配置默认 bm25 时不应调用 embedding")
    )
    _stub_lexical(monkeypatch, [_doc("劳动合同法", 24, 0.9)])

    traced = retriever.retrieve_traced(
        "竞业限制", "internal", 3, settings=_settings(retrieval_mode="bm25")
    )

    assert [(item.hit.article_no, item.dense, item.lexical) for item in traced] == [
        (24, None, 0.9)
    ]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"query": ""}, "query 不能为空"),
        ({"query": "   "}, "query 不能为空"),
        ({"query": "竞业限制", "top_k": 0}, "top_k"),
        ({"query": "竞业限制", "contract_type": "nope"}, "未知合同类型"),
        ({"query": "竞业限制", "mode": "magic"}, "未知检索模式"),
    ],
)
def test_traced_reuses_existing_validation(monkeypatch, kwargs, match):
    # 校验必须在碰模型 / 语料之前完成，所以这里不需要任何 fake
    with pytest.raises(ValueError, match=match):
        retriever.retrieve_traced(settings=_settings(), **kwargs)


def test_aretrieve_traced_delegates(monkeypatch):
    calls = {}

    def fake_retrieve_traced(query, contract_type="all", top_k=5, settings=None, mode=None):
        calls.update(query=query, contract_type=contract_type, top_k=top_k, mode=mode)
        return []

    monkeypatch.setattr(retriever, "retrieve_traced", fake_retrieve_traced)

    asyncio.run(
        retriever.aretrieve_traced(
            "竞业限制", "external", 4, mode="dense", settings=_settings()
        )
    )

    assert calls == {"query": "竞业限制", "contract_type": "external", "top_k": 4, "mode": "dense"}
