"""检索实验室的页面测试：输入、错误、命中渲染。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit", reason="界面测试需要 streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from ui import api  # noqa: E402

APP = str(ROOT / "ui" / "views" / "lab.py")


def _result() -> dict:
    return {
        "query": "试用期可以约定多久",
        "contract_type": "internal",
        "mode": "hybrid",
        "top_k": 8,
        "domains": ["labor", "tech"],
        "elapsed_ms": 42,
        "hits": [
            {
                "rank": 1,
                "law": "中华人民共和国劳动法",
                "article_no": 21,
                "article": "第二十一条",
                "chapter": "第四章",
                "domain": "labor",
                "similarity": 0.7697,
                "dense": 0.82,
                "lexical": None,
                "text": "劳动合同可以约定试用期……",
            },
            {
                "rank": 2,
                "law": "中华人民共和国劳动合同法",
                "article_no": 19,
                "article": "第十九条",
                "chapter": "第二章",
                "domain": "labor",
                "similarity": 0.7455,
                "dense": 0.7,
                "lexical": 0.61,
                "text": "劳动合同期限三个月以上不满一年的……",
            },
        ],
    }


def _run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def _markdown(at: AppTest) -> str:
    return " ".join(str(item.value) for item in at.markdown)


def test_page_renders_controls_and_examples(monkeypatch):
    at = _run()

    assert not at.exception
    assert [box.label for box in at.selectbox] == ["法域", "检索模式"]
    assert [item.label for item in at.text_input] == ["问题"]
    assert [item.label for item in at.slider] == ["返回条数"]
    assert at.button[0].label == "检索"


def test_empty_query_warns_without_calling_api(monkeypatch):
    called = []
    monkeypatch.setattr(api, "retrieve_debug", lambda *a, **k: called.append(1) or {})

    at = _run()
    at.button[0].click().run()

    assert not at.exception
    assert [warning.value for warning in at.warning] == ["先输入一个问题"]
    assert called == []


def test_api_error_is_shown(monkeypatch):
    def boom(*args, **kwargs):
        raise api.ApiError("连接检索服务失败：ConnectError")

    monkeypatch.setattr(api, "retrieve_debug", boom)

    at = _run()
    at.text_input[0].input("试用期可以约定多久")
    at.button[0].click().run()

    assert not at.exception
    assert any("连接检索服务失败" in str(error.value) for error in at.error)


def test_hits_render_with_both_signals(monkeypatch):
    monkeypatch.setattr(api, "retrieve_debug", lambda *a, **k: _result())

    at = _run()
    at.text_input[0].input("试用期可以约定多久")
    at.button[0].click().run()

    assert not at.exception
    html = _markdown(at)
    assert "中华人民共和国劳动法" in html
    assert "0.7697" in html
    # 一条只有向量、一条两路都有：缺的那一路要显示「—」而不是 0
    assert 'class="sig absent"' in html


def test_example_button_fills_the_question(monkeypatch):
    at = _run()
    at.button[1].click().run()

    assert not at.exception
    assert "竞业限制" in at.text_input[0].value


def test_clearing_the_query_drops_the_previous_result(monkeypatch):
    """清空输入再点检索：只给提示，不能把上一次的结果留在页面上。"""
    monkeypatch.setattr(api, "retrieve_debug", lambda *a, **k: _result())

    at = _run()
    at.text_input[0].input("试用期可以约定多久")
    at.button[0].click().run()
    assert "中华人民共和国劳动法" in _markdown(at)

    at.text_input[0].input("")
    at.button[0].click().run()

    assert not at.exception
    assert [warning.value for warning in at.warning] == ["先输入一个问题"]
    assert "中华人民共和国劳动法" not in _markdown(at)
