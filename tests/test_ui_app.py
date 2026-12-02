"""界面冒烟测试：用 Streamlit 的 AppTest 无头渲染真实页面。

覆盖"页面能渲染、控件在、点按钮后走对分支"。视觉部分不在这里，
但接口契约（哪个控件、什么分支、失败时给什么提示）可以测。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit", reason="界面测试需要 streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from ui import api  # noqa: E402

APP = str(ROOT / "ui" / "app.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """默认当作服务未连接，避免测试依赖本机是否起了 uvicorn。"""
    monkeypatch.setattr(api, "health", lambda base_url=None: False)


def _run(monkeypatch, events=None):
    if events is not None:
        monkeypatch.setattr(api, "stream_review", lambda *a, **k: iter(events))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def _report():
    return {
        "review_id": "abc123",
        "contract_type": "external",
        "status": "partial",
        "summary": {"text": "整体结论：第一条风险最高。", "counts": {"high": 1, "medium": 0, "low": 0, "none": 0}},
        "clauses": [
            {
                "clause_no": "第一条",
                "status": "ok",
                "risk_level": "high",
                "basis": [{"law": "中华人民共和国劳动合同法", "article_no": 19, "quote": "试用期"}],
                "reasoning": "试用期约定超过法定上限",
                "suggestion": "缩短至三个月",
            },
            {
                "clause_no": "第二条",
                "status": "failed",
                "risk_level": None,
                "basis": [],
                "reasoning": "",
                "suggestion": "",
                "failure_reason": "步数用尽（6 步）",
            },
        ],
        "failures": [{"clause_no": "第二条", "reason": "步数用尽（6 步）"}],
        "usage": {"elapsed_ms": 1000},
    }


def test_page_renders_without_exception(monkeypatch):
    at = _run(monkeypatch)

    assert not at.exception
    assert [button.label for button in at.button] == ["开始审查"]
    assert [box.label for box in at.selectbox] == ["合同类型", "示例合同"]
    assert at.selectbox[0].value == "auto"


def test_disconnected_service_is_stated(monkeypatch):
    at = _run(monkeypatch)
    html = " ".join(str(item.value) for item in at.markdown)

    assert "未连接到审查服务" in html


def test_selecting_a_sample_fills_the_text_area(monkeypatch):
    at = _run(monkeypatch)
    at.selectbox[1].select("labor-contract.txt").run()

    assert not at.exception
    assert "劳动合同" in (at.text_area[0].value or "")


def test_empty_contract_warns_instead_of_reviewing(monkeypatch):
    at = _run(monkeypatch)
    at.button[0].click().run()

    assert not at.exception
    assert [warning.value for warning in at.warning] == ["合同正文不能为空"]


def test_successful_review_renders_clauses_and_failures(monkeypatch):
    events = [
        {"stage": {"name": "classify", "detail": "external"}},
        {"clause": {"index": 1, "total": 2, "clause_no": "第一条", "status": "ok", "risk_level": "high"}},
        {"clause": {"index": 2, "total": 2, "clause_no": "第二条", "status": "failed", "risk_level": None}},
        {"report": _report()},
    ]
    at = _run(monkeypatch, events=events)
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    assert not at.exception
    html = " ".join(str(item.value) for item in at.markdown)
    assert "第一条" in html
    assert "试用期约定超过法定上限" in html
    assert "需要人工复核" in html
    assert "步数用尽" in html
    assert "整体结论：第一条风险最高。" in html
    assert at.chat_input[0] is not None


def test_api_error_is_shown_with_text(monkeypatch):
    def boom(*args, **kwargs):
        raise api.ApiError("连接审查服务失败：ConnectError")

    monkeypatch.setattr(api, "stream_review", boom)
    at = _run(monkeypatch)
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    assert not at.exception
    assert any("连接审查服务失败" in str(error.value) for error in at.error)


def test_followup_appends_answer_to_chat(monkeypatch):
    monkeypatch.setattr(api, "ask_followup", lambda question, report, **kwargs: "因为试用期超限。")
    at = _run(
        monkeypatch,
        events=[
            {"stage": {"name": "classify", "detail": "external"}},
            {"report": _report()},
        ],
    )
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()
    at.chat_input[0].set_value("第一条为什么高风险？").run()

    assert not at.exception
    assert any("因为试用期超限。" in str(item.value) for item in at.markdown)


def test_stream_without_report_is_not_shown_as_complete(monkeypatch):
    """流提前结束但没有报告时，界面不能显示"完成"。"""
    at = _run(monkeypatch, events=[{"stage": {"name": "classify", "detail": "external"}}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    assert not at.exception
    assert any("未拿到结果" in str(error.value) for error in at.error)
    assert at.session_state["report"] is None


def test_unreviewed_clauses_produce_warning(monkeypatch):
    report = {**_report(), "unreviewed": 5}
    at = _run(
        monkeypatch,
        events=[
            {"stage": {"name": "split", "detail": "80 条；另有 5 条未送审", "unreviewed": 5}},
            {"report": report},
        ],
    )
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    assert not at.exception
    assert any("未送审" in str(warning.value) for warning in at.warning)


def test_theme_is_pinned_light():
    """主题必须钉死为浅色：跟随系统暗色会让纸色底上的文字控件看不清。"""
    import tomllib

    config = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))

    assert config["theme"]["base"] == "light"
    assert config["theme"]["backgroundColor"].upper() == "#F7F6F2"


def test_summary_label_is_not_duplicated(monkeypatch):
    """摘要本身常以"整体结论"开头，界面不能再加一次标签。"""
    report = {
        **_report(),
        "summary": {"text": "整体结论：第一条风险最高。", "counts": {"high": 1}},
    }
    at = _run(monkeypatch, events=[{"report": report}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    html = " ".join(str(item.value) for item in at.markdown)
    assert "整体结论　整体结论" not in html
    assert html.count("整体结论") == 1
