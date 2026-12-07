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
    assert config["theme"]["backgroundColor"].upper() == "#F4F1EA"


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


def test_switching_contract_marks_report_stale_and_blocks_followup(monkeypatch):
    """正文已改但没重审时：报告标为过期，追问入口不出现。"""
    at = _run(monkeypatch, events=[{"report": _report()}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()
    assert at.chat_input

    at.text_area[0].input("第二条 乙方交付。").run()

    assert any("已变化" in str(warning.value) for warning in at.warning)
    assert len(at.chat_input) == 0


def test_unreviewed_warning_survives_followup(monkeypatch):
    """追问会触发页面重跑：未送审提示必须来自报告本身，而不是审查分支的局部变量。"""
    monkeypatch.setattr(api, "ask_followup", lambda *a, **k: "答")
    report = {**_report(), "unreviewed": 2}
    at = _run(monkeypatch, events=[{"report": report}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()
    assert any("未送审" in str(warning.value) for warning in at.warning)

    at.chat_input[0].set_value("继续").run()

    assert any("未送审" in str(warning.value) for warning in at.warning)


def test_clauses_are_grouped_by_risk(monkeypatch):
    """展示顺序按风险分组，不按报告里的原始顺序。"""
    report = {
        **_report(),
        "clauses": [
            {"clause_no": "第一条", "status": "ok", "risk_level": "low", "basis": [], "reasoning": "低", "suggestion": ""},
            {"clause_no": "第二条", "status": "ok", "risk_level": "high", "basis": [], "reasoning": "高", "suggestion": ""},
        ],
        "failures": [],
        "summary": {"text": "结论", "counts": {"high": 1, "low": 1}},
    }
    at = _run(monkeypatch, events=[{"report": report}])
    at.text_area[0].input("第一条 甲。第二条 乙。")
    at.button[0].click().run()

    texts = [str(item.value) for item in at.markdown]
    # 分组头用 data-group 标记：指标卡里也有"高风险"字样，只能按分组头本身定位
    high = next(index for index, text in enumerate(texts) if 'data-group="高风险"' in text)
    low = next(index for index, text in enumerate(texts) if 'data-group="低风险"' in text)
    assert high < low


def test_followup_sends_previous_turns_as_history(monkeypatch):
    calls = []

    def fake(question, report, **kwargs):
        calls.append({"question": question, "history": kwargs.get("history")})
        return f"答{len(calls)}"

    monkeypatch.setattr(api, "ask_followup", fake)
    at = _run(monkeypatch, events=[{"report": _report()}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    at.chat_input[0].set_value("第一问").run()
    at.chat_input[0].set_value("第二问").run()

    assert calls[0]["history"] == []
    assert [item["content"] for item in calls[1]["history"]] == ["第一问", "答1"]


def test_switching_only_contract_type_marks_report_stale(monkeypatch):
    """只换类型也会换法域：同样要标过期并收起追问入口。"""
    at = _run(monkeypatch, events=[{"report": _report()}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()
    assert at.chat_input

    at.selectbox[0].select("external").run()

    assert any("已变化" in str(warning.value) for warning in at.warning)
    assert len(at.chat_input) == 0


def test_long_conversation_still_answers(monkeypatch):
    """连续追问超过服务端历史上限时仍应成功：最近几轮被回带，其余丢弃但不报错。"""
    calls = []

    def fake(question, report, **kwargs):
        calls.append(kwargs.get("history") or [])
        return "答"

    monkeypatch.setattr(api, "ask_followup", fake)
    at = _run(monkeypatch, events=[{"report": _report()}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    for index in range(9):
        at.chat_input[0].set_value(f"第{index + 1}轮").run()

    assert len(calls) == 9  # 九轮都能继续，不会因为历史变长而失败
    assert calls[-1][-1]["content"] == "答"



def test_returning_to_the_page_restores_the_draft(monkeypatch):
    """切页回来后正文与合同类型不能丢。

    切页时 Streamlit 会清掉没有重新渲染的控件状态，回来时控件 key 已不存在、
    只剩 draft_* 镜像——这里就从这个状态起步，复刻"刚回到页面"的第一帧。
    """
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["draft_contract_input"] = "第一条 甲方应在验收后十日内付款。"
    at.session_state["draft_contract_type"] = "external"
    at.run()

    assert not at.exception
    assert at.text_area[0].value == "第一条 甲方应在验收后十日内付款。"
    assert at.selectbox[0].value == "external"


def test_editing_writes_the_draft_mirror(monkeypatch):
    """离开页面之前，当前输入必须已经落到镜像里，否则回来没得恢复。"""
    at = _run(monkeypatch)
    at.text_area[0].input("编辑中的正文")
    at.selectbox[0].select("external").run()

    assert at.session_state["draft_contract_input"] == "编辑中的正文"
    assert at.session_state["draft_contract_type"] == "external"


def test_current_edit_wins_over_the_draft_on_a_normal_run(monkeypatch):
    at = _run(monkeypatch)
    at.text_area[0].input("旧稿")
    at.run()

    at.text_area[0].input("新稿").run()

    assert at.text_area[0].value == "新稿"
    assert at.session_state["draft_contract_input"] == "新稿"


def test_loaded_sample_is_not_reapplied_after_return(monkeypatch):
    """选了示例再回页面：正文是用户改过的那份，不能被示例原文盖回去。"""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["draft_contract_input"] = "我改过的正文"
    at.session_state["draft_sample_name"] = "labor-contract.txt"
    at.session_state["draft_loaded_sample"] = "labor-contract.txt"
    at.run()

    assert at.text_area[0].value == "我改过的正文"


def test_feed_renders_cards_while_streaming(monkeypatch):
    """逐条判定时，卡片和计数都要随事件出现。"""
    from ui.views import review as review_view

    first = review_view._card_html(
        {
            "clause_no": "第一条",
            "status": "ok",
            "risk_level": "high",
            "basis": [{"law": "劳动合同法", "article_no": 19}],
            "reasoning": "试用期超限",
            "suggestion": "缩短至六个月",
        }
    )
    second = review_view._card_html({"clause_no": "第二条", "status": "ok"})

    html = review_view._feed_html(
        [first, second], 2, 5, {"high": 1, "medium": 0, "low": 0, "none": 1}
    )

    assert "正在逐条判定" in html
    assert "2/5" in html
    assert "试用期超限" in html  # 已经判完的内容立刻可见
    assert html.index("第一条") < html.index("第二条")  # 按判定顺序追加


def test_card_html_tolerates_a_minimal_event(monkeypatch):
    """事件字段缺失时也要能渲染——失败条款本来就只带 failure_reason。"""
    from ui.views import review as review_view

    html = review_view._card_html({"clause_no": "第二条", "status": "failed", "failure_reason": "步数用尽"})

    assert "第二条" in html
    assert "步数用尽" in html


def test_summary_streams_with_a_caret_then_settles(monkeypatch):
    """整体结论边收边画：未写完时带方块，收完后去掉。"""
    from ui.views import review as review_view

    streaming = review_view._summary_html("整体结论：主要风险", streaming=True)
    settled = review_view._summary_html("整体结论：主要风险集中在第一条。", streaming=False)

    assert "整体结论" in streaming
    assert "▍" in streaming
    assert "主要风险" in streaming
    assert "▍" not in settled
    assert "集中在第一条" in settled


def test_report_shows_llm_usage(monkeypatch):
    """报告里要能看见这次审查调了几次模型、用了多少 token。"""
    report = {
        **_report(),
        "usage": {"elapsed_ms": 1000, "llm": {"calls": 34, "prompt_tokens": 9000, "completion_tokens": 3000, "total_tokens": 12000}},
    }
    at = _run(monkeypatch, events=[{"report": report}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    html = " ".join(str(item.value) for item in at.markdown)
    assert "模型调用 34 次" in html
    assert "12000 tokens" in html


def test_report_without_usage_hides_the_line(monkeypatch):
    at = _run(monkeypatch, events=[{"report": _report()}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    html = " ".join(str(item.value) for item in at.markdown)
    assert "模型调用" not in html


def test_report_shows_estimated_cost_when_present(monkeypatch):
    report = {
        **_report(),
        "usage": {
            "elapsed_ms": 1000,
            "llm": {"calls": 12, "total_tokens": 17000, "estimated_cost": 0.0234},
        },
    }
    at = _run(monkeypatch, events=[{"report": report}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    html = " ".join(str(item.value) for item in at.markdown)
    assert "约 ¥0.0234" in html


def test_report_hides_cost_when_not_configured(monkeypatch):
    report = {
        **_report(),
        "usage": {"elapsed_ms": 1000, "llm": {"calls": 12, "total_tokens": 17000, "estimated_cost": None}},
    }
    at = _run(monkeypatch, events=[{"report": report}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    html = " ".join(str(item.value) for item in at.markdown)
    assert "约 ¥" not in html


def test_report_notes_the_risk_level_variance(monkeypatch):
    """单次判定有 ±1 档波动，界面必须说出来（P2-20）。"""
    at = _run(monkeypatch, events=[{"report": _report()}])
    at.text_area[0].input("第一条 甲方付款。")
    at.button[0].click().run()

    html = " ".join(str(item.value) for item in at.markdown)
    assert "单次判定结果" in html
    assert "相邻档" in html
    # 旧文案给过"跨两档才算实质差异"的通用阈值，实验没验证过，不能再用
    assert "跨两档" not in html
