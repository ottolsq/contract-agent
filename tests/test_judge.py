"""判定节点：输出协议、DoD、引用白名单、四道护栏。"""

import json

import pytest

from contract_agent import judge
from contract_agent.clauses import Clause
from contract_agent.config import Settings

LAW = "中华人民共和国劳动合同法"
CLAUSE = Clause(clause_no="第二十四条", raw_no="第二十四条", text="第二十四条 竞业限制期限由双方约定。", start=0, end=10)


def _settings():
    return Settings(_env_file=None, llm_api_key="test-key", warmup_on_startup=False)


def _tool_response(law=LAW, no=24):
    return {"ok": True, "results": [{"law": law, "article": f"第{no}条", "article_no": no, "text": "正文"}]}


@pytest.fixture(autouse=True)
def fake_tools(monkeypatch):
    monkeypatch.setattr(judge.tools, "law_aliases", lambda settings=None: {LAW: LAW, "劳动合同法": LAW})
    monkeypatch.setattr(
        judge.tools, "search_law", lambda args, **kwargs: _tool_response()
    )
    monkeypatch.setattr(
        judge.tools,
        "get_article",
        lambda args, **kwargs: {
            "ok": True,
            "article": {"law": LAW, "article": "第二十四条", "article_no": 24, "text": "正文"},
        },
    )


def scripted(monkeypatch, payloads):
    """按顺序返回预设的模型输出；超出后重复最后一个。"""
    calls = []

    async def fake_complete(settings, messages, **kwargs):
        calls.append(messages)
        return payloads[min(len(calls) - 1, len(payloads) - 1)]

    monkeypatch.setattr(judge, "complete", fake_complete)
    return calls


def tool_step(tool="search_law", query="竞业限制"):
    return json.dumps({"action": "tool", "tool": tool, "args": {"query": query}}, ensure_ascii=False)


def final_step(basis=None, status="ok", risk="medium", law=LAW, no=24):
    return json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "risk_level": risk,
                "basis_articles": basis if basis is not None else [{"law": law, "article_no": no, "quote": "正文"}],
                "reasoning": "理由",
                "suggestion": "建议",
                "status": status,
            },
        },
        ensure_ascii=False,
    )


async def test_tool_then_final_succeeds(monkeypatch):
    calls = scripted(monkeypatch, [tool_step(), final_step()])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "ok"
    assert result.risk_level == "medium"
    assert result.basis[0].article_no == 24
    assert result.steps == 2
    assert len(calls) == 2
    assert "已执行的动作" in calls[1][1]["content"]


async def test_final_without_tool_is_rejected_as_fabricated(monkeypatch):
    scripted(monkeypatch, [final_step()])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "未返回" in result.failure_reason


async def test_empty_basis_with_conclusion_is_rejected(monkeypatch):
    scripted(monkeypatch, [tool_step(), final_step(basis=[])])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "insufficient_evidence" in result.failure_reason


async def test_empty_basis_with_insufficient_evidence_passes(monkeypatch):
    scripted(monkeypatch, [final_step(basis=[], status="insufficient_evidence", risk=None)])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "insufficient_evidence"
    assert result.risk_level is None
    assert result.ok is True


async def test_short_law_name_is_normalized_against_whitelist(monkeypatch):
    scripted(monkeypatch, [tool_step(), final_step(law="劳动合同法")])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "ok"
    assert result.basis[0].law == LAW


async def test_invalid_final_gets_one_repair(monkeypatch):
    """一次格式失误不该报废整条：校验失败先回灌，模型改了就算过。"""
    bad = final_step(basis=[], status="ok")
    good = final_step(basis=[], status="insufficient_evidence")
    scripted(monkeypatch, [tool_step(), bad, good])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "insufficient_evidence"
    # 3 次调用 = 1 次工具 + 1 次非法 final + 1 次修正；修正轮不计工作步数（P2-11）
    assert result.steps == 2
    assert result.repairs == 1


async def test_invalid_final_twice_still_fails(monkeypatch):
    bad = final_step(basis=[], status="ok")
    scripted(monkeypatch, [tool_step(), bad, bad, bad])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"


async def test_missing_status_is_derived_when_basis_present(monkeypatch):
    """漏填 status 不该判死：没有引用才叫证据不足，有引用就是有结论。"""
    payload = json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "risk_level": "high",
                "basis_articles": [{"law": LAW, "article_no": 24, "quote": "正文"}],
                "reasoning": "理由",
                "suggestion": "建议",
            },
        },
        ensure_ascii=False,
    )
    scripted(monkeypatch, [tool_step(), payload])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "ok"
    assert result.status_derived is True
    assert result.risk_level == "high"


async def test_missing_status_without_basis_derives_insufficient(monkeypatch):
    payload = json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "basis_articles": [],
                "reasoning": "查不到",
                "suggestion": "人工确认",
            },
        },
        ensure_ascii=False,
    )
    scripted(monkeypatch, [payload])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "insufficient_evidence"
    assert result.status_derived is True


async def test_unknown_status_value_still_fails(monkeypatch):
    """有值但不在枚举里是内容错误，不是漏填——照旧判死。"""
    payload = json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "status": "done",
                "risk_level": "high",
                "basis_articles": [{"law": LAW, "article_no": 24, "quote": "正文"}],
            },
        },
        ensure_ascii=False,
    )
    scripted(monkeypatch, [tool_step(), payload])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "status 非法" in result.failure_reason


async def test_quote_must_come_from_the_article_text(monkeypatch):
    """白名单只证明查过这条法条；摘录是模型自己编的，仍要判死。"""
    invented = json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "status": "ok",
                "risk_level": "medium",
                "basis_articles": [{"law": LAW, "article_no": 24, "quote": "INVENTED-QUOTE"}],
                "reasoning": "理由",
                "suggestion": "建议",
            },
        },
        ensure_ascii=False,
    )
    scripted(monkeypatch, [tool_step(), invented])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "摘录不是" in result.failure_reason


async def test_quote_with_ellipsis_is_accepted_when_parts_exist(monkeypatch):
    """模型用省略号跳过大段原文时可以接受，但每一段都必须能在原文里找到。"""
    quoted = json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "status": "ok",
                "risk_level": "medium",
                "basis_articles": [{"law": LAW, "article_no": 24, "quote": "正……文"}],
                "reasoning": "理由",
                "suggestion": "建议",
            },
        },
        ensure_ascii=False,
    )
    scripted(monkeypatch, [tool_step(), quoted])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "ok"


async def test_quote_mismatch_message_does_not_leak_quote(monkeypatch):
    """失败原因只报前 30 字，不把编造的长引文整段回灌。"""
    long_quote = "编" * 200
    payload = json.dumps(
        {
            "action": "final",
            "result": {
                "clause_no": "第二十四条",
                "status": "ok",
                "risk_level": "medium",
                "basis_articles": [{"law": LAW, "article_no": 24, "quote": long_quote}],
            },
        },
        ensure_ascii=False,
    )
    scripted(monkeypatch, [tool_step(), payload])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert len(result.failure_reason) < 120


async def test_invalid_risk_level_is_rejected(monkeypatch):
    scripted(monkeypatch, [tool_step(), final_step(risk="catastrophic")])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "risk_level" in result.failure_reason


async def test_repeated_tool_action_is_blocked_then_aborts(monkeypatch):
    calls = scripted(monkeypatch, [tool_step(), tool_step("search_law", "竞业限制"), tool_step("search_law", "竞业限制")])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "重复动作" in result.failure_reason
    assert len(calls) == 3


async def test_consecutive_argument_errors_abort(monkeypatch):
    monkeypatch.setattr(
        judge.tools,
        "search_law",
        lambda args, **kwargs: {"ok": False, "error": "invalid_arguments", "hint": "参数错"},
    )
    scripted(monkeypatch, [tool_step("search_law", "甲"), tool_step("search_law", "乙")])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "参数错误" in result.failure_reason


async def test_failed_tool_does_not_abort_by_itself(monkeypatch):
    monkeypatch.setattr(
        judge.tools,
        "search_law",
        lambda args, **kwargs: {"ok": False, "error": "search_failed", "hint": "重试"},
    )
    scripted(monkeypatch, [tool_step(), final_step(basis=[], status="insufficient_evidence")])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "insufficient_evidence"


async def test_max_steps_exhausted(monkeypatch):
    payloads = [tool_step("search_law", f"查询{index}") for index in range(5)]
    scripted(monkeypatch, payloads)

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings(), max_steps=2)

    assert result.status == "failed"
    assert "步数用尽" in result.failure_reason
    assert result.steps == 2


async def test_two_unparseable_outputs_abort(monkeypatch):
    scripted(monkeypatch, ["我觉得有风险", "还是没有 JSON"])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "无法解析" in result.failure_reason


async def test_single_unparseable_output_recovers(monkeypatch):
    scripted(monkeypatch, ["坏输出", final_step(basis=[], status="insufficient_evidence")])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "insufficient_evidence"


async def test_model_failure_returns_failed(monkeypatch):
    async def boom(settings, messages, **kwargs):
        raise ConnectionError("upstream down")

    monkeypatch.setattr(judge, "complete", boom)

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert "ConnectionError" in result.failure_reason


async def test_trace_records_tool_calls(monkeypatch):
    scripted(monkeypatch, [tool_step(), final_step()])

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.trace[0]["tool"] == "search_law"
    assert result.trace[0]["ok"] is True


def test_parse_rejects_unknown_tool():
    decision, error = judge.parse_decision('{"action": "tool", "tool": "rm_rf", "args": {}}')
    assert decision is None
    assert "未知工具" in error


def test_parse_rejects_bad_action():
    decision, error = judge.parse_decision('{"action": "think"}')
    assert decision is None
    assert "action" in error


def test_parse_accepts_fenced_json():
    decision, error = judge.parse_decision('```json\n{"action": "final", "result": {}}\n```')
    assert error == ""
    assert decision.action == "final"


async def test_repair_is_available_even_when_the_budget_is_exhausted(monkeypatch):
    """P2-11：第 6 步才给出非法 final 时仍要给一次修正机会。

    旧行为要求 step < max_steps 才有修正机会，恰好"用满 6 步才收住"的条款
    ——最需要修正的那一类——反而永远拿不到。实测劳动合同第二十三条即如此。
    """
    # 5 次不同参数的检索（避免重复动作护栏）+ 第 6 步非法 final + 第 7 步修正成功
    steps = [tool_step(query=f"竞业限制{i}") for i in range(1, 6)]
    steps.append(final_step(basis=[], status="ok"))  # ok 但无依据 → 校验不过
    steps.append(final_step(basis=[], status="insufficient_evidence"))
    calls = scripted(monkeypatch, steps)

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "insufficient_evidence"
    assert result.repairs == 1
    assert result.steps == 6
    assert len(calls) == 7  # 上界：max_steps + 1


async def test_repair_never_exceeds_one_extra_call(monkeypatch):
    """修正只有一次：之后仍非法就判死，不会无限重试。"""
    steps = [tool_step(query=f"竞业限制{i}") for i in range(1, 6)]
    steps.append(final_step(basis=[], status="ok"))
    steps.append(final_step(basis=[], status="ok"))  # 修正后仍然非法
    steps.append(final_step(basis=[], status="insufficient_evidence"))
    calls = scripted(monkeypatch, steps)

    result = await judge.judge_clause(CLAUSE, contract_type="internal", settings=_settings())

    assert result.status == "failed"
    assert result.repairs == 1
    assert len(calls) == 7
