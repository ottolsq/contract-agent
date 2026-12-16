"""编排：事件顺序、逐条降级、断点续跑、汇总降级。"""

import json

import pytest

from contract_agent import review as review_module
from contract_agent.classify import ClassifyResult
from contract_agent.config import Settings
from contract_agent.judge import Basis, JudgeResult
from contract_agent.review import review, review_events

CONTRACT = (
    "第一条 甲方应于收到发票后三十日内付款。\n"
    "第二条 乙方应于合同生效后三十日内交付。\n"
    "第三条 双方应保守本合同项下的商业秘密。"
)


def _settings():
    return Settings(_env_file=None, llm_api_key="test-key", warmup_on_startup=False)


def _classified(contract_type="external"):
    return ClassifyResult(
        contract_type=contract_type,
        model_type=contract_type,
        confidence=0.9,
        reason="模型判断",
        rule_type=None,
        rule_hits=(),
        fallback=False,
    )


def _ok(clause_no, risk="medium"):
    return JudgeResult(
        clause_no=clause_no,
        status="ok",
        risk_level=risk,
        basis=(Basis(law="中华人民共和国劳动合同法", article_no=19, quote="摘录"),),
        reasoning="理由",
        suggestion="建议",
        steps=2,
        elapsed_ms=12,
    )


def _failed(clause_no, reason="步数用尽（4 步）"):
    return JudgeResult(clause_no=clause_no, status="failed", failure_reason=reason, steps=4)


class MemoryStore:
    def __init__(self):
        self.state = None
        self.files = {}

    def load(self, contract_hash):
        if self.state and self.state.get("contract_hash") == contract_hash:
            return json.loads(json.dumps(self.state))
        return None

    def save(self, state):
        self.state = json.loads(json.dumps(state))

    def write_clause(self, key, payload):
        name = f"c{len(self.files)}.json"
        self.files[name] = json.loads(json.dumps(payload))
        return name

    def read_clause(self, name):
        return self.files.get(name)


@pytest.fixture()
def store():
    memory = MemoryStore()
    return memory


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    calls = {"classify": 0, "judge": 0}

    async def fake_classify(text, settings, **kwargs):
        calls["classify"] += 1
        return _classified()

    async def fake_judge(clause, *, contract_type="all", settings=None, **kwargs):
        calls["judge"] += 1
        return _ok(clause.clause_no)

    async def fake_stream_chat(settings, messages, **kwargs):
        for piece in ("整体结论：", "主要风险集中在第一条。"):
            yield piece

    monkeypatch.setattr(review_module, "classify", fake_classify)
    monkeypatch.setattr(review_module, "judge_clause", fake_judge)
    # 汇总走流式：替身也必须是异步生成器，否则会真去打模型
    monkeypatch.setattr(review_module, "stream_chat", fake_stream_chat)
    return calls


async def _collect(store, **kwargs):
    settings = kwargs.pop("settings", None) or _settings()
    events = []
    async for event in review_events(
        kwargs.pop("contract", CONTRACT),
        settings=settings,
        store_factory=lambda rid: store,
        **kwargs,
    ):
        events.append(event)
    return events


async def test_event_order_and_report(store, stubs):
    events = await _collect(store)

    kinds = [event.kind for event in events]
    # 分类与拆分各有"开始 / 完成"两条 stage；判定逐条一条；
    # 汇总先是 summarize 阶段，再是若干 summary_delta，最后整份报告
    assert kinds == [
        "stage",
        "stage",
        "stage",
        "stage",
        "clause",
        "clause",
        "clause",
        "stage",
        "summary_delta",
        "summary_delta",
        "report",
    ]
    assert events[0].payload["name"] == "classify"
    assert events[1].payload["contract_type"] == "external"
    assert events[2].payload["name"] == "split"
    assert events[3].payload["clauses"] == 3
    assert [event.payload["index"] for event in events[4:7]] == [1, 2, 3]

    report = events[-1].payload["report"]
    assert report["status"] == "ok"
    assert report["contract_type"] == "external"
    assert len(report["clauses"]) == 3
    assert report["failures"] == []
    assert report["usage"]["clauses"] == 3
    assert report["usage"]["resumed"] is False
    assert stubs["judge"] == 3


async def test_partial_when_one_clause_fails(store, monkeypatch):
    async def flaky(clause, *, contract_type="all", settings=None, **kwargs):
        if clause.clause_no == "第二条":
            return _failed("第二条")
        return _ok(clause.clause_no)

    monkeypatch.setattr(review_module, "judge_clause", flaky)

    events = await _collect(store)
    report = events[-1].payload["report"]

    assert report["status"] == "partial"
    assert report["failures"] == [{"clause_no": "第二条", "reason": "步数用尽（4 步）"}]
    assert len(report["clauses"]) == 3


async def test_resume_skips_judged_clauses(store, stubs):
    await _collect(store)
    assert stubs["judge"] == 3

    events = await _collect(store)
    report = events[-1].payload["report"]

    assert stubs["judge"] == 3  # 第二轮没有新增判定
    assert all(event.payload["cached"] for event in events if event.kind == "clause")
    assert report["status"] == "ok"
    assert report["usage"]["resumed"] is True
    assert len(report["clauses"]) == 3


async def test_different_contract_restarts(store, stubs):
    await _collect(store)
    other = "第四条 甲方应提供技术资料。\n第五条 乙方应完成验收。"
    events = await _collect(store, contract=other)
    report = events[-1].payload["report"]

    assert stubs["judge"] == 5  # 3 + 2，新合同重新判定
    assert len(report["clauses"]) == 2


async def test_explicit_contract_type_skips_classifier(store, stubs):
    events = await _collect(store, contract_type="internal")

    assert stubs["classify"] == 0
    assert events[-1].payload["report"]["contract_type"] == "internal"


async def test_summary_streams_deltas_that_add_up_to_the_report(store, stubs):
    """汇总边生成边发；拼起来必须与报告里的结论一致。"""
    events = await _collect(store)

    kinds = [event.kind for event in events]
    deltas = [event.payload["delta"] for event in events if event.kind == "summary_delta"]
    report = events[-1].payload["report"]

    assert len(deltas) >= 2
    assert "".join(deltas) == report["summary"]["text"]
    # 增量必须夹在 summarize 阶段与最终报告之间
    assert kinds.index("summary_delta") < kinds.index("report")
    assert kinds[-2] == "summary_delta"


async def test_summary_falls_back_when_llm_fails(store, monkeypatch):
    async def boom(settings, messages, **kwargs):
        raise ConnectionError("down")
        yield ""  # noqa: unreachable - 让它成为异步生成器

    monkeypatch.setattr(review_module, "stream_chat", boom)
    events = await _collect(store)
    summary = events[-1].payload["report"]["summary"]
    fallback = [e for e in events if e.kind == "summary_delta"]

    assert summary["text"].startswith("共 3 条")
    assert summary["counts"]["medium"] == 3
    # 兜底文本也要发出去，界面上的"整体结论"才不会一直是空白
    assert fallback and fallback[-1].payload.get("fallback") is True
    assert fallback[-1].payload["delta"] == summary["text"]


async def test_empty_contract_is_rejected(store):
    with pytest.raises(ValueError, match="不能为空"):
        await _collect(store, contract="   ")


async def test_review_helper_returns_report(store):
    report = await review(CONTRACT, settings=_settings(), store_factory=lambda rid: store)

    assert report.status == "ok"
    assert report.review_id
    assert report.contract_hash


async def test_review_id_is_stable_for_same_text():
    from contract_agent.review import review_id_for

    assert review_id_for(CONTRACT) == review_id_for(CONTRACT)
    assert review_id_for(CONTRACT) != review_id_for(CONTRACT + " ")


async def test_clause_key_distinguishes_same_number_different_text():
    from contract_agent.clauses import Clause
    from contract_agent.review import clause_key

    first = Clause("第一条", "第一条", "第一条 甲方付款。", 0, 5)
    second = Clause("第一条", "第一条", "第一条 乙方交付。", 0, 5)

    assert clause_key(first) != clause_key(second)


async def test_truncation_is_reported_not_silent(store, stubs):
    """超出单份上限的条款必须显式记账：不能审了 80 条却报 ok。"""
    contract = "\n".join(f"第{i}条 内容{i}。" for i in range(1, 86))

    events = await _collect(store, contract=contract, max_clauses=80)

    report = events[-1].payload["report"]
    assert report["status"] == "partial"
    assert report["unreviewed"] == 5
    assert stubs["judge"] == 80
    split_stage = [e for e in events if e.kind == "stage" and e.payload.get("unreviewed")]
    assert split_stage and "未送审" in split_stage[0].payload["detail"]


async def test_resume_rejudges_failed_clauses(store, stubs, monkeypatch):
    """失败结论不能当"已完成"复用：否则重试永远拿不到新结果。"""
    state = {"first": True}

    async def flaky(clause, *, contract_type="all", settings=None, **kwargs):
        stubs["judge"] += 1
        if clause.clause_no == "第二条" and state["first"]:
            return _failed(clause.clause_no)
        return _ok(clause.clause_no)

    monkeypatch.setattr(review_module, "judge_clause", flaky)

    first = await _collect(store)
    assert first[-1].payload["report"]["status"] == "partial"

    state["first"] = False
    stubs["judge"] = 0
    second = await _collect(store)

    assert stubs["judge"] == 1  # 只重判失败的那条，其余复用
    assert second[-1].payload["report"]["status"] == "ok"


async def test_resume_rejudges_all_when_contract_type_changes(store, stubs, monkeypatch):
    """合同类型变了，之前按另一套法域得到的结论不能直接复用。"""
    await _collect(store)  # external

    async def classify_internal(text, settings, **kwargs):
        return _classified("internal")

    monkeypatch.setattr(review_module, "classify", classify_internal)
    stubs["judge"] = 0
    second = await _collect(store)

    assert stubs["judge"] == 3
    assert second[-1].payload["report"]["contract_type"] == "internal"


async def test_unreviewed_survives_resume(store, stubs):
    """续跑不能把"截断过的 80 条"当成全貌，否则重审会丢掉未送审标记。"""
    contract = "\n".join(f"第{i}条 内容{i}。" for i in range(1, 82))

    first = await _collect(store, contract=contract, max_clauses=80)
    first_report = first[-1].payload["report"]
    assert (first_report["status"], first_report["unreviewed"]) == ("partial", 1)

    second = await _collect(store, contract=contract, max_clauses=80)
    second_report = second[-1].payload["report"]
    assert (second_report["status"], second_report["unreviewed"]) == ("partial", 1)


async def test_resume_after_type_change_and_interrupt_has_no_mixed_results(store, stubs, monkeypatch):
    """换类型后中断：已写下的旧类型结论不能在新类型续跑里被复用。"""
    await _collect(store)  # external，三条全部缓存

    async def classify_internal(text, settings, **kwargs):
        return _classified("internal")

    class Boom(RuntimeError):
        pass

    async def explode(clause, *, contract_type="all", settings=None, **kwargs):
        raise Boom("中断")

    monkeypatch.setattr(review_module, "classify", classify_internal)
    monkeypatch.setattr(review_module, "judge_clause", explode)
    with pytest.raises(Boom):
        await _collect(store)

    judged: list[str] = []

    async def record(clause, *, contract_type="all", settings=None, **kwargs):
        judged.append(contract_type)
        return _ok(clause.clause_no)

    monkeypatch.setattr(review_module, "judge_clause", record)
    second = await _collect(store)

    assert judged == ["internal", "internal", "internal"]
    assert second[-1].payload["report"]["contract_type"] == "internal"


async def test_old_cache_without_rules_version_is_rejudged(store, stubs):
    """升级判定规则后，旧缓存不能绕过新校验。"""
    await _collect(store)
    for payload in store.files.values():
        payload.pop("rules_version", None)

    stubs["judge"] = 0
    await _collect(store)

    assert stubs["judge"] == 3


def _legacy_store(contract: str, clauses: list[tuple[str, str]]) -> MemoryStore:
    """构造旧版本写下的断点：(编号, 正文) 列表，缓存键按旧正文算。"""
    from contract_agent.clauses import Clause

    store = MemoryStore()
    index: dict[str, str] = {}
    stored = []
    for clause_no, text in clauses:
        clause = Clause(clause_no, clause_no, text, 0, len(text))
        payload = review_module._clause_payload(clause, _ok(clause_no))
        key = review_module.clause_key(clause)
        index[key] = store.write_clause(key, payload)
        stored.append(
            {
                "clause_no": clause_no,
                "raw_no": clause_no,
                "text": text,
                "start": 0,
                "end": len(text),
            }
        )
    store.state = {
        "contract_hash": review_module.contract_digest(contract),
        "review_id": review_module.review_id_for(contract),
        "contract_type": "external",
        "split_method": "article",
        "clauses": stored,
        "index": index,
    }
    return store


async def test_old_checkpoint_with_truncated_split_reports_unreviewed(stubs):
    """旧断点只存了 80 条：续跑要按正文重算，仍报 partial + 未审数量。"""
    contract = "\n".join(f"第{i}条 内容{i}。" for i in range(1, 82))
    legacy = _legacy_store(
        contract, [(f"第{i}条", f"第{i}条 内容{i}。") for i in range(1, 81)]
    )

    stubs["judge"] = 0
    events = await _collect(legacy, contract=contract, max_clauses=80)

    report = events[-1].payload["report"]
    assert (report["status"], report["unreviewed"]) == ("partial", 1)
    assert len(legacy.state["clauses"]) == 81
    assert stubs["judge"] == 0  # 前 80 条命中旧缓存；第 81 条在截断之外


async def test_old_checkpoint_without_preamble_is_rejudged(stubs, monkeypatch):
    """旧口径没把前言挂进第一条：续跑要按新口径重算，并重判那一条。"""
    contract = "合同编号：A-1\n第一条 甲。\n第二条 乙。"
    legacy = _legacy_store(contract, [("第一条", "第一条 甲。"), ("第二条", "第二条 乙。")])

    seen: list[str] = []

    async def capture(clause, *, contract_type="all", settings=None, **kwargs):
        seen.append(clause.text)
        return _ok(clause.clause_no)

    monkeypatch.setattr(review_module, "judge_clause", capture)
    await _collect(legacy, contract=contract)

    assert seen == ["合同编号：A-1\n第一条 甲。"]  # 只有被改动过的第一条重判
    assert "合同编号" in legacy.state["clauses"][0]["text"]


async def test_clause_event_carries_the_body_for_streaming(store, stubs):
    """判完一条就发这一条的内容：界面据此边判边显示，不必等整份报告。"""
    events = await _collect(store)

    clause_events = [event.payload for event in events if event.kind == "clause"]
    report = events[-1].payload["report"]

    assert len(clause_events) == 3
    for payload, clause in zip(clause_events, report["clauses"], strict=True):
        assert payload["clause_no"] == clause["clause_no"]
        assert payload["reasoning"] == clause["reasoning"]
        assert payload["suggestion"] == clause["suggestion"]
        assert payload["basis"] == clause["basis"]

    # 原文不进事件：界面用不到，它只由最终报告携带
    assert all("text" not in payload for payload in clause_events)


async def test_review_passes_the_usage_meter_down(store, monkeypatch):
    """编排要把同一个 meter 传给分类 / 判定 / 汇总，报告里才看得见用量。"""

    async def counting_classify(text, settings, *, force=None, meter=None):
        if meter is not None:
            from contract_agent.llm import Usage

            meter.add(Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12))
        return _classified()

    monkeypatch.setattr(review_module, "classify", counting_classify)
    events = await _collect(store)

    usage = events[-1].payload["report"]["usage"]["llm"]

    assert usage["calls"] == 1
    assert usage["prompt_tokens"] == 10
    assert usage["total_tokens"] == 12


async def test_review_stops_judging_when_the_call_budget_is_spent(store, monkeypatch):
    """预算用完后剩下的条款标为未判定，而不是继续烧调用。"""
    from contract_agent.llm import Usage

    judged: list[str] = []

    async def counting_judge(clause, **kwargs):
        judged.append(clause.clause_no)
        meter = kwargs.get("meter")
        if meter is not None:
            meter.add(Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        return _ok(clause.clause_no)

    monkeypatch.setattr(review_module, "judge_clause", counting_judge)
    settings = Settings(
        _env_file=None, llm_api_key="test-key", warmup_on_startup=False, review_max_llm_calls=2
    )

    events = await _collect(store, settings=settings)
    report = events[-1].payload["report"]
    statuses = [clause["status"] for clause in report["clauses"]]

    assert len(judged) == 2
    assert statuses == ["ok", "ok", "failed"]
    assert "调用预算" in report["clauses"][2]["failure_reason"]
    assert any("调用预算" in (item.get("reason") or "") for item in report["failures"])


async def test_checkpoint_from_the_old_splitter_is_replaced_and_rejudged(stubs):
    """P2-9 改了切分口径：旧断点里"标题挂在上一条末尾"的正文必须被替换并重判。"""
    contract = (
        "第一条 本合同期限为一年。\n"
        "\n"
        "二、工作内容和工作地点\n"
        "\n"
        "第二条 乙方从事技术开发工作。\n"
    )
    # 模拟旧切分的产物：标题留在了第一条末尾
    legacy = _legacy_store(
        contract,
        [
            ("第一条", "第一条 本合同期限为一年。\n\n二、工作内容和工作地点"),
            ("第二条", "第二条 乙方从事技术开发工作。"),
        ],
    )

    stubs["judge"] = 0
    events = await _collect(legacy, contract=contract)

    report = events[-1].payload["report"]
    texts = [clause["text"] for clause in report["clauses"]]

    assert texts[0] == "第一条 本合同期限为一年。"
    assert texts[1].startswith("二、工作内容和工作地点")
    # 标题挪位会同时改两条的正文：上一条摘掉标题、下一条新增标题，
    # 两个缓存键都失效，所以两条都要重判——这正是"改切分要重跑受影响合同"的含义
    assert stubs["judge"] == 2
    assert legacy.state["clauses"][1]["text"].startswith("二、工作内容和工作地点")


async def test_cost_estimate_appears_when_prices_are_configured(store, monkeypatch):
    """配了单价才显示金额：不内置价目表，算错比不算更糟（P2-18）。"""
    from contract_agent.llm import Usage

    async def counting_judge(clause, **kwargs):
        meter = kwargs.get("meter")
        if meter is not None:
            # 1000 输入 + 500 输出，单价 1 元/千输入、2 元/千输出 → 0.1 + 1.0 = 1.1
            meter.add(Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500))
        return _ok(clause.clause_no)

    monkeypatch.setattr(review_module, "judge_clause", counting_judge)
    settings = Settings(
        _env_file=None,
        llm_api_key="test-key",
        warmup_on_startup=False,
        llm_price_input_per_1k=1.0,
        llm_price_output_per_1k=2.0,
    )

    events = await _collect(store, settings=settings)
    llm_usage = events[-1].payload["report"]["usage"]["llm"]

    assert llm_usage["prompt_tokens"] == 3000
    assert llm_usage["completion_tokens"] == 1500
    assert llm_usage["estimated_cost"] == pytest.approx(3.0 + 3.0)


async def test_cost_estimate_is_absent_without_prices(store, stubs):
    events = await _collect(store)
    assert events[-1].payload["report"]["usage"]["llm"]["estimated_cost"] is None
