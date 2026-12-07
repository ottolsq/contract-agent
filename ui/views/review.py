"""审查台：粘一份合同，逐条看风险与法条依据。

版式取向：一页只回答一个问题——"这份合同哪几条有问题、依据是什么"。
所以从上到下是一条直线：输入 → 流程 → 结论 → 分组条款 → 追问。
风险靠左侧朱线的颜色与深浅区分，其余一律灰阶，避免颜色一多就分不清主次。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
for candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ui import api  # noqa: E402  以模块访问而非直接导入：测试会替换 api.stream_review
from ui import theme as T  # noqa: E402

SAMPLES = REPO_ROOT / "data" / "samples"

STATUS_LABEL = {"ok": "已判定", "insufficient_evidence": "证据不足", "failed": "判定失败"}
STAGE_SEQUENCE = [
    ("classify", "识别合同类型"),
    ("split", "拆分条款"),
    ("judge", "逐条判定"),
    ("summarize", "汇总报告"),
]
GROUPS = (
    ("high", "高风险"),
    ("medium", "中风险"),
    ("low", "低风险"),
    ("none", "无风险"),
    ("insufficient_evidence", "证据不足"),
)
CONTRACT_TYPE_LABEL = {
    "auto": "自动识别",
    "internal": "对内（劳动人事）",
    "external": "对外（商业 / 技术）",
}
DISCLAIMER = "仅供参考，不构成法律意见。正式签署前应由法务或律师复核。"


# --------------------------------------------------------------------------
# 状态与小工具
# --------------------------------------------------------------------------


def _load_samples() -> dict[str, str]:
    if not SAMPLES.exists():
        return {}
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(SAMPLES.glob("*.txt"))
    }


SAMPLE_NONE = "（粘贴自己的）"
# 切到别的页面再回来时，Streamlit 会清理没有重新渲染的控件状态，
# 输入框与选择框都回到默认值。这三个键的当前值另存一份到 draft_*，
# 页面重进时若控件状态已被清理，就从镜像恢复。
DRAFT_KEYS: dict[str, Any] = {
    "contract_input": "",
    "contract_type": "auto",
    "sample_name": SAMPLE_NONE,
    # 记住"上一次已经载入过哪个示例"：否则回到页面时会以为用户刚选了示例，
    # 把他改过的正文用示例原文盖掉
    "loaded_sample": SAMPLE_NONE,
}


def restore_drafts(state: Any) -> None:
    """控件状态缺失时从镜像恢复。已存在就不动——用户正在编辑。"""
    for widget_key, default in DRAFT_KEYS.items():
        if widget_key in state:
            continue
        mirror = f"draft_{widget_key}"
        state[widget_key] = state[mirror] if mirror in state else default


def remember_drafts(state: Any) -> None:
    """把本次渲染后的值写进镜像，供下次进页面时恢复。"""
    for widget_key in DRAFT_KEYS:
        if widget_key in state:
            state[f"draft_{widget_key}"] = state[widget_key]


def _init_state() -> None:
    # 注意：不要在这里预置 contract_input / contract_type / sample_name，
    # 它们是控件的 key，预置成空会让 restore_drafts 以为"已存在"而跳过恢复
    st.session_state.setdefault("report", None)
    st.session_state.setdefault("messages", [])


def _bucket(item: dict[str, Any]) -> str:
    if item.get("status") == "failed":
        return "failed"
    if item.get("status") == "insufficient_evidence":
        return "insufficient_evidence"
    return item.get("risk_level") or "none"


def _basis(item: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (str(entry.get("law", "")), int(entry.get("article_no") or 0))
        for entry in item.get("basis") or []
    ]


def _card_html(item: dict[str, Any]) -> str:
    """一条条款卡。流式事件与最终报告都走这里，避免两处渲染不一致。"""
    return T.clause_card(
        str(item.get("clause_no", "")),
        risk=item.get("risk_level"),
        status=str(item.get("status", "ok")),
        basis=_basis(item),
        reason=str(item.get("reasoning") or ""),
        advice=str(item.get("suggestion") or ""),
        failure=str(item.get("failure_reason") or ""),
    )


def _summary_html(text: str, *, streaming: bool) -> str:
    """整体结论的实时块。末尾的方块表示"还在写"。"""
    head = (
        '<div class="grouph"><span class="t">整体结论</span>'
        '<span class="r"></span></div>'
    )
    body = T.quote(text + ("▍" if streaming else ""))
    return head + T.card(body)


def _feed_html(
    cards: list[str], judged: int, total: int, counted: dict[str, int]
) -> str:
    """逐条判定时的实时列表：判完一条就多一张卡。"""
    header = (
        f'<div class="grouph"><span class="t">正在逐条判定</span>'
        f'<span class="n">{judged}/{total}</span><span class="r"></span>'
        f'<span class="n">高风险 {counted["high"]}　中 {counted["medium"]}　'
        f"低 {counted['low']}　无 {counted['none']}</span></div>"
        f'<div style="font-size:.82rem;color:{T.MUTE};margin:-.3rem 0 .9rem">'
        f"每判定完一条就出现一张卡；全部结束后会按风险重新分组。</div>"
    )
    return header + "".join(cards)


# --------------------------------------------------------------------------
# 流程条
# --------------------------------------------------------------------------


def _stage_html(done: set[str], active: str | None, details: dict[str, str]) -> str:
    items = []
    for index, (name, label) in enumerate(STAGE_SEQUENCE, 1):
        if name in done:
            state = "done"
        elif name == active:
            state = "active"
        else:
            state = "pending"
        detail = details.get(name, "")
        text = f"{label}　{detail}" if detail and state != "pending" else label
        items.append((f"{index:02d}", text, state))
    return T.stages(items)


def _run_review(contract_text: str, contract_type: str, base_url: str) -> bool:
    """跑一次审查。返回是否拿到报告。界面里的实时反馈都在这里更新。"""
    flow = st.empty()
    progress = st.progress(0.0, text="准备中…")
    feed = st.empty()
    summary_box = st.empty()
    cards: list[str] = []
    summary_text = ""

    done: set[str] = set()
    details: dict[str, str] = {}
    counted = {"high": 0, "medium": 0, "low": 0, "none": 0}
    total = 0
    last_index = 0
    received = False

    flow.markdown(_stage_html(done, "classify", details), unsafe_allow_html=True)
    try:
        for event in api.stream_review(contract_text, contract_type, base_url=base_url):
            if "stage" in event:
                payload = event["stage"]
                name = str(payload.get("name", ""))
                details[name] = str(payload.get("detail", ""))
                done.add(name)
                active = "split" if name == "classify" else name
                if name == "summarize":
                    active = "summarize"
                flow.markdown(
                    _stage_html(done, active, details), unsafe_allow_html=True
                )
            elif "clause" in event:
                payload = event["clause"]
                total = payload.get("total") or total
                last_index = payload.get("index") or last_index
                risk = payload.get("risk_level")
                if risk in counted:
                    counted[risk] += 1
                cards.append(_card_html(payload))
                if total:
                    progress.progress(
                        min(last_index / total, 1.0),
                        text=f"逐条判定　第 {last_index}/{total} 条",
                    )
                feed.markdown(
                    _feed_html(cards, last_index, total, counted),
                    unsafe_allow_html=True,
                )
                # judge 不进 done：它一直是"进行中"，直到 summarize 才结束
                details["judge"] = f"{last_index}/{total}" if total else ""
                flow.markdown(_stage_html(done, "judge", details), unsafe_allow_html=True)
            elif "summary" in event:
                payload = event["summary"]
                summary_text += str(payload.get("delta") or "")
                fallback = bool(payload.get("fallback"))
                summary_box.markdown(
                    _summary_html(summary_text, streaming=not fallback),
                    unsafe_allow_html=True,
                )
            elif "report" in event:
                st.session_state["report"] = event["report"]
                st.session_state["report_contract"] = contract_text.strip()
                st.session_state["report_type"] = contract_type
                received = True
    except api.ApiError as exc:
        progress.empty()
        flow.empty()
        feed.empty()
        summary_box.empty()
        st.error(str(exc))
        return False

    if not received:
        # 流提前结束但没有最终报告：不能显示"完成"，否则用户会以为审完了
        progress.empty()
        flow.empty()
        feed.empty()
        summary_box.empty()
        st.error("审查流在返回报告前结束，未拿到结果。请检查服务日志后重试。")
        return False

    progress.progress(1.0, text="完成")
    flow.empty()
    feed.empty()
    summary_box.empty()
    progress.empty()
    return True


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def _render_report(report: dict[str, Any]) -> None:
    summary = report.get("summary") or {}
    counts = summary.get("counts") or {}
    clauses = report.get("clauses") or []
    failures = report.get("failures") or []
    usage = report.get("usage") or {}

    st.markdown(
        T.section(
            "审查结论",
            num="02",
            meta=f"{len(clauses)} 条 · 失败 {len(failures)}",
        ),
        unsafe_allow_html=True,
    )

    items = [
        T.Kpi("条款", str(len(clauses)), foot=f"类型 {report.get('contract_type', '—')}"),
        T.Kpi("高风险", str(counts.get("high", 0)), foot="需优先处理"),
        T.Kpi("中风险", str(counts.get("medium", 0)), foot="建议修改"),
        T.Kpi("低风险", str(counts.get("low", 0)), foot="可保留"),
        T.Kpi("无风险", str(counts.get("none", 0)), foot="未发现问题"),
        T.Kpi("判定失败", str(len(failures)), foot="需人工复核"),
    ]
    st.markdown(T.kpi_grid(items), unsafe_allow_html=True)

    text = summary.get("text") or ""
    if text:
        # 摘要本身常以"整体结论："开头，再加标签就会出现两次
        prefix = "" if text.lstrip().startswith("整体结论") else "整体结论　"
        st.markdown(T.card(T.quote(prefix + text)), unsafe_allow_html=True)

    meta_bits = []
    if report.get("classify_reason"):
        meta_bits.append(f"类型判断：{report['classify_reason']}")
    if isinstance(usage.get("elapsed_ms"), (int, float)):
        meta_bits.append(f"耗时 {usage['elapsed_ms'] / 1000:.1f} s")
    if usage.get("resumed"):
        meta_bits.append("断点续跑")
    llm_usage = usage.get("llm") or {}
    if llm_usage.get("calls"):
        detail = f"模型调用 {llm_usage['calls']} 次 · {llm_usage.get('total_tokens', 0)} tokens"
        cost = llm_usage.get("estimated_cost")
        if isinstance(cost, (int, float)):
            detail += f" · 约 ¥{cost:.4f}"
        meta_bits.append(detail)
    if meta_bits:
        st.markdown(
            f'<div style="font-size:.84rem;color:{T.MUTE};margin-top:.5rem">'
            + "　·　".join(T.esc(bit) for bit in meta_bits)
            + "</div>",
            unsafe_allow_html=True,
        )

    # 实测范围：一份劳动合同的 10 条条款、各判 5 次，其中 60% 在相邻档之间浮动
    # （见 docs/test-records.md）。这里只陈述测到的事实，**不给通用阈值**——
    # "跨两档才算实质差异"当时没有验证过，不能拿来指导用户。
    st.markdown(
        f'<div style="font-size:.8rem;color:{T.MUTE};margin-top:.35rem">'
        "风险等级为单次判定结果。实测范围：10 条劳动合同条款各判 5 次，其中约 60% 在相邻档之间浮动；"
        "因此相邻档位的差异建议人工复核，不要直接当作结论变化。"
        "</div>",
        unsafe_allow_html=True,
    )

    # 未送审数量挂在报告上，追问触发页面重跑后仍然要显示
    if report.get("unreviewed"):
        st.warning(
            f"另有 {report['unreviewed']} 条超出单份审查上限，未送审；这些条款不在本次结果里。"
        )

    st.markdown(T.section("逐条结果", num="03", meta="按风险从高到低"), unsafe_allow_html=True)
    for key, label in GROUPS:
        group = [item for item in clauses if _bucket(item) == key]
        if not group:
            continue
        st.markdown(T.group_head(label, len(group)), unsafe_allow_html=True)
        for item in group:
            st.markdown(_card_html(item), unsafe_allow_html=True)

    failed = [item for item in clauses if _bucket(item) == "failed"]
    if failed:
        st.markdown(T.group_head("需要人工复核（判定失败）", len(failed)), unsafe_allow_html=True)
        for item in failed:
            st.markdown(_card_html(item), unsafe_allow_html=True)


def _render_followup(report: dict[str, Any], base_url: str) -> None:
    st.markdown(T.section("追问", num="04", meta="基于上面的结论回答"), unsafe_allow_html=True)
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("例如：第二条为什么是高危？要改哪里？")
    if not question:
        return

    history = list(st.session_state["messages"])  # 本轮之前的问答，作为上下文回带
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            answer = api.ask_followup(question, report, history=history, base_url=base_url)
        except api.ApiError as exc:
            answer = f"追问失败：{exc}"
        st.markdown(answer)
    st.session_state["messages"].append({"role": "assistant", "content": answer})


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------


def render() -> None:
    st.markdown(T.inject_css(), unsafe_allow_html=True)
    _init_state()

    samples = _load_samples()
    restore_drafts(st.session_state)
    # 示例文件可能被删：镜像里的旧选择不在选项里会让 selectbox 直接报错
    if st.session_state.get("sample_name") not in (SAMPLE_NONE, *samples.keys()):
        st.session_state["sample_name"] = SAMPLE_NONE
    base_url = st.session_state.get("api_base", api.DEFAULT_BASE_URL)
    online = api.health(base_url)

    st.markdown(
        T.page_head(
            "Review",
            "合同审查",
            "粘贴合同正文，逐条审查风险并给出法条依据。",
        ),
        unsafe_allow_html=True,
    )

    left, middle, right = st.columns([1.1, 1.3, 2.2])
    with left:
        contract_type = st.selectbox(
            "合同类型",
            ["auto", "internal", "external"],
            format_func=lambda value: CONTRACT_TYPE_LABEL[value],
            key="contract_type",
        )
    with middle:
        sample_name = st.selectbox("示例合同", [SAMPLE_NONE, *samples.keys()], key="sample_name")
    with right:
        tone = T.SAGE if online else T.SEAL
        st.markdown(
            f"<div style='margin-top:1.9rem;font-size:.88rem;color:{tone};"
            f"font-family:{T.FONT_MONO}'>● "
            f"{'审查服务已连接' if online else '未连接到审查服务，请先启动 uvicorn'}</div>",
            unsafe_allow_html=True,
        )

    # 选择示例时把正文写进输入框的会话状态；带 key 的 text_area 不会被 value=
    # 反复重置，用户改完正文再点按钮不会弹回上一次的内容
    if sample_name in samples and st.session_state.get("loaded_sample") != sample_name:
        st.session_state["contract_input"] = samples[sample_name]
        st.session_state["loaded_sample"] = sample_name
    elif sample_name not in samples:
        st.session_state["loaded_sample"] = sample_name

    contract_text = st.text_area(
        "合同正文", key="contract_input", height=260, label_visibility="collapsed",
        placeholder="在此粘贴合同全文……",
    )
    remember_drafts(st.session_state)

    action, hint = st.columns([1, 4])
    with action:
        start = st.button("开始审查", type="primary")
    with hint:
        st.markdown(
            f"<div style='margin-top:.55rem;font-size:.84rem;color:{T.MUTE}'>"
            "单份最多 80 条；单条判定超过 6 步或超时会降级为「需要人工复核」，不会静默丢条款。</div>",
            unsafe_allow_html=True,
        )

    if start:
        if not contract_text.strip():
            st.warning("合同正文不能为空")
            return
        st.session_state["report"] = None
        st.session_state["messages"] = []
        st.markdown(T.section("审查过程", num="01", meta="实时"), unsafe_allow_html=True)
        _run_review(contract_text, contract_type, base_url)

    report = st.session_state.get("report")
    if report:
        stale = (
            st.session_state.get("report_contract") != contract_text.strip()
            or st.session_state.get("report_type") != contract_type
        )
        if stale:
            st.warning("当前输入或合同类型已变化，下面是上一份报告的结论。请重新审查后再追问。")
        _render_report(report)
        if not stale:
            _render_followup(report, base_url)

    st.markdown(T.footnote(DISCLAIMER), unsafe_allow_html=True)


if __name__ == "__main__":
    st.set_page_config(page_title="合同审查", page_icon="📄", layout="wide")
    render()
