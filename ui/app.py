"""合同审查界面（Streamlit）。

运行方式（在 contract-agent/ 目录）：

    uv run streamlit run ui/app.py

需要先启动服务：

    uv run uvicorn contract_agent.main:app --app-dir src

设计取向：这份界面的对象是"印在纸上的条款"。所以底色是纸、正文用宋体、
唯一强调色是朱红（批注与印章的颜色），风险等级靠朱色的深浅与点的有无来区分，
其余一律灰阶。条款左侧留一条朱线，像法务在页边做批注。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from ui.api import ApiError, ask_followup, health, stream_review  # noqa: E402

SAMPLES = REPO_ROOT / "data" / "samples"
RISK_LABEL = {"high": "高", "medium": "中", "low": "低", "none": "无"}
RISK_COLOR = {"high": "#9E2B25", "medium": "#A9762F", "low": "#5B6670", "none": "#9A968C"}
STATUS_LABEL = {"ok": "已判定", "insufficient_evidence": "证据不足", "failed": "判定失败"}

CSS = """
<style>
  :root {
    --paper:#F7F6F2; --ink:#1C1C1A; --seal:#9E2B25; --rule:#D9D5CA; --mute:#6B675E;
  }
  .stApp { background: var(--paper); }
  /* 默认的 header 占位与 6rem 顶部内边距让首屏空掉一大块 */
  header[data-testid="stHeader"] { display: none; }
  .block-container { padding-top: 2.2rem !important; padding-bottom: 3rem !important; }
  html, body, [class*="css"] { color: var(--ink); }
  h1, h2, h3 { font-family: "Songti SC","SimSun","Noto Serif CJK SC",serif !important; letter-spacing: .02em; }
  h1 { font-size: 1.9rem; margin-bottom: .2rem; }
  .sub { color: var(--mute); font-size: .9rem; margin-bottom: 1.2rem; }
  .metric-line { border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
                 padding: .6rem 0; margin: .4rem 0 1.4rem 0; font-size: .95rem; }
  .metric-line b { font-family: "Songti SC","SimSun",serif; font-size: 1.15rem; }
  .clause { border-left: 3px solid var(--rule); padding: .1rem 0 .1rem .9rem; margin-bottom: 1.1rem; }
  .clause.high { border-left-color: var(--seal); }
  .clause.medium { border-left-color: #A9762F; }
  .clause.low { border-left-color: #5B6670; }
  .clause.failed { border-left-style: dotted; border-left-color: #9A968C; }
  .clause-no { font-family: "Songti SC","SimSun",serif; font-size: 1.05rem; font-weight: 600; }
  .risk { font-size: .8rem; padding: .05rem .45rem; border-radius: 2px; color: #fff; margin-left: .5rem; }
  .basis { color: var(--mute); font-size: .85rem; margin-top: .25rem; }
  .reason { margin-top: .45rem; font-size: .93rem; line-height: 1.65; }
  .advice { color: var(--mute); font-size: .88rem; margin-top: .3rem; }
  .fail-head { font-family: "Songti SC","SimSun",serif; color: #8A6A2F; margin: 1.4rem 0 .5rem; }
  .group-head { font-family: "Songti SC","SimSun",serif; color: var(--mute); font-size: .9rem;
                letter-spacing: .04em; border-bottom: 1px solid var(--rule);
                padding-bottom: .3rem; margin: 1.4rem 0 .9rem; }
  .disclaimer { color: var(--mute); font-size: .78rem; border-top: 1px solid var(--rule);
                margin-top: 2rem; padding-top: .6rem; }
</style>
"""


def _fragment(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _risk_chip(risk: str | None) -> str:
    if not risk:
        return ""
    return f'<span class="risk" style="background:{RISK_COLOR.get(risk, "#9A968C")}">{RISK_LABEL.get(risk, risk)}</span>'


def _clause_block(item: dict[str, Any]) -> None:
    status = item.get("status", "ok")
    risk = item.get("risk_level")
    css_class = "failed" if status == "failed" else (risk or "none")
    basis = "、".join(
        f"《{entry['law']}》第{entry['article_no']}条" for entry in item.get("basis") or []
    )
    reason = item.get("reasoning") or ""
    advice = item.get("suggestion") or ""
    failure = item.get("failure_reason") or ""

    _fragment(
        f'<div class="clause {css_class}">'
        f'<span class="clause-no">{item["clause_no"]}</span>{_risk_chip(risk)}'
        f'<span class="basis">{basis or STATUS_LABEL.get(status, status)}</span>'
        + (f'<div class="reason">{reason}</div>' if reason else "")
        + (f'<div class="advice">建议：{advice}</div>' if advice else "")
        + (f'<div class="advice">失败原因：{failure}</div>' if failure else "")
        + "</div>"
    )


def _load_samples() -> dict[str, str]:
    if not SAMPLES.exists():
        return {}
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(SAMPLES.glob("*.txt"))
    }


def _render_report(report: dict[str, Any]) -> None:
    summary = report.get("summary") or {}
    counts = summary.get("counts") or {}
    clauses = report.get("clauses") or []
    failures = report.get("failures") or []

    _fragment(
        '<div class="metric-line">'
        f'共 <b>{len(clauses)}</b> 条　·　'
        f'高风险 <b style="color:#9E2B25">{counts.get("high", 0)}</b>　·　'
        f'中风险 <b style="color:#A9762F">{counts.get("medium", 0)}</b>　·　'
        f'低风险 <b style="color:#5B6670">{counts.get("low", 0)}</b>　·　'
        f'无风险 <b>{counts.get("none", 0)}</b>　·　'
        f'判定失败 <b>{len(failures)}</b>'
        "</div>"
    )

    if summary.get("text"):
        text = summary["text"]
        # 摘要本身常以"整体结论："开头，再加标签就会出现两次
        prefix = "" if text.lstrip().startswith("整体结论") else "**整体结论**　"
        st.markdown(f"{prefix}{text}")

    # 未送审数量挂在报告上，追问触发页面重跑后仍然要显示
    if report.get("unreviewed"):
        st.warning(
            f"另有 {report['unreviewed']} 条超出单份审查上限，未送审；这些条款不在本次结果里。"
        )

    # 按风险分组：风险高的先看，失败与证据不足单列
    groups = (
        ("high", "高风险"),
        ("medium", "中风险"),
        ("low", "低风险"),
        ("none", "无风险"),
        ("insufficient_evidence", "证据不足"),
    )

    def bucket(item: dict[str, Any]) -> str:
        if item.get("status") == "failed":
            return "failed"
        if item.get("status") == "insufficient_evidence":
            return "insufficient_evidence"
        return item.get("risk_level") or "none"

    for key, label in groups:
        items = [item for item in clauses if bucket(item) == key]
        if not items:
            continue
        _fragment(f'<div class="group-head">{label}　{len(items)} 条</div>')
        for item in items:
            _clause_block(item)

    failed = [item for item in clauses if bucket(item) == "failed"]
    if failed:
        _fragment('<div class="fail-head">需要人工复核（判定失败）</div>')
        for item in failed:
            _clause_block(item)


def _init_state() -> None:
    st.session_state.setdefault("report", None)
    st.session_state.setdefault("contract_input", "")
    st.session_state.setdefault("loaded_sample", "（粘贴自己的）")
    st.session_state.setdefault("messages", [])


def main() -> None:
    # 居中版心：wide 会把法条理由拉到 1400px 宽，一行 130+ 字，读不下去
    st.set_page_config(page_title="合同审查", page_icon="📄", layout="centered")
    _fragment(CSS)
    _init_state()

    samples = _load_samples()
    base_url = st.session_state.get("api_base", "http://127.0.0.1:8000")

    # 窄栏：模式与连接状态
    left, middle, right = st.columns([1.4, 1.2, 2.4])
    with left:
        contract_type = st.selectbox(
            "合同类型", ["auto", "internal", "external"],
            format_func=lambda value: {"auto": "自动识别", "internal": "对内（劳动人事）", "external": "对外（商业/技术）"}[value],
        )
    with middle:
        sample_name = st.selectbox("示例合同", ["（粘贴自己的）", *samples.keys()])
    with right:
        online = health(base_url)
        st.markdown(
            f"<div style='margin-top:1.9rem;color:{'#3F6B4A' if online else '#9E2B25'};font-size:.85rem'>"
            f"{'● 审查服务已连接' if online else '● 未连接到审查服务，请先启动 uvicorn'}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<h1>合同审查</h1>", unsafe_allow_html=True)
    _fragment(
        '<div class="sub">粘贴合同正文，逐条审查风险并给出法条依据。'
        "结论仅供参考，不构成法律意见。</div>"
    )

    # 选择示例时把正文写进输入框的会话状态；带 key 的 text_area 不会被 value=
    # 反复重置，用户改完正文再点按钮不会弹回上一次的内容
    if sample_name in samples and st.session_state.get("loaded_sample") != sample_name:
        st.session_state["contract_input"] = samples[sample_name]
        st.session_state["loaded_sample"] = sample_name
    elif sample_name not in samples:
        st.session_state["loaded_sample"] = sample_name

    contract_text = st.text_area(
        "合同正文", key="contract_input", height=260, label_visibility="collapsed"
    )

    if st.button("开始审查", type="primary"):
        if not contract_text.strip():
            st.warning("合同正文不能为空")
            return
        st.session_state["report"] = None
        st.session_state["messages"] = []
        progress = st.progress(0.0, text="准备中…")
        stage_box = st.empty()
        last_index = 0
        total = 0
        received_report = False
        try:
            for event in stream_review(contract_text, contract_type, base_url=base_url):
                if "stage" in event:
                    payload = event["stage"]
                    stage_box.caption(f"{payload.get('name')}：{payload.get('detail', '')}")
                elif "clause" in event:
                    payload = event["clause"]
                    total = payload.get("total") or total
                    last_index = payload.get("index") or last_index
                    if total:
                        progress.progress(
                            min(last_index / total, 1.0),
                            text=f"第 {last_index}/{total} 条：{payload.get('clause_no', '')}",
                        )
                elif "report" in event:
                    st.session_state["report"] = event["report"]
                    # 记住这份报告对应哪段正文，切换合同后据此判断是否过期
                    st.session_state["report_contract"] = contract_text.strip()
                    st.session_state["report_type"] = contract_type
                    received_report = True
        except ApiError as exc:
            progress.empty()
            stage_box.empty()
            st.error(str(exc))
            return
        if not received_report:
            # 流提前结束但没有最终报告：不能显示"完成"，否则用户会以为审完了
            progress.empty()
            stage_box.empty()
            st.error("审查流在返回报告前结束，未拿到结果。请检查服务日志后重试。")
            return
        progress.progress(1.0, text="完成")
        stage_box.empty()

    report = st.session_state.get("report")
    if report:
        st.divider()
        # 正文或合同类型任一变了，报告就过期：只切类型也会换法域，不能继续追问
        stale = (
            st.session_state.get("report_contract") != contract_text.strip()
            or st.session_state.get("report_type") != contract_type
        )
        if stale:
            st.warning("当前输入或合同类型已变化，下面是上一份报告的结论。请重新审查后再追问。")
        _render_report(report)
        if not stale:
            _render_followup(report, base_url)

    _fragment('<div class="disclaimer">仅供参考，不构成法律意见。正式签署前应由法务或律师复核。</div>')


def _render_followup(report: dict[str, Any], base_url: str) -> None:
    st.divider()
    _fragment('<div class="fail-head" style="margin-top:0">追问</div>')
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
            answer = ask_followup(question, report, history=history, base_url=base_url)
        except ApiError as exc:
            answer = f"追问失败：{exc}"
        st.markdown(answer)
    st.session_state["messages"].append({"role": "assistant", "content": answer})


main()
