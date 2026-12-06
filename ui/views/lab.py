"""检索实验室：一条问题进去，看清检索到底干了什么。

为什么单独一页：审查报告只给"有风险 / 有依据"，看不到检索这一层；
评测看板给的是 100 题的平均数，也看不到单独一条命中的来龙去脉。
这一页把融合过程摊开——每条命中来自向量、词面，还是两路都认，
分数分别是多少，法域过滤把哪些领域排除在外。
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
for candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ui import api  # noqa: E402
from ui import theme as T  # noqa: E402

CONTRACT_TYPE_LABEL = {"all": "全部法域", "internal": "对内（劳动人事）", "external": "对外（商业 / 技术）"}
MODE_LABEL = {"hybrid": "混合（向量 + 词面）", "dense": "纯向量", "bm25": "纯词面"}
EXAMPLES = (
    "竞业限制期限最长可以约定多久",
    "数据处理者委托第三方处理个人信息需要什么条件",
    "开发方逾期交付，违约金上限怎么算",
)


def _fill(question: str) -> None:
    st.session_state["lab_query"] = question


def _render_result(result: dict) -> None:
    hits = result.get("hits") or []
    domains = result.get("domains") or []
    st.markdown(
        T.section(
            "检索结果",
            num="02",
            meta=f"{result.get('mode', '')} · top {result.get('top_k')}",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        T.kpi_grid(
            [
                T.Kpi("命中", str(len(hits)), foot=f"共 {result.get('top_k')} 名"),
                T.Kpi(
                    "用时",
                    str(result.get("elapsed_ms", "—")),
                    unit="ms",
                    foot="含向量化与融合",
                ),
                T.Kpi("法域", str(len(domains)), foot=" / ".join(str(item) for item in domains)),
                T.Kpi(
                    "最高分",
                    f"{hits[0]['similarity']:.4f}" if hits else "—",
                    foot=f"《{hits[0]['law']}》第{hits[0]['article_no']}条" if hits else "没有命中",
                ),
            ]
        ),
        unsafe_allow_html=True,
    )

    if not hits:
        st.markdown(
            T.empty_state(
                "没有命中任何法条",
                "可能是索引还没建（<code>scripts/build_index.py --rebuild</code>），"
                "也可能是问题与该法域关系太远。换「全部法域」再试一次。",
            ),
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        T.card(
            f'<div style="font-size:.82rem;color:{T.MUTE};margin-bottom:.4rem">'
            f"按融合分数排序。右侧大号数字是融合分；下面两条细条分别是两路的分量"
            f"（各自 min-max 归一化到 0–1，量纲不同，不能直接相加）。</div>"
            + T.traced_hits(hits)
        ),
        unsafe_allow_html=True,
    )

    with st.expander("原文与元数据（JSON）"):
        st.code(result, language="json")


def render() -> None:
    st.markdown(T.inject_css(), unsafe_allow_html=True)
    st.markdown(
        T.page_head(
            "Retrieval",
            "检索实验室",
            "输入一个问题，看清检索捞回了哪些法条、每条是被向量还是被词面捞上来的。",
        ),
        unsafe_allow_html=True,
    )

    base_url = st.session_state.get("api_base", api.DEFAULT_BASE_URL)
    st.session_state.setdefault("lab_query", "")

    first, second, third = st.columns([2.4, 1, 1])
    with first:
        query = st.text_input(
            "问题",
            key="lab_query",
            placeholder="例如：试用期最长可以约定多久",
        )
    with second:
        contract_type = st.selectbox(
            "法域",
            list(CONTRACT_TYPE_LABEL),
            format_func=lambda value: CONTRACT_TYPE_LABEL[value],
        )
    with third:
        mode = st.selectbox(
            "检索模式", list(MODE_LABEL), format_func=lambda value: MODE_LABEL[value]
        )

    controls, action = st.columns([3, 1])
    with controls:
        top_k = st.slider("返回条数", min_value=3, max_value=api.TOP_K_MAX, value=8, step=1)
    with action:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        run = st.button("检索", type="primary")

    st.markdown(
        f'<div style="font-size:.86rem;color:{T.MUTE};margin:.1rem 0 .2rem">试试：</div>',
        unsafe_allow_html=True,
    )
    example_cols = st.columns(len(EXAMPLES))
    for column, example in zip(example_cols, EXAMPLES, strict=True):
        with column:
            st.button(
                example,
                key=f"lab-example-{example}",
                on_click=_fill,
                args=(example,),
                use_container_width=True,
            )

    if run:
        if not query.strip():
            # 输入被清空后，上一次的结果不再代表当前问题：一并收起，避免误读
            st.session_state["lab_result"] = None
            st.warning("先输入一个问题")
        else:
            try:
                with st.spinner("检索中…"):
                    result = api.retrieve_debug(
                        query,
                        contract_type=contract_type,
                        top_k=top_k,
                        mode=mode,
                        base_url=base_url,
                    )
            except api.ApiError as exc:
                st.session_state["lab_result"] = None
                st.error(str(exc))
            else:
                st.session_state["lab_result"] = result

    result = st.session_state.get("lab_result")
    if result:
        asked = result.get("query", "")
        st.markdown(
            f'<div style="margin:.6rem 0 .2rem;font-family:{T.FONT_SERIF};font-size:1.08rem;color:{T.INK}">'
            f"「{T.esc(asked)}」</div>",
            unsafe_allow_html=True,
        )
        _render_result(result)
    else:
        st.markdown(
            T.section("怎么读这一页", num="01", meta="说明"), unsafe_allow_html=True
        )
        st.markdown(
            T.note(
                "混合检索把两路结果各自归一化后加权相加："
                "<b>向量</b>擅长「换个说法也能找到」，<b>词面（BM25）</b>擅长「法条原词的精确命中」。"
                "只出现在一路的命中，另一路显示为「—」而不是 0——"
                "0 分代表「算过但很低」，「—」代表「这条路根本没给出这条」。",
            ),
            unsafe_allow_html=True,
        )
    st.markdown(
        T.footnote("检索结果只反映法条与问题的相关性，不构成法律意见。"), unsafe_allow_html=True
    )


if __name__ == "__main__":
    st.set_page_config(page_title="检索实验室", page_icon="🔍", layout="wide")
    render()
