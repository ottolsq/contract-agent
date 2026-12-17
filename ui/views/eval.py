"""评测看板：把 reports/*.json 变成能看的结论，也把逐题的检索过程摊开。

为什么要有这一页：评测脚本只在终端打四行摘要，报告是几百 KB 的 JSON，
"哪几题没召回、差多少、比上版好了还是坏了"只能靠人翻文件。
这一页只做三件事——把同一次运行的数字读成结论、把这次运行和历史摆在一起、
把某一题为什么没命中摊开给人看。数据一律来自原始报告，不二次落盘。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
for candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ui import eval_runner  # noqa: E402
from ui import report_store as store  # noqa: E402
from ui import theme as T  # noqa: E402

# 报告目录可被环境变量覆盖：测试用临时目录，用户也可以指向另存的一份历史报告
REPORTS_DIR = Path(os.environ.get("CONTRACT_AGENT_REPORTS", REPO_ROOT / "reports"))
DISCLAIMER = "指标来自 reports/ 下的原始报告，只覆盖可判定的检索召回与条号存在性，不评价建议质量。"

STATUS_TONE = {"full": T.SAGE, "partial": T.OCHRE, "miss": T.SEAL}

# 章节编号按渲染顺序递增：没有基线时"与基线对比"整节不渲染，
# 硬编码的 06 会在页面上留下一个空号，看起来像漏了一段
_SECTION = {"n": 0}


def _section(title: str, *, meta: str = "") -> str:
    _SECTION["n"] += 1
    return T.section(title, num=f"{_SECTION['n']:02d}", meta=meta)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _num(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _delta_of(deltas: dict[str, float], key: str) -> float | None:
    return deltas.get(key)


# --------------------------------------------------------------------------
# 各区块
# --------------------------------------------------------------------------


def _render_overview(report: dict[str, Any], baseline: dict[str, Any] | None) -> None:
    st.markdown(_section("运行配置", meta="同配置才算同一实验"), unsafe_allow_html=True)
    rows = [(label, T.esc(value)) for label, value in store.config_rows(report)]
    st.markdown(T.card(T.kv(rows)), unsafe_allow_html=True)

    config = report.get("config") or {}
    if baseline is None:
        st.markdown(
            T.note(
                "没有找到同配置的历史运行，指标不显示变化量。<br>"
                "对比只发生在 <b>同一数据集 + 同一组配置</b> 之间：换了检索模式或 BM25 权重就是另一组实验，"
                "把两次的数字相减会得出错误结论。",
            ),
            unsafe_allow_html=True,
        )
        return

    same, mismatched = store.is_comparable(baseline, report)
    if not same:  # 理论上不会走到：基线本来就是按可比性挑的
        st.markdown(
            T.note("与所选基线的配置不一致：" + "、".join(mismatched), tone="warn"),
            unsafe_allow_html=True,
        )
        return
    base_config = baseline.get("config") or {}
    st.markdown(
        T.note(
            f"对比基线：<b>{T.esc(base_config.get('generated_at', ''))}</b>"
            f"（{T.esc(config.get('dataset', ''))}，{T.esc(config.get('retrieval_mode', ''))} 模式）",
            tone="good",
        ),
        unsafe_allow_html=True,
    )


def _kpi_cards(report: dict[str, Any], deltas: dict[str, float]) -> str:
    metrics = report.get("metrics") or {}
    total = int(metrics.get("questions") or 0)
    distribution = report.get("ranking_distribution") or {}
    top3 = (distribution.get("1-3") or {}).get("count") or 0
    misses = (distribution.get("未召回") or {}).get("count") or 0

    items = [
        T.Kpi(
            "Recall micro",
            _num(metrics.get("recall_micro")),
            delta=_delta_of(deltas, "recall_micro"),
            delta_unit="pt",
            foot=f"macro {_num(metrics.get('recall_macro'))}",
        ),
        T.Kpi(
            "MRR",
            _num(metrics.get("mrr")),
            delta=_delta_of(deltas, "mrr"),
            foot="首个命中名次的倒数均值",
        ),
        T.Kpi(
            "未召回",
            str(int(misses)),
            unit=f"/ {total}",
            foot="前 20 名内没有任何期望法条",
        ),
        T.Kpi(
            "前 3 名占比",
            f"{top3 / total:.0%}" if total else "—",
            foot=f"{int(top3)} 题落在 1–3 名",
        ),
        T.Kpi(
            "引用 L1",
            _num(metrics.get("citation_l1")),
            na=metrics.get("citation_l1") is None,
            foot="仅 full 模式评估" if metrics.get("citation_l1") is None else "条号存在性",
        ),
        T.Kpi(
            "题目数",
            str(total),
            foot=f"top_k {report.get('config', {}).get('top_k')} / 深度 {report.get('config', {}).get('rank_depth')}",
        ),
    ]
    return T.kpi_grid(items)


def _render_metrics(report: dict[str, Any], deltas: dict[str, float], runs: list[store.RunRef]) -> None:
    st.markdown(_section("核心指标", meta="Δ 为与基线的差值"), unsafe_allow_html=True)
    st.markdown(_kpi_cards(report, deltas), unsafe_allow_html=True)

    # 只画同配置的运行：把 hybrid 和 dense 连成一条线会读成"退步"
    points = store.trend(runs, key="recall_micro", like=report)
    if len(points) >= 2:
        series = [value for _moment, value in points]
        span = f"{points[0][0]:%m-%d} → {points[-1][0]:%m-%d}"
        body = (
            f'<div style="display:flex;align-items:center;gap:1.2rem;flex-wrap:wrap">'
            f'<div style="min-width:150px"><div style="font-size:.78rem;letter-spacing:.13em;'
            f'color:{T.MUTE};font-family:{T.FONT_MONO}">RECALL MICRO 趋势</div>'
            f'<div style="font-family:{T.FONT_MONO};font-size:1.18rem;margin-top:.25rem">'
            f"{series[0]:.4f} → {series[-1]:.4f}</div>"
            f'<div style="font-size:.82rem;color:{T.MUTE}">{span} · {len(series)} 次运行</div></div>'
            + T.sparkline(series, width=520, height=64, tone=T.SLATE)
            + "</div>"
        )
        st.markdown(T.card(body), unsafe_allow_html=True)


def _render_distribution(report: dict[str, Any], baseline: dict[str, Any] | None) -> None:
    st.markdown(
        _section("排名分布", meta="期望法条最好名次落在哪一档"),
        unsafe_allow_html=True,
    )
    rows = store.ranking_rows(report, baseline)
    bars = []
    for row in rows:
        marker = row["base_ratio"]
        bars.append(
            T.BarRow(
                label=row["bucket"],
                ratio=row["ratio"],
                note=f"{row['count']}　{row['ratio']:.0%}",
                tone=getattr(T, row["tone"].upper(), T.SLATE),
                marker=marker,
            )
        )
    if baseline:
        legend = (
            f'<div style="font-size:.82rem;color:{T.MUTE};margin-top:.8rem">'
            f"条形 = 本次占比，竖线 = 基线占比。未召回 {rows[-1]['count']} 题，"
            f"是优化优先级最高的一档。</div>"
        )
    else:
        legend = (
            f'<div style="font-size:.82rem;color:{T.MUTE};margin-top:.8rem">'
            f"条形 = 各档占比。未召回 {rows[-1]['count']} 题，是优化优先级最高的一档。</div>"
        )
    st.markdown(T.card(T.bar_chart(bars, scale=1.0) + legend), unsafe_allow_html=True)


def _render_questions(report: dict[str, Any]) -> None:
    rows = store.question_rows(report)
    st.markdown(
        _section("逐题结果", meta=f"{len(rows)} 题"), unsafe_allow_html=True
    )

    left, right = st.columns([2.2, 1.5])
    with left:
        status = st.radio(
            "筛选",
            ["全部", "未召回", "召回不足", "前 3 名"],
            horizontal=True,
            label_visibility="collapsed",
            key="eval_status_filter",
        )
    with right:
        query = st.text_input(
            "搜索",
            placeholder="按题号或关键词过滤，如 tech / 试用期",
            label_visibility="collapsed",
            key="eval_query",
        )

    picked = store.filter_questions(rows, status=status, query=query)
    if not picked:
        st.markdown(
            T.empty_state("没有符合条件的题目", "换一个筛选条件，或清空搜索框。"),
            unsafe_allow_html=True,
        )
        return

    counts = {key: sum(1 for row in picked if row.status == key) for key in ("full", "partial", "miss")}
    st.markdown(
        f'<div style="font-size:.86rem;color:{T.MUTE};margin:.2rem 0 .6rem">'
        f"当前 {len(picked)} 题　·　全部召回 {counts['full']}　部分召回 {counts['partial']}　"
        f"未召回 {counts['miss']}</div>",
        unsafe_allow_html=True,
    )

    table_rows: list[list[Any]] = []
    for row in picked:
        tone = STATUS_TONE.get(row.status, T.MUTE)
        table_rows.append(
            [
                (f'<span style="font-family:{T.FONT_MONO};font-size:.84rem">{T.esc(row.id)}</span>', "nowrap"),
                T.esc(row.question[:64]) + ("…" if len(row.question) > 64 else ""),
                (T.esc(row.contract_type), "nowrap"),
                (f"{row.hit_count}/{row.expected_count}", "num"),
                ("—" if row.best_rank is None else str(row.best_rank), "num"),
                (T.chip(store.STATUS_LABEL.get(row.status, row.status), tone=tone), "nowrap"),
            ]
        )
    st.markdown(
        T.card(
            '<div class="table-scroll">'
            + T.table(
                ["题号", "问题", "类型", "命中", "最佳名次", "状态"],
                table_rows,
                num_cols=(3, 4),
            )
            + "</div>",
            flush=True,
        )
        + (
            f'<div style="font-size:.82rem;color:{T.MUTE};padding:.5rem .7rem .1rem">'
            f"共 {len(picked)} 题；表格区域可滚动，表头固定。</div>"
            if len(picked) > 12
            else ""
        ),
        unsafe_allow_html=True,
    )

    _render_detail(report, picked)


def _render_detail(report: dict[str, Any], picked: list[store.QuestionRow]) -> None:
    ids = [row.id for row in picked]
    default = 0
    for index, row in enumerate(picked):
        if row.status == "miss":
            default = index
            break
    st.markdown(
        _section("检索过程", meta="为什么命中 / 为什么没命中"), unsafe_allow_html=True
    )
    choice = st.selectbox(
        "查看某一题",
        ids,
        index=min(default, len(ids) - 1),
        format_func=lambda value: value,
        key="eval_detail_id",
    )
    # 筛选条件变了以后旧的选择可能已不在选项里：退回首行，不让页面炸掉
    row = next((item for item in picked if item.id == choice), picked[0])
    detail = store.retrieval_detail(report, row.id)
    expected = store.expected_articles(report, choice)

    tone = STATUS_TONE.get(row.status, T.MUTE)
    head = (
        f'<div style="font-family:{T.FONT_SERIF};font-size:1.1rem;line-height:1.7;color:{T.INK}">'
        f"{T.esc(row.question)}</div>"
        f'<div style="margin-top:.5rem;display:flex;gap:.45rem;flex-wrap:wrap;align-items:center">'
        + T.chip(store.STATUS_LABEL.get(row.status, row.status), tone=tone)
        + T.tag(f"{row.contract_type} · recall {row.recall:.2f} · best_rank "
                f"{row.best_rank if row.best_rank is not None else '—'}")
        + "".join(
            T.chip(f"《{entry.get('law')}》第{entry.get('article_no')}条", tone=T.SEAL, solid=False)
            for entry in expected
        )
        + "</div>"
    )
    st.markdown(T.card(head), unsafe_allow_html=True)

    if not detail:
        st.markdown(
            T.note("这道题的报告里没有检索明细（可能来自更早版本的报告）。", tone="warn"),
            unsafe_allow_html=True,
        )
        return

    show = 10
    shown = detail[:show]
    hits = [
        T.Hit(
            rank=item["rank"],
            law=item["law"],
            article_no=item["article_no"],
            similarity=item["similarity"],
            snippet="",
            expected=item["expected"],
        )
        for item in shown
    ]
    # 说明必须跟着实际内容走：没有期望法条时说"朱色标记"是空话，
    # 而"期望法条排第几"正是判它未召回的依据
    expected_rank = next((item["rank"] for item in detail if item["expected"]), None)
    if expected_rank is not None and expected_rank <= min(show, len(detail)):
        verdict = f"朱色左线标记的是期望法条（第 {expected_rank} 名）。"
    elif expected_rank is not None:
        verdict = f"期望法条排在第 {expected_rank} 名，没进前 {show} 条。"
    else:
        verdict = f"{len(detail)} 条候选里没有出现期望法条——这就是它被判未召回的原因。"
    caption = (
        f'<div style="font-size:.82rem;color:{T.MUTE};margin-bottom:.5rem">'
        f"共 {len(detail)} 条候选，按融合分数排序；显示前 {min(show, len(detail))} 条。{verdict}</div>"
    )
    st.markdown(T.card(caption + T.hit_list(hits)), unsafe_allow_html=True)

    answer = store.question_answer(report, row.id)
    if answer:
        citation = answer.get("citation") or {}
        text = answer.get("answer") or ""
        if answer.get("answer_error"):
            st.markdown(
                T.note(f"生成失败：{T.esc(answer['answer_error'])}", tone="bad"),
                unsafe_allow_html=True,
            )
        elif text:
            resolved = citation.get("resolved") or []
            chips = "".join(
                T.chip(
                    f"《{entry.get('law')}》第{entry.get('article_no')}条",
                    tone=T.SAGE if entry.get("valid") else T.SEAL,
                )
                for entry in resolved
            )
            body = (
                f'<div style="font-size:.98rem;line-height:1.8;white-space:pre-wrap">'
                f"{T.esc(text)}</div>"
                f'<div style="margin-top:.7rem;display:flex;gap:.4rem;flex-wrap:wrap">'
                f"{chips}</div>"
                f'<div style="font-size:.82rem;color:{T.MUTE};margin-top:.5rem">'
                f"L1 = {citation.get('valid', 0)}/{citation.get('total', 0)}，"
                f"只核对条号是否存在于语料</div>"
            )
            st.markdown(T.card(body), unsafe_allow_html=True)

    with st.expander("查看完整候选列表（JSON）"):
        st.code(json.dumps(detail, ensure_ascii=False, indent=2), language="json")


def _render_compare(report: dict[str, Any], baseline: dict[str, Any] | None) -> None:
    if baseline is None:
        return
    st.markdown(_section("与基线对比", meta="同一配置的上一版"), unsafe_allow_html=True)
    rows = []
    for key, label in store.RETRIEVAL_METRICS:
        current_value = store.metric(report, key)
        base_value = store.metric(baseline, key)
        if current_value is None and base_value is None:
            continue
        delta = None if (current_value is None or base_value is None) else current_value - base_value
        if delta is None:
            delta_html = '<span style="color:#7C7668">—</span>'
        else:
            colour = T.SAGE if delta > 0 else (T.SEAL if delta < 0 else T.MUTE)
            arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "±")
            delta_html = f'<span style="color:{colour}">{arrow} {abs(delta):.4f}</span>'
        rows.append(
            [
                T.esc(label),
                (_num(current_value), "num"),
                (_num(base_value), "num"),
                (delta_html, "num"),
            ]
        )
    st.markdown(T.card(T.table(["指标", "本次", "基线", "变化"], rows, num_cols=(1, 2, 3))), unsafe_allow_html=True)



def _render_broken_reports(runs: list[store.RunRef], *, skip: str = "") -> None:
    """把读不出来的报告列出来：跳过它们，但不能假装它们不存在。"""
    broken = [name for name in store.unreadable_runs(runs) if name != skip]
    if not broken:
        return
    st.markdown(
        T.note(
            "以下报告无法解析，已从对比与趋势中排除："
            + "、".join(T.esc(name) for name in broken),
            tone="warn",
        ),
        unsafe_allow_html=True,
    )


def _render_live_run(report: dict[str, Any]) -> None:
    """用当前报告的配置重跑一次检索评测：过程可见，结果自动跳到新报告。"""
    st.markdown(
        _section("在线运行", meta="同配置重跑，过程可见"),
        unsafe_allow_html=True,
    )
    config = report.get("config") or {}
    mode = str(config.get("mode") or "retrieval")
    if mode != "retrieval":
        st.markdown(
            T.note(
                "在线重跑只覆盖<b>检索评测</b>（不调用模型）。分类与完整模式要真实调用模型，"
                "请在终端跑：<code>python scripts/evaluate.py --mode full</code>。",
            ),
            unsafe_allow_html=True,
        )
        return

    raw_dataset = config.get("dataset") or ""
    if not raw_dataset:
        st.markdown(T.note("报告里没有记数据集路径，无法重跑。", tone="warn"), unsafe_allow_html=True)
        return
    dataset = Path(raw_dataset)
    resolved = dataset if dataset.is_absolute() else REPO_ROOT / dataset
    if not resolved.exists():
        st.markdown(
            T.note(f"数据集不存在：{T.esc(str(resolved))}", tone="warn"),
            unsafe_allow_html=True,
        )
        return

    weight = config.get("hybrid_bm25_weight")
    spec = eval_runner.RunSpec(
        dataset=resolved,
        reports_dir=REPORTS_DIR.resolve(),
        mode="retrieval",
        top_k=int(config.get("top_k") or 5),
        rank_depth=int(config.get("rank_depth") or 20),
        retrieval_mode=config.get("retrieval_mode"),
        hybrid_bm25_weight=float(weight) if isinstance(weight, (int, float)) else None,
        # 历史报告没有这个键 ⇒ 当时关闭；显式传 off，别让子进程读 .env 的当前值
        query_rewrite=config.get("query_rewrite") or "off",
    )
    st.markdown(
        f'<div style="font-size:.86rem;color:{T.MUTE};margin-bottom:.5rem">'
        f"将运行 {T.tag('scripts/evaluate.py --mode retrieval')} · "
        f"数据集 {T.tag(resolved.name)} · top_k {spec.top_k} / 深度 {spec.rank_depth} · "
        f"检索 {T.tag(spec.retrieval_mode or '当前环境')}"
        f"{f' / BM25 权重 {spec.hybrid_bm25_weight:g}' if spec.hybrid_bm25_weight is not None else ''}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not st.button("开始重跑", key="eval_rerun"):
        return

    # 每次运行一套独立文件：并发会话不会互相覆盖进度与日志
    run_dir = REPO_ROOT / "data" / "tmp"
    eval_runner.cleanup_stale(run_dir)
    progress_path = eval_runner.new_progress_path(run_dir)
    bar = st.progress(0.0, text="启动中…")
    live = st.empty()
    counters = {"miss": 0, "done": 0}

    def on_event(event: dict[str, Any]) -> None:
        if event.get("event") != "question":
            return
        index = int(event.get("index") or 0)
        total = int(event.get("total") or 0) or 1
        counters["done"] = index
        if event.get("bucket") == "未召回":
            counters["miss"] += 1
        bar.progress(min(index / total, 1.0), text=f"检索第 {index}/{total} 题")
        live.markdown(
            f'<div style="font-size:.86rem;color:{T.MUTE};font-family:{T.FONT_MONO}">'
            f"{T.esc(str(event.get('id', '')))}　名次分桶 {T.esc(str(event.get('bucket', '')))}"
            f"　累计未召回 {counters['miss']}</div>",
            unsafe_allow_html=True,
        )

    try:
        code = eval_runner.run_evaluation(
            spec,
            script=REPO_ROOT / "scripts" / "evaluate.py",
            progress_path=progress_path,
            workdir=REPO_ROOT,
            on_event=on_event,
        )
    except TimeoutError as exc:
        bar.empty()
        live.empty()
        st.error(str(exc))
        return

    bar.progress(1.0, text="完成")
    if code != 0:
        live.empty()
        st.error(f"评测未通过（退出码 {code}）。下面是被测脚本的最后输出：")
        st.code(eval_runner.read_log(progress_path)[-2000:] or "（没有输出）", language="text")
        return

    # 不用 clear_cache()：缓存键带纳秒 mtime 与文件大小，新报告会自动被重新解析，
    # 其余报告继续用缓存。清空一次等于把上百份报告的钱再付一遍。
    st.session_state["eval_jump_latest"] = True
    st.rerun()

def _classify_policy_note(report: dict[str, Any]) -> tuple[str, str]:
    """返回 (分区标签, 降级脚注)。

    优先读报告里显式记录的开关；**缺字段不等于"关闭"**——仓库里就有改策略之前
    归档的报告，它们按"冲突降级"跑完，却没有这个字段。所以缺字段时按当时的
    策略描述推断，认不出来就中性表述，不断言策略。
    """
    config = report.get("config") or {}
    veto = config.get("classify_rule_veto")
    policy = str(config.get("classify_policy") or "")

    if veto is True:
        return "分类评测 · 规则否决已开启", "规则与模型冲突，或模型不可用时降级为全领域"
    if veto is False:
        return "分类评测 · 规则只记录", "模型不可用或输出无法解析时降级为全领域"

    # 历史报告：开关字段还不存在，按 classify_policy 当时的写法判断。
    # 只认"不否决"这个新写法里的关键词——"只记录"不能当判据：
    # 旧串"规则冲突才降级；置信度只记录"里也有"只记录"。
    if "不否决" in policy:
        return "分类评测 · 规则只记录", "模型不可用或输出无法解析时降级为全领域"
    if "冲突" in policy and "降级" in policy:
        return (
            "分类评测 · 规则否决已开启（历史报告）",
            "规则与模型冲突，或模型不可用时降级为全领域",
        )
    return "", "降级原因见报告配置（该报告未记录分类策略开关）"


def _render_classify(report: dict[str, Any], deltas: dict[str, float]) -> None:
    metrics = report.get("metrics") or {}
    policy_meta, fallback_foot = _classify_policy_note(report)
    st.markdown(_section("核心指标", meta=policy_meta), unsafe_allow_html=True)
    items = [
        T.Kpi("准确率", f"{float(metrics.get('accuracy') or 0):.1%}",
              delta=_delta_of(deltas, "accuracy"), delta_unit="pt",
              foot=f"{metrics.get('questions')} 题"),
        T.Kpi("已判定准确率",
              "—" if metrics.get("decided_accuracy") is None else f"{metrics['decided_accuracy']:.1%}",
              na=metrics.get("decided_accuracy") is None,
              foot=f"剔除降级后的 {metrics.get('decided')} 题"),
        T.Kpi("降级率", f"{float(metrics.get('fallback_rate') or 0):.1%}",
              foot=fallback_foot),
        T.Kpi("域过滤丢失", str(len(metrics.get("lost_questions") or [])),
              foot="期望法条落在被过滤掉的领域"),
    ]
    st.markdown(T.kpi_grid(items), unsafe_allow_html=True)

    st.markdown(_section("混淆矩阵", meta="期望 → 预测"), unsafe_allow_html=True)
    confusion = metrics.get("confusion") or {}
    columns = ["internal", "external", "all"]
    rows = []
    for expected, row in confusion.items():
        cells = [(T.esc(expected), "strong")]
        for column in columns:
            value = int(row.get(column) or 0)
            weight = "font-weight:600;color:#1A1A17" if column == expected and value else ""
            cells.append((f'<span style="{weight}">{value}</span>', "num"))
        rows.append(cells)
    st.markdown(
        T.card(T.table(["期望 \\ 预测", *columns], rows, num_cols=(1, 2, 3))),
        unsafe_allow_html=True,
    )

    lost = metrics.get("lost_questions") or []
    if lost:
        st.markdown(
            T.note("域过滤丢失：" + "、".join(T.esc(item) for item in lost), tone="warn"),
            unsafe_allow_html=True,
        )

    st.markdown(_section("逐题结果", meta="分类判断依据"), unsafe_allow_html=True)
    rows = []
    for item in report.get("per_question") or []:
        correct = item.get("predicted") == item.get("expected")
        rows.append(
            [
                (f'<span style="font-family:{T.FONT_MONO};font-size:.84rem">{T.esc(item.get("id"))}</span>', "nowrap"),
                T.esc(str(item.get("question"))[:56]),
                (T.esc(str(item.get("expected"))), "nowrap"),
                (
                    T.chip(
                        str(item.get("predicted")),
                        tone=T.SAGE if correct else T.SEAL,
                    ),
                    "nowrap",
                ),
                ("是" if item.get("fallback") else "否", "nowrap"),
                (T.esc(str(item.get("reason") or "")[:40]), ""),
            ]
        )
    st.markdown(
        T.card(T.table(["题号", "问题", "期望", "预测", "降级", "理由"], rows)),
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------


def render() -> None:
    _SECTION["n"] = 0
    st.markdown(T.inject_css(), unsafe_allow_html=True)
    st.markdown(
        T.page_head(
            "Evaluation",
            "评测看板",
            "读 reports/ 下的原始报告：这一次的数字、和上一版的差、以及某一题为什么没命中。",
        ),
        unsafe_allow_html=True,
    )

    runs = store.discover(REPORTS_DIR)
    if not runs:
        st.markdown(
            T.empty_state(
                "还没有评测报告",
                "在项目根目录跑一次评测，报告会落到 reports/：<br><br>"
                f'<span style="font-family:{T.FONT_MONO};font-size:.88rem">'
                "python scripts/evaluate.py --mode retrieval</span><br><br>"
                "页面会自动列出 reports/ 下的全部报告。",
            ),
            unsafe_allow_html=True,
        )
        st.markdown(T.footnote(DISCLAIMER), unsafe_allow_html=True)
        return

    # 刚跑完的评测要落在新报告上：这一步必须发生在 selectbox 创建之前
    if st.session_state.pop("eval_jump_latest", False):
        st.session_state["eval_run_index"] = 0

    left, right = st.columns([3.4, 1])
    with left:
        index = st.selectbox(
            "运行",
            range(len(runs)),
            format_func=lambda value: runs[value].label(),
            key="eval_run_index",
        )
    with right:
        st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        if st.button("重新读取报告", key="eval_reload"):
            store.clear_cache()
            st.rerun()

    run = runs[index]
    report = store.try_load(run)
    if report is None:
        st.markdown(
            T.note(
                f"这份报告读不出来，已跳过：<b>{T.esc(run.path.name)}</b><br>"
                "文件可能被手工改过、传输中断或写到一半。上面的「运行」里换一份即可，"
                "其它报告不受影响。",
                tone="bad",
            ),
            unsafe_allow_html=True,
        )
        _render_broken_reports(runs, skip=run.path.name)
        st.markdown(T.footnote(DISCLAIMER), unsafe_allow_html=True)
        return

    baseline_ref = store.find_baseline(runs, index)
    baseline = store.try_load(baseline_ref) if baseline_ref else None
    deltas = store.metric_deltas(report, baseline)
    _render_broken_reports(runs, skip=run.path.name)

    st.markdown(
        f'<div style="display:flex;gap:.5rem;flex-wrap:wrap;align-items:center;margin:.3rem 0 1rem">'
        f'{T.tag(run.path.name)}'
        f'{T.chip(store.headline(report), tone=T.SLATE)}'
        f'{T.chip(("分类评测" if store.report_kind(report) == "classify" else "检索评测"), tone=T.MUTE, solid=False)}'
        f"</div>",
        unsafe_allow_html=True,
    )

    _render_overview(report, baseline)
    if store.report_kind(report) == "classify":
        _render_classify(report, deltas)
    else:
        _render_metrics(report, deltas, runs)
        _render_distribution(report, baseline)
        _render_questions(report)
        _render_compare(report, baseline)
        _render_live_run(report)

    st.markdown(_section("导出", meta="可粘进 issue 或阶段记录"), unsafe_allow_html=True)
    markdown = store.export_markdown(report, baseline)
    columns = st.columns([1, 1, 3])
    with columns[0]:
        st.download_button(
            "下载 Markdown 摘要",
            data=markdown.encode("utf-8"),
            file_name=f"{run.path.stem}-summary.md",
            mime="text/markdown",
            key="eval_download_md",
        )
    with columns[1]:
        st.download_button(
            "下载原始 JSON",
            data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=run.path.name,
            mime="application/json",
            key="eval_download_json",
        )

    notes = report.get("notes") or []
    if notes:
        st.markdown(
            T.note("<br>".join("· " + T.esc(item) for item in notes), tone="warn"),
            unsafe_allow_html=True,
        )
    st.markdown(T.footnote(DISCLAIMER), unsafe_allow_html=True)


if __name__ == "__main__":
    st.set_page_config(page_title="评测看板", page_icon="📊", layout="wide")
    render()
