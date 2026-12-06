"""界面的视觉层：设计 token、CSS 和内联 HTML/SVG 组件。

为什么单独成一个模块：三个页面（审查台、评测看板、检索实验室）要长得像同一套系统。
把配色、字号、间距和"卡片 / 指标 / 条形图 / 迷你折线"这些积木集中在这里，
页面里只描述内容，不重复写样式；改一次视觉，三页同时生效。

取向：公文纸。暖纸底、宋体标题、朱红只用在一处（印章色，即强调与最高风险），
数字统一用等宽字体——法务在看表格时对齐比好看更重要。
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# token
# --------------------------------------------------------------------------

PAPER = "#F4F1EA"
PAPER_2 = "#EBE6DA"
CARD = "#FFFCF5"
INK = "#1A1A17"
INK_2 = "#45423B"
MUTE = "#7C7668"
LINE = "#E1DACB"
LINE_2 = "#CFC6B2"
SEAL = "#9E2B25"
SEAL_DEEP = "#7A1F1B"
OCHRE = "#A9762F"
SLATE = "#4F5D6B"
SAGE = "#3F6B4A"

FONT_SERIF = '"Songti SC","SimSun","Noto Serif SC","Source Han Serif SC",serif'
FONT_SANS = '"Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif'
FONT_MONO = '"Cascadia Mono","Consolas","SFMono-Regular",ui-monospace,monospace'

RISK_TONE = {
    "high": SEAL,
    "medium": OCHRE,
    "low": SLATE,
    "none": MUTE,
    "failed": MUTE,
    "insufficient_evidence": OCHRE,
}
RISK_LABEL = {"high": "高", "medium": "中", "low": "低", "none": "无"}


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


# --------------------------------------------------------------------------
# 全局样式
# --------------------------------------------------------------------------

_CSS = f"""
<style>
  :root {{
    --paper:{PAPER}; --paper2:{PAPER_2}; --card:{CARD};
    --ink:{INK}; --ink2:{INK_2}; --mute:{MUTE};
    --line:{LINE}; --line2:{LINE_2};
    --seal:{SEAL}; --ochre:{OCHRE}; --slate:{SLATE}; --sage:{SAGE};
    --serif:{FONT_SERIF}; --sans:{FONT_SANS}; --mono:{FONT_MONO};
  }}

  /* 全站字号：组件尺寸都用 rem，放大根字号一处生效；
     正文 14px→15px、标签 11px→13px 这一档最需要放大的是最小号字 */
  html {{ font-size: 17px; }}

  .stApp {{ background: var(--paper); }}

  /* 顶部条：不要 display:none。侧栏收起后的展开按钮（stExpandSidebarButton）
     就渲染在 header → stToolbar 里面，把这两层一起隐藏，侧栏就再也打不开了。
     这里只把整条 bar 变成半透明纸色，并隐藏会破坏版面的部署按钮。 */
  header[data-testid="stHeader"] {{
    /* 透明：header 横跨整页，给它底色会在侧栏顶部压出一条色差带 */
    background: transparent;
    box-shadow: none;
  }}
  [data-testid="stToolbar"] {{ background: transparent; }}
  [data-testid="stAppDeployButton"] {{ display: none; }}
  #MainMenu, footer {{ visibility: hidden; }}

  /* 侧栏开合按钮：纸面配色，保证在纸色底上看得见、点得到 */
  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapseButton"] {{
    color: var(--ink2) !important;
    border-radius: 3px;
    /* Streamlit 默认 visibility:hidden，要悬停侧栏才出现；
       第一次用的人找不到开合入口，这里让它常显、悬停加深 */
    visibility: visible !important;
    opacity: .55;
    transition: opacity .15s ease;
  }}
  [data-testid="stSidebarCollapseButton"]:hover,
  [data-testid="stExpandSidebarButton"]:hover {{
    opacity: 1;
  }}
  [data-testid="stExpandSidebarButton"]:hover,
  [data-testid="stSidebarCollapseButton"]:hover {{
    color: var(--seal) !important;
    background: var(--paper2);
  }}

  .stMainBlockContainer, .block-container {{
    /* 让开固定在顶部的 header，避免页头被开合按钮压住 */
    padding-top: 4.2rem !important;
    padding-bottom: 4rem !important;
    max-width: 1180px !important;
  }}
  [data-testid="stVerticalBlock"] {{ gap: .55rem; }}
  [data-testid="stHorizontalBlock"] {{ gap: .9rem; }}
  [data-testid="stMarkdownContainer"] p {{ margin: 0; }}

  html, body, [class*="css"] {{
    font-family: var(--sans);
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
  }}

  /* ---------- 侧栏 ---------- */
  [data-testid="stSidebar"] {{
    background: var(--paper2);
    border-right: 1px solid var(--line);
  }}
  [data-testid="stSidebar"] .stMainBlockContainer,
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: .15rem; }}
  [data-testid="stSidebarNav"] {{ padding-top: .5rem; }}
  /* 只给链接本身设字体。图标是 Material Symbols 的连字（"gavel" 直接显示成图标），
     一旦对链接里的 span 统一设字体，图标就会退化成英文单词——2026-12-06 实测踩过。 */
  [data-testid="stSidebarNavLink"] {{
    font-family: var(--sans); font-size: .98rem; letter-spacing: .02em;
    border-radius: 3px; padding: .18rem .4rem;
  }}

  /* 导航由 st.navigation 固定渲染在侧栏顶部，这段品牌块只能落在它下面，
     所以按"署名"的分量设计，不要做成压在导航上面的标题。 */
  .brand {{ padding: .9rem 0 .1rem; border-top: 1px solid var(--line2); margin: .6rem 0 .2rem; }}
  .brand .mark {{
    font-family: var(--serif); font-size: .94rem; letter-spacing: .1em;
    color: var(--ink2); line-height: 1.3;
  }}
  .brand .stamp {{
    display: inline-block; margin-top: .35rem; padding: .04rem .34rem;
    border: 1px solid var(--seal); color: var(--seal);
    font-size: .66rem; letter-spacing: .16em;
  }}
  .brand .sub {{
    margin-top: .3rem; font-size: .68rem; letter-spacing: .12em;
    text-transform: uppercase; color: var(--mute); font-family: var(--mono);
  }}

  /* ---------- 页头 ---------- */
  .pagehead {{ padding: .2rem 0 .9rem; border-bottom: 1px solid var(--line2); margin-bottom: .4rem; }}
  .pagehead .kicker {{
    font-family: var(--mono); font-size: .78rem; letter-spacing: .24em;
    text-transform: uppercase; color: var(--seal);
  }}
  .pagehead h1 {{
    font-family: var(--serif); font-size: 2rem; font-weight: 600;
    letter-spacing: .04em; margin: .35rem 0 .3rem; color: var(--ink);
  }}
  /* ch 是拉丁字符宽度，中文按它算一行只有三十来字：用 rem 直接定版心宽度 */
  .pagehead .lede {{ color: var(--ink2); font-size: 1rem; line-height: 1.7; max-width: 46rem; }}

  /* ---------- 分节 ---------- */
  .sec {{ display: flex; align-items: baseline; gap: .7rem; margin: 1.9rem 0 .85rem; }}
  .sec .num {{
    font-family: var(--mono); font-size: .8rem; color: var(--seal);
    letter-spacing: .1em; padding-top: .1rem;
  }}
  .sec h2 {{
    font-family: var(--serif); font-size: 1.13rem; font-weight: 600;
    letter-spacing: .06em; margin: 0; color: var(--ink); white-space: nowrap;
  }}
  .sec .rule {{ flex: 1; height: 1px; background: var(--line2); }}
  .sec .meta {{
    font-family: var(--mono); font-size: .8rem; color: var(--mute);
    letter-spacing: .04em; white-space: nowrap;
  }}

  /* ---------- 卡片 ---------- */
  .card {{
    background: var(--card); border: 1px solid var(--line);
    border-radius: 5px; padding: 1rem 1.1rem;
    box-shadow: 0 1px 0 rgba(26,26,23,.035);
  }}
  .card.flush {{ padding: 0; overflow: hidden; }}
  .card.tint {{ background: var(--paper2); border-color: var(--line2); }}
  .card.accent {{ border-left: 3px solid var(--seal); }}

  /* ---------- 指标 ---------- */
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)); gap: .7rem; }}
  .kpi {{
    background: var(--card); border: 1px solid var(--line); border-radius: 5px;
    padding: .8rem .9rem .75rem; position: relative; overflow: hidden;
  }}
  .kpi .label {{
    font-size: .78rem; letter-spacing: .13em; color: var(--mute);
    text-transform: uppercase; font-family: var(--mono);
  }}
  .kpi .value {{
    font-family: var(--mono); font-size: 1.6rem; font-weight: 600;
    letter-spacing: -.01em; margin: .3rem 0 0; color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .kpi .value .unit {{ font-size: .82rem; color: var(--mute); margin-left: .18rem; font-weight: 400; }}
  .kpi .foot {{ margin-top: .32rem; font-size: .82rem; color: var(--mute); line-height: 1.4; }}
  .kpi .delta {{ font-family: var(--mono); font-size: .82rem; }}
  .kpi .delta.up {{ color: var(--sage); }}
  .kpi .delta.down {{ color: var(--seal); }}
  .kpi .delta.flat {{ color: var(--mute); }}
  .kpi.na .value {{ color: var(--mute); font-size: 1.17rem; }}

  /* ---------- 徽标 ---------- */
  .chip {{
    display: inline-block; padding: .06rem .42rem; border-radius: 2px;
    font-size: .8rem; letter-spacing: .04em; line-height: 1.5;
    border: 1px solid transparent; white-space: nowrap;
  }}
  .chip.solid {{ color: #fff; }}
  .chip.line {{ background: transparent; }}
  .mono-tag {{
    font-family: var(--mono); font-size: .8rem; color: var(--ink2);
    background: var(--paper2); border: 1px solid var(--line2);
    padding: .05rem .38rem; border-radius: 2px; white-space: nowrap;
  }}

  /* ---------- 条形图 ---------- */
  .bars {{ display: flex; flex-direction: column; gap: .5rem; }}
  .bar-row {{ display: grid; grid-template-columns: 4.2rem 1fr 4.6rem; align-items: center; gap: .7rem; }}
  .bar-row .name {{ font-size: .9rem; color: var(--ink2); }}
  .bar-row .track {{ background: var(--paper2); height: 15px; border-radius: 2px; position: relative; overflow: hidden; }}
  /* span 默认 inline，height/width 会被忽略——必须 blockify，否则条形图只剩轨道 */
  .bar-row .fill {{ display: block; height: 100%; border-radius: 2px; min-width: 2px; }}
  .bar-row .ghost {{
    position: absolute; top: 0; bottom: 0; width: 2px;
    background: var(--ink2); opacity: .55;
  }}
  .bar-row .val {{
    font-family: var(--mono); font-size: .86rem; color: var(--ink);
    text-align: right; font-variant-numeric: tabular-nums;
  }}
  .bar-row .val small {{ color: var(--mute); font-size: .78rem; }}

  /* ---------- 表格 ---------- */
  table.grid {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
  table.grid th {{
    text-align: left; font-weight: 500; font-size: .78rem; letter-spacing: .11em;
    text-transform: uppercase; color: var(--mute); font-family: var(--mono);
    padding: .5rem .6rem; border-bottom: 1px solid var(--line2); white-space: nowrap;
  }}
  table.grid td {{
    padding: .48rem .6rem; border-bottom: 1px solid var(--line);
    color: var(--ink2); vertical-align: top; line-height: 1.55;
  }}
  table.grid tr:last-child td {{ border-bottom: none; }}
  table.grid td.num, table.grid th.num {{
    text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums;
  }}
  table.grid td.key {{ color: var(--mute); font-size: .84rem; white-space: nowrap; }}
  table.grid td.strong {{ color: var(--ink); font-weight: 500; }}
  /* 题号、类型、状态这类短字段不能折行：字号调大后 "labor-01" 会被断成两行 */
  table.grid td.nowrap {{ white-space: nowrap; }}
  table.grid tr:hover td {{ background: #FBF8F0; }}

  /* ---------- 定义列表 ---------- */
  .kv {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: .55rem 1.4rem; }}
  .kv .item {{ border-bottom: 1px dotted var(--line2); padding-bottom: .35rem; }}
  .kv .k {{ font-size: .78rem; letter-spacing: .1em; color: var(--mute); font-family: var(--mono); text-transform: uppercase; }}
  .kv .v {{ font-size: .94rem; color: var(--ink); margin-top: .12rem; word-break: break-word; }}

  /* ---------- 提示块 ---------- */
  .note {{
    border-left: 3px solid var(--line2); background: var(--paper2);
    padding: .7rem .9rem; font-size: .92rem; color: var(--ink2); line-height: 1.65;
  }}
  .note.warn {{ border-left-color: var(--ochre); }}
  .note.bad {{ border-left-color: var(--seal); }}
  .note.good {{ border-left-color: var(--sage); }}
  .note code {{
    font-family: var(--mono); font-size: .86rem; background: var(--card);
    border: 1px solid var(--line2); padding: .04rem .3rem; border-radius: 2px;
  }}

  .empty {{ text-align: center; padding: 2.6rem 1.5rem; border: 1px dashed var(--line2); border-radius: 5px; background: var(--card); }}
  .empty .t {{ font-family: var(--serif); font-size: 1.12rem; color: var(--ink); margin-bottom: .4rem; }}
  .empty .d {{ font-size: .93rem; color: var(--mute); line-height: 1.7; }}

  /* ---------- 检索命中 ---------- */
  .hit {{
    display: grid; grid-template-columns: 2.2rem 1fr 4.2rem; gap: .8rem;
    padding: .55rem .2rem; border-bottom: 1px solid var(--line);
  }}
  .hit:last-child {{ border-bottom: none; }}
  .hit.hit-expected {{ background: #FBF3EC; box-shadow: inset 3px 0 0 var(--seal); padding-left: .7rem; }}
  .hit .rank {{ font-family: var(--mono); font-size: .88rem; color: var(--mute); padding-top: .1rem; }}
  .hit .body .t {{ font-size: .92rem; color: var(--ink); }}
  .hit .body .t .law {{ font-family: var(--serif); }}
  .hit .body .s {{ font-size: .84rem; color: var(--mute); margin-top: .15rem; line-height: 1.5;
                   display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }}
  .hit .score {{ text-align: right; font-family: var(--mono); font-size: .86rem; color: var(--ink2); }}
  .hit .score .meter {{ height: 3px; background: var(--paper2); border-radius: 2px; margin-top: .3rem; }}
  .hit .score .meter i {{ display: block; height: 100%; background: var(--slate); border-radius: 2px; }}

  /* ---------- Streamlit 控件 ---------- */
  .stButton > button {{
    font-family: var(--sans); border-radius: 3px; border: 1px solid var(--line2);
    background: var(--card); color: var(--ink); font-size: .94rem; padding: .38rem 1rem;
    transition: background .12s ease, border-color .12s ease;
  }}
  .stButton > button:hover {{ border-color: var(--seal); color: var(--seal); background: var(--card); }}
  .stButton > button[kind="primary"] {{
    background: var(--seal); border-color: var(--seal); color: #FFF8F2; letter-spacing: .06em;
  }}
  .stButton > button[kind="primary"]:hover {{ background: {SEAL_DEEP}; border-color: {SEAL_DEEP}; color: #FFF8F2; }}
  .stDownloadButton > button {{
    font-size: .88rem; border-radius: 3px; border: 1px solid var(--line2);
    background: var(--card); color: var(--ink2);
  }}

  [data-testid="stSelectbox"] label, [data-testid="stTextInput"] label,
  [data-testid="stTextArea"] label, [data-testid="stRadio"] label,
  [data-testid="stSlider"] label, [data-testid="stMultiSelect"] label {{
    font-size: .82rem !important; letter-spacing: .1em; text-transform: uppercase;
    color: var(--mute) !important; font-family: var(--mono);
  }}
  [data-baseweb="select"] > div, [data-baseweb="input"] > div {{
    border-radius: 3px !important; border-color: var(--line2) !important;
    background: var(--card) !important; font-size: .94rem;
  }}
  .stTextArea textarea {{
    border-radius: 3px !important; border-color: var(--line2) !important;
    background: var(--card) !important; font-size: .98rem; line-height: 1.75;
    font-family: var(--sans);
  }}
  .stTextArea textarea:focus, [data-baseweb="input"] > div:focus-within {{ border-color: var(--seal) !important; }}

  .stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid var(--line2); }}
  .stTabs [data-baseweb="tab"] {{
    font-size: .92rem; letter-spacing: .05em; color: var(--mute); padding: .3rem 0 .55rem;
  }}
  .stTabs [aria-selected="true"] {{ color: var(--seal) !important; }}
  .stTabs [data-baseweb="tab-highlight"] {{ background: var(--seal); height: 2px; }}

  [data-testid="stExpander"] {{
    border: 1px solid var(--line); border-radius: 5px; background: var(--card);
  }}
  [data-testid="stExpander"] summary {{ font-size: .92rem; color: var(--ink2); }}
  .stProgress > div > div > div > div {{ background: var(--seal); }}
  .stAlert {{ border-radius: 4px; font-size: .92rem; }}

  /* 逐题表格最多 80 行，不设上限会把后面的"检索过程 / 对比 / 在线运行"顶到屏幕外 */
  .table-scroll {{ max-height: 520px; overflow: auto; border-radius: 4px; }}
  .table-scroll thead th {{
    position: sticky; top: 0; z-index: 1;
    background: var(--card);
    box-shadow: inset 0 -1px 0 var(--line2);
  }}

  .footnote {{
    margin-top: 2.4rem; padding-top: .7rem; border-top: 1px solid var(--line2);
    color: var(--mute); font-size: .82rem; line-height: 1.7;
  }}

  /* ---------- 审查流程 ---------- */
  .stages {{ display: flex; flex-wrap: wrap; gap: .45rem; align-items: center; }}
  .stage {{
    display: inline-flex; align-items: baseline; gap: .4rem;
    padding: .28rem .6rem; border-radius: 3px; font-size: .86rem;
    border: 1px solid var(--line2); background: var(--card); color: var(--mute);
  }}
  .stage .i {{ font-family: var(--mono); font-size: .75rem; color: var(--line2); }}
  .stage .d {{ font-size: .8rem; color: var(--mute); }}
  .stage.done {{ border-color: var(--line2); color: var(--ink2); }}
  .stage.done .i {{ color: var(--sage); }}
  .stage.active {{ border-color: var(--seal); color: var(--seal); background: #FBF3EC; }}
  .stage.active .d {{ color: var(--seal); }}

  /* ---------- 条款卡 ---------- */
  .clause {{
    background: var(--card); border: 1px solid var(--line); border-left: 3px solid var(--line2);
    border-radius: 4px; padding: .8rem 1rem .85rem; margin-bottom: .6rem;
  }}
  .clause.high {{ border-left-color: var(--seal); }}
  .clause.medium {{ border-left-color: var(--ochre); }}
  .clause.low {{ border-left-color: var(--slate); }}
  .clause.none {{ border-left-color: var(--line2); }}
  .clause.failed {{ border-left: 3px dashed var(--line2); }}
  .clause .top {{ display: flex; align-items: baseline; gap: .55rem; flex-wrap: wrap; }}
  .clause .no {{ font-family: var(--serif); font-size: 1.08rem; font-weight: 600; color: var(--ink); }}
  .clause .basis {{ font-size: .84rem; color: var(--mute); font-family: var(--mono); }}
  .clause .reason {{ margin-top: .45rem; font-size: .96rem; line-height: 1.75; color: var(--ink2); }}
  .clause .advice {{ margin-top: .35rem; font-size: .92rem; line-height: 1.7; color: var(--ink2); }}
  .clause .advice .lab {{
    font-size: .75rem; letter-spacing: .12em; color: var(--seal);
    font-family: var(--mono); margin-right: .35rem;
  }}
  .clause .fail {{ margin-top: .35rem; font-size: .88rem; color: var(--ochre); }}
  .grouph {{
    display: flex; align-items: center; gap: .6rem; margin: 1.5rem 0 .7rem;
  }}
  .grouph .t {{ font-family: var(--serif); font-size: 1.03rem; color: var(--ink2); letter-spacing: .06em; }}
  .grouph .n {{ font-family: var(--mono); font-size: .8rem; color: var(--mute); }}
  .grouph .r {{ flex: 1; height: 1px; background: var(--line); }}

  .quote {{
    border-left: 2px solid var(--seal); padding: .1rem 0 .1rem .9rem;
    font-family: var(--serif); font-size: 1.05rem; line-height: 1.9; color: var(--ink);
  }}

  /* ---------- 双路信号 ---------- */
  .signals {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .25rem .9rem; margin-top: .4rem; }}
  .sig {{ display: grid; grid-template-columns: 2.7rem 1fr 2.5rem; align-items: center; gap: .45rem; }}
  .sig .n {{ font-size: .75rem; color: var(--mute); font-family: var(--mono); }}
  .sig .t {{ background: var(--paper2); height: 5px; border-radius: 2px; overflow: hidden; }}
  .sig .t i {{ display: block; height: 100%; border-radius: 2px; }}
  .sig .v {{ font-size: .75rem; color: var(--ink2); font-family: var(--mono); text-align: right; }}
  .sig.absent .n {{ color: var(--line2); }}
  .sig.absent .v {{ color: var(--line2); }}
</style>
"""


def inject_css() -> str:
    """返回整段样式，交给 st.markdown 注入。"""
    return _CSS


# --------------------------------------------------------------------------
# 组件
# --------------------------------------------------------------------------


def page_head(kicker: str, title: str, lede: str) -> str:
    return (
        f'<div class="pagehead">'
        f'<div class="kicker">{esc(kicker)}</div>'
        f"<h1>{esc(title)}</h1>"
        f'<div class="lede">{esc(lede)}</div>'
        f"</div>"
    )


def section(title: str, *, num: str = "", meta: str = "") -> str:
    return (
        f'<div class="sec">'
        f'{f"<span class=\"num\">{esc(num)}</span>" if num else ""}'
        f"<h2>{esc(title)}</h2>"
        f'<span class="rule"></span>'
        f'{f"<span class=\"meta\">{esc(meta)}</span>" if meta else ""}'
        f"</div>"
    )


def card(body: str, *, tone: str = "", flush: bool = False) -> str:
    classes = ["card", tone] if tone else ["card"]
    if flush:
        classes.append("flush")
    return f'<div class="{" ".join(classes)}">{body}</div>'


def chip(label: str, *, tone: str = MUTE, solid: bool = True) -> str:
    if solid:
        return (
            f'<span class="chip solid" style="background:{tone}">{esc(label)}</span>'
        )
    return (
        f'<span class="chip line" style="border-color:{tone};color:{tone}">{esc(label)}</span>'
    )


def tag(text: str) -> str:
    return f'<span class="mono-tag">{esc(text)}</span>'


@dataclass
class Kpi:
    label: str
    value: str
    unit: str = ""
    delta: float | None = None
    delta_unit: str = ""
    foot: str = ""
    na: bool = False


def _delta_html(delta: float | None, unit: str) -> str:
    if delta is None:
        return ""
    if abs(delta) < 1e-12:
        return '<span class="delta flat">±0</span>'
    arrow = "▲" if delta > 0 else "▼"
    klass = "up" if delta > 0 else "down"
    if unit == "pt":
        text = f"{abs(delta) * 100:.1f}pt"
    elif unit == "%":
        text = f"{abs(delta) * 100:.1f}%"
    else:
        text = f"{abs(delta):.4f}"
    return f'<span class="delta {klass}">{arrow} {text}</span>'


def kpi_grid(items: Sequence[Kpi]) -> str:
    cells = []
    for item in items:
        value = (
            f'<div class="value" style="color:{MUTE}">—</div>'
            if item.na
            else f'<div class="value">{esc(item.value)}'
            f'{f"<span class=\"unit\">{esc(item.unit)}</span>" if item.unit else ""}</div>'
        )
        foot_parts = []
        delta = _delta_html(item.delta, item.delta_unit)
        if delta:
            foot_parts.append(delta)
        if item.foot:
            foot_parts.append(esc(item.foot))
        foot = f'<div class="foot">{"　".join(foot_parts)}</div>' if foot_parts else ""
        cells.append(
            f'<div class="kpi{" na" if item.na else ""}">'
            f'<div class="label">{esc(item.label)}</div>{value}{foot}</div>'
        )
    return f'<div class="kpis">{"".join(cells)}</div>'


@dataclass
class BarRow:
    label: str
    ratio: float
    note: str = ""
    tone: str = SLATE
    marker: float | None = None


def bar_chart(rows: Iterable[BarRow], *, scale: float = 1.0) -> str:
    out = []
    for row in rows:
        width = max(0.0, min(1.0, row.ratio / scale if scale else 0.0)) * 100
        marker = ""
        if row.marker is not None:
            left = max(0.0, min(1.0, row.marker / scale if scale else 0.0)) * 100
            marker = f'<span class="ghost" style="left:{left:.2f}%"></span>'
        out.append(
            f'<div class="bar-row">'
            f'<span class="name">{esc(row.label)}</span>'
            f'<span class="track">{marker}'
            f'<span class="fill" style="width:{width:.2f}%;background:{row.tone}"></span></span>'
            f'<span class="val">{esc(row.note)}</span>'
            f"</div>"
        )
    return f'<div class="bars">{"".join(out)}</div>'


def sparkline(
    values: Sequence[float],
    *,
    width: int = 240,
    height: int = 44,
    tone: str = SLATE,
    fill: bool = True,
) -> str:
    """极简折线：没有坐标轴，只画形状和最后一个点。"""
    points = [float(v) for v in values if v is not None]
    if len(points) == 0:
        return ""
    if len(points) == 1:
        points = [points[0], points[0]]
    low, high = min(points), max(points)
    span = high - low
    if span < 1e-9:
        span = 1.0
        low = high - 0.5
    pad = 5
    inner_w = width - pad * 2
    inner_h = height - pad * 2
    coords = []
    for index, value in enumerate(points):
        x = pad + inner_w * (index / (len(points) - 1))
        y = pad + inner_h * (1 - (value - low) / span)
        coords.append((x, y))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area = ""
    if fill:
        area = (
            f'<polygon points="{poly} {coords[-1][0]:.1f},{height - pad} '
            f'{coords[0][0]:.1f},{height - pad}" fill="{tone}" opacity="0.10" />'
        )
    last_x, last_y = coords[-1]
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" style="display:block">'
        f"{area}"
        f'<polyline points="{poly}" fill="none" stroke="{tone}" stroke-width="1.6" '
        f'stroke-linejoin="round" stroke-linecap="round" />'
        f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2.8" fill="{tone}" />'
        f"</svg>"
    )


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]], *, num_cols: Sequence[int] = ()) -> str:
    """rows 里每个单元格可以是已渲染的 HTML 字符串，或 {"html": ...} 包装。"""
    head = "".join(
        f'<th class="{"num" if index in num_cols else ""}">{esc(text)}</th>'
        for index, text in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            klass = "num" if index in num_cols else ""
            if isinstance(cell, tuple):
                cell, extra = cell[0], cell[1]
                klass = f"{klass} {extra}".strip()
            cells.append(f'<td class="{klass}">{cell}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f'<table class="grid"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>'
    )


def kv(items: Sequence[tuple[str, str]]) -> str:
    inner = "".join(
        f'<div class="item"><div class="k">{esc(key)}</div><div class="v">{value}</div></div>'
        for key, value in items
    )
    return f'<div class="kv">{inner}</div>'


def note(text: str, *, tone: str = "") -> str:
    return f'<div class="note {tone}">{text}</div>'


def empty_state(title: str, detail: str) -> str:
    return (
        f'<div class="empty"><div class="t">{esc(title)}</div>'
        f'<div class="d">{detail}</div></div>'
    )


def footnote(text: str) -> str:
    return f'<div class="footnote">{text}</div>'


@dataclass
class Hit:
    rank: int
    law: str
    article_no: int
    similarity: float | None = None
    snippet: str = ""
    expected: bool = False


def hit_list(hits: Sequence[Hit]) -> str:
    rows = []
    for hit in hits:
        score = ""
        if hit.similarity is not None:
            width = max(2.0, min(100.0, hit.similarity * 100)) if hit.similarity <= 1 else 100.0
            score = (
                f'<div class="score">{hit.similarity:.4f}'
                f'<div class="meter"><i style="width:{width:.0f}%"></i></div></div>'
            )
        badge = f' {chip("期望", tone=SEAL)}' if hit.expected else ""
        rows.append(
            f'<div class="hit{" hit-expected" if hit.expected else ""}">'
            f'<div class="rank">{hit.rank:02d}</div>'
            f'<div class="body"><div class="t"><span class="law">《{esc(hit.law)}》</span>'
            f"第{hit.article_no}条{badge}</div>"
            f'{f"<div class=\"s\">{esc(hit.snippet)}</div>" if hit.snippet else ""}</div>'
            f"{score}</div>"
        )
    return f'<div>{"".join(rows)}</div>'


def _signal(name: str, value: float | None, tone: str) -> str:
    if value is None:
        return (
            f'<div class="sig absent"><span class="n">{esc(name)}</span>'
            f'<span class="t"></span><span class="v">—</span></div>'
        )
    width = max(1.5, min(100.0, value * 100))
    return (
        f'<div class="sig"><span class="n">{esc(name)}</span>'
        f'<span class="t"><i style="width:{width:.0f}%;background:{tone}"></i></span>'
        f'<span class="v">{value:.2f}</span></div>'
    )


def traced_hits(items: Sequence[dict]) -> str:
    """带双路信号的命中列表：一眼看出这条是向量捞的、词面捞的，还是两边都认。"""
    rows = []
    for item in items:
        dense = item.get("dense")
        lexical = item.get("lexical")
        similarity = item.get("similarity")
        snippet = item.get("text") or item.get("snippet") or ""
        if len(snippet) > 150:
            snippet = snippet[:150] + "…"
        score_text = "—" if similarity is None else f"{float(similarity):.4f}"
        body = (
            f'<div class="t"><span class="law">《{esc(item.get("law"))}》</span>'
            f'第{int(item.get("article_no") or 0)}条 '
            f'<span class="mono-tag">{esc(item.get("domain") or "")}</span></div>'
            f'<div class="signals">{_signal("向量", dense, SLATE)}{_signal("词面", lexical, OCHRE)}</div>'
        )
        if snippet:
            body += f'<div class="s">{esc(snippet)}</div>'
        rows.append(
            f'<div class="hit">'
            f'<div class="rank">{int(item.get("rank") or 0):02d}</div>'
            f'<div class="body">{body}</div>'
            f'<div class="score">{score_text}</div>'
            f"</div>"
        )
    return f'<div>{"".join(rows)}</div>'


def brand(title: str = "合同审查", stamp: str = "内部演示", sub: str = "CONTRACT AGENT") -> str:
    return (
        f'<div class="brand"><div class="mark">{esc(title)}</div>'
        f'<div class="stamp">{esc(stamp)}</div>'
        f'<div class="sub">{esc(sub)}</div></div>'
    )


# --------------------------------------------------------------------------
# 审查流程专用
# --------------------------------------------------------------------------

STAGE_STATE_CLASS = {"done": "done", "active": "active", "pending": ""}


def stages(items: Sequence[tuple[str, str, str]]) -> str:
    """阶段条。items 为 (序号, 名称, 状态)，状态取 done / active / pending。"""
    cells = []
    for number, label, state in items:
        cells.append(
            f'<span class="stage {STAGE_STATE_CLASS.get(state, "")}">'
            f'<span class="i">{esc(number)}</span>{esc(label)}</span>'
        )
    return f'<div class="stages">{"".join(cells)}</div>'


def group_head(label: str, count: int) -> str:
    return (
        f'<div class="grouph" data-group="{esc(label)}"><span class="t">{esc(label)}</span>'
        f'<span class="n">{count} 条</span><span class="r"></span></div>'
    )


def quote(text: str) -> str:
    return f'<div class="quote">{esc(text)}</div>'


def clause_card(
    clause_no: str,
    *,
    risk: str | None,
    status: str,
    basis: Sequence[tuple[str, int]] = (),
    reason: str = "",
    advice: str = "",
    failure: str = "",
) -> str:
    klass = "failed" if status == "failed" else (risk or "none")
    top = [f'<span class="no">{esc(clause_no)}</span>']
    if risk:
        top.append(chip(RISK_LABEL.get(risk, risk), tone=RISK_TONE.get(risk, MUTE)))
    if basis:
        top.append(
            '<span class="basis">'
            + "、".join(f"《{esc(law)}》第{no}条" for law, no in basis)
            + "</span>"
        )
    elif status != "failed":
        top.append(f'<span class="basis">{esc(status)}</span>')
    body = []
    if reason:
        body.append(f'<div class="reason">{esc(reason)}</div>')
    if advice:
        body.append(f'<div class="advice"><span class="lab">建议</span>{esc(advice)}</div>')
    if failure:
        body.append(f'<div class="fail">判定失败：{esc(failure)}</div>')
    return f'<div class="clause {klass}"><div class="top">{"".join(top)}</div>{"".join(body)}</div>'
