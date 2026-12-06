"""合同 Agent 的界面入口：审查台 / 评测看板 / 检索实验室。

三页共用一套视觉（`ui/theme.py`）。导航放在这里而不是 `ui/pages/`，
是为了给每页配中文标题与图标——用目录式多页时，侧栏名字由文件名决定。

运行方式（在 contract-agent/ 目录）：

    uv run streamlit run ui/app.py

审查台需要先启动服务：

    uv run uvicorn contract_agent.main:app --app-dir src
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ui import theme as T  # noqa: E402
from ui.views import eval as eval_view  # noqa: E402
from ui.views import lab as lab_view  # noqa: E402
from ui.views import review as review_view  # noqa: E402

st.set_page_config(
    page_title="合同审查",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(T.inject_css(), unsafe_allow_html=True)

with st.sidebar:
    st.markdown(T.brand("合同审查", "内部演示", "CONTRACT AGENT"), unsafe_allow_html=True)

navigation = st.navigation(
    [
        st.Page(
            review_view.render,
            title="审查台",
            icon=":material/gavel:",
            url_path="review",
            default=True,
        ),
        st.Page(
            eval_view.render,
            title="评测看板",
            icon=":material/monitoring:",
            url_path="eval",
        ),
        st.Page(
            lab_view.render,
            title="检索实验室",
            icon=":material/search:",
            url_path="lab",
        ),
    ]
)
navigation.run()
