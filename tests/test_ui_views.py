"""视图模块的结构性测试。

AppTest 在脚本有语法错误时会安静地渲染出空页面（不抛异常），
所以单独把"模块能导入、render 可调用"钉住——这类错误必须在 CI 里直接红。
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit", reason="界面测试需要 streamlit")


@pytest.mark.parametrize("name", ["review", "eval", "lab"])
def test_view_module_imports_and_exposes_render(name):
    module = importlib.import_module(f"ui.views.{name}")

    assert callable(module.render)


def test_every_view_file_compiles():
    """import 只覆盖被引用的模块；这里扫一遍目录，防止漏掉新页面。"""
    views = ROOT / "ui" / "views"
    files = sorted(views.glob("*.py"))
    assert files

    for path in files:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")


def test_css_never_hides_the_header_or_toolbar():
    """侧栏的展开按钮长在 header → stToolbar 里，这两层被 display:none 就再也打不开。

    这是实测踩到的坑（2026-12-06）：为了去掉顶部空白把整条 header 隐藏，
    结果侧栏一收起就没有任何入口。样式层留一条断言兜住。
    """
    from ui import theme

    css = theme.inject_css()

    assert 'header[data-testid="stHeader"] { display: none' not in css
    assert '[data-testid="stToolbar"] { display: none' not in css
    assert "stExpandSidebarButton" in css
