"""合并镜像法规的纯逻辑：替换同名法律、保留其他、幂等。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent.laws import Article  # noqa: E402

SCRIPT = ROOT / "scripts" / "add_mirror_law.py"
spec = importlib.util.spec_from_file_location("add_mirror_law", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules["add_mirror_law"] = module
spec.loader.exec_module(module)


def _article(law: str, number: int) -> Article:
    return Article(
        law=law,
        article=f"第{number}条",
        article_no=number,
        chapter="",
        text=f"{law}第{number}条正文",
        source="demo.md",
        domain="tech",
    )


def test_merge_replaces_same_law_and_keeps_others():
    existing = [_article("劳动合同法", 1), _article("计算机软件保护条例", 9)]
    incoming = [_article("计算机软件保护条例", 9), _article("计算机软件保护条例", 10)]

    merged = module.merge(existing, incoming)

    assert [(item.law, item.article_no) for item in merged] == [
        ("劳动合同法", 1),
        ("计算机软件保护条例", 9),
        ("计算机软件保护条例", 10),
    ]
    assert merged[1].source == "demo.md"


def test_merge_is_idempotent():
    incoming = [_article("计算机软件保护条例", 9), _article("计算机软件保护条例", 10)]

    once = module.merge([], incoming)
    twice = module.merge(once, incoming)

    assert [(item.law, item.article_no) for item in once] == [
        (item.law, item.article_no) for item in twice
    ]
