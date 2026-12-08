"""法规导入校验：从语料重建的文本必须与原 DOCX 一致（含明确的前置排除口径）。

2026-12-08 审查：按旧口径直接比覆盖率只有 0.9802，通不过 AGENTS.md 的"导入必须退 0"。
差的 2% 是标题与公布信息——它们明确不入库，所以校验方式必须把这个排除写死。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent.laws import Article  # noqa: E402

SCRIPT = ROOT / "scripts" / "verify_law_import.py"
spec = importlib.util.spec_from_file_location("verify_law_import", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules["verify_law_import"] = module
spec.loader.exec_module(module)


def _article(law: str, number: int, chapter: str, text: str) -> Article:
    labels = {1: "第一条", 2: "第二条", 3: "第三条"}
    return Article(
        law=law,
        article=labels[number],
        article_no=number,
        chapter=chapter,
        text=text,
        source="demo.docx",
        domain="tech",
    )


def test_build_derived_emits_chapter_once_and_keeps_article_order():
    articles = [
        _article("示例法", 1, "第一章 总则", "第一条正文。"),
        _article("示例法", 2, "第一章 总则", "第二条正文。"),
        _article("示例法", 3, "第二章 附则", "第三条正文。"),
    ]

    derived = module.build_derived(articles)

    assert derived == (
        "第一章 总则\n第一条 第一条正文。\n第二条 第二条正文。\n第二章 附则\n第三条 第三条正文。"
    )


def test_law_import_verification_passes_on_a_matching_docx(tmp_path, capsys):
    law = "示例法"
    path = tmp_path / "demo.docx"
    document = Document()
    for text in [
        law,
        "(2020年1月1日公布)",
        "第一章 总则",
        "第一条 第一条正文。",
        "第二条 第二条正文。",
    ]:
        document.add_paragraph(text)
    document.save(path)

    corpus = tmp_path / "laws.jsonl"
    rows = [
        _article(law, 1, "第一章 总则", "第一条正文。"),
        _article(law, 2, "第一章 总则", "第二条正文。"),
    ]
    corpus.write_text(
        "\n".join(json.dumps({"law": r.law, "article": r.article, "article_no": r.article_no, "chapter": r.chapter, "text": r.text, "source": r.source, "domain": r.domain}, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    code = module.main(
        ["--law", law, "--source", str(path), "--corpus", str(corpus)]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "覆盖率 1.0000" in output
    assert "结论：通过" in output


def test_docx_by_law_strips_the_date_suffix(tmp_path):
    for name in ["示例法_20200101.docx", "另一部法_20191231.docx"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "说明.txt").write_text("x", encoding="utf-8")

    mapping = module.docx_by_law(tmp_path)

    assert mapping == {
        "示例法": tmp_path / "示例法_20200101.docx",
        "另一部法": tmp_path / "另一部法_20191231.docx",
    }


def test_all_mode_groups_exact_below_and_failed(tmp_path, monkeypatch, capsys):
    """分组数字必须能复算：13/5 这类结论以后由 --all 直接输出，不靠数。"""
    corpus_path = tmp_path / "laws.jsonl"
    corpus_path.write_text("", encoding="utf-8")
    docx_dir = tmp_path / "laws"
    docx_dir.mkdir()
    for law in ["甲法", "乙法", "丙法"]:
        (docx_dir / f"{law}_20200101.docx").write_bytes(b"")

    monkeypatch.setattr(
        module, "load_corpus_articles", lambda path: {("甲法", 1): object(), ("乙法", 1): object(), ("丙法", 1): object()}
    )

    results = {"甲法": (True, 1.0), "乙法": (True, 0.9979), "丙法": (False, 0.5)}

    def fake_check(corpus, law, source, *, min_coverage, verbose=True):
        return results[law]

    monkeypatch.setattr(module, "check_one", fake_check)

    code = module.main(["--all", "--docx-dir", str(docx_dir), "--corpus", str(corpus_path)])
    output = capsys.readouterr().out

    assert code == 1
    assert "通过 2 / 失败 1" in output
    assert "1.0000 = 1 部，低于 1.0000 = 1 部" in output
    assert "丙法" in output
