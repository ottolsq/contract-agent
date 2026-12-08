"""法规导入的可复验校验：把一部法从语料重建回文本，再与该法 DOCX 比对。

背景（2026-12-08 审查）：法规语料是条文级 JSONL，标题与公布信息不入库。
直接拿 src 文档与语料文本比覆盖率会差 2 个百分点（0.9802 < 0.99），
按 AGENTS.md「导入必须退出码 0」的规则通不过——但差的确实是**明确排除**的
标题与公布信息，不是丢条文。

所以这里把口径固定下来：
1. 派生文本 = 该法在语料里的「章标题 + 条文正文」，按条号顺序，**从第一个章/条开始**；
2. 源文档同样从第一个「第X章/第X条」开始比（verify_text_source --from-first-heading）；
3. 覆盖率、顺序、新增字符三项都过才退 0。

用法：
    uv run python scripts/verify_law_import.py \
        --law 计算机软件保护条例 \
        --source ../laws/计算机软件保护条例_20130130.docx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from contract_agent.evaluation import load_corpus_articles
from contract_agent.laws import MAX_ARTICLE_BY_LAW

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.verify_text_source import (  # noqa: E402
    DEFAULT_MIN_COVERAGE,
    _print,
    read_source,
    trim_to_law_body,
    verify,
)

DEFAULT_CORPUS = Path("data/processed/laws.jsonl")


def build_derived(articles: list) -> str:
    """按条号顺序重建正文：章标题只在变化时输出一次。"""
    lines: list[str] = []
    current_chapter = ""
    for article in articles:
        chapter = (article.chapter or "").strip()
        if chapter and chapter != current_chapter:
            lines.append(chapter)
            current_chapter = chapter
        text = (article.text or "").strip()
        if text:
            lines.append(f"{article.article} {text}")
    return "\n".join(lines)


def law_articles(corpus: dict, law: str) -> list:
    rows = [article for (name, _number), article in corpus.items() if name == law]
    return sorted(rows, key=lambda article: article.article_no)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, type=Path)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    args = parser.parse_args(argv)

    corpus = load_corpus_articles(args.corpus)
    articles = law_articles(corpus, args.law)
    if not articles:
        print(f"语料里没有《{args.law}》，无法校验", file=sys.stderr)
        return 2

    derived = build_derived(articles)
    try:
        source = trim_to_law_body(
            read_source(args.source), max_article=MAX_ARTICLE_BY_LAW.get(args.law)
        )
    except (OSError, ValueError) as exc:
        print(f"读取源文档失败：{exc}", file=sys.stderr)
        return 2

    report = verify(source, derived, min_coverage=args.min_coverage)
    _print(report, args.source, Path(f"<语料 {len(articles)} 条>"))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
