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


def docx_by_law(docx_dir: Path) -> dict[str, Path]:
    """DOCX 文件名约定为「法律名_YYYYMMDD.docx」。"""
    mapping: dict[str, Path] = {}
    for path in sorted(docx_dir.glob("*.docx")):
        law = path.stem.rsplit("_", 1)[0]
        mapping[law] = path
    return mapping


def check_one(
    corpus: dict,
    law: str,
    source_path: Path,
    *,
    min_coverage: float,
    verbose: bool = True,
) -> tuple[bool, float]:
    articles = law_articles(corpus, law)
    if not articles:
        raise ValueError(f"语料里没有《{law}》")
    derived = build_derived(articles)
    source = trim_to_law_body(
        read_source(source_path), max_article=MAX_ARTICLE_BY_LAW.get(law)
    )
    report = verify(source, derived, min_coverage=min_coverage)
    if verbose:
        _print(report, source_path, Path(f"<语料 {len(articles)} 条>"))
    return report.ok, report.coverage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", help="只校验一部；与 --all 二选一")
    parser.add_argument("--source", type=Path, help="该法的 DOCX（单部模式必填）")
    parser.add_argument(
        "--all",
        action="store_true",
        help="对语料里每部有本地 DOCX 的法律全量校验，并输出 1.0000/低于/失败分组",
    )
    parser.add_argument("--docx-dir", type=Path, default=Path("../laws"))
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, type=Path)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    args = parser.parse_args(argv)

    corpus = load_corpus_articles(args.corpus)

    if args.all:
        mapping = docx_by_law(args.docx_dir)
        laws = sorted({name for name, _number in corpus if name in mapping})
        if not laws:
            print(f"{args.docx_dir} 下没有与语料匹配的 DOCX", file=sys.stderr)
            return 2
        exact = below = 0
        failed: list[str] = []
        for law in laws:
            try:
                ok, coverage = check_one(
                    corpus,
                    law,
                    mapping[law],
                    min_coverage=args.min_coverage,
                    verbose=False,
                )
            except (OSError, ValueError) as exc:
                print(f"FAIL {law}：{exc}", file=sys.stderr)
                failed.append(law)
                continue
            if not ok:
                failed.append(law)
            elif abs(coverage - 1.0) < 1e-9:
                exact += 1
            else:
                below += 1
        print(
            f"通过 {exact + below} / 失败 {len(failed)}；"
            f"1.0000 = {exact} 部，低于 1.0000 = {below} 部"
        )
        if failed:
            print("失败：", "、".join(failed))
        return 0 if not failed else 1

    if not args.law or args.source is None:
        print("单部模式需要 --law 与 --source", file=sys.stderr)
        return 2
    try:
        ok, _coverage = check_one(
            corpus,
            args.law,
            args.source,
            min_coverage=args.min_coverage,
        )
    except (OSError, ValueError) as exc:
        print(f"校验失败：{exc}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
