"""把一部镜像来源的法律（Markdown）并入条文级 JSONL。

为什么单独一个脚本：官方 DOCX 由 import_official_laws.py 负责；官方库**没有**的
法规（如部门规范性文件《工资支付暂行规定》）才走镜像，用这里合并。

⚠️ 用之前先查官方库：能拿到官方 DOCX 就用官方，镜像只是兜底
（P2-5 的教训——曾对《计算机软件保护条例》跳过官方渠道直接用镜像）。

幂等：同一部法律的旧条目会先被替换，重复执行不会产生重复条文。

用法：
    uv run python scripts/add_mirror_law.py \
        --markdown data/raw/LawRefBook/行政法规/工资支付暂行规定(1994-12-06).md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from contract_agent.laws import Article, parse_law_markdown

DEFAULT_OUTPUT = Path("data/processed/laws.jsonl")


def merge(
    existing: list[Article], incoming: list[Article]
) -> list[Article]:
    """替换同名法律的旧条目，再按 (法律名, 条号) 排序。"""
    incoming_laws = {item.law for item in incoming}
    kept = [item for item in existing if item.law not in incoming_laws]
    merged = kept + list(incoming)
    return sorted(merged, key=lambda item: (item.law, item.article_no))


def load_output(path: Path) -> list[Article]:
    if not path.exists():
        return []
    articles = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            articles.append(Article(**json.loads(line)))
    return articles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    text = args.markdown.read_text(encoding="utf-8")
    incoming = parse_law_markdown(text, source=str(args.markdown))
    if not incoming:
        raise SystemExit(f"没有解析出条文：{args.markdown}")

    laws = sorted({item.law for item in incoming})
    if len(laws) != 1:
        raise SystemExit(f"一份文件里出现多部法律，拒绝合并：{laws}")

    before = load_output(args.output)
    merged = merge(before, incoming)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for article in merged:
            file.write(json.dumps(asdict(article), ensure_ascii=False) + "\n")

    print(
        f"并入《{laws[0]}》{len(incoming)} 条（领域 {incoming[0].domain}）；"
        f"总计 {len(before)} → {len(merged)} 条，{len({item.law for item in merged})} 部"
    )


if __name__ == "__main__":
    main()
