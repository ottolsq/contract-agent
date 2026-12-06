"""评测数据集：规模、分布、期望法条存在性、v2 是否覆盖 v1。"""

import json
from collections import Counter
from pathlib import Path

V1 = Path("data/eval/eval_v1.jsonl")
V2 = Path("data/eval/eval_v2.jsonl")
CORPUS = Path("data/processed/laws.jsonl")


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_v1_is_the_frozen_original():
    rows = load_jsonl(V1)
    assert len(rows) == 30
    assert len({row["id"] for row in rows}) == 30


def test_v2_has_100_unique_questions():
    rows = load_jsonl(V2)
    assert len(rows) == 100
    assert len({row["id"] for row in rows}) == 100


def test_v2_contains_v1_unchanged():
    """v2 是 v1 的超集，原有 30 条不能漂移，否则基线不可比。"""
    v1 = {row["id"]: row for row in load_jsonl(V1)}
    v2 = {row["id"]: row for row in load_jsonl(V2)}

    assert set(v1) <= set(v2)
    for qid, row in v1.items():
        for field in ("question", "contract_type", "expected_articles", "note"):
            assert v2[qid][field] == row[field], (qid, field)


def test_v2_source_tags_and_balance():
    rows = load_jsonl(V2)
    sources = Counter(row.get("source") for row in rows)

    assert sources == {"v1": 30, "v2": 70}


def test_domain_distribution_and_contract_type():
    rows = load_jsonl(V2)

    assert Counter(row["id"].split("-")[0] for row in rows) == {
        "labor": 32,
        "civil": 34,
        "tech": 34,
    }
    assert all(
        row["contract_type"] == "internal"
        for row in rows
        if row["id"].startswith("labor-")
    )
    assert all(
        row["contract_type"] == "external"
        for row in rows
        if row["id"].startswith("civil-")
    )


def test_expected_articles_exist_in_corpus():
    corpus = {(row["law"], row["article_no"]) for row in load_jsonl(CORPUS)}
    for row in load_jsonl(V2):
        expected = row["expected_articles"]
        assert 1 <= len(expected) <= 3, row["id"]
        for item in expected:
            assert (item["law"], item["article_no"]) in corpus, (row["id"], item)
