"""技术域第三份评测集（P2-12）的数据校验。

这份集子是为"混合检索在技术域是否更差"做**样本外验证**造的，所以两条必须钉住：
1. 期望条款真的在语料里（写错法条号会让整份结论无意义）；
2. 与 v2 已用条款不重叠（重叠就不是独立验证）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent.evaluation import load_dataset  # noqa: E402

TECH_V3 = ROOT / "data" / "eval" / "tech_v3.jsonl"
V2 = ROOT / "data" / "eval" / "eval_v2.jsonl"
CORPUS = ROOT / "data" / "processed" / "laws.jsonl"


def _corpus_keys() -> set[tuple[str, int]]:
    keys = set()
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            keys.add((row["law"], int(row["article_no"])))
    return keys


def test_third_dataset_is_well_formed():
    questions = load_dataset(TECH_V3)

    assert len(questions) == 30
    assert len({question.id for question in questions}) == 30
    for question in questions:
        assert question.question.strip(), question.id
        assert question.expected, question.id


def test_expected_articles_exist_in_the_corpus():
    corpus = _corpus_keys()
    for question in load_dataset(TECH_V3):
        for key in question.expected:
            assert key in corpus, f"{question.id} 期望的法条不在语料里：{key}"


def test_no_overlap_with_the_v2_questions():
    """样本外的意义就在这里：与揭示差距的那份集子不共用条款。"""
    v3_keys = {key for question in load_dataset(TECH_V3) for key in question.expected}
    v2_keys = {key for question in load_dataset(V2) for key in question.expected}

    assert not (v3_keys & v2_keys)
