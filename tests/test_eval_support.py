"""引用支撑性（L2）复核脚本的纯逻辑：解析、汇总、去重、取最弱。

真跑一轮要 69 次模型调用，所以"判定怎么算"必须单测——
把 partial 误算成 no（或反过来）会直接改变对引用质量的结论。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCRIPT = ROOT / "scripts" / "eval_support.py"
spec = importlib.util.spec_from_file_location("eval_support", SCRIPT)
support = importlib.util.module_from_spec(spec)
sys.modules["eval_support"] = support
spec.loader.exec_module(support)


def test_parse_verdicts_reads_a_clean_json_answer():
    raw = '{"verdicts":[{"index":1,"supports":"yes","reason":"直接规定"}],"overall":"yes"}'

    verdicts, error = support.parse_verdict(raw, 1)

    assert error == ""
    assert verdicts == [{"index": 1, "supports": "yes", "reason": "直接规定"}]


def test_parse_verdicts_tolerates_surrounding_text():
    raw = '复核结果如下：\n{"verdicts":[{"index":1,"supports":"partial","reason":"仅义务"}],"overall":"partial"}\n以上。'

    verdicts, error = support.parse_verdict(raw, 1)

    assert error == ""
    assert verdicts[0]["supports"] == "partial"


def test_parse_verdicts_rejects_wrong_count_or_bad_value():
    missing = '{"verdicts":[{"index":1,"supports":"yes"}],"overall":"yes"}'
    assert support.parse_verdict(missing, 2)[0] is None
    assert "数量不符" in support.parse_verdict(missing, 2)[1]

    illegal = '{"verdicts":[{"index":1,"supports":"maybe"}],"overall":"maybe"}'
    assert support.parse_verdict(illegal, 1)[0] is None
    assert "取值非法" in support.parse_verdict(illegal, 1)[1]


def test_parse_verdicts_reports_missing_json():
    verdicts, error = support.parse_verdict("这条法条是支持的。", 1)

    assert verdicts is None
    assert error == "没有 JSON"


def test_overall_takes_the_weakest():
    assert support.overall_of([{"supports": "yes"}]) == "yes"
    assert support.overall_of([{"supports": "yes"}, {"supports": "partial"}]) == "partial"
    assert (
        support.overall_of([{"supports": "partial"}, {"supports": "no"}, {"supports": "yes"}])
        == "no"
    )


def test_summarize_counts_unparsed_separately():
    results = [
        {"verdicts": [{"supports": "yes"}], "overall": "yes"},
        {"verdicts": [{"supports": "partial"}], "overall": "partial"},
        {"verdicts": None, "overall": None},
    ]

    summary = support.summarize(results)

    assert summary["judged"] == 2
    assert summary["unparsed"] == 1
    assert summary["yes"] == 1 and summary["partial"] == 1
    assert summary["support_rate"] == round(1 / 3, 4)


def test_load_clauses_dedupes_identical_clause_text(tmp_path):
    payload = {
        "clause_no": "第一条",
        "text": "第一条 甲方应付款。",
        "risk_level": "medium",
        "status": "ok",
        "reasoning": "理由",
        "basis": [{"law": "民法典", "article_no": 1, "quote": "原文"}],
    }
    (tmp_path / "a.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    clauses = support.load_clauses(tmp_path)

    assert len(clauses) == 1
    assert clauses[0]["clause_no"] == "第一条"


def test_load_clauses_skips_entries_without_basis(tmp_path):
    (tmp_path / "a.json").write_text(
        json.dumps({"clause_no": "第一条", "text": "无引用", "basis": []}), encoding="utf-8"
    )
    (tmp_path / "b.json").write_text("{ not json", encoding="utf-8")

    assert support.load_clauses(tmp_path) == []


def test_parse_verdicts_rejects_duplicate_indices():
    """逐条引用统计的前提：每条引用恰好被判一次。重复 1、漏 2 必须拒绝。"""
    raw = '{"verdicts":[{"index":1,"supports":"yes"},{"index":1,"supports":"no"}],"overall":"no"}'

    verdicts, error = support.parse_verdict(raw, 2)

    assert verdicts is None
    assert "编号" in error


def test_parse_verdicts_sorts_by_index_and_keeps_it():
    """模型乱序返回时，判词要能对应回原引用：按编号排序并保留编号。"""
    raw = '{"verdicts":[{"index":2,"supports":"no"},{"index":1,"supports":"yes"}]}'

    verdicts, error = support.parse_verdict(raw, 2)

    assert error == ""
    assert [item["index"] for item in verdicts] == [1, 2]
    assert [item["supports"] for item in verdicts] == ["yes", "no"]


def test_parse_verdicts_rejects_boolean_index():
    """True == 1，isinstance(True, int) 成立；编号必须是真整数。"""
    raw = '{"verdicts":[{"index":true,"supports":"yes"},{"index":2,"supports":"no"}]}'

    verdicts, error = support.parse_verdict(raw, 2)

    assert verdicts is None
    assert "整数" in error
