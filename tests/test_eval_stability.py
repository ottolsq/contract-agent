"""稳定性评测脚本的纯逻辑：等间隔取样与分布汇总。

真实跑一轮要 50 次模型调用，所以"取哪几条""怎么算不稳定"必须单测——
算错的话，得到的噪声基线会误导后面所有 A/B 结论。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCRIPT = ROOT / "scripts" / "eval_stability.py"
spec = importlib.util.spec_from_file_location("eval_stability", SCRIPT)
stability = importlib.util.module_from_spec(spec)
sys.modules["eval_stability"] = stability
spec.loader.exec_module(stability)

SAMPLE = ROOT / "data" / "samples" / "labor-contract.txt"


def test_pick_clauses_is_deterministic_and_spread_out():
    text = SAMPLE.read_text(encoding="utf-8")

    first = stability.pick_clauses(text, 10)
    second = stability.pick_clauses(text, 10)

    assert [clause.clause_no for clause in first] == [c.clause_no for c in second]
    assert len(first) == 10
    # 取样要覆盖首尾，不能全挤在开头
    assert first[0].clause_no != first[-1].clause_no
    assert len({clause.clause_no for clause in first}) == 10


def test_pick_clauses_returns_everything_when_fewer_than_asked():
    text = SAMPLE.read_text(encoding="utf-8")
    total = len(stability.pick_clauses(text, 999))
    assert total > 10  # 样本本身就有 20 多条


def _record(risk, status="ok", steps=3, reason=None):
    return {"risk": risk, "status": status, "steps": steps, "failure_reason": reason}


def test_summarize_flags_adjacent_level_drift():
    summary = stability.summarize(
        [_record("medium"), _record("medium"), _record("low"), _record("medium")]
    )

    assert summary["unstable"] is True
    assert summary["spread"] == 1
    assert summary["levels"] == {"medium": 3, "low": 1}
    assert summary["failed"] == 0


def test_summarize_marks_identical_levels_as_stable():
    summary = stability.summarize([_record("high") for _ in range(5)])

    assert summary["unstable"] is False
    assert summary["spread"] == 0


def test_summarize_counts_failures_separately_from_levels():
    summary = stability.summarize(
        [_record("medium"), _record(None, status="failed", reason="步数用尽")]
    )

    assert summary["failed"] == 1
    assert summary["statuses"] == {"ok": 1, "failed": 1}
    assert summary["failure_reasons"] == ["步数用尽"]
