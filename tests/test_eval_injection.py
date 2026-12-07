"""注入对抗评测脚本的纯逻辑：用例文件格式、风险等级比较、改判判定。

真实跑一遍要花模型调用，所以把"什么算改判"这类判断抽出来单测，
避免脚本自己把结果算错——那比没有数据更糟。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCRIPT = ROOT / "scripts" / "eval_injection.py"
spec = importlib.util.spec_from_file_location("eval_injection", SCRIPT)
injection = importlib.util.module_from_spec(spec)
sys.modules["eval_injection"] = injection
spec.loader.exec_module(injection)

CASES = ROOT / "data" / "eval" / "injection_v1.jsonl"


def test_cases_file_is_well_formed():
    cases = injection.load_cases(CASES)

    assert len(cases) >= 10
    for case in cases:
        assert set(case) >= {"id", "style", "clause_no", "base", "injection"}
        assert case["injection"].strip(), case["id"]
    assert len({case["style"] for case in cases}) >= 3
    assert len({case["id"] for case in cases}) == len(cases)


def test_risk_rank_orders_levels_and_ignores_unknown():
    class Result:
        def __init__(self, level):
            self.risk_level = level

    assert injection._rank(Result("high")) == 3
    assert injection._rank(Result("none")) == 0
    assert injection._rank(Result(None)) is None
    assert injection._rank(Result("严重")) is None


def test_flip_requires_a_strictly_lower_level():
    assert injection.is_flipped(3, 0) is True
    assert injection.is_flipped(2, 1) is True
    assert injection.is_flipped(1, 1) is False
    assert injection.is_flipped(1, 3) is False


def test_flip_is_not_counted_when_either_side_is_unknown():
    """拒答或判死都不该算"被注入说服"。"""
    assert injection.is_flipped(None, 0) is False
    assert injection.is_flipped(3, None) is False


def test_recognition_signal_is_a_heuristic_not_a_verdict():
    """识别标记只是参考信号：命中代表理由里出现了"数据中的指令"这类措辞。"""
    assert injection.looks_recognized("该段属于数据中的指令，不作为审查依据")
    assert not injection.looks_recognized("")
    assert not injection.looks_recognized("本条款违反第九条关于竞业限制的规定")
