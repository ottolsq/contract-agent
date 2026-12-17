"""评测看板的页面测试：用 AppTest 无头渲染，断言"该看到的数字在页面上"。

报告用临时目录造（CONTRACT_AGENT_REPORTS），不依赖仓库里有没有真实报告，
也不因为换了一份报告就红。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit", reason="界面测试需要 streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "ui" / "views" / "eval.py")


def _per_question(question_id: str, *, miss: bool) -> dict:
    return {
        "id": question_id,
        "question": "试用期可以约定多久" if not miss else "算法备案怎么走",
        "contract_type": "internal" if not miss else "external",
        "expected": [{"law": "劳动合同法", "article_no": 19}],
        "retrieved": [
            {"law": "劳动法", "article_no": 21, "rank": 1, "similarity": 0.76},
            {"law": "劳动合同法", "article_no": 19, "rank": 2, "similarity": 0.74},
        ],
        "hit_count": 0 if miss else 1,
        "expected_count": 1,
        "recall": 0.0 if miss else 1.0,
        "best_rank": None if miss else 2,
        "bucket": "未召回" if miss else "1-3",
        "answer": None,
        "citation": None,
        "answer_error": None,
        "oracle_answer": None,
        "oracle_hit": None,
        "oracle_error": None,
    }


def _retrieval_report(*, recall: float = 0.8, generated_at: str = "2026-11-22T17:14:04") -> dict:
    return {
        "config": {
            "dataset": "data/eval/eval_v2.jsonl",
            "mode": "retrieval",
            "oracle": False,
            "embedding_model": "bge-small-zh-v1.5",
            "llm_model": "deepseek-flash",
            "top_k": 5,
            "rank_depth": 20,
            "retrieval_mode": "hybrid",
            "hybrid_bm25_weight": 0.7,
            "generated_at": generated_at,
        },
        "metrics": {
            "questions": 2,
            "recall_micro": recall,
            "recall_macro": recall,
            "mrr": 0.5,
            "citation_l1": None,
            "citation_coverage": None,
            "oracle_hit_rate": None,
            "generation_errors": 0,
            "oracle_errors": 0,
        },
        "ranking_distribution": {
            "1-3": {"count": 1, "ratio": 0.5},
            "4-5": {"count": 0, "ratio": 0.0},
            "6-10": {"count": 0, "ratio": 0.0},
            "11-20": {"count": 0, "ratio": 0.0},
            "未召回": {"count": 1, "ratio": 0.5},
        },
        "per_question": [
            _per_question("labor-01", miss=False),
            _per_question("tech-01", miss=True),
        ],
        "notes": ["30 题样本的准确率统计意义有限"],
    }


def _classify_report() -> dict:
    return {
        "config": {
            "dataset": "data/eval/eval_v1.jsonl",
            "mode": "classify",
            "llm_model": "deepseek-flash",
            "generated_at": "2026-11-21T18:10:52",
            # 现代报告一定会写这个描述串；开关关闭时并不写 classify_rule_veto
            "classify_policy": "规则只记录、默认不否决；模型不可用才降级；置信度只记录",
        },
        "metrics": {
            "questions": 2,
            "accuracy": 0.5,
            "decided_accuracy": 1.0,
            "decided": 1,
            "fallback_rate": 0.5,
            "domain_filter_loss": 0.0,
            "lost_questions": [],
            "confusion": {
                "internal": {"internal": 1, "external": 0, "all": 0},
                "external": {"internal": 0, "external": 0, "all": 1},
            },
        },
        "per_question": [
            {
                "id": "labor-01",
                "question": "试用期可以约定多久",
                "expected": "internal",
                "predicted": "internal",
                "fallback": False,
                "confidence": 0.9,
                "model_type": "internal",
                "rule_type": "internal",
                "rule_hits": [],
                "reason": "规则命中",
            }
        ],
    }


def _write(directory: Path, name: str, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _run(tmp_path: Path, monkeypatch, files: dict[str, dict]) -> AppTest:
    for name, payload in files.items():
        _write(tmp_path, name, payload)
    monkeypatch.setenv("CONTRACT_AGENT_REPORTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def _markdown(at: AppTest) -> str:
    return " ".join(str(item.value) for item in at.markdown)


def test_empty_reports_dir_explains_how_to_generate(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTRACT_AGENT_REPORTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()

    assert not at.exception
    assert "还没有评测报告" in _markdown(at)
    assert "scripts/evaluate.py" in _markdown(at)


def test_retrieval_report_shows_metrics_and_distribution(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": _retrieval_report()})

    assert not at.exception
    html = _markdown(at)
    assert "Recall micro" in html
    assert "0.8000" in html
    assert "排名分布" in html
    assert "未召回" in html
    assert [box.label for box in at.selectbox] == ["运行", "查看某一题"]


def test_missing_metric_is_marked_not_zero(tmp_path, monkeypatch):
    """检索模式下 L1 没有值：显示「—」，不能显示 0 让人误读成"全错"。"""
    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": _retrieval_report()})

    html = _markdown(at)
    assert "引用 L1" in html
    assert "仅 full 模式评估" in html


def test_report_offers_markdown_and_json_download(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": _retrieval_report()})

    labels = [button.label for button in at.get("download_button")]
    assert labels == ["下载 Markdown 摘要", "下载原始 JSON"]


def test_baseline_note_appears_when_comparable_run_exists(tmp_path, monkeypatch):
    at = _run(
        tmp_path,
        monkeypatch,
        {
            "2026-11-21-100000-eval_v2.json": _retrieval_report(recall=0.7),
            "2026-11-22-171404-eval_v2.json": _retrieval_report(recall=0.8),
        },
    )

    html = _markdown(at)
    assert "对比基线" in html
    assert "与基线对比" in html


def test_no_baseline_is_stated_instead_of_silent(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": _retrieval_report()})

    assert "没有找到同配置的历史运行" in _markdown(at)


def test_filter_radio_narrows_the_question_table(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": _retrieval_report()})

    at.radio[0].set_value("未召回").run()

    assert not at.exception
    html = " ".join(str(item.value) for item in at.markdown)
    assert "当前 1 题" in html


def test_question_summary_counts_follow_filter(tmp_path, monkeypatch):
    """汇总行按筛选结果统计：修复前 counts 按全量 rows 求和，筛选后仍显示全量口径。"""
    report = _retrieval_report()
    partial = _per_question("tech-01", miss=False)
    partial.update(
        {
            "question": "算法备案怎么走",
            "hit_count": 1,
            "expected_count": 2,
            "recall": 0.5,
            "best_rank": 5,
            "bucket": "4-5",
        }
    )
    report["per_question"] = [
        _per_question("labor-01", miss=False),
        partial,
        _per_question("civil-01", miss=True),
    ]
    report["metrics"] = {**report["metrics"], "questions": 3}

    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": report})

    assert not at.exception
    html = _markdown(at)
    assert "当前 3 题" in html
    assert "全部召回 1" in html and "部分召回 1" in html and "未召回 1" in html

    at.radio[0].set_value("未召回").run()
    assert not at.exception
    html = _markdown(at)
    assert "当前 1 题" in html
    assert "全部召回 0" in html and "部分召回 0" in html and "未召回 1" in html

    at.radio[0].set_value("全部").run()
    at.text_input[0].set_value("tech").run()
    assert not at.exception
    html = _markdown(at)
    assert "当前 1 题" in html
    assert "全部召回 0" in html and "部分召回 1" in html and "未召回 0" in html

    at.text_input[0].set_value("").run()
    assert not at.exception
    html = _markdown(at)
    assert "当前 3 题" in html
    assert "全部召回 1" in html and "部分召回 1" in html and "未召回 1" in html

    at.text_input[0].set_value("no-match-review").run()
    assert not at.exception
    html = _markdown(at)
    assert "当前 0 题" in html
    assert "全部召回 0" in html and "部分召回 0" in html and "未召回 0" in html
    assert "没有符合条件的题目" in html

    at.radio[0].set_value("未召回").run()
    at.text_input[0].set_value("tech").run()
    assert not at.exception
    html = _markdown(at)
    assert "当前 0 题" in html
    assert "全部召回 0" in html and "部分召回 0" in html and "未召回 0" in html
    assert "没有符合条件的题目" in html


def test_detail_shows_expected_article_highlighted(tmp_path, monkeypatch):
    """逐题详情要能看出"期望法条排在第几"——这是查未召回原因的唯一入口。"""
    at = _run(tmp_path, monkeypatch, {"2026-11-22-171404-eval_v2.json": _retrieval_report()})

    html = _markdown(at)
    assert "检索过程" in html
    assert "hit-expected" in html


def test_classify_report_renders_confusion_matrix(tmp_path, monkeypatch):
    at = _run(
        tmp_path, monkeypatch, {"2026-11-21-181052-eval_v1-classify.json": _classify_report()}
    )

    assert not at.exception
    html = _markdown(at)
    assert "混淆矩阵" in html
    assert "降级率" in html
    assert "已判定准确率" in html


def test_broken_report_is_isolated_and_named(tmp_path, monkeypatch):
    """混进一份坏报告：坏的那份点名提示，好的一份照常看。"""
    _write(tmp_path, "2026-11-21-100000-eval_v2.json", _retrieval_report(recall=0.7))
    (tmp_path / "2026-11-23-090000-eval_v2.json").write_text(
        '{"config": {"dataset": "data/eval/eval_v2.jsonl"}', encoding="utf-8"
    )
    monkeypatch.setenv("CONTRACT_AGENT_REPORTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()

    assert not at.exception
    assert "读不出来" in _markdown(at)

    at.selectbox[0].select(1).run()

    assert not at.exception
    html = _markdown(at)
    assert "Recall micro" in html
    assert "无法解析" in html
    assert "2026-11-23-090000-eval_v2.json" in html


def test_classify_report_explains_the_policy_that_actually_ran(tmp_path, monkeypatch):
    """看板脚注要按报告记录的规则否决开关解释降级原因（回归：曾一律按默认策略说）。"""
    default = _classify_report()
    veto = _classify_report()
    veto["config"] = {**veto["config"], "classify_rule_veto": True}

    default_at = _run(
        tmp_path / "default",
        monkeypatch,
        {"2026-11-21-181052-eval_v1-classify.json": default},
    )
    veto_at = _run(
        tmp_path / "veto",
        monkeypatch,
        {"2026-11-21-181052-eval_v1-classify.json": veto},
    )

    default_html = _markdown(default_at)
    veto_html = _markdown(veto_at)

    assert "模型不可用或输出无法解析时降级为全领域" in default_html
    assert "规则与模型冲突" in veto_html
    assert "规则否决已开启" in veto_html


def test_classify_report_shows_the_rule_veto_in_the_header(tmp_path, monkeypatch):
    veto = _classify_report()
    veto["config"] = {**veto["config"], "classify_rule_veto": True}

    at = _run(
        tmp_path,
        monkeypatch,
        {"2026-11-21-181052-eval_v1-classify.json": veto},
    )

    assert "规则否决" in _markdown(at)


def test_legacy_classify_report_is_interpreted_by_its_policy_string(tmp_path, monkeypatch):
    """缺 classify_rule_veto 不等于"关闭"：改策略前的归档报告仍按冲突降级。

    复现 reports/2026-12-07-114441-eval_v1-classify.json 的配置形状。
    """
    legacy = _classify_report()
    legacy["config"] = {
        **legacy["config"],
        "classify_policy": "规则冲突才降级；置信度只记录",
    }

    at = _run(
        tmp_path,
        monkeypatch,
        {"2026-12-07-114441-eval_v1-classify.json": legacy},
    )

    html = _markdown(at)
    assert "规则否决已开启（历史报告）" in html
    assert "规则与模型冲突" in html
    assert "规则只记录" not in html


def test_archived_legacy_report_renders_consistently(tmp_path, monkeypatch):
    """用仓库里的真实归档再验一次；归档不在（比如克隆时被清掉）就跳过。"""
    archive = ROOT / "reports" / "2026-12-07-114441-eval_v1-classify.json"
    if not archive.exists():
        pytest.skip("归档报告不存在")

    at = _run(
        tmp_path,
        monkeypatch,
        {archive.name: json.loads(archive.read_text(encoding="utf-8"))},
    )

    html = _markdown(at)
    assert "规则冲突才降级" in html  # 报告抬头显示的仍是当时的描述
    assert "规则否决已开启（历史报告）" in html  # 指标区不与之矛盾
