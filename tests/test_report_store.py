"""评测报告数据层的单元测试。

不启动 Streamlit，也不读真实 reports/：这里验的是"读哪一次、和谁比、怎么筛"，
用临时目录造报告，把可比性、排名分桶、逐题明细这些口径钉住。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui import report_store as store  # noqa: E402


def _report(
    *,
    mode: str = "retrieval",
    retrieval_mode: str = "hybrid",
    recall: float = 0.8,
    mrr: float = 0.7,
    buckets: dict[str, int] | None = None,
    total: int = 10,
) -> dict:
    counts = buckets or {"1-3": 7, "4-5": 1, "6-10": 1, "11-20": 0, "未召回": 1}
    return {
        "config": {
            "dataset": "data/eval/eval_v2.jsonl",
            "mode": mode,
            "oracle": False,
            "embedding_model": "bge-small-zh-v1.5",
            "llm_model": "deepseek-flash",
            "top_k": 5,
            "rank_depth": 20,
            "retrieval_mode": retrieval_mode,
            "hybrid_bm25_weight": 0.7,
            "generated_at": "2026-11-22T17:14:04",
        },
        "metrics": {
            "questions": total,
            "recall_micro": recall,
            "recall_macro": recall,
            "mrr": mrr,
            "citation_l1": None,
            "citation_coverage": None,
            "oracle_hit_rate": None,
            "generation_errors": 0,
            "oracle_errors": 0,
        },
        "ranking_distribution": {
            bucket: {"count": count, "ratio": count / total}
            for bucket, count in counts.items()
        },
        "per_question": [
            {
                "id": "labor-01",
                "question": "试用期可以约定多久",
                "contract_type": "internal",
                "expected": [{"law": "劳动合同法", "article_no": 19}],
                "retrieved": [
                    {"law": "劳动法", "article_no": 21, "rank": 1, "similarity": 0.76},
                    {"law": "劳动合同法", "article_no": 19, "rank": 2, "similarity": 0.74},
                ],
                "hit_count": 1,
                "expected_count": 1,
                "recall": 1.0,
                "best_rank": 2,
                "bucket": "1-3",
                "answer": None,
                "citation": None,
                "answer_error": None,
                "oracle_answer": None,
                "oracle_hit": None,
                "oracle_error": None,
            },
            {
                "id": "tech-01",
                "question": "算法备案怎么走",
                "contract_type": "external",
                "expected": [{"law": "数据安全法", "article_no": 3}],
                "retrieved": [
                    {"law": "民法典", "article_no": 5, "rank": 1, "similarity": 0.5},
                ],
                "hit_count": 0,
                "expected_count": 1,
                "recall": 0.0,
                "best_rank": None,
                "bucket": "未召回",
                "answer": None,
                "citation": None,
                "answer_error": None,
                "oracle_answer": None,
                "oracle_hit": None,
                "oracle_error": None,
            },
        ],
    }


def _write(directory: Path, name: str, payload: dict) -> Path:
    path = directory / name
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_discover_sorts_newest_first_and_skips_unknown_names(tmp_path):
    _write(tmp_path, "2026-11-18-205256-eval_v1.json", _report())
    _write(tmp_path, "2026-11-22-171404-eval_v2.json", _report())
    _write(tmp_path, "2026-11-21-181052-eval_v1-classify.json", _report(mode="classify"))
    _write(tmp_path, "notes.json", _report())

    runs = store.discover(tmp_path)

    assert [run.path.name for run in runs] == [
        "2026-11-22-171404-eval_v2.json",
        "2026-11-21-181052-eval_v1-classify.json",
        "2026-11-18-205256-eval_v1.json",
    ]
    assert runs[1].kind == "classify"
    assert runs[0].dataset_stem == "eval_v2"


def test_discover_tolerates_missing_directory(tmp_path):
    assert store.discover(tmp_path / "nope") == []


def test_find_baseline_requires_same_dataset_and_config(tmp_path):
    _write(tmp_path, "2026-11-18-205256-eval_v1.json", _report())
    _write(tmp_path, "2026-11-22-171404-eval_v2.json", _report())
    runs = store.discover(tmp_path)

    # 数据集不同：不是同一个实验
    assert store.find_baseline(runs, 0) is None


def test_find_baseline_skips_runs_with_different_retrieval_mode(tmp_path):
    _write(tmp_path, "2026-11-22-171316-eval_v2.json", _report(retrieval_mode="hybrid"))
    _write(tmp_path, "2026-11-22-171404-eval_v2.json", _report(retrieval_mode="dense"))
    runs = store.discover(tmp_path)

    assert store.find_baseline(runs, 0) is None


def test_find_baseline_picks_latest_comparable(tmp_path):
    _write(tmp_path, "2026-11-20-100000-eval_v2.json", _report(recall=0.6))
    _write(tmp_path, "2026-11-21-100000-eval_v2.json", _report(recall=0.7))
    _write(tmp_path, "2026-11-22-171404-eval_v2.json", _report(recall=0.8))
    runs = store.discover(tmp_path)

    baseline = store.find_baseline(runs, 0)

    assert baseline is not None
    assert baseline.path.name == "2026-11-21-100000-eval_v2.json"


def test_metric_deltas_only_cover_present_metrics(tmp_path):
    current = _report(recall=0.8, mrr=0.75)
    previous = _report(recall=0.7, mrr=0.65)

    deltas = store.metric_deltas(current, previous)

    assert deltas["recall_micro"] == pytest.approx(0.1)
    assert deltas["mrr"] == pytest.approx(0.1)
    assert "citation_l1" not in deltas  # 两边都是 None，不制造 0


def test_metric_deltas_empty_without_baseline():
    assert store.metric_deltas(_report(), None) == {}


def test_ranking_rows_carry_baseline_marker(tmp_path):
    current = _report(buckets={"1-3": 8, "4-5": 1, "6-10": 0, "11-20": 0, "未召回": 1})
    baseline = _report(buckets={"1-3": 6, "4-5": 2, "6-10": 1, "11-20": 0, "未召回": 1})

    rows = store.ranking_rows(current, baseline)

    assert [row["bucket"] for row in rows] == list(store.BUCKETS)
    assert rows[0]["count"] == 8
    assert rows[0]["base_ratio"] == 0.6
    assert rows[-1]["tone"] == "seal"


def test_ranking_rows_without_baseline_have_no_marker():
    rows = store.ranking_rows(_report())
    assert all(row["base_ratio"] is None for row in rows)


def test_question_rows_and_filters():
    rows = store.question_rows(_report())

    assert [row.id for row in rows] == ["labor-01", "tech-01"]
    assert rows[0].status == "full"
    assert rows[1].status == "miss"
    assert [row.id for row in store.filter_questions(rows, status="未召回")] == ["tech-01"]
    assert [row.id for row in store.filter_questions(rows, query="备案")] == ["tech-01"]
    assert [row.id for row in store.filter_questions(rows, status="前 3 名")] == ["labor-01"]


def test_retrieval_detail_marks_expected_articles():
    detail = store.retrieval_detail(_report(), "labor-01")

    assert [item["rank"] for item in detail] == [1, 2]
    assert detail[0]["expected"] is False
    assert detail[1]["expected"] is True


def test_retrieval_detail_returns_empty_for_unknown_question():
    assert store.retrieval_detail(_report(), "nope") == []


def test_report_kind_separates_classify_reports():
    classify = _report(mode="classify")
    classify["metrics"]["confusion"] = {"internal": {"internal": 5}}
    assert store.report_kind(classify) == "classify"
    assert store.report_kind(_report()) == "retrieval"


def test_trend_is_chronological_and_filters_by_dataset(tmp_path):
    _write(tmp_path, "2026-11-20-100000-eval_v2.json", _report(recall=0.6))
    _write(tmp_path, "2026-11-21-100000-eval_v2.json", _report(recall=0.7))
    _write(tmp_path, "2026-11-21-100000-eval_v1.json", _report(recall=0.99))
    runs = store.discover(tmp_path)

    points = store.trend(runs, key="recall_micro", dataset_stem="eval_v2")

    assert [value for _moment, value in points] == [0.6, 0.7]


def test_config_rows_hides_unknown_keys():
    labels = [label for label, _value in store.config_rows(_report())]
    assert "数据集" in labels
    assert "BM25 权重" in labels


def test_export_markdown_contains_metrics_and_misses():
    markdown = store.export_markdown(_report())

    assert "Recall micro" in markdown
    assert "排名分布" in markdown
    assert "tech-01" in markdown  # 未召回的题单独列出来
    assert "0.8000" in markdown


def test_headline_differs_for_classify(tmp_path):
    classify = _report(mode="classify")
    classify["metrics"].update({"accuracy": 0.9, "fallback_rate": 0.1, "confusion": {}})

    assert "分类准确率" in store.headline(classify)
    assert "Recall micro" in store.headline(_report())


def test_try_load_returns_none_for_broken_file(tmp_path):
    _write(tmp_path, "2026-11-22-171404-eval_v2.json", _report())
    (tmp_path / "2026-11-23-100000-eval_v2.json").write_text(
        '{"metrics": {"recall_micr', encoding="utf-8"
    )
    runs = store.discover(tmp_path)

    assert store.try_load(runs[0]) is None
    assert store.try_load(runs[1]) is not None


def test_unreadable_runs_names_the_broken_files(tmp_path):
    _write(tmp_path, "2026-11-22-171404-eval_v2.json", _report())
    (tmp_path / "2026-11-23-100000-eval_v2.json").write_text("{", encoding="utf-8")

    names = store.unreadable_runs(store.discover(tmp_path))

    assert names == ["2026-11-23-100000-eval_v2.json"]


def test_find_baseline_skips_a_broken_report(tmp_path):
    """一份读不出来的历史报告，不能把整页对比挡掉。"""
    _write(tmp_path, "2026-11-21-100000-eval_v2.json", _report(recall=0.7))
    (tmp_path / "2026-11-22-100000-eval_v2.json").write_text("{}x", encoding="utf-8")
    _write(tmp_path, "2026-11-23-100000-eval_v2.json", _report(recall=0.8))
    runs = store.discover(tmp_path)

    baseline = store.find_baseline(runs, 0)

    assert baseline is not None
    assert baseline.path.name == "2026-11-21-100000-eval_v2.json"


def test_find_baseline_returns_none_when_current_report_is_broken(tmp_path):
    (tmp_path / "2026-11-22-171404-eval_v2.json").write_text("not json", encoding="utf-8")
    runs = store.discover(tmp_path)

    assert store.find_baseline(runs, 0) is None


def test_trend_skips_a_broken_report(tmp_path):
    _write(tmp_path, "2026-11-20-100000-eval_v2.json", _report(recall=0.6))
    (tmp_path / "2026-11-21-100000-eval_v2.json").write_text("{", encoding="utf-8")
    _write(tmp_path, "2026-11-22-100000-eval_v2.json", _report(recall=0.8))
    runs = store.discover(tmp_path)

    points = store.trend(runs, key="recall_micro", dataset_stem="eval_v2")

    assert [value for _moment, value in points] == [0.6, 0.8]



def test_trend_ignores_runs_with_a_different_config(tmp_path):
    """hybrid 与 dense 是两组实验：不能连成一条"趋势"看成退步。"""
    _write(tmp_path, "2026-11-20-100000-eval_v2.json", _report(recall=0.77, retrieval_mode="hybrid"))
    _write(tmp_path, "2026-11-21-100000-eval_v2.json", _report(recall=0.83, retrieval_mode="hybrid"))
    _write(tmp_path, "2026-11-22-100000-eval_v2.json", _report(recall=0.77, retrieval_mode="dense"))
    runs = store.discover(tmp_path)
    current = store.try_load(runs[0])

    points = store.trend(runs, key="recall_micro", like=current)

    assert [value for _moment, value in points] == [0.77]  # 只剩同配置的那次


def test_rewritten_report_is_read_fresh_without_clear_cache(tmp_path):
    """重写报告后要读到新内容：缓存键带 mtime 与大小（P2-16）。

    这里显式把 mtime 推到未来，而不是"写完立刻读"——两次写入可能落在同一个
    系统时间片内（Windows 约 15ms），mtime 相同且内容等长时签名不变，
    测出来的就是文件系统分辨率而不是缓存逻辑。
    """
    path = tmp_path / "2026-11-15-120000-eval_v2.json"
    path.write_text(json.dumps(_report(recall=0.5)), encoding="utf-8")
    run = store.discover(tmp_path)[0]

    first = store.load(run)

    path.write_text(json.dumps(_report(recall=0.95)), encoding="utf-8")
    later = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(later, later))
    second = store.load(run)

    assert first["metrics"]["recall_micro"] == 0.5
    assert second["metrics"]["recall_micro"] == 0.95


def test_unreadable_report_is_parsed_once(tmp_path, monkeypatch):
    """坏报告只解析一次：失败结果也要缓存，否则每轮交互都白付一次解析。"""
    path = tmp_path / "2026-11-15-120000-eval_v2.json"
    path.write_text("{not json", encoding="utf-8")
    run = store.discover(tmp_path)[0]

    calls = {"n": 0}
    real_loads = store.json.loads

    def counting_loads(text, *args, **kwargs):
        calls["n"] += 1
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(store.json, "loads", counting_loads)

    assert store.try_load(run) is None
    assert store.try_load(run) is None

    assert calls["n"] == 1


def test_cache_does_not_grow_without_bound(tmp_path, monkeypatch):
    """缓存有上界：报告再多也不会无限吃内存。"""
    monkeypatch.setattr(store, "_CACHE_MAXSIZE", 2)
    store.clear_cache()
    for index in range(5):
        (tmp_path / f"2026-11-15-1200{index:02d}-eval_v2.json").write_text(
            json.dumps(_report()), encoding="utf-8"
        )

    for run in store.discover(tmp_path):
        store.load(run)

    assert len(store._CACHE) <= 2


def test_config_rows_show_query_rewrite(tmp_path):
    """报告抬头要能看出这份结果是 fuse 还是 off（P2-19）。"""
    path = tmp_path / "2026-12-07-120000-eval_v2.json"
    report = _report()
    report["config"]["query_rewrite"] = "fuse"
    path.write_text(json.dumps(report), encoding="utf-8")

    rows = store.config_rows(store.load(store.discover(tmp_path)[0]))

    assert ("查询改写", "fuse") in rows



def test_dashboard_rejects_comparison_across_classify_policies(tmp_path):
    """看板的可比性判据与 CLI 共用 CONFIG_KEYS，翻转规则否决后必须不可比。"""
    old = _report()
    old["config"] = {**old["config"], "mode": "classify"}
    new = _report()
    new["config"] = {**new["config"], "mode": "classify", "classify_rule_veto": True}

    comparable, mismatched = store.is_comparable(old, new)

    assert comparable is False
    assert "classify_rule_veto" in mismatched

