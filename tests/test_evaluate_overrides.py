"""评测脚本的检索口径覆盖。

界面按历史报告的配置重跑时必须能指定 retrieval_mode 与 BM25 权重；
这两个值要真的作用到检索上，并且写进新报告的 config——
否则"同配置重跑"只是句口号。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from contract_agent.config import Settings
from contract_agent.vectorstore import Hit

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
spec = importlib.util.spec_from_file_location("evaluate_overrides", SCRIPT)
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)

LAW = "中华人民共和国劳动合同法"
ARTICLE = {
    "law": LAW,
    "article": "第十九条",
    "article_no": 19,
    "chapter": "第二章",
    "text": "试用期不得超过六个月。",
    "source": "test",
    "domain": "labor",
}
DATASET_ROW = {
    "id": "labor-01",
    "question": "试用期九个月合法吗？",
    "contract_type": "internal",
    "expected_articles": [{"law": LAW, "article_no": 19}],
    "note": "test",
}

SEEN: list[tuple[str, float]] = []


def _fake_retrieve(query, contract_type, top_k, settings):
    SEEN.append((settings.retrieval_mode, settings.hybrid_bm25_weight))
    return [
        Hit(
            law=LAW,
            article="第十九条",
            article_no=19,
            chapter="第二章",
            text="试用期不得超过六个月。",
            domain="labor",
            source="test",
            similarity=0.9,
        )
    ]


def _write_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "laws.jsonl"
    corpus.write_text(json.dumps(ARTICLE, ensure_ascii=False) + "\n", encoding="utf-8")
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text(json.dumps(DATASET_ROW, ensure_ascii=False) + "\n", encoding="utf-8")
    return dataset, corpus


def _run(tmp_path: Path, monkeypatch, *extra: str, retrieve=None) -> dict:
    SEEN.clear()
    dataset, corpus = _write_fixtures(tmp_path)
    reports = tmp_path / "reports"
    monkeypatch.setattr(evaluate.retriever, "retrieve", retrieve or _fake_retrieve)
    monkeypatch.setattr(
        evaluate, "get_settings", lambda: Settings(_env_file=None, llm_api_key="test-key")
    )
    code = evaluate.main(
        [
            "--mode",
            "retrieval",
            "--dataset",
            str(dataset),
            "--corpus",
            str(corpus),
            "--reports-dir",
            str(reports),
            "--no-compare",
            *extra,
        ]
    )
    assert code == 0
    report_files = list(reports.glob("*.json"))
    assert len(report_files) == 1
    return json.loads(report_files[0].read_text(encoding="utf-8"))


def test_overrides_reach_the_retriever_and_the_report(tmp_path, monkeypatch):
    report = _run(
        tmp_path,
        monkeypatch,
        "--retrieval-mode",
        "dense",
        "--hybrid-bm25-weight",
        "0.25",
    )

    assert SEEN, "检索没有被调用"
    assert SEEN[0] == ("dense", 0.25)
    assert report["config"]["retrieval_mode"] == "dense"
    assert report["config"]["hybrid_bm25_weight"] == 0.25


def test_without_overrides_the_configured_default_is_used(tmp_path, monkeypatch):
    report = _run(tmp_path, monkeypatch)

    assert SEEN[0][0] == "hybrid"
    assert report["config"]["retrieval_mode"] == "hybrid"
    assert report["config"]["hybrid_bm25_weight"] == 0.7


def test_unknown_retrieval_mode_is_rejected_by_argparse(tmp_path, monkeypatch):
    import pytest

    with pytest.raises(SystemExit):
        evaluate.main(["--mode", "retrieval", "--retrieval-mode", "vector"])


def test_query_rewrite_is_recorded_when_enabled(tmp_path, monkeypatch):
    """开了改写要在报告里留痕：配置键 + 逐题改写后的查询（P2-2）。"""

    async def fake_rewrite(question, settings, meter=None):
        if meter is not None:
            from contract_agent.llm import Usage

            meter.add(Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7))
        return "改写:" + question

    monkeypatch.setattr(evaluate, "rewrite_query", fake_rewrite)
    report = _run(tmp_path, monkeypatch, "--query-rewrite", "replace")

    assert report["config"]["query_rewrite"] == "replace"
    assert report["per_question"][0]["rewritten"] == "改写:试用期九个月合法吗？"
    assert report["rewrite"]["calls"] == 1


def test_query_rewrite_key_is_absent_when_off(tmp_path, monkeypatch):
    """关掉时不写这个键，旧报告与关闭着的新报告仍判为同配置。"""
    report = _run(tmp_path, monkeypatch, "--query-rewrite", "off")

    assert "query_rewrite" not in report["config"]
    assert report["per_question"][0]["rewritten"] == ""



def test_fuse_mode_retrieves_both_queries_without_rewriting_twice(tmp_path, monkeypatch):
    """fuse = 原查询 + 改写查询各检索一次。

    改写只做一次：这里数的是 retrieve 的调用参数，若实现里又走 aretrieve，
    就会再改写一次（首版就是这么白付一倍模型调用的）。
    """
    seen: list[str] = []

    def fake_retrieve(query, contract_type, top_k, settings):
        seen.append(query)
        return []

    async def fake_rewrite(question, settings, meter=None):
        return "改写:" + question

    monkeypatch.setattr(evaluate, "rewrite_query", fake_rewrite)

    report = _run(
        tmp_path, monkeypatch, "--query-rewrite", "fuse", retrieve=fake_retrieve
    )

    assert seen == ["试用期九个月合法吗？", "改写:试用期九个月合法吗？"]
    assert report["config"]["query_rewrite"] == "fuse"
    assert report["per_question"][0]["rewritten"] == "改写:试用期九个月合法吗？"
