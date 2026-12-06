"""检索缓存：命中条件、失效条件、以及返回的是副本。

P1-6：retrieve 每次两路全量查询，逐条审查会成倍放大。缓存键里必须带索引指纹，
否则重建索引后还会命中旧结果——这是这条债最核心的要求。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent import retriever  # noqa: E402
from contract_agent.config import Settings  # noqa: E402
from contract_agent.vectorstore import Hit  # noqa: E402


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="test-key",
        chroma_dir=str(tmp_path / "chroma"),
        laws_jsonl=str(tmp_path / "laws.jsonl"),
    )


def _hit(law: str = "劳动合同法", no: int = 24, similarity: float = 0.9) -> Hit:
    return Hit(
        law=law,
        article=f"第{no}条",
        article_no=no,
        chapter="第四章",
        text="示例条文",
        domain="labor",
        source="test",
        similarity=similarity,
    )


class _SearchCounter:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return [_hit()]


def _install(monkeypatch) -> _SearchCounter:
    counter = _SearchCounter()
    monkeypatch.setattr(retriever.embeddings, "embed_query", lambda text: [0.0] * 3)
    monkeypatch.setattr(retriever.vectorstore, "search", counter)
    monkeypatch.setattr(retriever.bm25, "rank", lambda q, d, p: [])
    return counter


def test_second_identical_query_hits_the_cache(monkeypatch, tmp_path):
    counter = _install(monkeypatch)
    settings = _settings(tmp_path)

    first = retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    second = retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)

    assert counter.calls == 1
    assert first == second
    # 一次 retrieve 会缓存两路（dense + bm25），所以第二次命中是两条而不是一条
    assert retriever.cache_stats()["hits"] == 2


def test_different_query_misses_but_top_k_shares_the_cache(monkeypatch, tmp_path):
    """换查询要重查；只改 top_k 不用——hybrid 融合前两路取的是同一个候选数。"""
    counter = _install(monkeypatch)
    settings = _settings(tmp_path)

    retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    retriever.retrieve("竞业限制范围", "internal", 3, settings=settings)
    retriever.retrieve("竞业限制期限", "internal", 5, settings=settings)

    assert counter.calls == 2


def test_touching_the_index_invalidates_the_cache(monkeypatch, tmp_path):
    """重建索引后不能还命中旧结果——指纹变了就必须重查。"""
    counter = _install(monkeypatch)
    settings = _settings(tmp_path)
    sqlite = tmp_path / "chroma" / "chroma.sqlite3"
    sqlite.parent.mkdir(parents=True, exist_ok=True)
    sqlite.write_text("v1", encoding="utf-8")

    retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    assert counter.calls == 1

    sqlite.write_text("v2", encoding="utf-8")
    os.utime(sqlite, ns=(10**18, 10**18))

    retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    assert counter.calls == 2


def test_returned_list_is_a_copy(monkeypatch, tmp_path):
    """调用方改自己的列表，不能把缓存改坏。"""
    _install(monkeypatch)
    settings = _settings(tmp_path)

    first = retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    first.clear()

    second = retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)

    assert len(second) == 1


def test_stats_report_hits_and_misses(monkeypatch, tmp_path):
    _install(monkeypatch)
    settings = _settings(tmp_path)

    retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)
    retriever.retrieve("竞业限制期限", "internal", 3, settings=settings)

    stats = retriever.cache_stats()
    assert stats["hits"] == 2
    assert stats["misses"] == 2
    assert stats["hit_rate"] == 0.5
