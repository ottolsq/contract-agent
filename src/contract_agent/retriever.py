"""检索入口：按合同类型选择法域，向量检索与 BM25 加权融合。

同步实现 + 异步包装：离线脚本用同步版，FastAPI 路由用 aretrieve，
避免把 CPU 编码阻塞在事件循环里。

三种模式：
- hybrid（默认）：向量 + BM25 融合，覆盖"口语问法 ↔ 法言法语"的词汇鸿沟
- dense：只走向量，用于对照实验
- bm25：只走词面，不加载 embedding 模型，测试与离线排查用

融合口径：两路各自 min-max 归一化到 [0,1] 后加权求和（BM25 权重见配置）。
必须先归一化再相加——余弦相似度和 BM25 分数的量纲完全不同，直接相加无意义。

retrieve_traced 在不改变 retrieve 结果的前提下额外给出两路分量（检索实验室用），
排序与 retrieve 共用同一套融合实现，避免两份口径漂移。
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any

from . import bm25, embeddings, vectorstore
from .bm25 import Doc
from .config import Settings, get_settings
from .vectorstore import Hit

DOMAIN_PRESETS: dict[str, tuple[str, ...]] = {
    "internal": ("labor", "tech"),
    "external": ("civil", "tech"),
    "all": ("labor", "civil", "tech"),
}

MODES = ("hybrid", "dense", "bm25")
ALL_DOMAINS = ("labor", "civil", "tech")


@dataclass(frozen=True)
class TracedHit:
    """命中及其两路分量，供前端看清一条结果是被向量还是被词面捞上来的。

    `dense` / `lexical` 为 None 表示该命中根本没有出现在这一路，而不是"得了 0 分"：
    0 是参与过排序但分量很低，None 是这一路没给出这条候选。两者语义不同，不能互相填充。
    """

    hit: Hit
    dense: float | None
    lexical: float | None


def domains_for(contract_type: str) -> tuple[str, ...]:
    try:
        return DOMAIN_PRESETS[contract_type]
    except KeyError:
        available = ", ".join(sorted(DOMAIN_PRESETS))
        raise ValueError(f"未知合同类型 {contract_type!r}，可选：{available}") from None


def _min_max(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-12:
        # 全部同分时不制造虚假差异，交给另一路决定排序
        return [0.0] * len(values)
    return [(v - low) / (high - low) for v in values]


def _hit(payload: Hit | Doc, score: float) -> Hit:
    if isinstance(payload, Hit):
        return replace(payload, similarity=round(score, 4))
    return Hit(
        law=payload.law,
        article=payload.article,
        article_no=payload.article_no,
        chapter=payload.chapter,
        text=payload.text,
        domain=payload.domain,
        source=payload.source,
        similarity=round(score, 4),
    )


_CACHE_MAXSIZE = 256


class _RetrievalCache:
    """按 (查询, 法域, top_k, 索引指纹) 缓存两路原始结果。

    缓存的不是融合后的列表，而是两路各自的原始结果：融合是几十微秒的纯算术，
    embedding 编码与 BM25 打分才是毫秒级开销。这样 retrieve 与 retrieve_traced
    共用同一份缓存，不会出现"两份口径"。

    计算放在锁外：命中率不为 100% 时，两个并发请求各算一次也好过互相阻塞。
    """

    def __init__(self, maxsize: int = _CACHE_MAXSIZE) -> None:
        self._maxsize = maxsize
        self._data: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, key: tuple[Any, ...], compute: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
            self.misses += 1

        value = compute()

        with self._lock:
            self._data[key] = value
            if len(self._data) > self._maxsize:
                self._data.popitem(last=False)
        return value

    def reset(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, float]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "hits": self.hits,
                "misses": self.misses,
                "size": len(self._data),
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
            }


_cache = _RetrievalCache()


def cache_stats() -> dict[str, float]:
    """进程级的检索缓存统计。评测脚本用它报命中率。"""
    return _cache.stats()


def reset_cache() -> None:
    """清空缓存并归零统计。测试用；重建索引后指纹会变，不需要手动清。"""
    _cache.reset()


def _fingerprint(settings: Settings) -> tuple[Any, ...]:
    """索引与语料的指纹：任何一项变了，旧缓存都必须失效。

    不做成"每次重建后手动清缓存"——那种约定迟早会漏。索引文件与语料文件的
    修改时间足够表达"内容换过没有"，代价只是两次 stat。
    """
    sqlite = Path(settings.chroma_dir) / "chroma.sqlite3"
    try:
        index_stamp = sqlite.stat().st_mtime_ns
    except OSError:
        index_stamp = 0
    try:
        corpus_stamp = Path(settings.laws_jsonl).stat().st_mtime_ns
    except OSError:
        corpus_stamp = 0
    return (
        str(Path(settings.chroma_dir).resolve()),
        index_stamp,
        corpus_stamp,
        embeddings.MODEL_NAME,
    )


def _dense(
    query: str, domains: Sequence[str], limit: int, settings: Settings
) -> list[Hit]:
    key = ("dense", query, tuple(domains), limit, _fingerprint(settings))
    return list(
        _cache.get_or_compute(key, lambda: _dense_uncached(query, domains, limit, settings))
    )


def _dense_uncached(
    query: str, domains: Sequence[str], limit: int, settings: Settings
) -> list[Hit]:
    vector = embeddings.embed_query(query)
    return vectorstore.search(vector, domains, limit, settings)


def _bm25(query: str, domains: Sequence[str], settings: Settings) -> list[tuple[Doc, float]]:
    key = ("bm25", query, tuple(domains), _fingerprint(settings))
    return list(
        _cache.get_or_compute(key, lambda: bm25.rank(query, domains, settings.laws_jsonl))
    )


@dataclass(frozen=True)
class _FusedCandidate:
    """融合中间结果：命中、融合分与两路分量放在一起，供两条检索入口共用。"""

    payload: Hit | Doc
    score: float
    dense: float | None
    lexical: float | None


def _fuse_candidates(
    query: str,
    domains: Sequence[str],
    top_k: int,
    settings: Settings,
) -> tuple[list[_FusedCandidate], bool]:
    """执行 hybrid 融合，返回候选与「是否真的融合过」。

    词面为空时历史行为是直接返回向量结果、不做归一化（否则同分或单条候选会被
    _min_max 压成 0，正确答案反而被丢掉），所以这条分支单独标出来，让调用方
    原样交付向量命中，而不是二次 round 改变 retrieve 的返回值。
    """
    weight = settings.hybrid_bm25_weight
    candidates = max(top_k, settings.hybrid_candidates)

    dense = _dense(query, domains, candidates, settings)
    lexical = _bm25(query, domains, settings)
    if not lexical:
        return (
            [
                _FusedCandidate(
                    payload=hit,
                    score=hit.similarity,
                    dense=hit.similarity,
                    lexical=None,
                )
                for hit in dense[:top_k]
            ],
            False,
        )

    fused: dict[tuple[str, int], float] = {}
    payload: dict[tuple[str, int], Hit | Doc] = {}
    dense_part: dict[tuple[str, int], float] = {}
    lexical_part: dict[tuple[str, int], float] = {}

    for doc, score in lexical:
        key = (doc.law, doc.article_no)
        fused[key] = weight * score
        payload[key] = doc
        lexical_part[key] = score

    for hit, norm in zip(dense, _min_max([h.similarity for h in dense]), strict=True):
        key = (hit.law, hit.article_no)
        fused[key] = fused.get(key, 0.0) + (1.0 - weight) * norm
        payload.setdefault(key, hit)
        # 分量跟 payload 取同一条：dense 列表里若有重复键，只记首次出现的那条
        dense_part.setdefault(key, norm)

    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return (
        [
            _FusedCandidate(
                payload=payload[key],
                score=score,
                dense=dense_part.get(key),
                lexical=lexical_part.get(key),
            )
            for key, score in ordered[:top_k]
        ],
        True,
    )


def _fused_hits(candidates: Sequence[_FusedCandidate], fused: bool) -> list[Hit]:
    """把融合候选还原成 Hit；空词面分支原样返回向量命中，不做二次 round。"""
    if not fused:
        return [item.payload for item in candidates if isinstance(item.payload, Hit)]
    return [_hit(item.payload, item.score) for item in candidates]


def _fuse(
    query: str,
    domains: Sequence[str],
    top_k: int,
    settings: Settings,
) -> list[Hit]:
    candidates, fused = _fuse_candidates(query, domains, top_k, settings)
    return _fused_hits(candidates, fused)


def _fuse_traced(
    query: str,
    domains: Sequence[str],
    top_k: int,
    settings: Settings,
) -> list[TracedHit]:
    candidates, fused = _fuse_candidates(query, domains, top_k, settings)
    hits = _fused_hits(candidates, fused)
    return [
        TracedHit(hit=hit, dense=item.dense, lexical=item.lexical)
        for hit, item in zip(hits, candidates, strict=True)
    ]


def _resolve(
    query: str,
    domains: Sequence[str],
    top_k: int,
    settings: Settings | None,
    mode: str | None,
) -> tuple[Settings, str, tuple[str, ...]]:
    """参数校验 + 模式解析 + 法域去重。检索入口共用同一套规则，不各自实现一遍。"""
    if not query.strip():
        raise ValueError("query 不能为空")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")
    if not domains:
        raise ValueError("domains 不能为空")
    unknown = set(domains) - set(ALL_DOMAINS)
    if unknown:
        raise ValueError(f"未知法域 {sorted(unknown)}，可选：{', '.join(ALL_DOMAINS)}")

    settings = settings or get_settings()
    resolved = mode or settings.retrieval_mode
    if resolved not in MODES:
        raise ValueError(f"未知检索模式 {resolved!r}，可选：{', '.join(MODES)}")

    ordered = tuple(dict.fromkeys(domains))  # 去重且保持调用方顺序
    return settings, resolved, ordered


def retrieve_domains(
    query: str,
    domains: Sequence[str],
    top_k: int = 5,
    settings: Settings | None = None,
    mode: str | None = None,
) -> list[Hit]:
    """在给定法域集合内检索。工具层用它支持"模型自选法域"，但仍受调用方约束。"""
    settings, resolved, ordered = _resolve(query, domains, top_k, settings, mode)
    if resolved == "dense":
        return _dense(query, ordered, top_k, settings)
    if resolved == "bm25":
        return [_hit(doc, score) for doc, score in _bm25(query, ordered, settings)[:top_k]]
    return _fuse(query, ordered, top_k, settings)


def retrieve(
    query: str,
    contract_type: str = "all",
    top_k: int = 5,
    settings: Settings | None = None,
    mode: str | None = None,
) -> list[Hit]:
    """按合同类型检索法条。mode 为空时取配置里的 retrieval_mode。"""
    return retrieve_domains(query, domains_for(contract_type), top_k, settings, mode)


def fuse_ranked(result_lists: Sequence[Sequence[Hit]], top_k: int) -> list[Hit]:
    """按名次融合多路检索结果（reciprocal rank fusion，k=60）。

    为什么不用分数：两路是同一套检索、只是查询不同，但同一个分数在不同查询下
    含义不同；名次是可比的口径，也不需要标定。同一法条被多路命中会累加，
    于是"两路都认为相关"的排在最前。
    """
    scores: dict[tuple[str, int], float] = {}
    payload: dict[tuple[str, int], Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, 1):
            key = (hit.law, hit.article_no)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            payload.setdefault(key, hit)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return [payload[key] for key, _score in ordered[:top_k]]


def fuse_traced(result_lists: Sequence[Sequence[TracedHit]], top_k: int) -> list[TracedHit]:
    """与 fuse_ranked 同一套名次口径，只是保留两路分量。

    同一法条被两路命中时保留名次更靠前那份的分量——它解释的是"这条为什么被捞上来"。
    """
    scores: dict[tuple[str, int], float] = {}
    payload: dict[tuple[str, int], TracedHit] = {}
    for traced in result_lists:
        for rank, item in enumerate(traced, 1):
            key = (item.hit.law, item.hit.article_no)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            payload.setdefault(key, item)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return [payload[key] for key, _score in ordered[:top_k]]


async def _fetch_all(
    queries: Sequence[str], contract_type: str, top_k: int, settings: Settings, mode: str | None
) -> list[list[Hit]]:
    """并发跑多路检索；多线程里都是 CPU/IO 混合，够用。"""
    return list(
        await asyncio.gather(
            *(
                asyncio.to_thread(retrieve, query, contract_type, top_k, settings, mode)
                for query in queries
            )
        )
    )


async def aretrieve(
    query: str,
    contract_type: str = "all",
    top_k: int = 5,
    settings: Settings | None = None,
    mode: str | None = None,
) -> list[Hit]:
    resolved = settings or get_settings()
    strategy = resolved.query_rewrite
    if strategy == "off":
        return await asyncio.to_thread(
            retrieve, query, contract_type, top_k, resolved, mode
        )

    from .rewrite import rewrite_query  # 延迟导入：不开改写的人不该为它加载模块

    rewritten = await rewrite_query(query, resolved)
    if strategy == "replace" or rewritten == query:
        return await asyncio.to_thread(
            retrieve, rewritten, contract_type, top_k, resolved, mode
        )

    # fuse：原查询与改写查询各取一份，按名次融合。
    # 只取 top_k 会让两路都"差一点"的条目落选，所以每路多取一些再截断。
    depth = max(top_k, top_k * 2)
    lists = await _fetch_all((query, rewritten), contract_type, depth, resolved, mode)
    return fuse_ranked(lists, top_k)


def retrieve_traced(
    query: str,
    contract_type: str = "all",
    top_k: int = 5,
    settings: Settings | None = None,
    mode: str | None = None,
) -> list[TracedHit]:
    """按合同类型检索，并给出每条命中的两路分量。

    排序、去重与 hit.similarity 与 retrieve 完全一致（共用融合内部实现，不另算一遍）。
    dense 模式只有 dense 分量，bm25 模式只有 lexical 分量，另一路为 None。
    hybrid 下两路都是归一化后的分量：lexical 直接取 BM25 分数（bm25 已在域内做过
    min-max），dense 取相似度经 _min_max 归一化后的值；只出现在一路的命中另一路为
    None 而不是 0。
    """
    settings, resolved, ordered = _resolve(
        query, domains_for(contract_type), top_k, settings, mode
    )
    if resolved == "dense":
        return [
            TracedHit(hit=hit, dense=hit.similarity, lexical=None)
            for hit in _dense(query, ordered, top_k, settings)
        ]
    if resolved == "bm25":
        return [
            TracedHit(hit=_hit(doc, score), dense=None, lexical=score)
            for doc, score in _bm25(query, ordered, settings)[:top_k]
        ]
    return _fuse_traced(query, ordered, top_k, settings)


async def aretrieve_traced(
    query: str,
    contract_type: str = "all",
    top_k: int = 5,
    settings: Settings | None = None,
    mode: str | None = None,
) -> list[TracedHit]:
    resolved = settings or get_settings()
    strategy = resolved.query_rewrite
    if strategy == "off":
        return await asyncio.to_thread(
            retrieve_traced, query, contract_type, top_k, resolved, mode
        )

    from .rewrite import rewrite_query

    rewritten = await rewrite_query(query, resolved)
    if strategy == "replace" or rewritten == query:
        return await asyncio.to_thread(
            retrieve_traced, rewritten, contract_type, top_k, resolved, mode
        )
    depth = max(top_k, top_k * 2)
    lists = list(
        await asyncio.gather(
            *(
                asyncio.to_thread(
                    retrieve_traced, item, contract_type, depth, resolved, mode
                )
                for item in (query, rewritten)
            )
        )
    )
    return fuse_traced(lists, top_k)
