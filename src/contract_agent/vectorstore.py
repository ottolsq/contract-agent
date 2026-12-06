"""向量库封装：只负责存向量、按元数据过滤检索，不负责算 embedding。

分工：
    embeddings     文本 → 向量
    vectorstore    向量 → 存储 / 检索
    build_index    串联：读 JSONL → embed → 入库
    retriever      串联：query → embed → 检索 → 返回
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .embeddings import MODEL_NAME, dimension
from .laws import Article

COLLECTION_NAME = "laws"
META_MODEL = "embedding_model"
META_DIM = "embedding_dim"
BATCH_SIZE = 500


def diagnose_dir(path: str) -> list[str]:
    """逐层检查目录能不能被 Chroma 用起来，返回可读的检查结果。

    Chroma 打不开 sqlite 时只报 `code: 14`，不带路径也不说哪一层失败。
    这里把"目录能否写文件"和"标准库 sqlite 能否建库"分开测，
    好让调用方知道是权限问题、文件系统问题，还是 Chroma 依赖的锁定/WAL 被拦。
    """
    target = Path(path)
    findings: list[str] = []
    if not target.exists():
        findings.append(f"目录不存在：{path}")
        return findings
    probe = target / f".dsh-write-probe-{uuid.uuid4().hex[:8]}"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        findings.append("目录可写")
    except OSError as exc:
        findings.append(f"目录不可写：{type(exc).__name__}")
        return findings

    db_path = target / f".dsh-sqlite-probe-{uuid.uuid4().hex[:8]}.sqlite3"
    try:
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE probe (x INTEGER)")
            conn.commit()
        findings.append("标准库 sqlite 可建库")
    except sqlite3.Error as exc:
        findings.append(f"标准库 sqlite 建库失败：{type(exc).__name__}")
    finally:
        try:
            db_path.unlink(missing_ok=True)
        except OSError:
            pass
    return findings


@dataclass(frozen=True)
class Hit:
    law: str
    article: str
    article_no: int
    chapter: str
    text: str
    domain: str
    source: str
    similarity: float


def _article_id(article: Article) -> str:
    return f"{article.law}#{article.article_no}"


def _dir_writable(path: str) -> bool:
    if not path:
        return False
    target = Path(path)
    if not target.is_dir():
        return False
    probe = target / f".dsh-write-probe-{uuid.uuid4().hex[:8]}"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def ensure_writable_temp(chroma_dir: str) -> str | None:
    """保证 `TMP` 可写，否则把进程的 TMP 指到索引旁边的目录。

    Chroma 的 SQLite 连接会为临时文件读 `TMP`；该目录不可写（或不存在）时直接抛
    `code: 14 unable to open database file`，且只改 `TEMP` / `TMPDIR` / `SQLITE_TMPDIR`
    都不生效。这里在建立连接前检查并切换，返回切换后的目录；无需切换时返回 None。
    """
    current = os.environ.get("TMP") or os.environ.get("TEMP") or tempfile.gettempdir()
    if _dir_writable(current):
        return None
    fallback = Path(chroma_dir).resolve().parent / "tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(fallback)
    if not _dir_writable(os.environ.get("TEMP", "")):
        os.environ["TEMP"] = str(fallback)
    return str(fallback)


def _temp_note() -> str:
    tmp = os.environ.get("TMP") or os.environ.get("TEMP") or ""
    state = "可写" if _dir_writable(tmp) else "不可写"
    return f"TMP={tmp or '（未设置）'}（{state}）"


@lru_cache(maxsize=4)
def _collection(chroma_dir: str, model_name: str):
    import chromadb  # 惰性导入，避免 import main 时就加载向量库

    ensure_writable_temp(chroma_dir)
    try:
        client = chromadb.PersistentClient(path=chroma_dir)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                META_MODEL: model_name,
                META_DIM: dimension(model_name),
            },
            embedding_function=None,
        )
    except Exception as exc:  # noqa: BLE001 - 转成带路径的可操作提示
        dir_findings = diagnose_dir(chroma_dir)
        temp_note = _temp_note()
        findings = "；".join(dir_findings + [temp_note])
        all_clear = (
            "目录可写" in dir_findings
            and "标准库 sqlite 可建库" in dir_findings
            and "（可写）" in temp_note
        )
        hint = (
            "目录、标准库 sqlite 与 TMP 都正常，说明拦截在 Chroma 依赖的 SQLite 锁定/WAL 或文件映射层"
            "（常见于受限沙箱、杀软、网络盘）。"
            if all_clear
            else "先解决上面这一层的问题。"
        )
        raise RuntimeError(
            f"无法打开向量库目录 {chroma_dir}（{type(exc).__name__}）。"
            f"检查结果：{findings}。{hint}"
            "也可以换一个本地可写目录后重跑 `scripts/build_index.py --rebuild`。"
        ) from exc
    # 每次取得集成都校验一次（空库不校验，用于首次建库）
    if collection.count() > 0:
        _ensure_model_matches(collection, model_name)
    return collection


def _ensure_model_matches(collection: Any, model_name: str) -> None:
    metadata = collection.metadata or {}
    stored_model = metadata.get(META_MODEL)
    stored_dim = metadata.get(META_DIM)
    expected_dim = dimension(model_name)

    if stored_model != model_name or stored_dim != expected_dim:
        raise RuntimeError(
            f"索引是用模型 {stored_model}（{stored_dim} 维）建的，"
            f"当前是 {model_name}（{expected_dim} 维）。请重建索引。"
        )


def _is_stale_handle(exc: Exception) -> bool:
    """索引被另一个进程重建后，缓存里的 collection 句柄会指向已删除的集合。"""
    if type(exc).__name__ in {"NotFoundError", "InvalidCollectionException"}:
        return True
    return "does not exist" in str(exc).lower()


def _with_refresh(fn, settings: Settings | None, model_name: str):
    try:
        return fn(get_collection(settings, model_name))
    except Exception as exc:
        if not _is_stale_handle(exc):
            raise
        _collection.cache_clear()
        return fn(get_collection(settings, model_name))


def get_collection(settings: Settings | None = None, model_name: str = MODEL_NAME):
    settings = settings or get_settings()
    return _collection(str(settings.chroma_dir), model_name)


def verify_model(settings: Settings | None = None, model_name: str = MODEL_NAME) -> None:
    """索引与当前模型不一致时直接报错，避免静默召回错误结果。"""
    get_collection(settings, model_name)  # 取得集合时已校验


def add_articles(
    articles: Sequence[Article],
    vectors: Sequence[Sequence[float]],
    settings: Settings | None = None,
    model_name: str = MODEL_NAME,
) -> int:
    if len(articles) != len(vectors):
        raise ValueError(f"文章数 {len(articles)} 与向量数 {len(vectors)} 不一致")
    if not articles:
        return 0

    expected_dim = dimension(model_name)
    if len(vectors[0]) != expected_dim:
        raise ValueError(f"向量维度 {len(vectors[0])} 与模型维度 {expected_dim} 不一致")

    collection = get_collection(settings, model_name)
    for start in range(0, len(articles), BATCH_SIZE):
        batch_articles = articles[start : start + BATCH_SIZE]
        batch_vectors = vectors[start : start + BATCH_SIZE]
        collection.add(
            ids=[_article_id(a) for a in batch_articles],
            embeddings=[list(v) for v in batch_vectors],
            documents=[a.text for a in batch_articles],
            metadatas=[
                {
                    "law": a.law,
                    "article": a.article,
                    "article_no": a.article_no,
                    "chapter": a.chapter,
                    "domain": a.domain,
                    "source": a.source,
                }
                for a in batch_articles
            ],
        )
    return len(articles)


def search(
    vector: Sequence[float],
    domains: Sequence[str] | None = None,
    top_k: int = 5,
    settings: Settings | None = None,
    model_name: str = MODEL_NAME,
) -> list[Hit]:
    where: dict[str, Any] | None = None
    if domains:
        where = {"domain": {"$in": list(domains)}}

    def _query(collection):
        return collection.query(
            query_embeddings=[list(vector)],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    result = _with_refresh(_query, settings, model_name)

    hits: list[Hit] = []
    metadatas = result.get("metadatas") or [[]]
    documents = result.get("documents") or [[]]
    distances = result.get("distances") or [[]]
    for metadata, text, distance in zip(metadatas[0], documents[0], distances[0], strict=True):
        hits.append(
            Hit(
                law=metadata["law"],
                article=metadata["article"],
                article_no=int(metadata["article_no"]),
                chapter=metadata.get("chapter", ""),
                text=text,
                domain=metadata["domain"],
                source=metadata.get("source", ""),
                similarity=round(1.0 - float(distance), 4),
            )
        )
    return hits


def count(settings: Settings | None = None, model_name: str = MODEL_NAME) -> int:
    return _with_refresh(lambda collection: collection.count(), settings, model_name)


def reset(settings: Settings | None = None, model_name: str = MODEL_NAME) -> None:
    """删除集合并清空缓存，供重建索引用。"""
    import chromadb

    settings = settings or get_settings()
    ensure_writable_temp(str(settings.chroma_dir))
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _collection.cache_clear()
