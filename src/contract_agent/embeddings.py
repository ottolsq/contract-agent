"""Embedding 封装：用 sentence-transformers 加载 BGE 中文模型。

要点：
- 模型惰性加载，避免导入本模块时就把 torch 拉进来
- 输出做 L2 归一化，与 Chroma 的 cosine 空间一致
- query 支持前缀参数，换模型（如 bge-m3）时不用改调用方
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from .config import get_settings

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = ""
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FALLBACK_HF_HOME = PROJECT_ROOT / "temp" / "hf-cache"

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _apply_hf_endpoint() -> str:
    """把下载源写进环境变量，返回最终生效的值。

    优先级：真实环境变量 > 配置（.env） > 内置默认。

    必须在 import sentence_transformers 之前调用：huggingface_hub 在导入时读取
    HF_ENDPOINT。也**不能**改成在导入本模块时写默认值——那会把 HF_ENDPOINT 塞进
    os.environ，而 pydantic-settings 里环境变量优先于 .env，用户配的地址就永远读不到
    （P1-1 就是这个坑的另一半）。
    """
    current = os.environ.get("HF_ENDPOINT")
    if current:
        return current
    endpoint = get_settings().hf_endpoint.strip() or DEFAULT_HF_ENDPOINT
    os.environ["HF_ENDPOINT"] = endpoint
    return endpoint


def _default_hf_home() -> Path:
    """未设 HF_HOME 时 Hugging Face 实际使用的缓存目录（尊重 XDG_CACHE_HOME）。"""
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "huggingface"


def _default_hf_home_usable() -> bool:
    """默认缓存目录能不能写。写探测文件比看权限位可靠（只读挂载）。"""
    cache = _default_hf_home()
    try:
        cache.mkdir(parents=True, exist_ok=True)
        probe = cache / f".write-probe-{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _apply_hf_home() -> str:
    """确定 HF 缓存目录：真实环境变量 > .env 配置 > 默认 ~/.cache，不可写时退项目内。

    同 HF_ENDPOINT，必须在 import sentence_transformers 之前调用；模块导入时不碰环境变量。
    """
    current = os.environ.get("HF_HOME")
    if current:
        return current
    configured = get_settings().hf_home.strip()
    if configured:
        os.environ["HF_HOME"] = configured
        return configured
    if _default_hf_home_usable():
        return str(_default_hf_home())
    FALLBACK_HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(FALLBACK_HF_HOME)
    return str(FALLBACK_HF_HOME)


@lru_cache(maxsize=1)
def get_model(model_name: str = MODEL_NAME):
    """进程内只加载一次；首次加载约 1–2 秒。"""
    _apply_hf_endpoint()
    _apply_hf_home()
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str],
    *,
    prefix: str = "",
    model_name: str = MODEL_NAME,
    batch_size: int = 32,
) -> list[list[float]]:
    """批量编码为归一化向量。"""
    if not texts:
        return []

    model = get_model(model_name)
    inputs = [f"{prefix}{text}" for text in texts]
    vectors = model.encode(
        inputs,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vectors.tolist()


def embed_query(
    text: str,
    *,
    prefix: str = QUERY_PREFIX,
    model_name: str = MODEL_NAME,
) -> list[float]:
    """单条查询编码，与文档走同一条路径。"""
    if not text.strip():
        raise ValueError("query 不能为空")
    return embed_texts([text], prefix=prefix, model_name=model_name)[0]


def dimension(model_name: str = MODEL_NAME) -> int:
    """向量维度，用于建库时校验。"""
    model = get_model(model_name)
    getter = getattr(model, "get_embedding_dimension", None)
    if getter is not None:
        return getter()
    return model.get_sentence_embedding_dimension()
