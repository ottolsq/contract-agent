import os
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置，全部来自环境变量或 .env 文件。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2
    llm_timeout: float = 60.0
    # 输出侧上限；不设会让长报告无界生成
    llm_max_tokens: int = 4096
    # 仅重试瞬时故障（429 / 5xx / 连接错误）；流式已输出内容时不回退重试
    llm_max_retries: int = 3
    # 流式请求是否顺带取回 token 用量（stream_options.include_usage）。
    # 少数 OpenAaI 兼容网关不认识这个参数，报错时关掉即可：只失去 token 数，
    # 调用次数仍然照记。
    llm_stream_usage: bool = True
    # 熔断：连续失败达到阈值后暂停请求上游，避免"上游挂了但每一轮还在重试"。
    # 单次调用内部已有 max_retries，这里管的是跨调用。
    llm_failure_threshold: int = Field(default=5, ge=1)
    llm_breaker_seconds: float = Field(default=30.0, gt=0)
    # 向量库持久化目录，索引属于构建产物，不入库
    chroma_dir: str = "data/chroma"
    # 启动时预加载 embedding 模型：线上建议开启，避免首个请求等十几秒；
    # 用 --reload 开发时可设为 false
    warmup_on_startup: bool = True

    # 分类时规则与模型冲突，是否按规则否决并降级为 all。
    # 默认关闭：2026-12-07 的 30 题评测里 2 次冲突**全部是规则误判**（模型都对），
    # 其中的关键词是"个人信息"——它是"主题"词，语境（员工个人信息）才决定归属。
    # 打开后规则恢复否决权，用于对照实验。
    classify_rule_veto: bool = False

    # 查询改写：把口语问题改写成法条术语后再检索。默认关闭——每题多一次模型调用。
    # replace = 用改写后的查询替换原查询；fuse = 原查询与改写查询各检索一次，
    # 结果按名次融合（改写能救回未召回，但也会把原本靠前的题拖后，融合两头都要）
    query_rewrite: Literal["off", "replace", "fuse"] = "off"

    # 检索模式：hybrid = 向量 + BM25 融合；dense 只走向量；bm25 只走词面（不加载模型）
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    # 融合权重：给 BM25 的比重。0 = 纯 dense，1 = 纯 BM25；
    # 0.7 是在 W3 评测集上做留一法交叉验证选出来的（30 折全部选中 0.7）
    hybrid_bm25_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    # 融合前向量侧多取的候选数；BM25 侧默认覆盖域内全部法条，无需单设
    hybrid_candidates: int = Field(default=100, ge=1)
    # 法条语料路径：BM25 索引与评测都从这里读，与 build_index 的输入保持一致
    laws_jsonl: str = "data/processed/laws.jsonl"

    # 估算费用用的单价（每 1000 token，输入 / 输出）。0 表示不估算——
    # 内置价目表会过期，所以只在你按服务商当前价填了之后才显示金额。
    llm_price_input_per_1k: float = Field(default=0.0, ge=0.0)
    llm_price_output_per_1k: float = Field(default=0.0, ge=0.0)

    # 单次审查的模型调用上限。正常规模约 30 条 × 5 次 + 分类 + 汇总 ≈ 150；
    # 最坏情况是每条都用满 6 步工作 + 1 次修正（30 × 7 + 2 = 212），仍低于此值。
    # 这道闸是给"条款上限或步数被调大"兜底，超出的条款标记为未判定而不是静默丢弃。
    review_max_llm_calls: int = Field(default=240, ge=1)

    # embedding 模型下载源。留空表示用内置默认（hf-mirror.com）。
    # huggingface_hub 在 import 时就读取 HF_ENDPOINT，所以这个值由 embeddings
    # 在加载模型前写回环境变量；真实的同名环境变量优先于它。
    hf_endpoint: str = ""

    # HuggingFace 模型缓存目录。留空时用默认缓存（尊重 XDG_CACHE_HOME）；
    # 该目录不可写（受限环境）时由 embeddings 退到项目内 temp/hf-cache。
    hf_home: str = ""


def sanitize_no_proxy() -> None:
    """httpx 解析 NO_PROXY 里的方括号 IPv6（如 [::1]）会报 Invalid port，统一写法。

    去掉条目两侧空白，把 `[host]` 改成 `host`（保留直连规则），按原顺序去重。
    """
    for key in ("NO_PROXY", "no_proxy"):
        value = os.environ.get(key)
        if not value:
            continue
        parts: list[str] = []
        for raw in value.split(","):
            entry = raw.strip()
            if entry.startswith("[") and entry.endswith("]"):
                entry = entry[1:-1]
            if entry and entry not in parts:
                parts.append(entry)
        cleaned = ",".join(parts)
        if cleaned != value:
            os.environ[key] = cleaned


@lru_cache
def get_settings() -> Settings:
    sanitize_no_proxy()
    return Settings()
