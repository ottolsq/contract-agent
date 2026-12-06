from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI

from .config import Settings

_client: AsyncOpenAI | None = None


@dataclass(frozen=True)
class Usage:
    """一次模型调用的 token 用量。

    服务端没回用量时是三个 0，但仍然算"调用了一次"——调用次数本身就是成本信号。
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_api(cls, usage: Any) -> "Usage":
        if usage is None:
            return cls()
        return cls(
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        )


@dataclass
class UsageMeter:
    """一次请求内的用量累计。调用方持有它，按秒表一样传给每次模型调用。"""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, usage: Usage) -> None:
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


def create_client(
    settings: Settings,
    http_client: httpx.AsyncClient | None = None,
) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout,
        max_retries=settings.llm_max_retries,
        http_client=http_client,
    )


def get_client(settings: Settings) -> AsyncOpenAI:
    """进程内复用一个客户端，让连接池跨请求复用；由 lifespan 统一关闭。"""
    global _client
    if _client is None:
        _client = create_client(settings)
    return _client


async def close_client() -> None:
    global _client
    if _client is None:
        return
    client, _client = _client, None
    await client.close()


async def stream_chat(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    temperature: float | None = None,
    on_usage: Callable[[Usage], None] | None = None,
) -> AsyncIterator[str]:
    """调用 OpenAI 兼容接口，逐 token 产出文本。

    温度默认走配置；需要确定性输出的调用方（如汇总）显式传 0.0。
    用量通过 stream_options 在流末尾单独回一帧，这里把它转给 on_usage。
    """
    client = get_client(settings)
    options: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": settings.llm_temperature if temperature is None else temperature,
        "max_tokens": settings.llm_max_tokens,
        "stream": True,
    }
    if settings.llm_stream_usage:
        # 少数网关不认识这个参数；关掉开关即可退回"只记调用次数、不记 token"
        options["stream_options"] = {"include_usage": True}

    stream: Any = await client.chat.completions.create(**options)
    usage: Usage | None = None
    async for chunk in stream:
        # 最后一帧只有 usage、没有 choices，先取用量再判断内容
        if getattr(chunk, "usage", None) is not None:
            usage = Usage.from_api(chunk.usage)
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

    if on_usage is not None:
        on_usage(usage or Usage())


async def complete(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    on_usage: Callable[[Usage], None] | None = None,
) -> str:
    """非流式补全：需要拿到完整结果再解析的场景（分类、结构化判定）用它。

    温度默认走配置；分类这类确定性任务由调用方传 0.0。
    """
    client = get_client(settings)
    response: Any = await client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=settings.llm_temperature if temperature is None else temperature,
        max_tokens=settings.llm_max_tokens if max_tokens is None else max_tokens,
        stream=False,
    )
    if on_usage is not None:
        on_usage(Usage.from_api(getattr(response, "usage", None)))
    if not response.choices:
        return ""
    return response.choices[0].message.content or ""
