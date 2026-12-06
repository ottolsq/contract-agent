"""模型用量统计：token 怎么取回来、怎么累计。

P1-3 说"全仓没有 token / 费用记录"。这份测试钉住三件事：
非流式调用能拿到 usage、流式调用能从末尾那一帧拿到 usage、
服务端不回 usage 时仍然记一次调用（调用次数本身就是成本信号）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent import llm  # noqa: E402
from contract_agent.config import Settings  # noqa: E402


def _settings(**overrides) -> Settings:
    base = {"_env_file": None, "llm_api_key": "test-key", "llm_stream_usage": True}
    base.update(overrides)
    return Settings(**base)


def _usage(prompt=11, completion=7):
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


def _complete_response(content="好", usage=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


def _chunk(content=None, usage=None):
    delta = SimpleNamespace(content=content)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta)] if content is not None else [],
        usage=usage,
    )


class _FakeCompletions:
    def __init__(self, *, response=None, chunks=None, record=None):
        self._response = response
        self._chunks = chunks
        self._record = record

    async def create(self, **kwargs):
        if self._record is not None:
            self._record.update(kwargs)
        if self._chunks is None:
            return self._response

        async def stream():
            for chunk in self._chunks:
                yield chunk

        return stream()


def _client(monkeypatch, **kwargs):
    completions = _FakeCompletions(**kwargs)
    monkeypatch.setattr(
        llm,
        "get_client",
        lambda settings: SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    return completions


async def test_complete_reports_usage(monkeypatch):
    _client(monkeypatch, response=_complete_response(usage=_usage()))
    meter = llm.UsageMeter()

    text = await llm.complete(
        _settings(), [{"role": "user", "content": "hi"}], on_usage=meter.add
    )

    assert text == "好"
    assert meter.as_dict() == {
        "calls": 1,
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }


async def test_complete_without_usage_still_counts_the_call(monkeypatch):
    _client(monkeypatch, response=_complete_response(usage=None))
    meter = llm.UsageMeter()

    await llm.complete(_settings(), [{"role": "user", "content": "hi"}], on_usage=meter.add)

    assert meter.calls == 1
    assert meter.prompt_tokens == 0


async def test_stream_reports_usage_from_the_trailing_frame(monkeypatch):
    chunks = [_chunk("三"), _chunk("个月"), _chunk(usage=_usage(prompt=20, completion=3))]
    _client(monkeypatch, chunks=chunks)
    meter = llm.UsageMeter()

    pieces = [piece async for piece in llm.stream_chat(_settings(), [], on_usage=meter.add)]

    assert pieces == ["三", "个月"]
    assert meter.as_dict()["prompt_tokens"] == 20
    assert meter.as_dict()["completion_tokens"] == 3


async def test_stream_asks_for_usage_by_default(monkeypatch):
    record: dict = {}
    _client(monkeypatch, chunks=[_chunk("好")], record=record)

    async for _ in llm.stream_chat(_settings(), []):
        pass

    assert record["stream_options"] == {"include_usage": True}


async def test_stream_can_skip_usage_for_picky_gateways(monkeypatch):
    record: dict = {}
    _client(monkeypatch, chunks=[_chunk("好")], record=record)

    async for _ in llm.stream_chat(_settings(llm_stream_usage=False), []):
        pass

    assert "stream_options" not in record
