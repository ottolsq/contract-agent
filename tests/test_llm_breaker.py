"""熔断：连续失败后暂停请求上游。

为什么需要：单次调用内部有 max_retries，但上游整体挂掉时，30 条条款 × 每条最多 6 步
× 内部 3 次重试，会把"等一次超时"放大成几分钟的无意义请求。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent import llm  # noqa: E402
from contract_agent.config import Settings  # noqa: E402


def _settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "llm_api_key": "test-key",
        "llm_failure_threshold": 3,
        "llm_breaker_seconds": 30.0,
    }
    base.update(overrides)
    return Settings(**base)


def _client(monkeypatch, outcomes: list[bool]) -> dict[str, int]:
    """outcomes[i]=True 表示第 i+1 次调用成功。"""
    calls = {"n": 0}

    async def create(**kwargs):
        index = calls["n"]
        calls["n"] += 1
        if not outcomes[index]:
            raise RuntimeError("upstream down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm, "get_client", lambda settings: client)
    return calls


async def test_breaker_opens_after_threshold_failures(monkeypatch):
    llm.reset_breaker()
    calls = _client(monkeypatch, [False, False, False])
    settings = _settings()

    for _ in range(3):
        with pytest.raises(RuntimeError):
            await llm.complete(settings, [])

    assert llm.breaker_state()["open"] is True

    with pytest.raises(llm.CircuitOpenError):
        await llm.complete(settings, [])

    # 第四次没有打到客户端——这才是熔断的意义
    assert calls["n"] == 3


async def test_success_resets_the_counter(monkeypatch):
    llm.reset_breaker()
    _client(monkeypatch, [False, False, True, False, False])
    settings = _settings()

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await llm.complete(settings, [])
    await llm.complete(settings, [])
    for _ in range(2):
        with pytest.raises(RuntimeError):
            await llm.complete(settings, [])

    assert llm.breaker_state()["open"] is False


async def test_window_expiry_lets_one_probe_through(monkeypatch):
    llm.reset_breaker()
    _client(monkeypatch, [False, False, False, True])
    settings = _settings(llm_breaker_seconds=30.0)

    # 先用假时钟接管，再制造失败——否则 _opened_at 记的是真实时钟，两把尺子对不上
    clock = {"now": 1000.0}
    monkeypatch.setattr(llm, "time", SimpleNamespace(monotonic=lambda: clock["now"]))

    for _ in range(3):
        with pytest.raises(RuntimeError):
            await llm.complete(settings, [])

    with pytest.raises(llm.CircuitOpenError):
        await llm.complete(settings, [])

    # 时间前进超过窗口：放行一次探测
    clock["now"] += 31.0

    assert await llm.complete(settings, []) == "ok"
    assert llm.breaker_state()["open"] is False


async def test_stream_calls_also_trip_the_breaker(monkeypatch):
    llm.reset_breaker()
    calls = _client(monkeypatch, [False, False, False])
    settings = _settings()

    async def drain():
        return [piece async for piece in llm.stream_chat(settings, [])]

    for _ in range(3):
        with pytest.raises(RuntimeError):
            await drain()

    with pytest.raises(llm.CircuitOpenError):
        await drain()
    assert calls["n"] == 3
