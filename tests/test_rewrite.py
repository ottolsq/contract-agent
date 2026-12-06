"""查询改写：清洗、失败退回、以及"开了才改写"的接线。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent import rewrite  # noqa: E402
from contract_agent.config import Settings  # noqa: E402
from contract_agent.llm import UsageMeter  # noqa: E402


def _settings(**overrides) -> Settings:
    base = {"_env_file": None, "llm_api_key": "test-key", "query_rewrite": "replace"}
    base.update(overrides)
    return Settings(**base)


def test_clean_rewrite_takes_the_first_line_and_strips_quotes():
    assert rewrite.clean_rewrite('"竞业限制 期限 经济补偿"\n解释：……') == "竞业限制 期限 经济补偿"
    assert rewrite.clean_rewrite("“竞业限制 期限”") == "竞业限制 期限"
    assert rewrite.clean_rewrite("   ") == ""
    assert len(rewrite.clean_rewrite("长" * 200)) == rewrite.MAX_REWRITE_CHARS


def test_rewrite_returns_the_model_output(monkeypatch):
    async def fake_complete(settings, messages, **kwargs):
        assert messages[-1]["content"] == "离职后不能去同行"
        return "竞业限制 期限 经济补偿 违约金"

    monkeypatch.setattr(rewrite, "complete", fake_complete)
    meter = UsageMeter()

    result = asyncio.run(
        rewrite.rewrite_query("离职后不能去同行", _settings(), meter=meter)
    )

    assert result == "竞业限制 期限 经济补偿 违约金"


def test_rewrite_falls_back_to_the_original_question(monkeypatch):
    """改写是增强项：模型挂了也必须让检索照常进行。"""

    async def boom(settings, messages, **kwargs):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(rewrite, "complete", boom)

    result = asyncio.run(rewrite.rewrite_query("离职后不能去同行", _settings()))

    assert result == "离职后不能去同行"


def test_rewrite_ignores_an_empty_answer(monkeypatch):
    async def empty_answer(settings, messages, **kwargs):
        return "   "

    monkeypatch.setattr(rewrite, "complete", empty_answer)

    assert asyncio.run(rewrite.rewrite_query("竞业限制", _settings())) == "竞业限制"


def test_rewrite_reports_usage(monkeypatch):
    from contract_agent.llm import Usage

    async def fake_complete(settings, messages, **kwargs):
        kwargs["on_usage"](Usage(prompt_tokens=30, completion_tokens=10, total_tokens=40))
        return "竞业限制"

    monkeypatch.setattr(rewrite, "complete", fake_complete)
    meter = UsageMeter()

    asyncio.run(rewrite.rewrite_query("离职后不能去同行", _settings(), meter=meter))

    assert meter.as_dict() == {
        "calls": 1,
        "prompt_tokens": 30,
        "completion_tokens": 10,
        "total_tokens": 40,
    }


def test_blank_question_is_not_sent_to_the_model(monkeypatch):
    calls = {"n": 0}

    async def fake_complete(settings, messages, **kwargs):
        calls["n"] += 1
        return "不该到这里"

    monkeypatch.setattr(rewrite, "complete", fake_complete)

    assert asyncio.run(rewrite.rewrite_query("   ", _settings())) == "   "
    assert calls["n"] == 0
