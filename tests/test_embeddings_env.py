"""HF_ENDPOINT 的优先级：真实环境变量 > 配置 > 内置默认。

P1-1：.env 里写 HF_ENDPOINT 不生效——Settings 没这个字段，extra="ignore" 把它吞了，
embeddings 又只认环境变量。

修的时候踩到第二个坑：最初在导入 embeddings 时就把默认镜像写进 os.environ，
而 pydantic-settings 里环境变量优先于 .env，于是配置永远读不到。所以现在只允许
在加载模型前写，模块导入时不碰环境变量。这份测试钉住这两点。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent import embeddings  # noqa: E402
from contract_agent.config import Settings  # noqa: E402


def _settings(endpoint: str = "") -> Settings:
    return Settings(_env_file=None, llm_api_key="test-key", hf_endpoint=endpoint)


def test_configured_endpoint_is_applied_before_the_model_loads(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings("https://example.invalid/hf"))

    assert embeddings._apply_hf_endpoint() == "https://example.invalid/hf"
    assert os.environ["HF_ENDPOINT"] == "https://example.invalid/hf"


def test_real_environment_variable_wins_over_config(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://env-wins.invalid")
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings("https://config.invalid"))

    assert embeddings._apply_hf_endpoint() == "https://env-wins.invalid"


def test_empty_setting_falls_back_to_the_builtin_mirror(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings(""))

    assert embeddings._apply_hf_endpoint() == embeddings.DEFAULT_HF_ENDPOINT


def test_settings_exposes_the_field():
    """字段真的存在，才谈得上从 .env 读进来。"""
    assert "hf_endpoint" in Settings.model_fields
