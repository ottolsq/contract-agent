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

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contract_agent import config, embeddings  # noqa: E402
from contract_agent.config import Settings  # noqa: E402


def _settings(endpoint: str = "", hf_home: str = "") -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="test-key",
        hf_endpoint=endpoint,
        hf_home=hf_home,
    )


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
    assert "hf_home" in Settings.model_fields


def test_configured_hf_home_is_applied(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings(hf_home="temp/test-hf"))

    assert embeddings._apply_hf_home() == "temp/test-hf"
    assert os.environ["HF_HOME"] == "temp/test-hf"


def test_real_hf_home_environment_variable_wins(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/env-wins/hf")
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings(hf_home="config-hf"))

    assert embeddings._apply_hf_home() == "/env-wins/hf"


def test_unwritable_home_cache_falls_back_to_project_temp(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings(hf_home=""))
    monkeypatch.setattr(embeddings, "_default_hf_home_usable", lambda: False)

    assert embeddings._apply_hf_home() == str(embeddings.FALLBACK_HF_HOME)
    assert os.environ["HF_HOME"] == str(embeddings.FALLBACK_HF_HOME)


def test_default_hf_home_respects_xdg_cache_home(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(embeddings, "get_settings", lambda: _settings(hf_home=""))

    assert embeddings._apply_hf_home() == str(tmp_path / "huggingface")
    assert (tmp_path / "huggingface").is_dir()


def test_bracketed_ipv6_in_no_proxy_is_normalized(monkeypatch):
    monkeypatch.setenv("NO_PROXY", " localhost , 127.0.0.1 ,::1,[::1], [fe80::1] ")

    config.sanitize_no_proxy()

    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1,::1,fe80::1"


def test_lowercase_no_proxy_is_normalized(monkeypatch):
    monkeypatch.setenv("no_proxy", " localhost , [::1] ")

    config.sanitize_no_proxy()

    assert os.environ["no_proxy"] == "localhost,::1"


def test_sanitized_no_proxy_lets_httpx_read_env(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost, [::1]")

    config.sanitize_no_proxy()

    client = httpx.Client()
    try:
        assert os.environ["NO_PROXY"] == "localhost,::1"
    finally:
        client.close()
