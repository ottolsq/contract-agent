"""与 FastAPI 服务通信的薄客户端，供 Streamlit 使用。

单独成一模块的理由：Streamlit 页面本身很难测，但"怎么发请求、怎么解析 SSE"
是纯逻辑，可以脱离界面测。`AppTest` 之外的测试都从这里来。
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from typing import Any

import httpx

from contract_agent.config import sanitize_no_proxy

# Streamlit 进程不调用 get_settings()，但 httpx 会直接读取 NO_PROXY；
# 导入客户端时先清理方括号 IPv6，避免健康检查/请求一进来就抛 InvalidURL。
sanitize_no_proxy()

DEFAULT_BASE_URL = os.environ.get("CONTRACT_AGENT_API", "http://127.0.0.1:8000")
REVIEW_TIMEOUT = 900.0
FOLLOWUP_TIMEOUT = 120.0
DONE = "[DONE]"
HISTORY_TURNS = 6  # 只回带最近 6 条消息（3 轮问答），与服务端上限一致

# 追问只发送结构化字段，条款原文（text）留在本地，不随请求重传。
FOLLOWUP_CLAUSE_KEYS = (
    "clause_no",
    "status",
    "risk_level",
    "basis",
    "reasoning",
    "suggestion",
    "failure_reason",
)


def followup_report(report: dict[str, Any]) -> dict[str, Any]:
    """裁掉条款原文，只保留追问需要的结构化结果。"""
    return {
        "contract_type": report.get("contract_type"),
        "summary": report.get("summary") or {},
        "failures": report.get("failures") or [],
        "clauses": [
            {key: clause.get(key) for key in FOLLOWUP_CLAUSE_KEYS}
            for clause in report.get("clauses") or []
        ],
    }


class ApiError(RuntimeError):
    """服务端返回错误或连接失败。界面据此展示可操作的提示。"""


def parse_event(line: str) -> dict[str, Any] | None:
    """把一行 SSE 解析成事件对象；`[DONE]` 与空行返回 None。"""
    if not line.startswith("data: "):
        return None
    payload = line[len("data: ") :].strip()
    if not payload or payload == DONE:
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def iter_events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        event = parse_event(line)
        if event is not None:
            yield event


def stream_review(
    contract_text: str,
    contract_type: str = "auto",
    *,
    base_url: str = DEFAULT_BASE_URL,
    client: httpx.Client | None = None,
) -> Iterator[dict[str, Any]]:
    """逐事件产出 stage / clause / report。错误统一抛 ApiError。"""
    owns_client = client is None
    client = client or httpx.Client(timeout=REVIEW_TIMEOUT)
    try:
        with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/api/review/stream",
            json={"contract_text": contract_text, "contract_type": contract_type},
        ) as response:
            if response.status_code == 422:
                raise ApiError("合同内容不合法：可能是空文本或超过 5 万字上限")
            if response.status_code == 503:
                raise ApiError("服务未配置模型 Key，请先在 .env 中填写 LLM_API_KEY")
            if response.status_code != 200:
                raise ApiError(f"服务返回 {response.status_code}")

            for line in response.iter_lines():
                for event in iter_events([line]):
                    if "error" in event:
                        raise ApiError(str(event["error"]))
                    yield event
    except httpx.HTTPError as exc:
        raise ApiError(f"连接审查服务失败：{type(exc).__name__}") from exc
    finally:
        if owns_client:
            client.close()


def ask_followup(
    question: str,
    report: dict[str, Any],
    *,
    history: list[dict[str, Any]] | None = None,
    base_url: str = DEFAULT_BASE_URL,
    client: httpx.Client | None = None,
) -> str:
    """基于已完成的审查结果追问，不重传合同原文。"""
    owns_client = client is None
    client = client or httpx.Client(timeout=FOLLOWUP_TIMEOUT)
    try:
        response = client.post(
            f"{base_url.rstrip('/')}/api/followup",
            json={
                "question": question,
                "report": followup_report(report),
                "history": (history or [])[-HISTORY_TURNS:],
            },
        )
        if response.status_code == 503:
            raise ApiError("服务未配置模型 Key")
        if response.status_code == 422:
            raise ApiError("追问或审查结果不合法")
        if response.status_code != 200:
            raise ApiError(f"服务返回 {response.status_code}")
        return str(response.json().get("answer", "")).strip()
    except httpx.HTTPError as exc:
        raise ApiError(f"连接服务失败：{type(exc).__name__}") from exc
    finally:
        if owns_client:
            client.close()


RETRIEVE_TIMEOUT = 60.0
TOP_K_MAX = 50


def retrieve_debug(
    query: str,
    *,
    contract_type: str = "all",
    top_k: int = 8,
    mode: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """调 /api/retrieve：一次检索的完整过程（融合分 + 向量 / 词面两路分量）。"""
    owns_client = client is None
    client = client or httpx.Client(timeout=RETRIEVE_TIMEOUT)
    payload: dict[str, Any] = {
        "query": query,
        "contract_type": contract_type,
        "top_k": top_k,
    }
    if mode:
        payload["mode"] = mode
    try:
        response = client.post(
            f"{base_url.rstrip('/')}/api/retrieve", json=payload
        )
        if response.status_code == 404:
            raise ApiError("服务没有 /api/retrieve 接口，请重启 uvicorn 使用最新代码")
        if response.status_code == 503:
            raise ApiError("知识库索引为空，请先运行 scripts/build_index.py --rebuild")
        if response.status_code == 422:
            detail = ""
            try:
                detail = response.json().get("detail")
            except Exception:  # noqa: BLE001 - 422 的 detail 可能是列表
                detail = ""
            raise ApiError(f"检索参数不合法：{detail or '请检查问题与法域'}")
        if response.status_code != 200:
            raise ApiError(f"服务返回 {response.status_code}")
        return dict(response.json())
    except httpx.HTTPError as exc:
        raise ApiError(f"连接检索服务失败：{type(exc).__name__}") from exc
    finally:
        if owns_client:
            client.close()


def health(base_url: str = DEFAULT_BASE_URL) -> bool:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/health", timeout=5.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False
