"""合同审查编排：分类 → 拆分 → 逐条判定 → 汇总。

编排是确定的（`for` 循环，不是图），决策只在判定节点里发生。这样做的理由见
`docs/adr/001-workflow-over-graph.md`。

**逐条降级**
单条判定失败不拖垮整份报告：失败记进 `failures`，整份标记 `partial`。只有分类、
拆分这类整份级别的前置失败才会让报告变成 `failed`。

**断点续跑**
`review_id` 由合同文本的 sha256 派生，同一份合同再次审查会命中同一个运行目录。
每条结果单独落盘（原子替换），`state.json` 只存索引；续跑时按 `clause_no + text_hash`
跳过已完成条款。`contract_hash` 不一致则整份重跑，避免把旧合同的结论套到新合同上。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .classify import ClassifyResult, classify
from .clauses import Clause, split_clauses
from .config import Settings, get_settings
from .judge import RULES_VERSION, JudgeResult, judge_clause
from .llm import UsageMeter, estimate_cost, stream_chat
from .prompts import build_summary_messages

DEFAULT_RUN_DIR = Path("data/runs")
MAX_CONTRACTS_CHARS = 50_000
MAX_CLAUSES = 80


@dataclass(frozen=True)
class ReviewEvent:
    kind: str  # stage / clause / report
    payload: dict[str, Any]


class RunStore(Protocol):
    """运行状态的持久化接口；测试可注入内存实现，避免依赖文件系统。"""

    def load(self, contract_hash: str) -> dict[str, Any] | None: ...

    def save(self, state: dict[str, Any]) -> None: ...

    def write_clause(self, key: str, payload: dict[str, Any]) -> str: ...

    def read_clause(self, filename: str) -> dict[str, Any] | None: ...


class FileRunStore:
    """`data/runs/<review_id>/` 下的文件实现。写入用临时文件 + 原子替换。"""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.state_path = directory / "state.json"

    def _atomic_write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)

    def load(self, contract_hash: str) -> dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if state.get("contract_hash") != contract_hash:
            return None
        return state

    def save(self, state: dict[str, Any]) -> None:
        self._atomic_write(
            self.state_path, json.dumps(state, ensure_ascii=False, indent=2)
        )

    def write_clause(self, key: str, payload: dict[str, Any]) -> str:
        filename = f"clause-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}.json"
        self._atomic_write(
            self.directory / filename, json.dumps(payload, ensure_ascii=False, indent=2)
        )
        return filename

    def read_clause(self, filename: str) -> dict[str, Any] | None:
        path = self.directory / filename
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None


def contract_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def review_id_for(text: str) -> str:
    """同一份文本得到同一个 id，续跑才能找到上次的目录。"""
    return contract_digest(text)[:12]


def clause_key(clause: Clause) -> str:
    """编号可能重复（附件、补充协议），所以文本哈希一起进 key。"""
    text_hash = hashlib.sha1(clause.text.encode("utf-8")).hexdigest()[:8]
    return f"{clause.clause_no}|{text_hash}"


def _clause_payload(clause: Clause, result: JudgeResult) -> dict[str, Any]:
    payload = asdict(result)
    payload["text"] = clause.text
    payload["rules_version"] = RULES_VERSION
    return payload


def _same_split(stored: list[dict[str, Any]], current: list[Clause]) -> bool:
    """断点里存的拆分是否与当前口径一致（编号与正文都相同）。"""
    if len(stored) != len(current):
        return False
    return all(
        item.get("clause_no") == clause.clause_no and item.get("text") == clause.text
        for item, clause in zip(stored, current, strict=True)
    )


@dataclass
class ReviewReport:
    review_id: str
    contract_hash: str
    contract_type: str
    classify_reason: str
    status: str
    summary: dict[str, Any]
    clauses: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    usage: dict[str, Any]
    unreviewed: int = 0  # 超出单份上限、没有送审的条款数

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summary_counts(
    results: list[dict[str, Any]],
) -> tuple[dict[str, int], int, int, str]:
    """确定性统计与兜底摘要。

    汇总只吃结构化结果，不重读合同原文；LLM 不可用时用它兜底，
    报告里永远有一句可读的结论。
    """
    counts = {"high": 0, "medium": 0, "low": 0, "none": 0}
    insufficient = 0
    failed = 0
    for item in results:
        if item["status"] == "failed":
            failed += 1
        elif item["status"] == "insufficient_evidence":
            insufficient += 1
        elif item.get("risk_level") in counts:
            counts[item["risk_level"]] += 1

    fallback = (
        f"共 {len(results)} 条：高风险 {counts['high']}、中风险 {counts['medium']}、"
        f"低风险 {counts['low']}、无风险 {counts['none']}；"
        f"证据不足 {insufficient} 条，判定失败 {failed} 条。"
    )
    return counts, insufficient, failed, fallback


async def review_events(
    contract_text: str,
    *,
    settings: Settings | None = None,
    contract_type: str = "auto",
    store_factory: Callable[[str], RunStore] | None = None,
    resume: bool = True,
    max_clauses: int = MAX_CLAUSES,
) -> AsyncIterator[ReviewEvent]:
    """逐阶段产出事件，最后一条是 `report`。异常照常抛出，由调用方转成错误事件。"""
    settings = settings or get_settings()
    # 一次审查内的用量：分类 + 每条判定（可能多步）+ 汇总，都记在同一个表上
    meter = UsageMeter()
    text = contract_text.strip()
    if not text:
        raise ValueError("合同文本不能为空")
    if len(text) > MAX_CONTRACTS_CHARS:
        raise ValueError(f"合同文本超过 {MAX_CONTRACTS_CHARS} 字上限")

    started = time.perf_counter()
    digest = contract_digest(text)
    review_id = review_id_for(text)
    store = (store_factory or (lambda rid: FileRunStore(DEFAULT_RUN_DIR / rid)))(review_id)
    state = store.load(digest) if resume else None
    resumed = state is not None

    # 1. 合同类型
    yield ReviewEvent("stage", {"name": "classify", "detail": "识别合同类型"})
    if contract_type in ("internal", "external"):
        classified = ClassifyResult(
            contract_type=contract_type,
            model_type=None,
            confidence=None,
            reason="调用方指定",
            rule_type=None,
            rule_hits=(),
            fallback=False,
        )
    else:
        classified = await classify(text, settings, meter=meter)
    yield ReviewEvent(
        "stage",
        {
            "name": "classify",
            "detail": f"{classified.contract_type}（{classified.reason}）",
            "contract_type": classified.contract_type,
            "fallback": classified.fallback,
        },
    )

    # 2. 条款拆分
    yield ReviewEvent("stage", {"name": "split", "detail": "拆分条款"})
    # 拆分永远以合同正文为准，不信任断点里存的条款列表：
    # 旧版本可能存的是截断后的子集，或缺少前言/长行切分的旧口径。
    # 拆分是纯本地计算（毫秒级），重算比"猜断点是否可信"便宜。
    split = split_clauses(text)
    all_clauses: list[Clause] = list(split.clauses)
    method = split.method
    # 截断只影响本轮送审范围，不影响持久化的拆分结果：否则续跑时会把
    # "80 条"当成全貌，漏掉的条款再也算不回来
    truncated = max(0, len(all_clauses) - max_clauses)
    clauses = all_clauses[:max_clauses]
    detail = f"{len(clauses)} 条（{method}）"
    if truncated:
        detail += f"；另有 {truncated} 条超出单份 {max_clauses} 条上限，未送审"
    yield ReviewEvent(
        "stage",
        {
            "name": "split",
            "detail": detail,
            "clauses": len(clauses),
            "unreviewed": truncated,
        },
    )

    if state is None:
        state = {
            "contract_hash": digest,
            "review_id": review_id,
            "contract_type": classified.contract_type,
            "split_method": method,
            "clauses": [asdict(clause) for clause in all_clauses],
            "index": {},
        }
    elif not _same_split(state.get("clauses") or [], all_clauses):
        # 断点里的拆分与当前口径不一致（旧版本截断过、或缺少前言）：换成当前拆分。
        # 索引保留——条款 key 由编号+正文 hash 组成，正文没变的条款仍能命中缓存。
        state["clauses"] = [asdict(clause) for clause in all_clauses]
        state["split_method"] = method
        store.save(state)

    # 3. 逐条判定
    payloads: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total = len(clauses)
    budget = settings.review_max_llm_calls
    # 续跑只复用「同一合同类型下、同一判定规则版本、上次真正判定成功」的结论：
    # 失败条款要重判；切换审查类型会让之前的域过滤失效，整份重判。
    cached_type = (state or {}).get("contract_type")
    type_changed = bool(cached_type and cached_type != classified.contract_type)
    if type_changed:
        # 只改类型不清索引的话，中断后续跑会把「对外」的旧结论当成本类型结果复用
        state["contract_type"] = classified.contract_type
        state["index"] = {}
        store.save(state)
    for index, clause in enumerate(clauses, 1):
        key = clause_key(clause)
        cached_name = state["index"].get(key)
        cached = store.read_clause(cached_name) if cached_name else None
        reusable = (
            cached is not None
            and not type_changed
            and cached.get("status") != "failed"
            and cached.get("rules_version") == RULES_VERSION
        )

        if reusable:
            payload = cached
        elif meter.calls >= budget:
            # 预算花完了：这条不判，也**不写进断点**——它不是结论，重跑时应当重判
            payload = _clause_payload(
                clause,
                JudgeResult(
                    clause_no=clause.clause_no,
                    status="failed",
                    failure_reason=f"超出本次审查的模型调用预算（{budget} 次），未判定",
                ),
            )
        else:
            result = await judge_clause(
                clause,
                contract_type=classified.contract_type,
                settings=settings,
                meter=meter,
            )
            payload = _clause_payload(clause, result)
            state["index"][key] = store.write_clause(key, payload)
            store.save(state)

        payloads.append(payload)
        if payload["status"] == "failed":
            failures.append({"clause_no": payload["clause_no"], "reason": payload.get("failure_reason")})

        # 判完一条就把这一条的内容发出去：界面据此边判边显示，
        # 不必等整份报告。text / rules_version 不进事件——界面用不到原文，
        # 它们仍由最终报告携带。
        yield ReviewEvent(
            "clause",
            {
                "index": index,
                "total": total,
                "clause_no": clause.clause_no,
                "status": payload["status"],
                "risk_level": payload.get("risk_level"),
                "cached": reusable,
                "basis": payload.get("basis") or [],
                "reasoning": payload.get("reasoning") or "",
                "suggestion": payload.get("suggestion") or "",
                "failure_reason": payload.get("failure_reason") or "",
            },
        )

    # 4. 汇总：边生成边发。整份报告的结论往往只有一两句，但让它一个字一个字
    #    浮现，比盯着一句"汇总报告"干等更能说明还在干活。
    yield ReviewEvent("stage", {"name": "summarize", "detail": "汇总报告"})
    counts, insufficient, failed_count, fallback_text = _summary_counts(payloads)
    pieces: list[str] = []
    try:
        async for delta in stream_chat(
            settings,
            build_summary_messages(payloads),
            temperature=0.0,
            on_usage=meter.add,
        ):
            pieces.append(delta)
            yield ReviewEvent("summary_delta", {"delta": delta})
    except Exception:
        pieces = []  # 半截的结论不如不显示，直接换兜底

    text = "".join(pieces).strip()
    if not text:
        # 汇总失败或返回空：退回确定性摘要，并把它当作一次 delta 发出去，
        # 界面上的"整体结论"不会停在空白
        text = fallback_text
        yield ReviewEvent("summary_delta", {"delta": fallback_text, "fallback": True})
    summary = {
        "text": text,
        "counts": counts,
        "insufficient": insufficient,
        "failed": failed_count,
    }

    status = "ok" if not failures and not truncated else "partial"
    report = ReviewReport(
        review_id=review_id,
        contract_hash=digest,
        contract_type=classified.contract_type,
        classify_reason=classified.reason,
        status=status,
        summary=summary,
        clauses=payloads,
        failures=failures,
        usage={
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "clauses": total,
            "resumed": resumed,
            "unreviewed": truncated,
            "llm": {
                **meter.as_dict(),
                "estimated_cost": estimate_cost(
                    meter.prompt_tokens, meter.completion_tokens, settings
                ),
            },
        },
        unreviewed=truncated,
    )
    yield ReviewEvent("report", {"report": report.to_dict()})


async def review(contract_text: str, **kwargs: Any) -> ReviewReport:
    """不带事件的版本：跑完返回报告。"""
    report: dict[str, Any] | None = None
    async for event in review_events(contract_text, **kwargs):
        if event.kind == "report":
            report = event.payload["report"]
    if report is None:
        raise RuntimeError("审查未产出报告")
    return ReviewReport(**report)
