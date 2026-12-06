"""条款风险判定：有界的"模型决定下一步"循环，外加四道护栏。

这是 W4 里唯一的 Agent 节点——编排是确定的，决策交给模型：查不查、查什么、
够不够下结论。但自由度被 `MAX_STEPS` 和四道护栏围住。

**为什么用文本协议而不是 function calling**
本项目要兼容多家 OpenAI 协议实现，各家把工具调用的字段、并行调用、错误回传做得
不一致。文本 JSON 协议（`{"action": "tool"}` / `{"action": "final"}`）在所有实现上
行为一致，出问题时整段历史可以直接打印出来看。代价是模型可能输出格式错误的 JSON，
用"连续两次解析失败即中止"兜住。

**DoD 写在输出契约里，不是事后检查**
引用为空却给出风险等级 = 失败；引用了本轮工具没返回过的条号 = 失败。这两条挡的是
最常见的两种编造：无据下结论、凭记忆写条号。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import tools
from .clauses import Clause
from .config import Settings, get_settings
from .llm import CircuitOpenError, UsageMeter, complete
from .prompts import build_judge_messages
from .retriever import domains_for

MAX_STEPS = 6
DEADLINE_SECONDS = 120.0
RISK_LEVELS = ("high", "medium", "low", "none")
STATUSES = ("ok", "insufficient_evidence")

# 判定规则版本：白名单、摘录校验、DoD 等规则变化时递增。
# 断点续跑只复用同版本的结果，否则升级后旧缓存会绕过新校验。
RULES_VERSION = 2
TOOLS = ("search_law", "get_article")

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class Decision:
    action: str  # tool / final
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Basis:
    law: str
    article_no: int
    quote: str


@dataclass
class JudgeResult:
    clause_no: str
    status: str  # ok / insufficient_evidence / failed
    risk_level: str | None = None
    basis: tuple[Basis, ...] = ()
    reasoning: str = ""
    suggestion: str = ""
    failure_reason: str | None = None
    steps: int = 0
    elapsed_ms: int = 0
    trace: tuple[dict[str, Any], ...] = ()
    status_derived: bool = False  # status 缺失、由 basis 推导得出
    repairs: int = 0  # 触发过几轮"输出不合规→重新输出"的修正

    @property
    def ok(self) -> bool:
        return self.status in STATUSES


def parse_decision(raw: str) -> tuple[Decision | None, str]:
    """从模型输出里抠出一步决策；失败返回原因，交给调用方决定是否重试。"""
    match = _JSON_RE.search(raw)
    if match is None:
        return None, "输出里没有 JSON 对象"
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "JSON 解析失败"
    if not isinstance(data, dict):
        return None, "顶层不是对象"

    action = str(data.get("action") or "").strip()
    if action == "tool":
        tool = str(data.get("tool") or "").strip()
        if tool not in TOOLS:
            return None, f"未知工具 {tool!r}，可用：{', '.join(TOOLS)}"
        args = data.get("args") or {}
        if not isinstance(args, dict):
            return None, "args 必须是对象"
        return Decision(action="tool", tool=tool, args=args), ""

    if action == "final":
        result = data.get("result")
        if not isinstance(result, dict):
            return None, "final 缺少 result 对象"
        return Decision(action="final", result=result), ""

    return None, f"action 必须是 tool 或 final，收到 {action!r}"


def _canonical(tool: str, args: dict[str, Any]) -> str:
    return tool + "|" + json.dumps(args, ensure_ascii=False, sort_keys=True)


def _dispatch(
    tool: str, args: dict[str, Any], contract_type: str, settings: Settings
) -> dict[str, Any]:
    if tool == "search_law":
        return tools.search_law(args, contract_type=contract_type, settings=settings)
    return tools.get_article(args, settings=settings)


def _collect(
    result: dict[str, Any],
    seen: set[tuple[str, int]],
    texts: dict[tuple[str, int], str],
) -> None:
    """把本轮工具真实返回过的法条记下来，作为引用白名单；同时留下原文供摘录校验。"""
    if result.get("ok") and "results" in result:
        for item in result["results"]:
            key = (item["law"], int(item["article_no"]))
            seen.add(key)
            texts[key] = str(item.get("text") or "")
    if result.get("ok") and "article" in result:
        article = result["article"]
        key = (article["law"], int(article["article_no"]))
        seen.add(key)
        texts[key] = str(article.get("text") or "")


def _normalize_text(value: str) -> str:
    """去掉所有空白再比较，避免换行、空格导致"明明摘录自原文"被误判。"""
    return "".join(value.split())


def _quote_matches(quote: str, source: str) -> bool:
    """摘录必须能在法条原文里找到。

    允许模型用 `……` 省略中间部分：按省略号切开后，每一段都要在原文中出现。
    空摘录不算错（模型可以不摘），但只要写了，就必须真是原文。
    """
    quote = _normalize_text(quote)
    source = _normalize_text(source)
    if not quote:
        return True
    if not source:
        return False
    parts = [part for part in re.split(r"…+|\.{3,}|。{3,}", quote) if part]
    return all(part in source for part in parts)


def _render(step: int, tool: str, args: dict[str, Any], result: dict[str, Any]) -> str:
    if not result.get("ok"):
        return (
            f"第 {step} 步 {tool}({json.dumps(args, ensure_ascii=False)}) 失败："
            f"{result.get('error')}；{result.get('hint', '')}"
        )
    if "results" in result:
        lines = [
            f"  {index}. 《{item['law']}》第{item['article_no']}条：{item['text'][:220]}"
            for index, item in enumerate(result["results"], 1)
        ]
        body = "\n".join(lines) if lines else "  （无结果）"
        return f"第 {step} 步 {tool}({json.dumps(args, ensure_ascii=False)}) 返回：\n{body}"
    article = result["article"]
    return (
        f"第 {step} 步 {tool}({json.dumps(args, ensure_ascii=False)}) 返回："
        f"《{article['law']}》第{article['article_no']}条：{article['text'][:220]}"
    )


def _failed(
    clause_no: str,
    reason: str,
    *,
    steps: int,
    elapsed_ms: int,
    trace: list[dict[str, Any]],
    repairs: int = 0,
) -> JudgeResult:
    return JudgeResult(
        clause_no=clause_no,
        status="failed",
        failure_reason=reason,
        steps=steps,
        elapsed_ms=elapsed_ms,
        trace=tuple(trace),
        repairs=repairs,
    )


def _resolve(
    clause_no: str,
    result: dict[str, Any],
    whitelist: set[tuple[str, int]],
    aliases: dict[str, str],
    texts: dict[tuple[str, int], str],
    *,
    steps: int,
    elapsed_ms: int,
    trace: list[dict[str, Any]],
) -> JudgeResult:
    raw_status = str(result.get("status") or "").strip()
    # 有值但不在枚举内 = 内容错误，判死；空值 = 漏填，后面按 basis 推导
    if raw_status and raw_status not in STATUSES:
        return _failed(
            clause_no,
            f"status 非法：{raw_status!r}",
            steps=steps,
            elapsed_ms=elapsed_ms,
            trace=trace,
        )
    status_derived = not raw_status

    raw_basis = result.get("basis_articles") or []
    if not isinstance(raw_basis, list):
        return _failed(
            clause_no, "basis_articles 必须是数组", steps=steps, elapsed_ms=elapsed_ms, trace=trace
        )

    basis: list[Basis] = []
    for item in raw_basis:
        if not isinstance(item, dict):
            return _failed(
                clause_no, "basis_articles 的元素必须是对象", steps=steps, elapsed_ms=elapsed_ms, trace=trace
            )
        law_raw = str(item.get("law") or "").strip()
        law = aliases.get(law_raw, law_raw)
        try:
            article_no = int(item.get("article_no"))
        except (TypeError, ValueError):
            return _failed(
                clause_no, f"条号不是整数：{item.get('article_no')!r}", steps=steps, elapsed_ms=elapsed_ms, trace=trace
            )
        basis.append(Basis(law=law, article_no=article_no, quote=str(item.get("quote") or "").strip()))

    if not basis:
        if raw_status == "ok":
            return _failed(
                clause_no,
                "没有引用却给出了结论（basis_articles 为空时 status 必须是 insufficient_evidence）",
                steps=steps,
                elapsed_ms=elapsed_ms,
                trace=trace,
            )
        return JudgeResult(
            clause_no=clause_no,
            status="insufficient_evidence",
            reasoning=str(result.get("reasoning") or "").strip(),
            suggestion=str(result.get("suggestion") or "").strip(),
            steps=steps,
            elapsed_ms=elapsed_ms,
            trace=tuple(trace),
            status_derived=status_derived,
        )

    fabricated = [f"{b.law}第{b.article_no}条" for b in basis if (b.law, b.article_no) not in whitelist]
    if fabricated:
        return _failed(
            clause_no,
            "引用了本轮工具未返回的法条：" + "、".join(fabricated),
            steps=steps,
            elapsed_ms=elapsed_ms,
            trace=trace,
        )

    # 白名单只证明"查过这条法条"，不证明摘录真出自原文：模型可能记住条号却自己编引文
    for item in basis:
        if not _quote_matches(item.quote, texts.get((item.law, item.article_no), "")):
            return _failed(
                clause_no,
                f"摘录不是《{item.law}》第{item.article_no}条的原文：{item.quote[:30]}",
                steps=steps,
                elapsed_ms=elapsed_ms,
                trace=trace,
            )

    risk = str(result.get("risk_level") or "").strip()
    if risk not in RISK_LEVELS:
        return _failed(
            clause_no, f"risk_level 非法：{risk!r}", steps=steps, elapsed_ms=elapsed_ms, trace=trace
        )

    return JudgeResult(
        clause_no=clause_no,
        status="insufficient_evidence" if raw_status == "insufficient_evidence" else "ok",
        risk_level=risk,
        basis=tuple(basis),
        reasoning=str(result.get("reasoning") or "").strip(),
        suggestion=str(result.get("suggestion") or "").strip(),
        steps=steps,
        elapsed_ms=elapsed_ms,
        trace=tuple(trace),
        status_derived=status_derived,
    )


def _finish(
    clause_no: str,
    result: dict[str, Any],
    whitelist: set[tuple[str, int]],
    aliases: dict[str, str],
    texts: dict[tuple[str, int], str],
    *,
    steps: int,
    elapsed_ms: int,
    trace: list[dict[str, Any]],
    repairs: int = 0,
) -> JudgeResult:
    """校验模型给出的 final，并把"修正过几轮"带进结果。

    校验失败全走 _resolve 里的 _failed，这里统一补 repairs，
    免得每条出口都写一遍、漏一条就永远统计到 0。
    """
    outcome = _resolve(
        clause_no,
        result,
        whitelist,
        aliases,
        texts,
        steps=steps,
        elapsed_ms=elapsed_ms,
        trace=trace,
    )
    outcome.repairs = repairs
    return outcome


async def judge_clause(
    clause: Clause,
    *,
    contract_type: str = "all",
    settings: Settings | None = None,
    max_steps: int = MAX_STEPS,
    deadline_seconds: float = DEADLINE_SECONDS,
    meter: UsageMeter | None = None,
) -> JudgeResult:
    """审一条条款。所有失败都返回 `status="failed"`，不抛异常——上层据此降级。"""
    settings = settings or get_settings()
    domains = domains_for(contract_type)
    aliases = tools.law_aliases(settings)

    history: list[str] = []
    whitelist: set[tuple[str, int]] = set()
    article_texts: dict[tuple[str, int], str] = {}
    trace: list[dict[str, Any]] = []
    started = time.perf_counter()

    last_action = ""
    repeat_warnings = 0
    argument_errors = 0
    parse_errors = 0
    repairs = 0

    def elapsed() -> int:
        return round((time.perf_counter() - started) * 1000)

    # 用 while 自己管步数：修正轮不计入工作步数（见下），for range 表达不了这件事。
    # 终止性：repairs 最多 1，所以最多只减一次 step，迭代次数上界是 max_steps + 1。
    step = 0
    while step < max_steps:
        step += 1
        if time.perf_counter() - started > deadline_seconds:
            return _failed(
                clause.clause_no,
                f"超时（{deadline_seconds:.0f}s）",
                steps=step - 1,
                elapsed_ms=elapsed(),
                trace=trace,
                repairs=repairs,
            )

        try:
            raw = await complete(
                settings,
                build_judge_messages(clause.text, contract_type, domains, history),
                temperature=0.0,
                on_usage=meter.add if meter else None,
            )
        except CircuitOpenError as exc:
            # 熔断时直接说出"暂停多少秒"，比抛个类名有用得多
            return _failed(clause.clause_no, str(exc), steps=step, elapsed_ms=elapsed(), trace=trace)
        except Exception as exc:
            return _failed(
                clause.clause_no, f"模型调用失败：{type(exc).__name__}", steps=step, elapsed_ms=elapsed(), trace=trace
            )

        decision, error = parse_decision(raw)
        if decision is None:
            parse_errors += 1
            history.append(f"第 {step} 步输出无法解析：{error}。只输出一个 JSON 对象。")
            if parse_errors >= 2:
                return _failed(
                    clause.clause_no, f"连续两次输出无法解析：{error}", steps=step, elapsed_ms=elapsed(), trace=trace
                )
            continue

        if decision.action == "final":
            outcome = _finish(
                clause.clause_no,
                decision.result,
                whitelist,
                aliases,
                article_texts,
                steps=step,
                elapsed_ms=elapsed(),
                trace=trace,
                repairs=repairs,
            )
            # 校验失败若还是模型能自己改的（缺字段、枚举值错、引用不在白名单），
            # 给一次修正机会再判死——否则一次格式失误就报废整条。
            #
            # 这一轮**不计工作步数**：以前要求 step < max_steps 才有修正机会，
            # 结果最需要修正的条款（恰好用满 6 步才给出 final 的那些）反而永远拿不到机会。
            # 实测劳动合同第二十三条就是 6 步用尽、因摘录不匹配判死。成本上界 +1 次调用。
            if outcome.status == "failed" and repairs < 1:
                repairs += 1
                step -= 1
                history.append(
                    f"第 {step} 步的最终结论未通过校验：{outcome.failure_reason}\n"
                    "修正要求：\n"
                    "- status 必填，只能是 ok 或 insufficient_evidence\n"
                    "- basis_articles 为空时 status 必须是 insufficient_evidence，且不要给 risk_level\n"
                    "- basis_articles 里的每一条都必须是本轮工具返回过的条文\n"
                    "- risk_level 只能是 high / medium / low / none\n"
                    "请直接重新输出 final。"
                )
                continue
            return outcome

        signature = _canonical(decision.tool, decision.args)
        if signature == last_action:
            repeat_warnings += 1
            history.append(
                f"第 {step} 步被拦下：{decision.tool} 的参数与上一步完全相同。"
                "换一个检索式，或直接用已有结果给结论。"
            )
            if repeat_warnings >= 2:
                return _failed(
                    clause.clause_no, "重复动作：同一工具与参数连续提交", steps=step, elapsed_ms=elapsed(), trace=trace
                )
            continue  # 不执行，本步只消耗一次机会
        last_action = signature

        result = _dispatch(decision.tool, decision.args, contract_type, settings)
        trace.append(
            {"step": step, "tool": decision.tool, "args": decision.args, "ok": bool(result.get("ok"))}
        )

        if result.get("ok"):
            _collect(result, whitelist, article_texts)
            argument_errors = 0
        elif result.get("error") == "invalid_arguments":
            argument_errors += 1
            if argument_errors >= 2:
                return _failed(
                    clause.clause_no, "连续两次参数错误", steps=step, elapsed_ms=elapsed(), trace=trace
                )

        history.append(_render(step, decision.tool, decision.args, result))

    return _failed(
        clause.clause_no,
        f"步数用尽（{max_steps} 步）",
        steps=step,
        elapsed_ms=elapsed(),
        trace=trace,
        repairs=repairs,
    )
