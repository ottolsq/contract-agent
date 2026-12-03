"""多轮追问：基于已完成的审查结果回答后续问题。

关键约束（W4 设计 5.9）：**只传结构化审查结果，不传原始合同**。

理由有两条：
1. 合同正文是长文本，多轮里反复传等于重复付费，且容易把上下文挤爆
2. 追问只需要"哪一条、什么风险、依据哪一条法条、当时的理由"——这些已经在了

因此 `build_followup_messages` 刻意**不读取**报告里的 `text` 字段（条款原文），
只取编号、状态、风险等级、法条依据与理由。测试里有一条断言守这个边界。
"""

from __future__ import annotations

from typing import Any

from .config import Settings, get_settings
from .llm import complete

MAX_CLAUSES_IN_PROMPT = 40
MAX_HISTORY_TURNS = 6          # 最多回带 6 条历史消息（3 轮问答）
MAX_HISTORY_CHARS = 500        # 单条历史上限，防止上下文被旧回答挤爆

FOLLOWUP_SYSTEM_PROMPT = """你是科技公司法务的合同审查助手，正在回答关于一份**已经审完**的合同的追问。

【你掌握的】
只有结构化的审查结果：条款编号、风险等级、引用的法条、当时的判定理由和修改建议。你**看不到合同原文**。

【回答规则】
1. 只依据给出的审查结果回答，不要编造原文内容或新法条。
2. 被问到某条款的细节时，引用该条款的编号、风险等级和依据法条。
3. 审查结果里没有的信息，直接说"审查结果里没有这一项"，并说明需要回去查合同原文。
4. 回答控制在 200 字以内，先给结论再给依据。"""


def _format_clause(index: int, item: dict[str, Any]) -> str:
    basis = "、".join(
        f"《{entry['law']}》第{entry['article_no']}条" for entry in item.get("basis") or []
    ) or "无法条依据"
    status = item.get("status")
    risk = item.get("risk_level") or "—"
    reason = (item.get("reasoning") or "").strip().replace("\n", " ")[:160]
    suggestion = (item.get("suggestion") or "").strip().replace("\n", " ")[:120]
    lines = [f"{index}. {item['clause_no']}｜{status}｜风险 {risk}｜依据 {basis}"]
    if reason:
        lines.append(f"   理由：{reason}")
    if suggestion:
        lines.append(f"   建议：{suggestion}")
    return "\n".join(lines)


def build_followup_messages(
    report: dict[str, Any],
    question: str,
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """把审查结果压成提示词。故意不含条款原文——见模块说明。"""
    clauses = report.get("clauses") or []
    shown = clauses[:MAX_CLAUSES_IN_PROMPT]
    body = "\n".join(_format_clause(index, item) for index, item in enumerate(shown, 1))
    if len(clauses) > len(shown):
        body += f"\n（其余 {len(clauses) - len(shown)} 条未列出）"

    summary = (report.get("summary") or {}).get("text", "")
    counts = (report.get("summary") or {}).get("counts", {})
    failures = report.get("failures") or []

    context = [
        f"【审查概况】共 {len(clauses)} 条，"
        f"高风险 {counts.get('high', 0)}、中风险 {counts.get('medium', 0)}、"
        f"低风险 {counts.get('low', 0)}、无风险 {counts.get('none', 0)}",
    ]
    if summary:
        context.append(f"【整体结论】{summary}")
    if failures:
        names = "、".join(item["clause_no"] for item in failures)
        context.append(f"【判定失败（需人工复核）】{names}")
    context.append(f"【逐条结果】\n{body}")

    messages = [
        {"role": "system", "content": FOLLOWUP_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(context)},
    ]
    # 带上之前几轮问答：追问常引用上一轮结论（"你刚才说的那一点"），
    # 只给当前问题会让模型接不上。历史只保留 user/assistant，条数与长度都设上限。
    for item in (history or [])[-MAX_HISTORY_TURNS:]:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})
    messages.append({"role": "user", "content": f"【追问】{question.strip()}"})
    return messages


async def answer_followup(
    question: str,
    report: dict[str, Any],
    settings: Settings | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """返回回答文本。模型故障时抛异常，由调用方转成错误响应。"""
    question = question.strip()
    if not question:
        raise ValueError("追问不能为空")
    if not report.get("clauses"):
        raise ValueError("审查结果为空，无法回答追问")

    settings = settings or get_settings()
    return await complete(
        settings,
        build_followup_messages(report, question, history),
        temperature=0.2,
    )
