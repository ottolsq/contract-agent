"""引用支撑性（L2）复核：判断被引法条是否真的支持该条款的审查结论。

L1 只证明"条号存在于语料、摘录逐字对得上"；L2 问的是"这条法条支不支持这个结论"。
P2-4 一直是人工抽样，这个脚本先把它变成**可重复的记录**：只判定、不改行为。

样本默认取 data/runs 下已存的逐条判定结果（断点续跑会重复落盘，按条款正文去重）。

用法：
    uv run python scripts/eval_support.py [--runs data/runs] [--limit 60]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from contract_agent.config import get_settings
from contract_agent.llm import complete

DEFAULT_RUNS = Path("data/runs")
DEFAULT_OUT = Path("reports")

SYSTEM = """你是法条引用复核员。任务是判断：给出的法条是否**支持**该条款的审查结论。

判定口径：
- yes：条文直接规定了结论所依赖的规则（违法性、义务、后果等）
- partial：条文相关，但不足以支撑该结论（例如只规定义务，没规定违反后果；或只覆盖部分要件）
- no：条文与结论无关，或内容与结论相反

只输出一个 JSON 对象，不要解释文字：
{"verdicts":[{"index":1,"supports":"yes|partial|no","reason":"20 字以内"}],"overall":"yes|partial|no"}

overall 取最弱者：任一条 no 则为 no，否则任一条 partial 则为 partial，全 yes 才是 yes。
"""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def load_clauses(runs_dir: Path) -> list[dict]:
    """收集已存的逐条结果；同一段条款正文只保留一份（续跑会重复写盘）。"""
    seen: dict[str, dict] = {}
    for path in sorted(runs_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or not payload.get("basis"):
            continue
        text = str(payload.get("text") or "").strip()
        if not text:
            continue
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        if digest in seen:
            continue
        seen[digest] = {
            "key": digest,
            "clause_no": payload.get("clause_no"),
            "text": text,
            "risk_level": payload.get("risk_level"),
            "status": payload.get("status"),
            "reasoning": str(payload.get("reasoning") or ""),
            "basis": payload.get("basis") or [],
        }
    return list(seen.values())


def build_support_messages(item: dict) -> list[dict[str, str]]:
    basis_lines = []
    for index, entry in enumerate(item["basis"], 1):
        basis_lines.append(
            f'{index}. 《{entry.get("law")}》第{entry.get("article_no")}条：'
            f'{str(entry.get("quote") or "").strip()}'
        )
    user = (
        f"【待审条款】\n{item['text']}\n\n"
        f"【审查结论】风险等级 {item.get('risk_level')}；理由：{item['reasoning']}\n\n"
        f"【引用法条】\n" + "\n".join(basis_lines)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(raw: str, count: int) -> tuple[list[dict] | None, str]:
    """解析模型输出；拿不到完整结构就返回失败原因，由调用方计入 unparsed。"""
    match = _JSON.search(raw or "")
    if match is None:
        return None, "没有 JSON"
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "JSON 解析失败"
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, list) or len(verdicts) != count:
        return None, f"verdicts 数量不符（期望 {count}）"
    # 编号必须恰好覆盖 1..count：否则模型重复判第一条、漏判第二条时，
    # "逐条引用"的统计会静默把同一条引用数两遍（2026-12-08 审查）
    indices = []
    for item in verdicts:
        if not isinstance(item, dict):
            return None, "verdicts 元素不是对象"
        index = item.get("index")
        # type is int：bool 会被 isinstance(int) 放过（True == 1），必须显式排除
        if type(index) is not int:
            return None, f"引用编号必须是整数：{index!r}"
        indices.append(index)
    if sorted(indices) != list(range(1, count + 1)):
        return None, f"引用编号不是 1..{count} 的一一对应：{indices}"
    cleaned = []
    for item in sorted(verdicts, key=lambda pair: pair["index"]):
        supports = str(item.get("supports") or "").strip().lower()
        if supports not in {"yes", "partial", "no"}:
            return None, f"supports 取值非法：{supports!r}"
        cleaned.append(
            {
                "index": item["index"],
                "supports": supports,
                "reason": str(item.get("reason") or "")[:60],
            }
        )
    return cleaned, ""


def overall_of(verdicts: list[dict]) -> str:
    values = {item["supports"] for item in verdicts}
    if "no" in values:
        return "no"
    if "partial" in values:
        return "partial"
    return "yes"


def summarize(results: list[dict]) -> dict:
    counted = [item for item in results if item["verdicts"]]
    buckets = {"yes": 0, "partial": 0, "no": 0}
    for item in counted:
        buckets[item["overall"]] += 1
    total = len(results)
    return {
        "clauses": total,
        "judged": len(counted),
        "unparsed": total - len(counted),
        "yes": buckets["yes"],
        "partial": buckets["partial"],
        "no": buckets["no"],
        "support_rate": round(buckets["yes"] / total, 4) if total else 0.0,
        "weak_rate": round((buckets["partial"] + buckets["no"]) / total, 4) if total else 0.0,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="引用支撑性（L2）复核")
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=0, help="最多复核多少条（0 = 全部）")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.llm_api_key:
        print("LLM_API_KEY 未配置，L2 复核需要真实模型", file=sys.stderr)
        raise SystemExit(2)

    clauses = load_clauses(Path(args.runs))
    if args.limit:
        clauses = clauses[: args.limit]
    print(f"待复核 {len(clauses)} 条（去重后）", flush=True)

    results = []
    for index, item in enumerate(clauses, 1):
        verdicts, error = None, ""
        # 这个模型带推理：预算给小了会把推理写满、正文为空。引用越多输出越长，
        # 所以失败时升预算重试一次（首轮 400 时 45/69 解析失败，正是这个原因）。
        for attempt, budget in enumerate((1600, 3200), 1):
            try:
                raw = await complete(
                    settings,
                    build_support_messages(item),
                    temperature=0.0,
                    max_tokens=budget,
                )
                verdicts, error = parse_verdict(raw, len(item["basis"]))
            except Exception as exc:  # noqa: BLE001 - 单条失败不影响整批
                error = f"调用失败：{type(exc).__name__}"
            if verdicts is not None:
                if attempt > 1:
                    error = ""
                break
        record = {
            "key": item["key"],
            "clause_no": item["clause_no"],
            "risk_level": item["risk_level"],
            "text": item["text"][:80],
            "basis_count": len(item["basis"]),
            "verdicts": verdicts,
            "overall": overall_of(verdicts) if verdicts else None,
            "error": error,
        }
        results.append(record)
        label = record["overall"] or f"UNPARSED({error})"
        print(f"[{index}/{len(clauses)}] {item['clause_no']}: {label}", flush=True)

    summary = summarize(results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"support-{datetime.now().strftime('%Y-%m-%d-%H%M%S')}.json"
    path.write_text(
        json.dumps(
            {"config": {"runs": args.runs, "limit": args.limit}, "summary": summary, "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        f"复核 {summary['clauses']} 条：全支持 {summary['yes']}"
        f"｜部分 {summary['partial']}｜不支持 {summary['no']}"
        f"｜无法判定 {summary['unparsed']}"
        f"（支持率 {summary['support_rate']:.1%}，可疑率 {summary['weak_rate']:.1%}）"
    )
    print(f"报告：{path}")


if __name__ == "__main__":
    asyncio.run(main())
