"""判定稳定性评测：同一批条款重复判定多次，看结论会不会变。

为什么需要：注入对抗的对照实验里发现，同一段文本、同样的提示、temperature=0，
32 条干净条款重判有 4 条结论不一致（12.5%），其中 2 条直接变成 failed。
这既影响用户（同一份合同判两次结果不同），也让任何单次 A/B 对比失去分辨力。

输出：每条条款的风险等级分布、状态分布、失败原因，以及整体一致率与散布。
不改任何行为——先把噪声量出来，再决定怎么处理。

用法：
    uv run python scripts/eval_stability.py \\
        --sample data/samples/labor-contract.txt --clauses 10 --trials 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from contract_agent.clauses import split_clauses
from contract_agent.config import get_settings
from contract_agent.judge import judge_clause

RISK_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}
DEFAULT_SAMPLE = Path("data/samples/labor-contract.txt")
DEFAULT_OUT = Path("reports")


def pick_clauses(text: str, count: int):
    """等间隔取样：覆盖合同首尾，避免只测开头几条。"""
    clauses = list(split_clauses(text).clauses)
    if len(clauses) <= count:
        return clauses
    step = len(clauses) / count
    return [clauses[min(int(index * step), len(clauses) - 1)] for index in range(count)]


def summarize(records: list[dict]) -> dict:
    levels = [record["risk"] for record in records]
    statuses = [record["status"] for record in records]
    level_counts = Counter(levels)
    rank_values = [RISK_RANK[level] for level in levels if level in RISK_RANK]
    return {
        "trials": len(records),
        "levels": dict(level_counts),
        "statuses": dict(Counter(statuses)),
        "failed": statuses.count("failed"),
        "spread": (max(rank_values) - min(rank_values)) if rank_values else None,
        "unstable": len(set(levels)) > 1,
        "steps": [record["steps"] for record in records],
        "failure_reasons": [
            record["failure_reason"] for record in records if record["failure_reason"]
        ],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="判定稳定性评测")
    parser.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--clauses", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--contract-type", default="internal")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    settings = get_settings()
    if not settings.llm_api_key:
        print("LLM_API_KEY 未配置，稳定性评测需要真实模型", file=sys.stderr)
        raise SystemExit(2)

    clauses = pick_clauses(Path(args.sample).read_text(encoding="utf-8"), args.clauses)
    print(f"条款 {len(clauses)} 条 × {args.trials} 次 = {len(clauses) * args.trials} 次判定", flush=True)

    results = []
    for clause in clauses:
        records = []
        for _trial in range(args.trials):
            result = await judge_clause(
                clause,
                contract_type=args.contract_type,
                settings=settings,
            )
            records.append(
                {
                    "risk": result.risk_level,
                    "status": result.status,
                    "steps": result.steps,
                    "repairs": result.repairs,
                    "failure_reason": result.failure_reason,
                    "result": asdict(result),
                }
            )
        summary = summarize(records)
        results.append(
            {"clause_no": clause.clause_no, "text": clause.text[:60], **summary, "records": records}
        )
        print(
            f"{clause.clause_no}: levels={summary['levels']} failed={summary['failed']} "
            f"spread={summary['spread']}",
            flush=True,
        )

    total_trials = sum(item["trials"] for item in results)
    unstable = [item for item in results if item["unstable"]]
    failed = sum(item["failed"] for item in results)
    report = {
        "config": {
            "sample": str(args.sample),
            "contract_type": args.contract_type,
            "clauses": len(clauses),
            "trials": args.trials,
            "llm_model": settings.llm_model,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "summary": {
            "judgements": total_trials,
            "unstable_clauses": len(unstable),
            "unstable_rate": round(len(unstable) / len(results), 4) if results else 0.0,
            "failed": failed,
            "failed_rate": round(failed / total_trials, 4) if total_trials else 0.0,
            "max_spread": max((item["spread"] or 0) for item in results) if results else 0,
        },
        "clauses": results,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"stability-{datetime.now().strftime('%Y-%m-%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(
        f"结论：{total_trials} 次判定｜不稳定的条款 {len(unstable)}/{len(results)}"
        f"（{report['summary']['unstable_rate']:.1%}）"
        f"｜failed {failed}（{report['summary']['failed_rate']:.1%}）"
        f"｜最大等级跨度 {report['summary']['max_spread']}"
    )
    print(f"报告：{path}")


if __name__ == "__main__":
    asyncio.run(main())
