"""评测报告的读取、索引与聚合。纯数据层，不依赖 Streamlit。

为什么单独成模块：评测结果的可视化有两条路——页面直接读 JSON，或者先聚合成
"一次运行"再喂给页面。前一种会让筛选、对比、趋势的判据散落在页面里，
和后端 evaluation.py 的口径迟早对不上。这里把口径收拢成一处，
数据源仍是 reports/ 下的原始 JSON（不进数据库、不二次落盘）。

与后端一致的两条约束：
- 可比性判据复用 contract_agent.evaluation.CONFIG_KEYS，不另定义一套
- 排名分桶沿用报告里写好的 bucket，不重新计算（避免 rank_depth 口径漂移）
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:  # 与后端保持同一份配置键；装不上包时退化为本地副本，页面仍可用
    from contract_agent.evaluation import BUCKETS as _BUCKETS
    from contract_agent.evaluation import CONFIG_KEYS as _CONFIG_KEYS
except Exception:  # pragma: no cover - 只在包不可导入时触发
    _BUCKETS = ("1-3", "4-5", "6-10", "11-20", "未召回")
    _CONFIG_KEYS = (
        "dataset",
        "mode",
        "top_k",
        "rank_depth",
        "embedding_model",
        "llm_model",
        "retrieval_mode",
        "hybrid_bm25_weight",
    )

BUCKETS: tuple[str, ...] = tuple(_BUCKETS)
CONFIG_KEYS: tuple[str, ...] = tuple(_CONFIG_KEYS)

_NAME = re.compile(
    r"^(?P<stamp>\d{4}-\d{2}-\d{2}-\d{6})-(?P<stem>.+?)(?P<cls>-classify)?\.json$"
)
# 报告抬头里展示的配置项：只挑会改变数字的
CONFIG_LABELS = {
    "dataset": "数据集",
    "mode": "模式",
    "oracle": "oracle",
    "embedding_model": "嵌入模型",
    "llm_model": "生成模型",
    "top_k": "top_k",
    "rank_depth": "排名深度",
    "retrieval_mode": "检索模式",
    "hybrid_bm25_weight": "BM25 权重",
    "query_rewrite": "查询改写",
    "generated_at": "生成时间",
    "classify_policy": "分类策略",
    "classify_rule_veto": "规则否决",
}

RETRIEVAL_METRICS: tuple[tuple[str, str], ...] = (
    ("recall_micro", "Recall micro"),
    ("recall_macro", "Recall macro"),
    ("mrr", "MRR"),
    ("citation_l1", "引用 L1"),
    ("citation_coverage", "引用覆盖"),
    ("oracle_hit_rate", "oracle 命中"),
)


@dataclass(frozen=True)
class RunRef:
    """一次评测运行。只描述"是哪一次"，内容按需 load。"""

    path: Path
    generated_at: datetime
    dataset_stem: str
    kind: str  # retrieval / classify

    @property
    def key(self) -> str:
        return self.path.name

    @property
    def short(self) -> str:
        return self.generated_at.strftime("%m-%d %H:%M")

    def label(self, *, with_kind: bool = True) -> str:
        parts = [self.generated_at.strftime("%Y-%m-%d %H:%M"), self.dataset_stem]
        if with_kind:
            parts.append("分类评测" if self.kind == "classify" else "检索评测")
        return " · ".join(parts)


def _parse(path: Path) -> RunRef | None:
    matched = _NAME.match(path.name)
    if not matched:
        return None
    try:
        moment = datetime.strptime(matched.group("stamp"), "%Y-%m-%d-%H%M%S")
    except ValueError:
        return None
    return RunRef(
        path=path,
        generated_at=moment,
        dataset_stem=matched.group("stem"),
        kind="classify" if matched.group("cls") else "retrieval",
    )


def discover(reports_dir: Path) -> list[RunRef]:
    """列出报告，最近的在前。文件名不合约定的忽略（不是本工具写的）。"""
    if not reports_dir.is_dir():
        return []
    runs = [run for run in (_parse(path) for path in reports_dir.glob("*.json")) if run]
    runs.sort(key=lambda run: run.generated_at, reverse=True)
    return runs


_CACHE_MAXSIZE = 512
# 值类型是 dict（读成功）或 None（读失败）。失败也要缓存：
# 一份坏报告如果每次都重新解析、重新抛错，每轮交互都白付一次解析成本。
_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any] | None] = OrderedDict()


def _read(path_text: str, signature: tuple[str, int, int]) -> dict[str, Any] | None:
    cached = _CACHE.get(signature)
    if cached is not None or signature in _CACHE:
        _CACHE.move_to_end(signature)
        return cached
    try:
        data = json.loads(Path(path_text).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # json.JSONDecodeError 与 UnicodeDecodeError 都是 ValueError 的子类
        data = None
    _CACHE[signature] = data
    if len(_CACHE) > _CACHE_MAXSIZE:
        _CACHE.popitem(last=False)
    return data


def _signature(run: RunRef) -> tuple[str, int, int]:
    """缓存键：路径 + 修改时间（纳秒）+ 大小。

    用纳秒而不是秒：评测跑完后立刻写下一份报告，秒级 mtime 会相同，
    于是"新报告"命中旧缓存。这也是以前每次写完报告都得 clear_cache() 的原因。
    """
    stat = run.path.stat()
    return (str(run.path), stat.st_mtime_ns, stat.st_size)


def load(run: RunRef) -> dict[str, Any]:
    data = _read(str(run.path), _signature(run))
    if data is None:
        raise ValueError(f"报告读不出来：{run.path.name}")
    return data


def clear_cache() -> None:
    """兜底：正常不需要调用——缓存键带纳秒 mtime 与文件大小，重写报告会自动失效。"""
    _CACHE.clear()


def try_load(run: RunRef) -> dict[str, Any] | None:
    """读一次运行；文件坏了返回 None，不让一份坏报告挡住整页。

    历史报告可能被手工改过、传输中断或写到一半，JSON 解析会抛
    JSONDecodeError / UnicodeDecodeError。这里把"读不了"降级成"这一份跳过"，
    由调用方决定是提示还是忽略。读失败也被缓存，坏报告不会每轮交互都重解析一遍。
    """
    try:
        return _read(str(run.path), _signature(run))
    except OSError:
        return None


def unreadable_runs(runs: list[RunRef]) -> list[str]:
    """列出读不出来的报告文件名，供界面提示（不静默吞掉）。"""
    return [run.path.name for run in runs if try_load(run) is None]


def report_kind(report: dict[str, Any]) -> str:
    return "classify" if "confusion" in (report.get("metrics") or {}) else "retrieval"


def config_rows(report: dict[str, Any]) -> list[tuple[str, str]]:
    config = report.get("config") or {}
    rows: list[tuple[str, str]] = []
    for key, label in CONFIG_LABELS.items():
        if key not in config:
            continue
        value = config[key]
        if isinstance(value, bool):
            value = "是" if value else "否"
        elif isinstance(value, float):
            value = f"{value:g}"
        rows.append((label, str(value)))
    return rows


def _numbers(report: dict[str, Any], key: str) -> float | None:
    value = (report.get("metrics") or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def metric(report: dict[str, Any], key: str) -> float | None:
    return _numbers(report, key)


def is_comparable(
    previous: dict[str, Any], current: dict[str, Any]
) -> tuple[bool, list[str]]:
    """与 scripts/evaluate.py 相同的可比性判据：这些配置键全部一致才算同实验。"""
    prev_cfg = previous.get("config") or {}
    curr_cfg = current.get("config") or {}
    mismatched = [key for key in CONFIG_KEYS if prev_cfg.get(key) != curr_cfg.get(key)]
    return (not mismatched, mismatched)


def find_baseline(runs: list[RunRef], index: int) -> RunRef | None:
    """同一数据集、同配置的上一版。找不到就返回 None，页面不显示 delta。"""
    current_run = runs[index]
    current = try_load(current_run)
    if current is None:
        return None
    for other in runs[index + 1 :]:
        if other.dataset_stem != current_run.dataset_stem:
            continue
        if other.kind != current_run.kind:
            continue
        previous = try_load(other)
        if previous is None:  # 坏文件跳过，不影响后面还能用的基线
            continue
        if is_comparable(previous, current)[0]:
            return other
    return None


def metric_deltas(report: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, float]:
    if not baseline:
        return {}
    deltas: dict[str, float] = {}
    keys = [key for key, _label in RETRIEVAL_METRICS]
    keys += ["questions", "accuracy", "fallback_rate", "domain_filter_loss"]
    for key in keys:
        current_value = _numbers(report, key)
        base_value = _numbers(baseline, key)
        if current_value is not None and base_value is not None:
            deltas[key] = current_value - base_value
    return deltas


def ranking_rows(
    report: dict[str, Any], baseline: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    distribution = report.get("ranking_distribution") or {}
    base_distribution = (baseline or {}).get("ranking_distribution") or {}
    rows = []
    for bucket in BUCKETS:
        entry = distribution.get(bucket) or {}
        count = int(entry.get("count", 0) or 0)
        ratio = float(entry.get("ratio", 0.0) or 0.0)
        base = base_distribution.get(bucket) or {}
        base_ratio = base.get("ratio") if base else None
        if bucket == "1-3":
            tone = "sage"
        elif bucket == "未召回":
            tone = "seal"
        else:
            tone = "slate"
        rows.append(
            {
                "bucket": bucket,
                "count": count,
                "ratio": ratio,
                "base_ratio": (
                    float(base_ratio) if isinstance(base_ratio, (int, float)) else None
                ),
                "tone": tone,
            }
        )
    return rows


def trend(
    runs: list[RunRef],
    *,
    key: str,
    dataset_stem: str | None = None,
    kind: str = "retrieval",
    like: dict[str, Any] | None = None,
) -> list[tuple[datetime, float]]:
    """按时间正序的指标序列，用于折线。

    like 给一份报告时，只取与它同配置的运行：否则会把 hybrid 与 dense 两次实验
    画成一条"趋势"，看起来像退步，实际是换了实验条件。
    """
    if like is not None:
        kind = report_kind(like)
        if not dataset_stem:
            dataset = (like.get("config") or {}).get("dataset")
            dataset_stem = Path(str(dataset)).stem if dataset else None

    points: list[tuple[datetime, float]] = []
    for run in sorted(runs, key=lambda item: item.generated_at):
        if kind and run.kind != kind:
            continue
        if dataset_stem and run.dataset_stem != dataset_stem:
            continue
        report = try_load(run)
        if report is None:
            continue
        if like is not None and not is_comparable(report, like)[0]:
            continue
        value = _numbers(report, key)
        if value is not None:
            points.append((run.generated_at, value))
    return points


@dataclass(frozen=True)
class QuestionRow:
    id: str
    question: str
    contract_type: str
    recall: float
    hit_count: int
    expected_count: int
    best_rank: int | None
    bucket: str
    note: str
    citation: dict[str, Any] | None

    @property
    def status(self) -> str:
        if self.best_rank is None:
            return "miss"
        if self.recall >= 1.0:
            return "full"
        return "partial"


STATUS_LABEL = {"full": "全部召回", "partial": "部分召回", "miss": "未召回"}


def question_rows(report: dict[str, Any]) -> list[QuestionRow]:
    rows = []
    for item in report.get("per_question") or []:
        rows.append(
            QuestionRow(
                id=str(item.get("id", "")),
                question=str(item.get("question", "")),
                contract_type=str(item.get("contract_type", "")),
                recall=float(item.get("recall") or 0.0),
                hit_count=int(item.get("hit_count") or 0),
                expected_count=int(item.get("expected_count") or 0),
                best_rank=item.get("best_rank"),
                bucket=str(item.get("bucket", "")),
                note=str(item.get("note", "") or ""),
                citation=item.get("citation"),
            )
        )
    return rows


def filter_questions(
    rows: list[QuestionRow], *, status: str = "全部", query: str = ""
) -> list[QuestionRow]:
    picked = rows
    if status == "未召回":
        picked = [row for row in picked if row.status == "miss"]
    elif status == "召回不足":
        picked = [row for row in picked if row.status == "partial"]
    elif status == "前 3 名":
        picked = [row for row in picked if row.best_rank is not None and row.best_rank <= 3]
    needle = query.strip().lower()
    if needle:
        picked = [
            row for row in picked if needle in row.id.lower() or needle in row.question.lower()
        ]
    return picked


def retrieval_detail(report: dict[str, Any], question_id: str) -> list[dict[str, Any]]:
    """某题的检索明细：期望法条打标，附带每条的排名与分数。"""
    for item in report.get("per_question") or []:
        if item.get("id") != question_id:
            continue
        expected = {
            (str(entry.get("law")), int(entry.get("article_no")))
            for entry in item.get("expected") or []
        }
        detail = []
        for hit in item.get("retrieved") or []:
            key = (str(hit.get("law")), int(hit.get("article_no")))
            detail.append(
                {
                    "rank": int(hit.get("rank") or 0),
                    "law": key[0],
                    "article_no": key[1],
                    "similarity": hit.get("similarity"),
                    "expected": key in expected,
                }
            )
        return detail
    return []


def expected_articles(report: dict[str, Any], question_id: str) -> list[dict[str, Any]]:
    for item in report.get("per_question") or []:
        if item.get("id") == question_id:
            return list(item.get("expected") or [])
    return []


def question_answer(report: dict[str, Any], question_id: str) -> dict[str, Any] | None:
    """full 模式才有：模型回答与引用校验结果。"""
    for item in report.get("per_question") or []:
        if item.get("id") != question_id:
            continue
        if item.get("answer") is None and item.get("citation") is None:
            return None
        return {
            "answer": item.get("answer"),
            "citation": item.get("citation"),
            "answer_error": item.get("answer_error"),
            "oracle_answer": item.get("oracle_answer"),
            "oracle_hit": item.get("oracle_hit"),
        }
    return None


def headline(report: dict[str, Any]) -> str:
    """一句话结论，用在卡片标题和导出文件的抬头。"""
    metrics = report.get("metrics") or {}
    if report_kind(report) == "classify":
        return (
            f"分类准确率 {float(metrics.get('accuracy') or 0):.2%}"
            f"，降级率 {float(metrics.get('fallback_rate') or 0):.0%}"
        )
    recall = float(metrics.get("recall_micro") or 0)
    mrr = float(metrics.get("mrr") or 0)
    return f"Recall micro {recall:.4f} / MRR {mrr:.4f}"


def export_markdown(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> str:
    """把当前视图导成一份可粘进 issue 的 Markdown。"""
    config = report.get("config") or {}
    lines = [
        f"# 评测报告 · {config.get('generated_at', '')}",
        "",
        f"- 数据集：{config.get('dataset', '')}",
        f"- 模式：{config.get('mode', '')}",
    ]
    if "oracle" in config:
        lines.append(f"- oracle：{'是' if config.get('oracle') else '否'}")
    if config.get("retrieval_mode"):
        lines.append(
            f"- 检索：{config['retrieval_mode']}，BM25 权重 {config.get('hybrid_bm25_weight')}"
        )
    if config.get("embedding_model"):
        lines.append(f"- 嵌入模型：{config['embedding_model']}")
    lines.append("")

    if report_kind(report) == "classify":
        metrics = report.get("metrics") or {}
        lines += [
            "## 指标",
            "",
            "| 指标 | 值 |",
            "|---|---|",
            f"| 题目数 | {metrics.get('questions')} |",
            f"| 准确率 | {float(metrics.get('accuracy') or 0):.4f} |",
            f"| 已判定准确率 | {metrics.get('decided_accuracy')} |",
            f"| 降级率 | {float(metrics.get('fallback_rate') or 0):.4f} |",
            f"| 域过滤丢失 | {len(metrics.get('lost_questions') or [])} |",
        ]
        return "\n".join(lines) + "\n"

    lines += ["## 指标", "", "| 指标 | 本次 | 上次 | 变化 |", "|---|---:|---:|---:|"]
    for key, label in RETRIEVAL_METRICS:
        value = _numbers(report, key)
        if value is None:
            continue
        base = _numbers(baseline, key) if baseline else None
        base_text = "—" if base is None else f"{base:.4f}"
        delta_text = "—" if base is None else f"{value - base:+.4f}"
        lines.append(f"| {label} | {value:.4f} | {base_text} | {delta_text} |")

    lines += ["", "## 排名分布", "", "| 名次 | 条数 | 占比 |", "|---|---:|---:|"]
    for row in ranking_rows(report, baseline):
        lines.append(f"| {row['bucket']} | {row['count']} | {row['ratio']:.1%} |")

    misses = [row for row in question_rows(report) if row.status == "miss"]
    if misses:
        lines += ["", f"## 未召回（{len(misses)} 题）", ""]
        for row in misses:
            lines.append(f"- `{row.id}` {row.question}")
    return "\n".join(lines) + "\n"
