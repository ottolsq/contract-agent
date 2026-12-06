"""从界面触发评测：起一个子进程跑 scripts/evaluate.py，边跑边读进度。

为什么不直接 import 调用 main()：评测要加载 embedding 模型、占满 CPU，
和 Streamlit 的脚本运行线程挤在一起，页面会整片卡死，也没法中途放弃。
子进程的代价是要处理"怎么知道跑到哪了"——由 evaluate.py 的
--progress-jsonl 解决：每判完一题写一行 JSON，这里轮询读取即可。

超出范围的事：不解析 stdout 的人读摘要（格式会变）、不合并多次运行。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

POLL_INTERVAL = 0.35
DEFAULT_TIMEOUT = 1800.0
LOG_NAME = "eval-run.log"


@dataclass(frozen=True)
class RunSpec:
    """一次评测的配置。字段名对齐 evaluate.py 的命令行参数。"""

    dataset: Path
    reports_dir: Path
    mode: str = "retrieval"
    top_k: int = 5
    rank_depth: int = 20
    # 原报告记录的检索口径。为空时沿用子进程环境（等价于"用当前配置"），
    # 有值时必须显式传给子进程，否则重跑用的不是同一组实验条件
    retrieval_mode: str | None = None
    hybrid_bm25_weight: float | None = None

    def to_args(self) -> list[str]:
        args = [
            "--mode",
            self.mode,
            "--dataset",
            str(self.dataset),
            "--reports-dir",
            str(self.reports_dir),
            "--top-k",
            str(self.top_k),
            "--rank-depth",
            str(self.rank_depth),
            "--no-compare",
        ]
        if self.retrieval_mode:
            args += ["--retrieval-mode", self.retrieval_mode]
        if self.hybrid_bm25_weight is not None:
            args += ["--hybrid-bm25-weight", f"{self.hybrid_bm25_weight:g}"]
        return args


def build_command(
    python: str,
    script: Path,
    spec: RunSpec,
    progress_path: Path,
) -> list[str]:
    return [
        python,
        str(script),
        *spec.to_args(),
        "--progress-jsonl",
        str(progress_path),
    ]


def read_progress(path: Path) -> list[dict[str, Any]]:
    """读进度文件。末行可能只写了一半，解析失败就跳过——下一次轮询会读到完整的。"""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def run_evaluation(
    spec: RunSpec,
    *,
    script: Path,
    progress_path: Path,
    workdir: Path | None = None,
    python: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    poll_interval: float = POLL_INTERVAL,
    timeout: float = DEFAULT_TIMEOUT,
) -> int:
    """跑到结束才返回；进度通过 on_event 逐条回调。返回子进程退出码。

    stdout / stderr 都重定向到文件而不是管道：评测脚本的输出量虽小，但用管道
    就必须在进程退出前后精确 consume，一旦界面卡住就会互相等死。
    """
    script = script.resolve()
    progress_path = progress_path.resolve()
    workdir = (workdir or script.parent.parent).resolve()
    log_path = progress_path.with_name(LOG_NAME)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text("", encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PYTHONUNBUFFERED", "1")

    command = build_command(python or sys.executable, script, spec, progress_path)
    seen = 0
    deadline = time.monotonic() + timeout

    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(  # noqa: S603 - 参数由本模块拼装，不来自用户输入
            command,
            cwd=str(workdir),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
        try:
            while True:
                events = read_progress(progress_path)
                for event in events[seen:]:
                    if on_event is not None:
                        on_event(event)
                seen = len(events)

                if process.poll() is not None:
                    break
                if time.monotonic() > deadline:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:  # pragma: no cover - 极端情况
                        process.kill()
                    raise TimeoutError(f"评测超过 {timeout:.0f} 秒未结束，已终止")
                time.sleep(poll_interval)
        finally:
            if process.poll() is None:  # 界面中断（页面被关掉）时不要留下孤儿进程
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:  # pragma: no cover - 极端情况
                    process.kill()

    # 收尾再读一遍：最后一题的回调可能落在退出之后
    for event in read_progress(progress_path)[seen:]:
        if on_event is not None:
            on_event(event)
    return int(process.returncode or 0)


def read_log(progress_path: Path, *, limit: int = 4000) -> str:
    """子进程输出尾巴，用于在界面上展示失败原因。"""
    path = progress_path.with_name(LOG_NAME)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]
