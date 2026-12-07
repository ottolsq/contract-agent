"""在线评测的子进程封装：只要命令拼对、进度能读、退出码能传出来。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui import eval_runner  # noqa: E402

FAKE_SCRIPT = '''
import json
import sys
import time

args = sys.argv[1:]
path = args[args.index("--progress-jsonl") + 1]
total = 3
with open(path, "w", encoding="utf-8") as handle:
    handle.write(json.dumps({"event": "start", "total": total}) + "\\n")
    handle.flush()
    for index in range(1, total + 1):
        handle.write(
            json.dumps(
                {
                    "event": "question",
                    "index": index,
                    "total": total,
                    "id": f"q{{index}}",
                    "bucket": "未召回" if index == 2 else "1-3",
                },
                ensure_ascii=False,
            )
            + "\\n"
        )
        handle.flush()
print("fake evaluation done")
sys.exit({code})
'''


def _fake_script(tmp_path: Path, code: int = 0, sleep: float = 0.0) -> Path:
    script = tmp_path / "fake_eval.py"
    body = FAKE_SCRIPT.replace("{code}", str(code))
    if sleep:
        body = body.replace(
            'path = args[args.index("--progress-jsonl") + 1]',
            f'time.sleep({sleep})\npath = args[args.index("--progress-jsonl") + 1]',
        )
    script.write_text(body, encoding="utf-8")
    return script


def _spec(tmp_path: Path) -> eval_runner.RunSpec:
    return eval_runner.RunSpec(
        dataset=tmp_path / "eval.jsonl",
        reports_dir=tmp_path / "reports",
        mode="retrieval",
        top_k=5,
        rank_depth=20,
    )


def test_build_command_carries_every_argument():
    command = eval_runner.build_command(
        "python",
        Path("scripts/evaluate.py"),
        _spec(Path(".")),
        Path("progress.jsonl"),
    )

    assert command[0] == "python"
    assert command[1].endswith("evaluate.py")
    assert "--mode" in command and "retrieval" in command
    assert "--progress-jsonl" in command
    assert "--no-compare" in command  # 界面自己负责对比，脚本不必再翻历史


def test_run_streams_progress_and_returns_exit_code(tmp_path):
    seen: list[dict] = []
    progress = tmp_path / "runs" / "progress.jsonl"

    code = eval_runner.run_evaluation(
        _spec(tmp_path),
        script=_fake_script(tmp_path),
        progress_path=progress,
        python=sys.executable,
        workdir=tmp_path,
        on_event=seen.append,
        poll_interval=0.05,
    )

    assert code == 0
    assert seen[0]["event"] == "start"
    assert [event["index"] for event in seen[1:]] == [1, 2, 3]
    assert all(event["event"] == "question" for event in seen[1:])


def test_non_zero_exit_code_is_propagated_with_log(tmp_path):
    progress = tmp_path / "progress.jsonl"

    code = eval_runner.run_evaluation(
        _spec(tmp_path),
        script=_fake_script(tmp_path, code=2),
        progress_path=progress,
        python=sys.executable,
        workdir=tmp_path,
        poll_interval=0.05,
    )

    assert code == 2
    assert "fake evaluation done" in eval_runner.read_log(progress)


def test_read_progress_skips_half_written_last_line(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_text(
        '{"event": "start", "total": 2}\n{"event": "question", "index": 1}\n{"event": "ques',
        encoding="utf-8",
    )

    events = eval_runner.read_progress(path)

    assert [event["event"] for event in events] == ["start", "question"]


def test_read_progress_returns_empty_for_missing_file(tmp_path):
    assert eval_runner.read_progress(tmp_path / "nope.jsonl") == []


def test_timeout_terminates_the_child(tmp_path):
    progress = tmp_path / "progress.jsonl"

    with pytest.raises(TimeoutError):
        eval_runner.run_evaluation(
            _spec(tmp_path),
            script=_fake_script(tmp_path, sleep=3),
            progress_path=progress,
            python=sys.executable,
            workdir=tmp_path,
            poll_interval=0.05,
            timeout=0.6,
        )


def test_to_args_carries_the_reported_retrieval_config(tmp_path):
    """重跑要沿用原报告的检索口径，否则结果不能当复测。"""
    spec = eval_runner.RunSpec(
        dataset=tmp_path / "eval.jsonl",
        reports_dir=tmp_path / "reports",
        retrieval_mode="dense",
        hybrid_bm25_weight=0.3,
    )

    args = spec.to_args()

    assert args[args.index("--retrieval-mode") + 1] == "dense"
    assert args[args.index("--hybrid-bm25-weight") + 1] == "0.3"


def test_to_args_omits_overrides_when_report_says_nothing(tmp_path):
    args = eval_runner.RunSpec(
        dataset=tmp_path / "eval.jsonl", reports_dir=tmp_path / "reports"
    ).to_args()

    assert "--retrieval-mode" not in args
    assert "--hybrid-bm25-weight" not in args


def test_each_run_gets_its_own_progress_path(tmp_path):
    """并发跑两次不能共用一份进度文件（P2-17）。"""
    first = eval_runner.new_progress_path(tmp_path)
    second = eval_runner.new_progress_path(tmp_path)

    assert first != second
    assert first.name.startswith(eval_runner.PROGRESS_PREFIX)
    assert first.suffix == ".jsonl"


def test_log_follows_its_own_run(tmp_path):
    """日志跟着进度文件走：两次运行的日志不会互相覆盖。"""
    first = eval_runner.new_progress_path(tmp_path)
    second = eval_runner.new_progress_path(tmp_path)

    assert eval_runner.log_path_for(first) != eval_runner.log_path_for(second)
    assert eval_runner.log_path_for(first).with_suffix(".jsonl") == first

    eval_runner.log_path_for(first).write_text("first run", encoding="utf-8")
    eval_runner.log_path_for(second).write_text("second run", encoding="utf-8")

    assert eval_runner.read_log(first) == "first run"
    assert eval_runner.read_log(second) == "second run"


def test_cleanup_stale_removes_old_runs_only(tmp_path):
    stale = eval_runner.new_progress_path(tmp_path)
    stale.write_text("", encoding="utf-8")
    eval_runner.log_path_for(stale).write_text("", encoding="utf-8")
    fresh = eval_runner.new_progress_path(tmp_path)
    fresh.write_text("", encoding="utf-8")

    old = time.time() - eval_runner.STALE_SECONDS - 60
    os.utime(stale, (old, old))
    os.utime(eval_runner.log_path_for(stale), (old, old))

    removed = eval_runner.cleanup_stale(tmp_path)

    assert removed == 2
    assert not stale.exists()
    assert fresh.exists()


def test_cleanup_stale_also_removes_legacy_shared_files(tmp_path):
    """历史遗留的固定文件名（并发串味的来源）也要清掉。"""
    legacy = tmp_path / "eval-progress.jsonl"
    legacy.write_text("", encoding="utf-8")
    old = time.time() - eval_runner.STALE_SECONDS - 60
    os.utime(legacy, (old, old))

    assert eval_runner.cleanup_stale(tmp_path) == 1
    assert not legacy.exists()


def test_run_spec_carries_query_rewrite(tmp_path):
    """按历史配置重跑时必须带上查询改写口径（P2-19）。"""
    spec = eval_runner.RunSpec(
        dataset=tmp_path / "eval.jsonl",
        reports_dir=tmp_path / "reports",
        query_rewrite="fuse",
    )
    command = eval_runner.build_command(
        "python", tmp_path / "evaluate.py", spec, tmp_path / "progress.jsonl"
    )
    assert "--query-rewrite" in command
    assert command[command.index("--query-rewrite") + 1] == "fuse"


def test_run_spec_omits_query_rewrite_when_unset(tmp_path):
    spec = eval_runner.RunSpec(dataset=tmp_path / "d.jsonl", reports_dir=tmp_path / "r")
    command = eval_runner.build_command(
        "python", tmp_path / "evaluate.py", spec, tmp_path / "p.jsonl"
    )
    assert "--query-rewrite" not in command

