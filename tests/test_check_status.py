"""文档数字门禁的规则自测与扫描行为。

这份脚本原先在外层工作区、没有测试，于是"匹配规则写窄了"导致 docs/plan.md 的
「385 用例全绿」长期漏检，只能靠评审发现。搬进仓库后先把规则钉住：
下面这些写法都是文档里真实出现过的。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_status.py"

spec = importlib.util.spec_from_file_location("check_status", SCRIPT)
check_status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_status)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("403 个用例，分三十一类：", [403]),
        ("`uv run pytest` 385 用例全绿；打开看板能看到指标", [385]),
        ("uv run pytest   # 全量测试（403 用例）", [403]),
        ("共 403 个测试通过", [403]),
        ("另有 12 项测试需要联网", [12]),
        ("6 个用例曾在 setup 阶段 ERROR", [6]),
        ("没有数字的句子不该产生匹配", []),
    ],
)
def test_extract_test_counts(line, expected):
    """四种真实写法 + 一行无数字 + 一行历史记录。"""
    assert check_status.extract_test_counts(line) == expected


def test_scan_flags_a_stale_count(tmp_path):
    doc = tmp_path / "plan.md"
    doc.write_text("本项目 `uv run pytest` 385 用例全绿。\n", encoding="utf-8")

    problems = check_status.scan_test_counts((doc,), 403)

    assert len(problems) == 1
    assert "385" in problems[0]
    assert "403" in problems[0]
    assert problems[0].startswith("plan.md:1")


def test_scan_passes_when_numbers_agree(tmp_path):
    doc = tmp_path / "plan.md"
    doc.write_text("403 个用例全绿\n", encoding="utf-8")

    assert check_status.scan_test_counts((doc,), 403) == []


def test_scan_skips_missing_files(tmp_path):
    assert check_status.scan_test_counts((tmp_path / "nope.md",), 403) == []


def test_count_articles_counts_laws_and_domains(tmp_path):
    path = tmp_path / "laws.jsonl"
    rows = [
        {"law": "甲", "article_no": 1, "domain": "labor"},
        {"law": "甲", "article_no": 2, "domain": "labor"},
        {"law": "乙", "article_no": 1, "domain": "civil"},
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8"
    )

    laws, articles, by_domain = check_status.count_articles(path)

    assert (laws, articles) == (2, 3)
    assert by_domain == {"labor": 2, "civil": 1}


def test_count_articles_returns_none_without_corpus(tmp_path):
    assert check_status.count_articles(tmp_path / "nope.jsonl") is None


def test_self_test_mode_passes():
    """--self-test 是外部可跑的规则自检，必须自己也是绿的。"""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--self-test"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "规则可识别全部写法" in result.stdout


def test_count_dirty_ignores_git_warnings():
    """git 的 warning 走 stderr；合并输出后按行数统计会虚报未提交文件。"""
    assert check_status.count_dirty("") == 0
    assert check_status.count_dirty(" M ui/app.py\n?? tests/new.py\n") == 2
    assert check_status.count_dirty("warning: could not open directory 'x': Permission denied\n") == 0
    assert check_status.count_dirty("warning: a\n M b.py\n") == 1


def test_run_stdout_drops_stderr(tmp_path):
    code = "import sys; print('out'); print('warning: noise', file=sys.stderr)"
    assert check_status.run_stdout([sys.executable, "-c", code], cwd=tmp_path).strip() == "out"
    assert "noise" in check_status.run([sys.executable, "-c", code], cwd=tmp_path)


def test_collect_command_prefers_the_running_interpreter():
    """CI 里是 uv run python scripts/…：当前解释器就有 pytest，不该再套一层 uv run。"""
    command = check_status.pytest_collect_command()

    assert command[0] == sys.executable
    assert command[1:3] == ["-m", "pytest"]


def test_child_env_forces_utf8(monkeypatch):
    """Windows 代码页 936 时子进程按 GBK 输出，必须显式改成 UTF-8。

    回归：未设 PYTHONIOENCODING 时，pytest 收集输出里的中文让 run() 抛
    UnicodeDecodeError，count_tests() 拿到 None 再抛 TypeError，整份核对崩掉。
    """
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    assert check_status.child_env()["PYTHONIOENCODING"] == "utf-8"


def test_run_decodes_non_ascii_child_output(tmp_path):
    code = "print('劳动合同 第二十三条')"

    assert "劳动合同" in check_status.run([sys.executable, "-c", code], cwd=tmp_path)


def test_run_survives_bytes_that_are_not_utf8(tmp_path):
    """子进程写出的非 UTF-8 字节只做替换，不该让整轮核对抛异常。"""
    code = "import sys; sys.stdout.buffer.write(b'contract ' + bytes([0xBE, 0xC8]) + b' ok')"

    out = check_status.run([sys.executable, "-c", code], cwd=tmp_path)

    assert "contract" in out
    assert "ok" in out
