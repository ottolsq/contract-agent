"""核对文档里宣称的事实与仓库实际状态是否一致。

用法（在 contract-agent/ 下）：

    uv run python scripts/check_status.py
    uv run python scripts/check_status.py --self-test      # 只验数字匹配规则

只依赖标准库：不读 .env、不联网、不加载 embedding。

匹配规则是文本启发式：句中任何「N 用例」「N 个用例」都会被当成"宣称的用例总数"。
所以在正文里提到别的数量时，写成「N 个测试用例」（不会误命中）；成批的数字记进
docs/test-records.md —— 那份带日期，不参与核对。

退出码：0 = 全部一致（"跳过"不算失败），1 = 有不一致。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent

# 实际写法比想象的多：README 是「403 个用例」，AGENTS 是「（403 用例）」，
# docs/plan.md 曾写「385 用例全绿」。最初只匹配「N 个用例」，385 那条因此长期漏检。
TEST_COUNT_PATTERNS = (
    r"(\d+)\s*个?\s*用例",
    r"(\d+)\s*个?\s*测试通过",
    r"(\d+)\s*项测试",
)

# "描述现状"的文档：里面的数字必须与实测一致。
# 不扫 docs/test-records.md、docs/history/、docs/adr/、docs/postmortems/——
# 那些是带日期的快照，数字属于当时那一刻，按今天的结果判错没有意义。
PRESCRIPTIVE_DOCS = (
    REPO / "README.md",
    REPO / "AGENTS.md",
    REPO / "docs" / "plan.md",
    REPO / "docs" / "goal.md",
    REPO / "docs" / "architecture.md",
    REPO / "docs" / "tech-debt.md",
)

# 外层工作区的计划文档。克隆出来的仓库没有它，这时跳过而不是判失败。
OUTER_PLAN = WORKSPACE / "PLAN.md"

CORPUS = REPO / "data" / "processed" / "laws.jsonl"

# 自检用例：(文档里的一行, 期望抽出的用例数)。规则被改窄时先在这里红。
SELF_TEST_CASES = (
    ("403 个用例，分三十一类：", [403]),
    ("`uv run pytest` 385 用例全绿；打开看板能看到指标", [385]),
    ("uv run pytest   # 全量测试（403 用例）", [403]),
    ("共 403 个测试通过", [403]),
    ("另有 12 项测试需要联网", [12]),
    ("没有数字的句子不该产生匹配", []),
)

README_CORPUS_PATTERNS = (
    ("法规部数", r"共 \*\*(\d+) 部、\d+ 条\*\*"),
    ("法规条数", r"共 \*\*\d+ 部、(\d+) 条\*\*"),
)


# --------------------------------------------------------------------------
# 纯函数：可单独测，不碰网络与进程
# --------------------------------------------------------------------------


def extract_test_counts(line: str) -> list[int]:
    """一行文本里出现的用例数。"""
    found: list[int] = []
    for pattern in TEST_COUNT_PATTERNS:
        found.extend(int(match.group(1)) for match in re.finditer(pattern, line))
    return found


def scan_test_counts(paths: tuple[Path, ...], expected: int) -> list[str]:
    """扫描文档，返回不一致的描述行；路径不存在则跳过。"""
    problems: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            for claimed in extract_test_counts(line):
                if claimed != expected:
                    problems.append(f"{path.name}:{number}  文档写 {claimed}，实际 {expected}")
    return problems


def count_articles(path: Path = CORPUS) -> tuple[int, int, dict[str, int]] | None:
    """语料的（部数, 条数, 各法域条数）；语料不存在返回 None。"""
    if not path.exists():
        return None
    articles = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_domain: dict[str, int] = {}
    for article in articles:
        key = str(article.get("domain", "unknown"))
        by_domain[key] = by_domain.get(key, 0) + 1
    return len({a["law"] for a in articles}), len(articles), by_domain


# --------------------------------------------------------------------------
# 环境探测
# --------------------------------------------------------------------------


def child_env() -> dict[str, str]:
    """给子进程统一按 UTF-8 输出。

    Windows 代码页是 936 时，pytest 往管道写的是 GBK：中文用例名（参数化 id）一出现，
    这里按 utf-8 解码就抛 UnicodeDecodeError，count_tests() 于是拿到空串、报回 -1。
    设 PYTHONIOENCODING 把两端编码对齐；errors="replace" 再兜住第三方输出的零散
    非 UTF-8 字节——核对脚本不该因为一个字节整体崩掉。
    """
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(cmd: list[str], cwd: Path = REPO) -> str:
    """合并 stdout 与 stderr，用于"两边都可能出结果"的调用（如 pytest 收集）。"""
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env(),
    )
    return (result.stdout or "") + (result.stderr or "")


def run_stdout(cmd: list[str], cwd: Path = REPO) -> str:
    """只取 stdout。

    git 在输出结果的同时会把 "warning: could not open directory ..." 写到 stderr；
    两者合并后按行数统计，就会把这些警告算成"未提交的文件"。
    """
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env(),
    )
    return result.stdout or ""


def count_dirty(porcelain: str) -> int:
    """git status --porcelain 里真正有变更的行数。"""
    return len(
        [
            line
            for line in porcelain.splitlines()
            if line.strip() and not line.startswith("warning:")
        ]
    )


def pytest_collect_command() -> list[str]:
    """挑一个能直接跑 pytest 的解释器。

    顺序是「当前解释器 → 仓库内 .venv → uv run」，理由各不相同：
    - 当前解释器：`uv run python scripts/check_status.py` 时它就是项目环境，
      省掉一层 `uv run` 嵌套；CI 与本地都走这一条。
    - 仓库内 .venv：直接 `python scripts/check_status.py` 时当前解释器可能没有依赖。
    - uv run：最后兜底。受限环境里它会因 uv 缓存锁失败（技术债 P1-4），
      所以只在前两条都不可用时才用。
    """
    if importlib.util.find_spec("pytest") is not None:
        return [sys.executable, "-m", "pytest", "--collect-only", "-q"]
    for candidate in (
        REPO / ".venv" / "Scripts" / "python.exe",
        REPO / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            return [str(candidate), "-m", "pytest", "--collect-only", "-q"]
    return ["uv", "run", "pytest", "--collect-only", "-q"]


def count_tests() -> int:
    out = run(pytest_collect_command())
    match = re.search(r"(\d+) tests? collected", out)
    return int(match.group(1)) if match else -1


# --------------------------------------------------------------------------
# 自检与主流程
# --------------------------------------------------------------------------


def self_test() -> int:
    failed = 0
    for line, expected in SELF_TEST_CASES:
        found = extract_test_counts(line)
        if found != expected:
            failed += 1
        status = "ok  " if found == expected else "FAIL"
        print(f"  [{status}] 期望 {expected}，实际 {found}  ← {line}")
    print()
    print(f"结论：{'规则可识别全部写法' if failed == 0 else f'{failed} 条写法未被识别'}")
    return 0 if failed == 0 else 1


def main() -> int:
    tests = count_tests()
    corpus = count_articles()

    print("=" * 46)
    print("仓库实际状态")
    print("=" * 46)
    if corpus is None:
        print(f"  法规        跳过（{CORPUS.relative_to(REPO)} 不存在）")
    else:
        laws, articles, by_domain = corpus
        print(f"  法规        {laws} 部 / {articles} 条")
        for domain, count in sorted(by_domain.items()):
            print(f"    - {domain:<7} {count} 条")
    print(f"  测试        {tests}")

    if tests < 0:
        # 统计不到用例数时，所有文档都会被判成"写错了"——那是环境问题，
        # 不是文档问题。先单独报出来，别用几十条 FAIL 掩盖真正的故障。
        print()
        print("无法统计用例数：pytest --collect-only 没有返回结果。")
        print("先解决环境（`uv sync` / pytest 可用），再跑这份核对。")
        return 2

    dirty = count_dirty(run_stdout(["git", "status", "--porcelain"]))
    commits = run_stdout(["git", "rev-list", "--count", "HEAD"]).strip() or "0"
    print(f"  提交        {commits}（工作区未提交 {dirty} 个文件）")
    print()

    print("=" * 46)
    print("文档核对（带日期的记录不参与）")
    print("=" * 46)

    problems = 0

    # 1. 仓库内描述现状的文档
    for message in scan_test_counts(PRESCRIPTIVE_DOCS, tests):
        problems += 1
        print(f"  [FAIL] 测试总数  {message}")

    # 2. 外层计划文档：只在它存在时核对
    if OUTER_PLAN.exists():
        text = OUTER_PLAN.read_text(encoding="utf-8")
        for match in re.finditer(r"共 (\d+) 个测试通过", text):
            claimed = int(match.group(1))
            if claimed != tests:
                problems += 1
                print(f"  [FAIL] 测试总数  PLAN.md  文档写 {claimed}，实际 {tests}")
    else:
        print("  跳过    测试总数   外层 PLAN.md 不存在")

    # 3. README 宣称的语料规模
    readme = REPO / "README.md"
    if corpus is None:
        print("  跳过    法规规模   语料不存在")
    elif readme.exists():
        laws, articles, _ = corpus
        expected = {"法规部数": laws, "法规条数": articles}
        for label, pattern in README_CORPUS_PATTERNS:
            for number, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), 1):
                for match in re.finditer(pattern, line):
                    claimed = int(match.group(1))
                    if claimed != expected[label]:
                        problems += 1
                        print(
                            f"  [FAIL] {label:<8} README.md:{number}"
                            f"  文档写 {claimed}，实际 {expected[label]}"
                        )

    if problems == 0:
        print("  [OK] 全部一致")
    print()
    print(f"结论：{'一致' if problems == 0 else f'{problems} 处不一致'}")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(self_test())
    sys.exit(main())
