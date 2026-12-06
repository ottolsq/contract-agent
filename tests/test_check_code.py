"""代码契约核对的规则测试。

这份脚本原先在外层工作区、没有测试。搬进仓库时顺手修掉两个真问题，
都用用例钉住：依赖解析被 uvicorn[standard] 的 "]" 截断，
以及手写的标准库清单漏了 sqlite3 / tempfile 导致每次跑都报假警告。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_code.py"

spec = importlib.util.spec_from_file_location("check_code", SCRIPT)
check_code = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_code)


def _write(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def test_collect_imports_sees_top_level_names_only(tmp_path):
    first = _write(
        tmp_path,
        "a.py",
        "import os\nimport contract_agent.main\nfrom pydantic import BaseModel\n",
    )
    second = _write(tmp_path, "b.py", "from . import sibling\nimport httpx\n")

    imported = check_code.collect_imports([first, second])

    assert {"os", "contract_agent", "pydantic", "httpx"} <= imported
    assert "main" not in imported  # import contract_agent.main 只取顶层
    assert "sibling" not in imported  # 相对导入不算


def test_declared_packages_survives_extra_brackets():
    """uvicorn[standard] 里的 "]" 曾把正则截断，导致后面依赖全被漏掉。"""
    text = (
        "[project]\n"
        'name = "x"\n'
        "dependencies = [\n"
        '  "uvicorn[standard]>=0.30",\n'
        '  "python-docx>=1.2.0",\n'
        '  "sentence-transformers>=6.2",\n'
        "]\n"
    )

    assert check_code.declared_packages(text) == {
        "uvicorn",
        "python-docx",
        "sentence-transformers",
    }


def test_declared_packages_ignores_dev_group():
    text = (
        "[project]\n"
        'dependencies = ["fastapi>=0.115"]\n'
        "[dependency-groups]\n"
        'dev = ["pytest>=8.0"]\n'
    )

    assert check_code.declared_packages(text) == {"fastapi"}


def test_undeclared_packages_maps_and_skips_stdlib():
    imported = {"os", "contract_agent", "docx", "fastapi", "chromadb"}

    missing = check_code.undeclared_packages(
        imported,
        declared={"python-docx", "fastapi"},
        stdlib={"os"},
        mapping={"docx": "python-docx"},
    )

    assert missing == {"chromadb"}


def test_stdlib_names_include_modules_the_old_list_missed():
    stdlib = check_code.stdlib_names()

    assert "sqlite3" in stdlib
    assert "tempfile" in stdlib


def test_env_keys_ignores_comments_and_blanks():
    text = "# 注释\n\nLLM_API_KEY=\nLLM_MODEL=deepseek\n  # 缩进注释\nRETRIEVAL_MODE=hybrid\n"

    assert check_code.env_keys(text) == {"LLM_API_KEY", "LLM_MODEL", "RETRIEVAL_MODE"}


def test_documented_routes_and_missing_routes():
    readme = "见 `POST /api/retrieve` 与 `POST /api/followup`，另有 GET /health。"
    documented = check_code.documented_routes(readme)

    assert documented == {
        ("POST", "/api/retrieve"),
        ("POST", "/api/followup"),
        ("GET", "/health"),
    }
    registered = {("POST", "/api/retrieve"), ("POST", "/api/followup")}
    assert check_code.missing_routes(documented, registered) == {("GET", "/health")}


def test_script_passes_on_the_current_repo():
    """端到端：语法、导入、依赖、配置、路由、冒烟一次跑通。"""
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "结论：通过" in result.stdout
