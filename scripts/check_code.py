"""核对代码与文档 / 配置的契约，并跑一次不依赖网络的冒烟测试。

用法（在 contract-agent/ 下）：

    uv run python scripts/check_code.py

只做静态核对与本地 ASGI 冒烟：不联网、不调用模型、不读 .env。
退出码：0 = 通过（警告不算失败），1 = 有失败，2 = 环境不满足。
"""

from __future__ import annotations

import ast
import asyncio
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "contract_agent"
README = REPO / "README.md"
PYPROJECT = REPO / "pyproject.toml"
ENV_EXAMPLE = REPO / ".env.example"

# 导入名 → 发行包名。只登记"名字和包名不一致"的；同名的不用写在这里。
IMPORT_TO_PKG = {
    "pydantic_settings": "pydantic-settings",
    "docx": "python-docx",
    "dotenv": "python-dotenv",
    "sentence_transformers": "sentence-transformers",
}

# 声明式接口：README 里写出来的 (方法, 路径) 必须真的注册过。
ROUTE_PATTERN = r"(GET|POST|PUT|DELETE) (\/[a-zA-Z0-9_\/{}]+)"

problems: list[str] = []
warnings: list[str] = []


# --------------------------------------------------------------------------
# 纯函数：可以脱离进程与文件系统单测
# --------------------------------------------------------------------------


def collect_imports(paths: list[Path]) -> set[str]:
    """源文件里出现的顶层导入名（相对导入不算）。"""
    imported: set[str] = set()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    return imported


def declared_packages(pyproject_text: str) -> set[str]:
    """pyproject 里 [project] dependencies 声明的包名（去掉版本约束）。

    用 tomllib 而不是正则：'uvicorn[standard]>=0.30' 里的 ']' 会让
    "匹配到第一个 ]" 的写法提前截断，把后面的依赖全漏掉。
    """
    data = tomllib.loads(pyproject_text)
    packages: set[str] = set()
    for raw in data.get("project", {}).get("dependencies", []) or []:
        name = re.split(r"[<>=!~\[ ;]", str(raw).strip(), maxsplit=1)[0]
        if name:
            packages.add(name)
    return packages


def undeclared_packages(
    imported: set[str],
    declared: set[str],
    *,
    stdlib: set[str],
    mapping: dict[str, str] | None = None,
) -> set[str]:
    """导入过、但 pyproject 没声明的发行包。

    旧实现还会报"未登记的第三方导入"，但它依赖一张手写的映射表，
    sqlite3 / tempfile 这类漏项会变成假警告。现在默认"模块名即包名"，
    只在名字确实不同时查映射表。
    """
    mapping = IMPORT_TO_PKG if mapping is None else mapping
    missing: set[str] = set()
    for module in imported:
        if module in stdlib or module == "contract_agent":
            continue
        package = mapping.get(module, module)
        if package not in declared:
            missing.add(package)
    return missing


def stdlib_names() -> set[str]:
    """标准库模块名。用解释器自带的清单，避免维护一张总会漏项的表。

    旧实现手写清单，漏了 sqlite3 / tempfile，于是每次运行都报两条假警告。
    """
    return set(getattr(sys, "stdlib_module_names", ()))


def env_keys(text: str) -> set[str]:
    """`.env.example` 里定义的键（忽略注释与空行）。"""
    keys: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        keys.add(stripped.split("=", 1)[0].strip())
    return keys


def documented_routes(readme_text: str) -> set[tuple[str, str]]:
    return {(method, path) for method, path in re.findall(ROUTE_PATTERN, readme_text)}


def missing_routes(
    documented: set[tuple[str, str]], registered: set[tuple[str, str]]
) -> set[tuple[str, str]]:
    return {item for item in documented if item not in registered}


# --------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------


def ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    problems.append(msg)


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")
    warnings.append(msg)


# --------------------------------------------------------------------------
# 各项检查
# --------------------------------------------------------------------------


def check_syntax() -> None:
    print("\n1. 语法与导入")
    result = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(SRC)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode == 0:
        ok("全部源文件可编译")
    else:
        fail(f"编译失败:\n{result.stderr}")

    # 必须继承现有环境：只给 PYTHONPATH 会丢掉 SYSTEMROOT / TEMP 等，
    # Windows 上子进程连解释器都起不来，报错还看不出根因
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "-c", "import contract_agent.main"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    if result.returncode == 0:
        ok("contract_agent.main 可导入")
    else:
        fail(f"导入失败:\n{result.stderr.strip()[:400]}")


def check_imports_declared() -> None:
    print("\n2. 依赖声明")
    imported = collect_imports(sorted(SRC.rglob("*.py")))
    declared = declared_packages(PYPROJECT.read_text(encoding="utf-8"))
    undeclared = undeclared_packages(imported, declared, stdlib=stdlib_names())

    for package in sorted(undeclared):
        fail(f"{package} 被导入，但 pyproject 未声明")

    if not undeclared:
        third_party = {
            module
            for module in imported
            if module not in stdlib_names() and module != "contract_agent"
        }
        ok(f"导入均已声明（第三方 {len(third_party)} 个）")


def check_config_contract() -> None:
    print("\n3. 配置契约")
    from contract_agent.config import Settings

    fields = {name.upper() for name in Settings.model_fields}
    keys = env_keys(ENV_EXAMPLE.read_text(encoding="utf-8"))

    missing_in_example = fields - keys
    extra_in_example = keys - fields

    if missing_in_example:
        warn(f".env.example 未覆盖配置项: {sorted(missing_in_example)}")
    if extra_in_example:
        fail(f".env.example 有未定义的配置项: {sorted(extra_in_example)}")
    if not missing_in_example and not extra_in_example:
        ok(f"{len(fields)} 个配置项与 .env.example 完全对应")


def check_routes() -> None:
    print("\n4. 接口契约")
    from contract_agent.main import app

    registered = {
        (method, route.path)
        for route in app.routes
        if hasattr(route, "methods")
        for method in route.methods
        if method in {"GET", "POST", "PUT", "DELETE"}
    }
    for method, path in sorted(registered, key=lambda item: item[1]):
        ok(f"{method:<5} {path}")

    documented = documented_routes(README.read_text(encoding="utf-8"))
    for method, path in sorted(missing_routes(documented, registered)):
        fail(f"README 写了 {method} {path}，但应用没有注册")


def check_smoke() -> None:
    print("\n5. 冒烟测试（不联网）")
    import httpx

    from contract_agent import main
    from contract_agent.config import Settings

    original = main.get_settings

    async def run() -> None:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            main.get_settings = lambda: Settings(_env_file=None, llm_api_key="test-key")
            response = await client.get("/health")
            if response.status_code == 200 and response.json()["status"] == "ok":
                ok("/health 返回 200")
            else:
                fail(f"/health 异常: {response.status_code} {response.text[:200]}")

            main.get_settings = lambda: Settings(_env_file=None, llm_api_key="")
            response = await client.post(
                "/api/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
            )
            if response.status_code == 503:
                ok("缺 Key 时 /api/chat/stream 返回 503")
            else:
                fail(f"缺 Key 时应返回 503，实际 {response.status_code}")

    try:
        asyncio.run(run())
    finally:
        main.get_settings = original


def ensure_project_env() -> None:
    """当前解释器缺项目依赖时，优先换用项目自己的 venv 重跑。

    旧实现固定用 `uv run --project`，受限环境里 uv 拿不到缓存锁就整份检查跑不起来
    （技术债 P1-4）。这里先找 .venv，找不到再让人用 uv。
    """
    try:
        import pydantic_settings  # noqa: F401
    except ModuleNotFoundError:
        for candidate in (
            REPO / ".venv" / "Scripts" / "python.exe",
            REPO / ".venv" / "bin" / "python",
        ):
            if not candidate.exists():
                continue
            result = subprocess.run(
                [str(candidate), str(Path(__file__).resolve())],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            print(result.stdout, end="")
            if result.returncode != 0:
                print(result.stderr, end="", file=sys.stderr)
            sys.exit(result.returncode)

        print("当前解释器缺少项目依赖，且没有找到 .venv。")
        print("用 `uv sync` 建好环境，或直接 `uv run python scripts/check_code.py`。")
        sys.exit(2)


def main() -> int:
    if not SRC.exists():
        print(f"找不到源码目录 {SRC}")
        return 2

    ensure_project_env()
    sys.path.insert(0, str(SRC))

    print("=" * 46)
    print(f"代码核对：{REPO.name}")
    print("=" * 46)

    check_syntax()
    check_imports_declared()
    check_config_contract()
    check_routes()
    check_smoke()

    print("\n" + "=" * 46)
    if problems:
        print(f"结论：{len(problems)} 个失败，{len(warnings)} 个警告")
        return 1
    print(f"结论：通过（{len(warnings)} 个警告）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
