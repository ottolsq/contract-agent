"""pytest 全局配置。

受限环境（沙箱、ACL 异常）下，pytest 默认的 basetemp 目录可能已存在且不可访问：
`tempfile.gettempdir()/pytest-of-<user>` 一旦落在别的权限上下文里，session 启动时
无法在其中创建子目录，所有用到 `tmp_path` 的用例都会在 setup 阶段报 PermissionError。
这不是代码问题，但会让整套测试跑不起来。

这里在测试开始前探测一次默认 basetemp：不可用就改用仓库内的 `data/tmp/pytest`
（已在 .gitignore 中）。普通机器不触发，行为不变。
"""

from __future__ import annotations

import getpass
import os
import tempfile
import uuid
from pathlib import Path

import pytest

FALLBACK_ROOT = Path(__file__).resolve().parent / "data" / "tmp"


def _usable(path: Path) -> bool:
    """能否在该路径下建目录、写文件并删除（pytest 会反复这样做）。

    只探目录不够：本机 DSH 沙箱的临时目录上，建子目录成功、建文件却报
    Permission denied，而 pytest 的 basetemp 第一步就是写 `.lock` 文件。
    """
    probe_dir = path / f".pytest-probe-{uuid.uuid4().hex[:6]}"
    try:
        path.mkdir(parents=True, exist_ok=True)
        # 复刻 pytest 的真实动作：先按 0o700 建 basetemp 子目录，再往里写 .lock
        probe_dir.mkdir(mode=0o700)
        lock = probe_dir / ".lock"
        lock.write_text("ok", encoding="utf-8")
        lock.unlink()
        probe_dir.rmdir()
        return True
    except OSError:
        return False


def _relax_mkdir_mode() -> None:
    """把 0o700 的 mkdir 放宽到 0o777。

    这个文件系统（DSH 沙箱的工作区）上，`Path.mkdir(mode=0o700)` 建出的目录
    连创建者自己都无法 iterdir / 删除，pytest 的 basetemp 正好用 0o700。
    只在默认临时目录不可用时打这个补丁，普通机器不受影响。
    """
    original = Path.mkdir

    def mkdir(self, mode: int = 0o777, parents: bool = False, exist_ok: bool = False):
        if mode == 0o700:
            mode = 0o777
        return original(self, mode=mode, parents=parents, exist_ok=exist_ok)

    Path.mkdir = mkdir  # type: ignore[method-assign]


def pytest_configure(config) -> None:
    if getattr(config.option, "basetemp", None):
        return
    default = Path(tempfile.gettempdir()) / f"pytest-of-{getpass.getuser()}"
    if _usable(default):
        return
    _relax_mkdir_mode()
    # 同时把进程的临时目录切到工作区：系统临时目录里 TemporaryDirectory 的
    # 清理会抛 PermissionError，污染 pytest 的退出码。
    tmp_home = FALLBACK_ROOT / "tmp"
    tmp_home.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_home)
    os.environ["TEMP"] = str(tmp_home)
    # 只改环境变量不够：pytest 在 configure 之前就调过 gettempdir()，
    # 结果被缓存在 tempfile.tempdir 里，之后 new 出来的 TemporaryDirectory
    # 仍指向不可清理的系统临时目录，退出时抛 PermissionError，把退出码变成 1。
    tempfile.tempdir = str(tmp_home)
    # 每次用全新路径：pytest 会在 session 开始时 rmtree(basetemp)，
    # 复用旧路径会在权限异常时直接失败；新路径不存在，删除是空操作。
    fresh = FALLBACK_ROOT / f"pytest-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    config.option.basetemp = str(fresh)
    print(f"[conftest] 默认临时目录不可用，basetemp 改用 {fresh}")

    def _cleanup(session):  # noqa: ANN001 - pytest hook
        import shutil

        shutil.rmtree(fresh, ignore_errors=True)

    config.add_cleanup(lambda: _cleanup(None))


@pytest.fixture(autouse=True)
def _reset_retrieval_cache():
    """检索缓存是进程级的：每个用例都从空缓存开始，避免上一条用例的结果串进来。

    test_retriever 大量 monkeypatch vectorstore.search / bm25.rank 来构造两路信号，
    而缓存键里的索引指纹在同一台机器上是稳定的，不重置就会出现"这条用例根本没调用
    被替换的函数"这种假绿/假红。
    """
    from contract_agent.retriever import reset_cache

    reset_cache()
    yield
    reset_cache()


@pytest.fixture(autouse=True)
def _reset_llm_breaker():
    """熔断器是进程级的：每个用例从"未熔断"开始，避免用例之间串状态。"""
    from contract_agent.llm import reset_breaker

    reset_breaker()
    yield
    reset_breaker()
