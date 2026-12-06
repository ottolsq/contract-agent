"""lint 门禁：ruff 必须按 pyproject 的配置零告警。

缺 ruff 时直接失败而不是 skip——跳过等于没检查，而这项检查存在的理由
正是"人不会每次都记得跑"。ruff 在 dev 依赖组里，`uv run pytest` 会带上。

配置在 pyproject.toml 的 [tool.ruff.lint]。规则集刻意选了窄的一组：
本项目大量用宽泛 except 做降级，强上 BLE001 会逼出一片 noqa，反而看不见真问题。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_ruff_reports_nothing():
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "."],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )

    assert result.returncode == 0, (
        "ruff 有告警（或没有安装）：\n" + result.stdout + result.stderr
    )
