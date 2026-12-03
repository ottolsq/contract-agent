"""自检：当前环境能否用 Chroma 打开向量库。

用法（在 contract-agent/ 下）：

    uv run python scripts/check_vectorstore.py

退出码 0 表示可用于审查；1 表示环境不满足，输出里会指出卡在哪一层。
不修改现有索引：临时库写在 data/tmp 下，用完删除。
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contract_agent import vectorstore
from contract_agent.config import get_settings


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    chroma_dir = str(settings.chroma_dir)
    print(f"索引目录：{chroma_dir}")
    print(f"TMP（检查前）：{vectorstore._temp_note()}")

    switched = vectorstore.ensure_writable_temp(chroma_dir)
    if switched:
        print(f"TMP 不可用，已切换到：{switched}")
    else:
        print("TMP 可用，无需切换")

    findings = vectorstore.diagnose_dir(chroma_dir)
    print("目录检查：" + "；".join(findings))

    probe = Path(chroma_dir).resolve().parent / "tmp" / f"check-{uuid.uuid4().hex[:8]}"
    probe.parent.mkdir(parents=True, exist_ok=True)
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(probe))
        collection = client.get_or_create_collection(name="check", embedding_function=None)
        collection.add(ids=["a"], embeddings=[[0.1, 0.2]], documents=["x"])
        print(f"写入探针：OK（{collection.count()} 条，目录 {probe}）")
    except Exception as exc:  # noqa: BLE001 - 自检要把原因原样打出来
        print(f"写入探针：FAIL {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
        return 1
    finally:
        import shutil

        shutil.rmtree(probe, ignore_errors=True)

    if Path(chroma_dir).exists():
        try:
            print(f"现有索引：{vectorstore.count(settings)} 条，可正常打开")
        except Exception as exc:  # noqa: BLE001
            print(f"现有索引：FAIL {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
            return 1
    else:
        print("现有索引：不存在（首次使用需跑 scripts/build_index.py --rebuild）")

    print("结论：当前环境可以使用向量库。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
