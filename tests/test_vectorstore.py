"""向量库：模型校验、句柄失效后的重取、建库去重。"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import uuid
from pathlib import Path

import chromadb
import pytest

from contract_agent import vectorstore
from contract_agent.config import Settings
from contract_agent.laws import Article


class _FakeCollection:
    def __init__(self, metadata: dict, count: int) -> None:
        self.metadata = metadata
        self._count = count

    def count(self) -> int:
        return self._count


def _patch_client(monkeypatch, collection: _FakeCollection) -> None:
    """注入假客户端：这两条测的是我们的元数据校验，不需要真实数据库文件。

    真实 Chroma 会去写 `~/.cache/chroma` 并建 sqlite 文件，在只读用户目录或受限
    沙箱里会直接失败，导致测试从未真正执行到断言。
    """

    class FakeClient:
        def get_or_create_collection(self, **kwargs):
            return collection

    monkeypatch.setattr(chromadb, "PersistentClient", lambda **kwargs: FakeClient())
    vectorstore._collection.cache_clear()


def test_model_mismatch_raises_on_collection_access(monkeypatch):
    monkeypatch.setattr(vectorstore, "dimension", lambda *args, **kwargs: 512)
    _patch_client(
        monkeypatch,
        _FakeCollection(
            {
                "hnsw:space": "cosine",
                vectorstore.META_MODEL: "some-other-model",
                vectorstore.META_DIM: 3,
            },
            count=1,
        ),
    )
    settings = Settings(_env_file=None, chroma_dir="unused-chroma")

    with pytest.raises(RuntimeError, match="重建索引"):
        vectorstore.get_collection(settings)


def test_empty_index_skips_model_check(monkeypatch):
    monkeypatch.setattr(vectorstore, "dimension", lambda *args, **kwargs: 512)
    _patch_client(monkeypatch, _FakeCollection({}, count=0))
    settings = Settings(_env_file=None, chroma_dir="unused-chroma")

    # 空库不校验，允许首次建库；不应抛错
    assert vectorstore.count(settings) == 0


def test_search_refreshes_stale_handle(monkeypatch):
    calls = {"count": 0}

    class FakeCollection:
        def query(self, **kwargs):
            return {"metadatas": [[]], "documents": [[]], "distances": [[]]}

    not_found = type("NotFoundError", (Exception,), {})

    def fake_get_collection(settings=None, model_name=vectorstore.MODEL_NAME):
        calls["count"] += 1
        if calls["count"] == 1:
            raise not_found("Collection [dead-uuid] does not exist")
        return FakeCollection()

    monkeypatch.setattr(vectorstore, "get_collection", fake_get_collection)
    monkeypatch.setattr(
        vectorstore, "_collection", types.SimpleNamespace(cache_clear=lambda: None)
    )

    assert vectorstore.search([0.0, 0.0, 0.0]) == []
    assert calls["count"] == 2


def test_search_propagates_unrelated_errors(monkeypatch):
    def fake_get_collection(settings=None, model_name=vectorstore.MODEL_NAME):
        raise ValueError("boom")

    monkeypatch.setattr(vectorstore, "get_collection", fake_get_collection)

    with pytest.raises(ValueError, match="boom"):
        vectorstore.search([0.0, 0.0, 0.0])


def _load_build_index():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_index.py"
    spec = importlib.util.spec_from_file_location("build_index", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dedupe_keeps_first_occurrence():
    module = _load_build_index()
    first = Article(
        law="L", article="第一条", article_no=1, chapter="", text="a", source="s", domain="labor"
    )
    duplicate = Article(
        law="L", article="第一条之二", article_no=1, chapter="", text="b", source="s", domain="labor"
    )
    second = Article(
        law="L", article="第二条", article_no=2, chapter="", text="c", source="s", domain="labor"
    )

    result = module.dedupe([first, duplicate, second])

    assert [item.text for item in result] == ["a", "c"]


def test_unopenable_chroma_reports_path_and_hint(monkeypatch):
    """Chroma 只抛 code: 14 时，我们至少要告诉用户是哪个目录、下一步做什么。"""

    def boom(**kwargs):
        raise RuntimeError("code: 14 — unable to open database file")

    monkeypatch.setattr(chromadb, "PersistentClient", boom)
    vectorstore._collection.cache_clear()
    settings = Settings(_env_file=None, chroma_dir="unwritable-chroma")

    with pytest.raises(RuntimeError) as excinfo:
        vectorstore.get_collection(settings)

    message = str(excinfo.value)
    assert "unwritable-chroma" in message
    assert "build_index.py --rebuild" in message


def test_diagnose_dir_reports_each_layer():
    directory = Path.cwd()
    findings = vectorstore.diagnose_dir(str(directory))
    if "目录不可写" in findings:
        pytest.skip("当前环境工作目录不可写")
    assert "目录可写" in findings
    assert "标准库 sqlite 可建库" in findings


def test_chroma_failure_hints_at_lock_or_sandbox(monkeypatch):
    """目录和标准库 sqlite 都正常时，提示问题在 Chroma 依赖的锁定/WAL 层。"""

    def boom(**kwargs):
        raise RuntimeError("code: 14")

    monkeypatch.setattr(chromadb, "PersistentClient", boom)
    monkeypatch.setattr(
        vectorstore, "diagnose_dir", lambda path: ["目录可写", "标准库 sqlite 可建库"]
    )
    vectorstore._collection.cache_clear()
    settings = Settings(_env_file=None, chroma_dir="some-chroma")

    with pytest.raises(RuntimeError) as excinfo:
        vectorstore.get_collection(settings)

    message = str(excinfo.value)
    assert "锁定/WAL" in message
    assert "some-chroma" in message


def test_chroma_failure_names_the_failing_layer(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("code: 14")

    monkeypatch.setattr(chromadb, "PersistentClient", boom)
    monkeypatch.setattr(
        vectorstore,
        "diagnose_dir",
        lambda path: ["目录不可写：PermissionError"],
    )
    vectorstore._collection.cache_clear()
    settings = Settings(_env_file=None, chroma_dir="some-chroma")

    with pytest.raises(RuntimeError) as excinfo:
        vectorstore.get_collection(settings)

    assert "目录不可写" in str(excinfo.value)
    assert "先解决上面这一层" in str(excinfo.value)


def test_ensure_writable_temp_switches_when_tmp_unusable(monkeypatch):
    """TMP 指向不存在的目录时，切到索引旁边的可写目录。"""
    import shutil

    scratch = Path("data/tmp") / f"pytest-{uuid.uuid4().hex[:8]}"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir()
    try:
        monkeypatch.setenv("TMP", str(scratch / "missing"))
        result = vectorstore.ensure_writable_temp(str(scratch / "index"))
        assert result is not None
        assert Path(os.environ["TMP"]).is_dir()
        assert vectorstore._dir_writable(os.environ["TMP"])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_ensure_writable_temp_keeps_usable_tmp(monkeypatch):
    monkeypatch.setenv("TMP", str(Path.cwd()))
    assert vectorstore.ensure_writable_temp(str(Path.cwd() / "data" / "chroma")) is None
    assert os.environ["TMP"] == str(Path.cwd())


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="这是 Windows 的机制：SQLite 只为临时文件读 TMP；POSIX 上认 TMPDIR / P_tmpdir，"
    "把 TMP 指向坏目录不会让它失败，复现不了 code:14",
)
def test_bad_tmp_causes_chroma_failure_and_fallback_fixes_it(monkeypatch):
    """复现 code:14 的机制：TMP 不可用 → Chroma 失败；切换后可正常写入。"""
    import shutil

    scratch = Path("data/tmp") / f"pytest-{uuid.uuid4().hex[:8]}"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir()
    try:
        monkeypatch.setenv("TMP", str(scratch / "missing"))
        with pytest.raises(Exception) as excinfo:
            chromadb.PersistentClient(path=str(scratch / "before")).get_or_create_collection(
                name="probe", embedding_function=None
            )
        assert "14" in str(excinfo.value) or "unable to open" in str(excinfo.value)

        vectorstore.ensure_writable_temp(str(scratch / "after"))
        collection = chromadb.PersistentClient(
            path=str(scratch / "after")
        ).get_or_create_collection(name="probe", embedding_function=None)
        collection.add(ids=["a"], embeddings=[[0.1, 0.2]], documents=["x"])
        assert collection.count() == 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_temp_note_falls_back_to_the_interpreter_temp_dir(monkeypatch, tmp_path):
    """TMP/TEMP/TMPDIR 都没设时，要问解释器而不是直接判"不可写"。

    Linux CI 上 TMP 与 TEMP 通常为空，只读这两个变量会把可写的 /tmp 报成不可写，
    于是"锁定/WAL"这条提示永远进不去——CI 上就是这么挂的。
    """
    for name in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(vectorstore.tempfile, "gettempdir", lambda: str(tmp_path))

    note = vectorstore._temp_note()

    assert str(tmp_path) in note
    assert "（可写）" in note


def test_ensure_writable_temp_sets_every_platform_variable(monkeypatch, tmp_path):
    """切换时三个变量都要设：只设 TMP 在 Linux 上不生效。"""
    bad = tmp_path / "missing"
    monkeypatch.setenv("TMP", str(bad))
    monkeypatch.setenv("TEMP", str(bad))
    monkeypatch.delenv("TMPDIR", raising=False)

    result = vectorstore.ensure_writable_temp(str(tmp_path / "chroma"))

    assert result is not None
    for name in ("TMP", "TEMP", "TMPDIR"):
        assert os.environ[name] == result
    assert vectorstore._dir_writable(result)
