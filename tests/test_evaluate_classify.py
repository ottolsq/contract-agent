"""分类评测：准确率、降级率、域过滤丢失、混淆矩阵。"""

import importlib.util
import json
from pathlib import Path

from contract_agent.classify import ClassifyResult
from contract_agent.evaluation import EvalQuestion

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
spec = importlib.util.spec_from_file_location("evaluate_script_classify", SCRIPT)
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)

LABOR_KEY = ("中华人民共和国劳动合同法", 24)
CIVIL_KEY = ("中华人民共和国民法典", 171)
ARTICLE_DOMAIN = {LABOR_KEY: "labor", CIVIL_KEY: "civil"}


def _question(question_id, contract_type, expected, text="问"):
    return EvalQuestion(
        id=question_id,
        question=text,
        contract_type=contract_type,
        expected=expected,
        note="test",
    )


def _result(contract_type, fallback=False, confidence=0.9):
    return ClassifyResult(
        contract_type=contract_type,
        model_type=None if fallback else contract_type,
        confidence=confidence,
        reason="test",
        rule_type=None,
        rule_hits=(),
        fallback=fallback,
    )


def test_accuracy_counts_exact_match():
    pairs = [
        (_question("a", "internal", (LABOR_KEY,)), _result("internal")),
        (_question("b", "external", (CIVIL_KEY,)), _result("external")),
    ]
    metrics = evaluate._classify_metrics(pairs, ARTICLE_DOMAIN)
    assert metrics["accuracy"] == 1.0
    assert metrics["fallback_rate"] == 0.0


def test_fallback_counts_wrong_but_is_excluded_from_decided_accuracy():
    pairs = [
        (_question("a", "internal", (LABOR_KEY,)), _result("internal")),
        (_question("b", "external", (CIVIL_KEY,)), _result("all", fallback=True)),
    ]
    metrics = evaluate._classify_metrics(pairs, ARTICLE_DOMAIN)
    assert metrics["accuracy"] == 0.5
    assert metrics["decided"] == 1
    assert metrics["decided_accuracy"] == 1.0
    assert metrics["fallback_rate"] == 0.5


def test_wrong_prediction_can_lose_the_answer_domain():
    """classified as external on an internal question: labor is filtered out."""
    pairs = [
        (_question("labor-x", "internal", (LABOR_KEY,)), _result("external")),
    ]
    metrics = evaluate._classify_metrics(pairs, ARTICLE_DOMAIN)
    assert metrics["lost_questions"] == ["labor-x"]
    assert metrics["domain_filter_loss"] == 1.0


def test_fallback_never_loses_domains():
    pairs = [
        (_question("labor-x", "internal", (LABOR_KEY,)), _result("all", fallback=True)),
    ]
    metrics = evaluate._classify_metrics(pairs, ARTICLE_DOMAIN)
    assert metrics["lost_questions"] == []
    assert metrics["domain_filter_loss"] == 0.0


def test_confusion_matrix_shape():
    pairs = [
        (_question("a", "internal", (LABOR_KEY,)), _result("internal")),
        (_question("b", "internal", (LABOR_KEY,)), _result("external")),
        (_question("c", "external", (CIVIL_KEY,)), _result("all", fallback=True)),
    ]
    metrics = evaluate._classify_metrics(pairs, ARTICLE_DOMAIN)
    assert metrics["confusion"]["internal"] == {"internal": 1, "external": 1, "all": 0}
    assert metrics["confusion"]["external"] == {"internal": 0, "external": 0, "all": 1}


async def test_classify_all_degrades_on_single_failure(monkeypatch):
    async def flaky(text, settings):
        if text == "bad":
            raise RuntimeError("boom")
        return _result("internal")

    monkeypatch.setattr(evaluate, "classify", flaky)

    questions = [
        _question("ok", "internal", (LABOR_KEY,), text="ok"),
        _question("bad", "internal", (LABOR_KEY,), text="bad"),
    ]
    pairs = await evaluate._classify_all(questions, None)

    assert pairs[0][1].contract_type == "internal"
    assert pairs[1][1].contract_type == "all"
    assert pairs[1][1].fallback is True
    assert "RuntimeError" in pairs[1][1].reason


def test_classify_policy_is_part_of_comparability():
    """改了分类策略，两次分类评测不能当同配置回归（P2-8）。"""
    from contract_agent.evaluation import CONFIG_KEYS, compare_reports

    old = {"config": {"dataset": "d", "mode": "classify", "classify_policy": "规则冲突才降级"}}
    new = {"config": {"dataset": "d", "mode": "classify", "classify_policy": "规则只记录、默认不否决"}}

    assert "classify_policy" in CONFIG_KEYS
    comparison = compare_reports(old, new)
    assert comparison["comparable"] is False
    assert "classify_policy" in comparison["reason"]


def _write_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    corpus = tmp_path / "laws.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "law": LABOR_KEY[0],
                "article": "第二十四条",
                "article_no": LABOR_KEY[1],
                "chapter": "第四章",
                "text": "竞业限制期限不得超过二年。",
                "domain": "labor",
                "source": "test",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "labor-01",
                "question": "竞业限制最长几年？",
                "contract_type": "internal",
                "expected_articles": [{"law": LABOR_KEY[0], "article_no": LABOR_KEY[1]}],
                "note": "test",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return dataset, corpus


def _run_classify_cli(tmp_path, monkeypatch, **settings_overrides) -> dict:
    from contract_agent.config import Settings

    dataset, corpus = _write_fixtures(tmp_path)
    reports = tmp_path / "reports"

    async def fake_classify(text, settings):
        return ClassifyResult(
            contract_type="internal",
            model_type="internal",
            confidence=0.9,
            reason="test",
            rule_type=None,
            rule_hits=(),
            fallback=False,
        )

    monkeypatch.setattr(evaluate, "classify", fake_classify)
    base = {"_env_file": None, "llm_api_key": "test-key", "warmup_on_startup": False}
    base.update(settings_overrides)
    monkeypatch.setattr(evaluate, "get_settings", lambda: Settings(**base))

    code = evaluate.main(
        [
            "--mode",
            "classify",
            "--dataset",
            str(dataset),
            "--corpus",
            str(corpus),
            "--reports-dir",
            str(reports),
            "--no-compare",
        ]
    )
    assert code == 0
    report_files = list(reports.glob("*.json"))
    assert len(report_files) == 1
    return json.loads(report_files[0].read_text(encoding="utf-8"))


def test_rule_veto_is_recorded_only_when_enabled(tmp_path, monkeypatch):
    """描述性常量翻转开关时不变，所以必须记录生效开关本身（回归：曾因此被当成同配置）。"""
    off_report = _run_classify_cli(tmp_path / "off", monkeypatch)
    on_report = _run_classify_cli(tmp_path / "on", monkeypatch, classify_rule_veto=True)

    assert "classify_rule_veto" not in off_report["config"]
    assert on_report["config"]["classify_rule_veto"] is True


def test_switching_rule_veto_makes_reports_incomparable():
    """CLI 与看板共用 CONFIG_KEYS：翻转开关的两份报告必须拒绝比较。"""
    from contract_agent.evaluation import compare_reports

    off_report = {"config": {"dataset": "d", "mode": "classify", "classify_policy": "同一串描述"}}
    on_report = {
        "config": {
            "dataset": "d",
            "mode": "classify",
            "classify_policy": "同一串描述",
            "classify_rule_veto": True,
        }
    }

    comparison = compare_reports(off_report, on_report)

    assert comparison["comparable"] is False
    assert "classify_rule_veto" in comparison["reason"]


def _previous_classify_report(dataset: Path, *, veto: bool, accuracy: float) -> dict:
    from contract_agent.config import Settings

    config = {
        "dataset": str(dataset),
        "mode": "classify",
        "llm_model": Settings(_env_file=None, llm_api_key="test-key").llm_model,
        "classify_policy": "规则只记录、默认不否决；模型不可用才降级；置信度只记录",
        "generated_at": "2026-01-01T00:00:00",
    }
    if veto:
        config["classify_rule_veto"] = True
    return {
        "config": config,
        "metrics": {
            "questions": 1,
            "accuracy": accuracy,
            "decided_accuracy": accuracy,
            "decided": 1,
            "fallback_rate": 0.0,
            "domain_filter_loss": 0.0,
            "lost_questions": [],
            "confusion": {
                "internal": {"internal": 1, "external": 0, "all": 0},
                "external": {"internal": 0, "external": 0, "all": 0},
            },
        },
        "per_question": [],
    }


def test_classify_cli_compares_against_the_previous_report(tmp_path, monkeypatch, capsys):
    """分类分支曾经写完报告就 return，切换策略重跑时连对比提示都没有（2026-12-08 审查）。"""
    from contract_agent.config import Settings

    dataset, corpus = _write_fixtures(tmp_path)
    reports = tmp_path / "reports"
    reports.mkdir()

    previous = _previous_classify_report(dataset, veto=False, accuracy=0.5)
    (reports / "2026-01-01-000000-eval-classify.json").write_text(
        json.dumps(previous, ensure_ascii=False), encoding="utf-8"
    )

    async def fake_classify(text, settings):
        return ClassifyResult(
            contract_type="internal",
            model_type="internal",
            confidence=0.9,
            reason="test",
            rule_type=None,
            rule_hits=(),
            fallback=False,
        )

    monkeypatch.setattr(evaluate, "classify", fake_classify)
    monkeypatch.setattr(
        evaluate,
        "get_settings",
        lambda: Settings(_env_file=None, llm_api_key="test-key", classify_rule_veto=True),
    )

    code = evaluate.main(
        [
            "--mode",
            "classify",
            "--dataset",
            str(dataset),
            "--corpus",
            str(corpus),
            "--reports-dir",
            str(reports),
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    # 开关不同 → 必须提示不可比，而不是静默
    assert "配置不一致" in output
    assert "classify_rule_veto" in output


def test_classify_cli_prints_metric_deltas_when_configs_match(tmp_path, monkeypatch, capsys):
    from contract_agent.config import Settings

    dataset, corpus = _write_fixtures(tmp_path)
    reports = tmp_path / "reports"
    reports.mkdir()
    previous = _previous_classify_report(dataset, veto=False, accuracy=0.5)
    (reports / "2026-01-01-000000-eval-classify.json").write_text(
        json.dumps(previous, ensure_ascii=False), encoding="utf-8"
    )

    async def fake_classify(text, settings):
        return ClassifyResult(
            contract_type="internal",
            model_type="internal",
            confidence=0.9,
            reason="test",
            rule_type=None,
            rule_hits=(),
            fallback=False,
        )

    monkeypatch.setattr(evaluate, "classify", fake_classify)
    monkeypatch.setattr(
        evaluate,
        "get_settings",
        lambda: Settings(_env_file=None, llm_api_key="test-key"),
    )

    code = evaluate.main(
        [
            "--mode",
            "classify",
            "--dataset",
            str(dataset),
            "--corpus",
            str(corpus),
            "--reports-dir",
            str(reports),
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "accuracy" in output
