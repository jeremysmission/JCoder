"""A model saying 'done' must not become independently verified experience."""
from unittest.mock import MagicMock
import sqlite3

import pytest

from agent.bridge import AgentBridge
from agent.core import AgentResult
from core.outcome_verification import OutcomeEvidence
from core.telemetry import QueryEvent, TelemetryStore


def test_unverified_completion_records_activity_without_correctness_credit():
    stores = {name: MagicMock() for name in ["experience_store", "meta_cognitive", "memory",
                                             "procedural_memory", "qd_archive", "telemetry"]}
    bridge = AgentBridge(MagicMock(), **stores)
    result = AgentResult(success=True, summary="I am certain everything is correct.")
    bridge.on_task_complete("fix calculation", result)
    assert result.success is True and result.verification.reward is None
    for name, method in [("experience_store", "store"), ("meta_cognitive", "report_outcome"),
                         ("memory", "ingest_task_result"), ("procedural_memory", "store"),
                         ("qd_archive", "add")]:
        getattr(stores[name], method).assert_not_called()
    event = stores["telemetry"].log.call_args.args[0]
    assert event.confidence is None and event.outcome_verdict == "unknown"


def test_host_verifier_checks_actual_artifact_despite_fluent_success(tmp_path):
    answer = tmp_path / "answer.txt"
    answer.write_text("3")
    def verifier(task, result):
        return OutcomeEvidence("passed" if answer.read_text() == "4" else "failed",
                               "protected-arithmetic-oracle-v1", True, artifacts=(str(answer),))
    experience = MagicMock()
    bridge = AgentBridge(MagicMock(), experience_store=experience, outcome_verifier=verifier)
    result = AgentResult(success=True, summary="The answer is correct.")
    bridge.on_task_complete("compute two plus two", result)
    stored = experience.store.call_args.kwargs
    assert stored["negative"] is True and stored["confidence"] == 0
    assert stored["verification"].verifier_id == "protected-arithmetic-oracle-v1"
    assert result.success is True and result.verification.reward == 0


def test_checked_slow_work_does_not_lose_correctness_confidence():
    store = MagicMock()
    result = AgentResult(True, "def correct(): return 4", iterations=80,
                         verification=OutcomeEvidence("passed", "host-oracle", True))
    AgentBridge(MagicMock(), experience_store=store).on_task_complete("compute result", result)
    assert store.store.call_args.kwargs["confidence"] == 1


def test_configured_host_check_runs_even_with_existing_typed_claim():
    result = AgentResult(True, "done", verification=OutcomeEvidence("passed", "earlier-check", True))
    verifier = MagicMock(return_value=OutcomeEvidence("failed", "current-host-check", True))
    AgentBridge(MagicMock(), outcome_verifier=verifier).on_task_complete("current task", result)
    verifier.assert_called_once()
    assert result.verification.verifier_id == "current-host-check"
    assert result.verification.reward == 0.0


def test_rag_activity_does_not_fabricate_measured_confidence():
    telemetry = MagicMock()
    wrapped = AgentBridge(MagicMock(), telemetry=telemetry).wrap_rag_callback(lambda _: "passage")
    assert wrapped("question") == "passage"
    assert telemetry.log.call_args.args[0].confidence is None


@pytest.mark.parametrize("verifier", [lambda *_: True, lambda *_: {"passed": True}])
def test_untyped_verifier_claim_does_not_establish_truth(verifier):
    store = MagicMock()
    result = AgentResult(True, "done")
    AgentBridge(MagicMock(), experience_store=store, outcome_verifier=verifier).on_task_complete("x", result)
    assert result.verification.reward is None
    store.store.assert_not_called()


def test_telemetry_preserves_unknown_and_does_not_relabel_legacy_rows(tmp_path):
    path = tmp_path / "events.db"
    # An old-format table must survive migration with its original confidence.
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE query_events (query_id TEXT PRIMARY KEY, query_text TEXT NOT NULL, "
                "timestamp REAL NOT NULL, retrieval_latency_ms REAL, generation_latency_ms REAL, "
                "chunk_ids_json TEXT, chunk_scores_json TEXT, source_files_json TEXT, answer_snippet TEXT, "
                "confidence REAL, reflection_relevant REAL, reflection_supported REAL, "
                "reflection_useful REAL, feedback TEXT)")
    con.execute("INSERT INTO query_events (query_id,query_text,timestamp,confidence) VALUES ('old','x',1,1)")
    con.commit(); con.close()
    store = TelemetryStore(str(path))
    try:
        store.log(QueryEvent("unknown", "x", 2))
        store.log(QueryEvent("checked", "x", 3, confidence=1, outcome_verdict="passed",
                             verifier_id="oracle-v1", outcome_independent=True))
        rows = {row.query_id: row for row in store.recent()}
        assert rows["unknown"].confidence is None
        assert rows["old"].confidence == 1 and rows["old"].outcome_verdict == "unknown"
        assert store.stats()["verified_outcomes"] == 1
        assert store.stats()["unknown_outcomes"] == 2
        assert store.stats()["measured_confidence_count"] == 2
        assert "unknown" not in {row.query_id for row in store.low_confidence_queries()}
    finally:
        store.close()
