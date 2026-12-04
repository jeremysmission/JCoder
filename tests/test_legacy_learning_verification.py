"""Real legacy SQLite rows cannot re-enter production as checked successes."""
import sqlite3
from types import SimpleNamespace

import pytest

from agent.bridge import AgentBridge
from core.experience_replay import ExperienceStore
from core.learning_digest import collect_whats_new, format_whats_new, study_candidates
from core.outcome_verification import OutcomeEvidence
from core.procedural_memory import ProceduralExperience, ProceduralMemory


def stores(tmp_path):
    exp = ExperienceStore(str(tmp_path / "exp.db"))
    proc = ProceduralMemory(str(tmp_path / "proc.db"))
    task = "Explain caching behavior"
    # No verification_json/metadata evidence: these are actual legacy rows.
    exp.store("legacy", task, "def caching():\n    return unverified_result\n# legacy", [], 1)
    with sqlite3.connect(proc._path) as conn:
        conn.execute("INSERT INTO experiences VALUES (?, ?, ?, ?, ?, ?)",
                     (proc.state_key(task), "skip tests", "unverified procedural answer", 1, "{}", 1))
    return task, exp, proc


def test_legacy_rows_browsable_but_never_labeled_worked(tmp_path):
    task, exp, proc = stores(tmp_path)
    assert len(exp.recent()) == len(proc.recent()) == 1
    assert proc.recall(proc.state_key(task))[0].success is True  # original value preserved
    found = collect_whats_new(experience=exp, procedural=proc)
    assert {f.kind for f in found} == {"unverified"}
    assert study_candidates(found) == []  # unknown is not an observed failure
    text = format_whats_new(found)
    assert "unverified" in text and "[worked," not in text and "skip tests worked" not in text
    assert collect_whats_new(experience=exp, procedural=proc, verified_only=True) == []


def test_production_prompt_cannot_bypass_verified_filter_via_digest(tmp_path):
    task, exp, proc = stores(tmp_path)
    agent = SimpleNamespace(_system_prompt="base")
    bridge = AgentBridge(agent, experience_store=exp, procedural_memory=proc, learned_context=True)
    assert bridge.recall_procedures(task) == []
    assert bridge.learned_context(task, include_whats_new=True) == ""
    assert bridge.prime_agent(task, include_whats_new=True) == ""
    assert agent._system_prompt == "base"
    assert "unverified" in bridge.whats_new_text()  # explicit browsing is preserved


@pytest.mark.parametrize("success", [True, False])
def test_verified_procedural_outcomes_use_evidence_and_survive_filters(tmp_path, success):
    task, exp, proc = stores(tmp_path)
    evidence = OutcomeEvidence("passed" if success else "failed", "fixture:oracle", True)
    proc.store(ProceduralExperience(proc.state_key(task), "checked procedure", "checked result",
               not success, metadata={"verification": evidence.to_dict()}))
    with sqlite3.connect(proc._path) as conn:
        conn.execute("UPDATE experiences SET timestamp=32503680000 WHERE action='skip tests'")
    # Deliberately contradictory legacy success bit cannot override evidence.
    found = proc.recall_ranked(proc.state_key(task), verified_only=True)
    assert len(found) == 1 and found[0].verification.reward == float(success)
    assert len(proc.recall(proc.state_key(task), max_results=1, verified_only=True)) == 1
    assert len(proc.recent(limit=1, verified_only=True)) == 1
    bridge = AgentBridge(SimpleNamespace(_system_prompt="base"), procedural_memory=proc)
    text = bridge.learned_context(task, include_whats_new=True)
    assert ("checked procedure worked" if success else "checked procedure did NOT work") in text
    assert "skip tests" not in text


@pytest.mark.parametrize("raw", [{}, {"verdict": "passed"},
    {"verdict": "passed", "verifier_id": "model", "independent": False},
    {"verdict": "passed", "verifier_id": "oracle", "independent": "false"},
    {"verdict": "unknown", "verifier_id": "oracle", "independent": True}, True])
def test_malformed_or_unknown_metadata_never_passes_procedural_filter(tmp_path, raw):
    proc = ProceduralMemory(str(tmp_path / "proc.db"))
    proc.store(ProceduralExperience("k", "legacy", "claimed correct", True,
                                   metadata={"verification": raw}))
    assert proc.recall("k")[0].verification.reward is None
    assert proc.recall("k", verified_only=True) == []


def test_checked_experience_failure_is_not_rewritten_as_worked(tmp_path):
    exp = ExperienceStore(str(tmp_path / "exp.db"))
    exp.store("bad", "Explain caching behavior", "def bad(): return 1", [], 1,
              fail_count=1, verification=OutcomeEvidence("passed", "fixture:partial-check", True))
    found = collect_whats_new(experience=exp, verified_only=True)
    assert [f.kind for f in found] == ["failed"]
