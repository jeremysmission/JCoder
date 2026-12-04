"""Offline protected-check regressions; no model/backend calls."""
import subprocess

import pytest

from core.outcome_verification import OutcomeEvidence
from scripts import flywheel_experiment as fx


class ScriptedChat:
    native = False
    model = "offline-fixture"

    def __init__(self, answer):
        self.answer = answer

    def complete(self, *args, **kwargs):
        return self.answer

    def describe(self):
        return "offline fixture"


def task(test_code="assert solve() == 42\nprint('PASS')"):
    return fx.Challenge("fixture", "Protected answer", "Return 42", "hard",
                        "testing", test_code, "solve")


@pytest.mark.parametrize("code, expected", [
    ("def solve(): return 42", True),
    ("def solve(): return 41", False),
    ("print('PASS')\nraise SystemExit(0)", False),
    ("print('PASS')\ndef solve(): return 41", False),
    ("def solve(): raise SystemExit(0)", False),
])
def test_only_completed_protected_checks_create_determinate_evidence(code, expected):
    result = fx.run_challenge(task(), chat=ScriptedChat(code))
    evidence = OutcomeEvidence(**result["verification"])
    assert result["passed"] is expected
    assert evidence.reward == float(expected)
    assert evidence.verifier_id.startswith("host:core.playbook_gate.check:")


def test_print_only_oracle_is_unknown():
    result = fx.run_challenge(task("print('PASS')"),
                              chat=ScriptedChat("def solve(): return 42"))
    assert result["passed"] is False
    assert OutcomeEvidence(**result["verification"]).reward is None


def test_actual_gate_timeout_is_unknown_end_to_end(monkeypatch):
    from scripts import sandbox_exec

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fixture", 10)

    monkeypatch.setattr(sandbox_exec, "run_isolated", timeout)
    result = fx.run_challenge(task(), chat=ScriptedChat("def solve(): return 42"))
    assert result["passed"] is False
    assert OutcomeEvidence(**result["verification"]).reward is None
    assert "inconclusive" in result["error"]


def test_program_gate_timeout_is_unknown(monkeypatch):
    from core.playbook_gate import GateTask, check
    from scripts import sandbox_exec

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fixture", 10)

    monkeypatch.setattr(sandbox_exec, "run_isolated", timeout)
    verdict, detail = check("print(42)", GateTask("program", "p", "d", "", "",
                            io_tests=[{"input": "", "output": "42"}]))
    assert verdict is None
    assert "inconclusive" in detail


@pytest.mark.parametrize("failure", ["unknown", "timeout", "unavailable"])
def test_unexecuted_or_inconclusive_checks_do_not_create_negative_lessons(
        tmp_path, monkeypatch, failure):
    from core import playbook_gate
    from core.experience_replay import ExperienceStore

    def unavailable(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("fixture", 10)
        if failure == "unavailable":
            raise OSError("fixture unavailable")
        return None, "No valid oracle configured"

    monkeypatch.setattr(playbook_gate, "check", unavailable)
    monkeypatch.setattr(fx, "BANK_A", [task()])
    monkeypatch.setattr(fx, "BANK_B", [task()])
    report = fx.run_experiment(str(tmp_path), chat=ScriptedChat("def solve(): return 42"))
    assert report["lessons_stored"] == 0
    assert report["bank_a_unknown"] == report["bank_b_unknown"] == 1
    assert ExperienceStore(str(tmp_path / "experience.db")).stats()["total"] == 0
    assert all(OutcomeEvidence(**r["verification"]).reward is None
               for bank in ("bank_a_results", "bank_b_results") for r in report[bank])


def test_generation_failure_is_unknown_and_experiment_does_not_crash(tmp_path, monkeypatch):
    class BrokenChat(ScriptedChat):
        def complete(self, *args, **kwargs):
            raise RuntimeError("offline generation failed")

    monkeypatch.setattr(fx, "BANK_A", [task()])
    monkeypatch.setattr(fx, "BANK_B", [task()])
    report = fx.run_experiment(str(tmp_path), chat=BrokenChat(""))
    assert report["lessons_stored"] == 0
    assert report["bank_a_unknown"] == report["bank_b_unknown"] == 1


def test_evidence_corresponds_to_full_executed_candidate():
    code = "# padding\n" * 600 + "def solve(): return 42"
    result = fx.run_challenge(task(), chat=ScriptedChat(code))
    assert result["passed"] is True
    assert result["code"] == code
    assert len(result["code"]) > 5000
