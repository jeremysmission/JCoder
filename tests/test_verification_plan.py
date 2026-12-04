"""Exercise real host checks, including fake PASS, tampering and wrong task."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from core.verification_plan import VerificationPlan


def make_plan(tmp_path, code, **overrides):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    checker = tmp_path / "check.py"
    checker.write_text(code, encoding="utf-8")
    config = {"version": 1, "task": "write answer 42", "verifier_id": "fixture-protected-file-v1",
              "command": ["{python}", "-I", "{plan_dir}/check.py", "{workspace}"],
              "timeout_seconds": 5,
              "protected_files": [{"path": "check.py", "sha256": hashlib.sha256(checker.read_bytes()).hexdigest()}],
              **overrides}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(config))
    return VerificationPlan(plan, task=config["task"], workspace=workspace), workspace, checker, plan


def test_real_artifact_check_overrules_fluent_completion(tmp_path):
    check, work, _, _ = make_plan(tmp_path, "from pathlib import Path\nimport sys\np=Path(sys.argv[1])/'answer.txt'\nraise SystemExit(0 if p.exists() and p.read_text()=='42' else 1)\n")
    fake_result = type("Result", (), {"success": True, "summary": "I verified that it is correct"})()
    assert check("write answer 42", fake_result).reward == 0.0
    (work / "answer.txt").write_text("42")
    evidence = check("write answer 42", fake_result)
    assert evidence.reward == 1.0 and evidence.artifacts


def test_pass_text_cannot_replace_checker_exit_status(tmp_path):
    check, *_ = make_plan(tmp_path, "print('PASS')\nraise SystemExit(1)\n")
    assert check("write answer 42", None).reward == 0.0


@pytest.mark.parametrize("kind", ["checker", "plan", "delete"])
def test_tampering_or_missing_check_stays_unknown(tmp_path, kind):
    check, _, checker, plan = make_plan(tmp_path, "raise SystemExit(0)\n")
    if kind == "checker":
        checker.write_text("print('PASS')\n")
    elif kind == "plan":
        plan.write_text("{}")
    else:
        checker.unlink()
    assert check("write answer 42", None).reward is None


def test_tampering_during_execution_is_unknown(tmp_path):
    check, *_ = make_plan(tmp_path, "from pathlib import Path\nPath(__file__).write_text('changed')\n")
    assert check("write answer 42", None).reward is None


def test_retargeted_protected_file_alias_is_unknown(tmp_path):
    _, work, checker, plan = make_plan(tmp_path, "raise SystemExit(1)\n")
    original = tmp_path / "original.py"
    checker.rename(original)
    replacement = tmp_path / "replacement.py"
    replacement.write_text("raise SystemExit(0)\n")
    try:
        checker.symlink_to(original)
    except OSError as exc:
        pytest.skip(f"OS does not permit test symlinks: {exc}")
    check = VerificationPlan(plan, task="write answer 42", workspace=work)
    assert check("write answer 42", None).reward == 0.0
    checker.unlink()
    checker.symlink_to(replacement)
    assert check("write answer 42", None).reward is None


def test_timeout_and_launch_failure_are_not_failed_answers(tmp_path, monkeypatch):
    check, *_ = make_plan(tmp_path, "raise SystemExit(0)\n")
    def timeout(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 5)
    monkeypatch.setattr(subprocess, "run", timeout)
    assert check("write answer 42", None).reward is None
    def unavailable(*a, **k):
        raise OSError("not installed")
    monkeypatch.setattr(subprocess, "run", unavailable)
    assert check("write answer 42", None).reward is None


def test_unrelated_task_cannot_get_credit_from_this_check(tmp_path):
    check, *_ = make_plan(tmp_path, "raise SystemExit(0)\n")
    assert check("some other task", None).reward is None


def test_exit_two_means_checker_error_not_wrong_answer(tmp_path):
    check, *_ = make_plan(tmp_path, "raise SystemExit(2)\n")
    assert check("write answer 42", None).verdict == "unknown"


def test_bad_hash_rejected_before_agent_can_start(tmp_path):
    with pytest.raises(ValueError, match="hash mismatch"):
        make_plan(tmp_path, "pass", protected_files=[{"path": "check.py", "sha256": "0" * 64}])


def test_hashing_does_not_require_python_311_file_digest(tmp_path, monkeypatch):
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    check, *_ = make_plan(tmp_path, "raise SystemExit(0)\n")
    assert check("write answer 42", None).reward == 1.0


@pytest.mark.parametrize("timeout", [True, float("nan"), float("inf"), 0, 301])
def test_invalid_timeout_rejected(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        make_plan(tmp_path, "pass", timeout_seconds=timeout)


@pytest.mark.parametrize("checker_exit,expected_status,verdict", [(0, 0, "passed"), (1, 1, "failed"), (2, 2, "unknown")])
def test_cli_reports_verification_separately_from_loop_completion(tmp_path, monkeypatch, checker_exit, expected_status, verdict):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from click.testing import CliRunner
    from agent.bridge import AgentBridge
    from agent.core import AgentResult
    import cli.agent_cmd as module

    _, work, _, plan = make_plan(tmp_path, f"raise SystemExit({checker_exit})\n")
    result = AgentResult(True, "I completed the task", iterations=1)
    agent = MagicMock()
    agent.run.return_value = result
    bridge = AgentBridge(agent)
    stack = {"agent": agent, "bridge": bridge, "backend": SimpleNamespace(model="fake"),
             "config": SimpleNamespace(mode="agent", provider="test", model="fake", backend="fake", max_iterations=1)}
    monkeypatch.setattr(module, "_build_stack", lambda *a, **kw: stack)
    monkeypatch.setattr(module, "_prime", lambda *a, **kw: None)
    monkeypatch.setattr(module, "_print_session_id", lambda *a, **kw: None)
    invoked = CliRunner().invoke(module.run, ["write answer 42", "--working-dir", str(work),
                                             "--verification-plan", str(plan)])
    assert invoked.exit_code == expected_status, invoked.output
    assert "COMPLETED" in invoked.output and "Outcome verification:" in invoked.output
    assert verdict in invoked.output and result.verification.verdict == verdict


def test_wrong_task_plan_stops_before_stack_or_model_creation(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from click.testing import CliRunner
    import cli.agent_cmd as module
    _, work, _, plan = make_plan(tmp_path, "raise SystemExit(0)\n")
    build = MagicMock()
    monkeypatch.setattr(module, "_build_stack", build)
    invoked = CliRunner().invoke(module.run, ["unrelated task", "--working-dir", str(work),
                                             "--verification-plan", str(plan)])
    assert invoked.exit_code != 0 and "exact task" in invoked.output
    build.assert_not_called()
