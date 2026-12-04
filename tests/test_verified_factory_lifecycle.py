"""Public factory/CLI lifecycle contracts; scripted backend, real file oracle/SQLite.

No model inference, network, training or production data is used.
"""
from pathlib import Path
import copy
import hashlib
import json

import pytest


def lean_config(work):
    from agent.config_loader import AgentConfig
    return AgentConfig(backend="openai", model="unused-configured-model",
                       endpoint="http://127.0.0.1:65501/v1", working_dir=str(work),
                       memory_enabled=False, federated_enabled=False,
                       session_enabled=False, logging_enabled=False,
                       embedder_enabled=False, skills={"enabled": False},
                       max_iterations=4, max_tokens_budget=10000)


def isolate_factory(monkeypatch, tmp_path):
    from agent import bridge_factory as factory
    monkeypatch.setenv("JCODER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("JCODER_DATA", str(tmp_path / "home/data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(factory, "_get_self_learning_config", lambda: {
        "pipeline_enabled": False, "continual_learner_enabled": False,
        "active_learner_model_calls": False, "playbook_enabled": False,
        "learned_context": True,
    })
    return factory


def test_explicit_backend_is_used_without_constructing_unused_backend(tmp_path, monkeypatch):
    from agent import llm_backend
    factory = isolate_factory(monkeypatch, tmp_path)
    supplied = object()
    def forbidden(**kwargs):
        raise AssertionError("unused configured backend constructed")
    monkeypatch.setattr(llm_backend, "create_backend", forbidden)
    agent, bridge = factory.create_wired_agent(lean_config(tmp_path), backend=supplied)
    assert agent._backend is supplied and bridge.agent is agent


class ScriptedBackend:
    """A transport test double: proves wiring, never real-model improvement."""
    model = "scripted-offline"
    def __init__(self, needs_reference=False, marker="RECORDED_CORRECTION", distill_rule=None,
                 before_first=None):
        self.needs_reference = needs_reference
        self.marker = marker
        self.distill_rule = distill_rule
        self.before_first = before_first
        self.calls = []
        self.saw_reference = False

    def chat(self, messages, **kwargs):
        from agent.llm_backend import ChatResponse, ToolCall
        self.calls.append(copy.deepcopy(messages))
        if self.distill_rule and kwargs.get("tools") is None and len(messages) == 1:
            return ChatResponse(content=json.dumps([{"rule": self.distill_rule,
                                                    "scope": "global", "kind": "do"}]))
        if len(self.calls) == 1:
            if self.before_first:
                self.before_first()
            self.saw_reference = any(self.marker in str(m.get("content", ""))
                                     for m in messages if m.get("role") == "system")
            number = "42" if not self.needs_reference or self.saw_reference else "41"
            return ChatResponse(tool_calls=[ToolCall("fixture-write", "write_file",
                                {"path": "answer.txt", "content": number})],
                                input_tokens=10, output_tokens=10)
        return ChatResponse(content="RECORDED_CORRECTION: def solution(): return 42",
                            input_tokens=10, output_tokens=10)


def protected_plan(tmp_path, task, work):
    checker = tmp_path / "protected_check.py"
    checker.write_text("from pathlib import Path\nimport sys\np=Path(sys.argv[1])/'answer.txt'\nraise SystemExit(0 if p.is_file() and p.read_text()=='42' else 1)\n")
    plan = tmp_path / "verification.json"
    plan.write_text(json.dumps({"version": 1, "task": task,
        "verifier_id": "fixture-file-answer42-v1", "timeout_seconds": 5,
        "command": ["{python}", "-I", "{plan_dir}/protected_check.py", "{workspace}"],
        "protected_files": [{"path": checker.name,
            "sha256": hashlib.sha256(checker.read_bytes()).hexdigest()}]}))
    return plan


def test_public_cli_factory_grade_persist_and_fresh_action(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from agent import config_loader, llm_backend
    from cli.agent_cmd import agent_cmd
    from core.procedural_memory import ProceduralMemory
    factory = isolate_factory(monkeypatch, tmp_path)
    work = tmp_path / "work"; work.mkdir()
    task = "Write answer.txt containing exactly the decimal number 42"
    plan = protected_plan(tmp_path, task, work)
    monkeypatch.setattr(config_loader, "load_agent_config", lambda **kwargs: lean_config(work))
    monkeypatch.setattr(config_loader, "resolve_api_key", lambda cfg: "")
    backends = [ScriptedBackend(), ScriptedBackend(needs_reference=True)]
    queue = iter(backends)
    monkeypatch.setattr(llm_backend, "create_backend", lambda **kwargs: next(queue))
    command = ["run", task, "--backend", "openai", "--model", "scripted-offline",
               "--endpoint", "http://127.0.0.1:65501/v1", "--working-dir", str(work),
               "--verification-plan", str(plan)]
    first = CliRunner().invoke(agent_cmd, command)
    assert first.exit_code == 0, first.output + repr(first.exception)
    assert "Outcome verification: passed" in first.output
    assert (work / "answer.txt").read_text() == "42"
    memory = ProceduralMemory(factory._db("_procedural_memory/memory.db"))
    stored = memory.recall_ranked(memory.state_key(task), verified_only=True)
    assert len(stored) == 1 and stored[0].verification.reward == 1.0
    assert stored[0].verification.verifier_id == "fixture-file-answer42-v1"
    assert "RECORDED_CORRECTION" in stored[0].outcome
    (work / "answer.txt").unlink()
    second = CliRunner().invoke(agent_cmd, command)
    assert second.exit_code == 0, second.output + repr(second.exception)
    assert backends[1].saw_reference
    assert (work / "answer.txt").read_text() == "42"
    assert backends[0] is not backends[1]
    (tmp_path / "LIFECYCLE_RESULT.json").write_text(json.dumps({
        "route": "public Click agent run -> real _build_stack -> real factory -> Agent/tool -> VerificationPlan -> bridge -> SQLite -> fresh factory/Agent",
        "scripted_transport_not_model_inference": True,
        "learned_context_explicitly_enabled_in_fixture": True,
        "seed_cli_exit": first.exit_code, "fresh_cli_exit": second.exit_code,
        "verdict": stored[0].verification.verdict,
        "verifier_id": stored[0].verification.verifier_id,
        "persisted_reward": stored[0].verification.reward,
        "fresh_system_prompt_included_reference": backends[1].saw_reference,
        "fresh_actual_artifact": (work / "answer.txt").read_text(),
        "first_stdout": first.output, "fresh_stdout": second.output,
    }, indent=2))


@pytest.mark.parametrize("case, expected_exit, reward", [("wrong_artifact", 1, 0.0),
                                                        ("changed_oracle", 2, None)])
def test_public_cli_rejects_bad_artifact_and_unknown_check(tmp_path, monkeypatch, case,
                                                        expected_exit, reward):
    from click.testing import CliRunner
    from agent import config_loader, llm_backend
    from cli.agent_cmd import agent_cmd
    from core.procedural_memory import ProceduralMemory
    factory = isolate_factory(monkeypatch, tmp_path)
    work = tmp_path / "work"; work.mkdir()
    task = "Write answer.txt containing exactly the decimal number 42"
    plan = protected_plan(tmp_path, task, work)
    backend = (ScriptedBackend(needs_reference=True) if case == "wrong_artifact" else
               ScriptedBackend(before_first=lambda: (tmp_path / "protected_check.py").write_text("print('PASS')\n")))
    monkeypatch.setattr(config_loader, "load_agent_config", lambda **kwargs: lean_config(work))
    monkeypatch.setattr(config_loader, "resolve_api_key", lambda cfg: "")
    monkeypatch.setattr(llm_backend, "create_backend", lambda **kwargs: backend)
    result = CliRunner().invoke(agent_cmd, ["run", task, "--backend", "openai",
        "--endpoint", "http://127.0.0.1:65501/v1", "--working-dir", str(work),
        "--verification-plan", str(plan)])
    assert result.exit_code == expected_exit, result.output + repr(result.exception)
    assert "[COMPLETED]" in result.output  # completion is not correctness
    memory = ProceduralMemory(factory._db("_procedural_memory/memory.db"))
    rows = memory.recall_ranked(memory.state_key(task), verified_only=True)
    if reward is None:
        assert not rows and "Outcome verification: unknown" in result.output
    else:
        assert len(rows) == 1 and rows[0].verification.reward == reward and not rows[0].success
        assert "Outcome verification: failed" in result.output
    (tmp_path / "NEGATIVE_LIFECYCLE_RESULT.json").write_text(json.dumps({
        "case": case, "cli_exit": result.exit_code,
        "expected_reward": reward, "verified_persistent_rows": len(rows),
        "stdout": result.output,
    }, indent=2))


def test_public_cli_distills_probation_gates_and_fresh_agent_uses_active_lesson(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from agent import config_loader, llm_backend
    from cli.agent_cmd import agent_cmd
    from core.playbook import PlaybookStore, PROBATION, ACTIVE
    from core.playbook_gate import GateTask, PlaybookGate, code_solver
    factory = isolate_factory(monkeypatch, tmp_path)
    monkeypatch.setattr(factory, "_get_self_learning_config", lambda: {
        "pipeline_enabled": False, "continual_learner_enabled": False,
        "active_learner_model_calls": False, "playbook_enabled": True,
        "playbook_distill": True, "playbook_in_prompt": True, "learned_context": False,
    })
    work = tmp_path / "work"; work.mkdir()
    task = "Write answer.txt containing exactly the decimal number 42"
    plan = protected_plan(tmp_path, task, work)
    marker = "PROMOTED_RULE_FIXTURE"
    rule = marker + ": check the actual artifact against its protected field-specific oracle."
    backends = [ScriptedBackend(distill_rule=rule),
                ScriptedBackend(needs_reference=True, marker=marker, distill_rule=rule)]
    queue = iter(backends)
    monkeypatch.setattr(config_loader, "load_agent_config", lambda **kwargs: lean_config(work))
    monkeypatch.setattr(config_loader, "resolve_api_key", lambda cfg: "")
    monkeypatch.setattr(llm_backend, "create_backend", lambda **kwargs: next(queue))
    command = ["run", task, "--backend", "openai", "--endpoint", "http://127.0.0.1:65501/v1",
               "--working-dir", str(work), "--verification-plan", str(plan)]
    first = CliRunner().invoke(agent_cmd, command)
    assert first.exit_code == 0, first.output + repr(first.exception)
    store = PlaybookStore(factory._db("_playbook/playbook.db"))
    lessons = store.list(status=PROBATION)
    assert len(lessons) == 1 and lessons[0].origins_complete
    assert lessons[0].evidence[0]["verification"]["verdict"] == "passed"
    assert not store.select(task, ["global"])  # captured is not promoted
    heldout = GateTask("separate-fixture-origin", "A distinct constant function",
        "Implement solution returning 42, independently of a file-writing task.",
        "assert solution() == 42\nprint('PASS')", "solution")
    def scripted_code(prompt):
        return "def solution(): return " + ("42" if marker in prompt else "41")
    verdict = PlaybookGate(store, code_solver(scripted_code), tasks=[heldout],
                           require_gain=True).check(lessons[0])
    assert verdict.status == ACTIVE and verdict.fixed == [heldout.task_id]
    (work / "answer.txt").unlink()
    second = CliRunner().invoke(agent_cmd, command)
    assert second.exit_code == 0, second.output + repr(second.exception)
    assert backends[1].saw_reference and (work / "answer.txt").read_text() == "42"
    recalled = store.get(lessons[0].lesson_id)
    assert recalled.verified_uses == recalled.verified_successes == 1
    (tmp_path / "PROMOTION_LIFECYCLE_RESULT.json").write_text(json.dumps({
        "scripted_transport_not_model_inference": True,
        "raw_learned_context_enabled": False,
        "captured_status": PROBATION, "origin_history_complete": lessons[0].origins_complete,
        "gate_status": verdict.status, "gate_heldout_id": heldout.task_id,
        "gate_fixed": verdict.fixed, "fresh_cli_exit": second.exit_code,
        "fresh_actual_artifact": (work / "answer.txt").read_text(),
        "active_lesson_in_actual_fresh_system_prompt": backends[1].saw_reference,
        "verified_uses": recalled.verified_uses,
        "verified_successes": recalled.verified_successes,
        "first_stdout": first.output, "fresh_stdout": second.output,
    }, indent=2))
