"""CLI evaluators must not clear or write a reused real project's workspace."""
from pathlib import Path
from unittest.mock import MagicMock

from agent.core import Agent
from agent.llm_backend import ChatResponse, ToolCall
from agent.tools import ToolRegistry
from cli.playbook_cmd import run_gate, run_train
from core.playbook import Lesson, PlaybookStore
from core.playbook_gate import GateTask


class CodeBackend:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools=None, **kwargs):
        if not tools:  # Distillation is irrelevant to this filesystem test.
            return ChatResponse(content="[]")
        self.calls += 1
        if self.calls % 2:
            return ChatResponse(tool_calls=[ToolCall(str(self.calls), "write_file", {
                "path": "solution.py", "content": "def answer(): return 4\n"})])
        return ChatResponse(content="done")


def make_stack(tmp_path):
    project = tmp_path / "user_project"
    project.mkdir()
    sentinel = project / "precious.txt"
    sentinel.write_text("keep this user work")
    backend = CodeBackend()
    tools = ToolRegistry(working_dir=str(project))
    agent = Agent(backend, tools, system_prompt="base", max_iterations=5)
    return {"agent": agent, "backend": backend}, project, sentinel


def test_gate_uses_disposable_scratch_instead_of_existing_project(tmp_path, monkeypatch):
    import core.playbook_gate as gate
    stack, project, sentinel = make_stack(tmp_path)
    task = GateTask("independent", "Small sum", "Return two plus two.",
                    "assert answer() == 4\nprint('PASS')", "answer", scopes=["lang:python"])
    monkeypatch.setattr(gate, "default_tasks", lambda: [task])
    store = PlaybookStore(str(tmp_path / "playbook.db"))
    store.add(Lesson("Check arithmetic with a simple example.", scope="lang:python"))
    verdicts = run_gate(stack, store, say=lambda _: None)
    assert verdicts and verdicts[0].status == "active"
    assert sentinel.read_text() == "keep this user work"
    assert list(project.iterdir()) == [sentinel]
    assert Path(stack["agent"]._tools.working_dir) == project


def test_training_uses_disposable_scratch_instead_of_existing_project(tmp_path):
    stack, project, sentinel = make_stack(tmp_path)
    task = GateTask("train", "Small sum", "Return two plus two.",
                    "assert answer() == 4\nprint('PASS')", "answer", scopes=["lang:python"])
    store = PlaybookStore(str(tmp_path / "playbook.db"))
    report = run_train(stack, store, [task], say=lambda _: None)
    assert report.passed_first == 1
    assert sentinel.read_text() == "keep this user work"
    assert list(project.iterdir()) == [sentinel]
    assert Path(stack["agent"]._tools.working_dir) == project
