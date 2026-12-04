"""
Agent loop behaviour that depends on the model server: context limits,
malformed tool calls, empty replies and errors that must not be retried.

The model is simulated (``tests/sim_llm_server.py``); tools are real and run
in a temporary directory.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.core import Agent
from agent.history_compaction import (
    compact_history,
    estimate_tokens,
    history_budget,
)
from agent.llm_backend import (
    AnthropicBackend,
    ChatResponse,
    LLMBackend,
    OllamaBackend,
    OpenAIBackend,
    ToolCall,
)
from agent.tools import ToolRegistry
from tests.sim_llm_server import SimServer


class RecordingBackend(LLMBackend):
    """Scripted backend that keeps a copy of what it was sent."""

    def __init__(self, responses, context_window=0):
        self._responses = list(responses)
        self.context_window = context_window
        self.model = "scripted"
        self.calls = []

    def chat(self, messages, tools=None, temperature=0.1, max_tokens=4096):
        self.calls.append({"messages": json.loads(json.dumps(messages)),
                           "max_tokens": max_tokens})
        if self._responses:
            reply = self._responses.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return ChatResponse(content="Done.", input_tokens=1, output_tokens=1)

    def close(self):
        pass


def _call(name, args, call_id):
    return ChatResponse(content="", input_tokens=5, output_tokens=5,
                        tool_calls=[ToolCall(id=call_id, name=name, arguments=args)])


def _agent(backend, tmp_path, **kwargs):
    kwargs.setdefault("sleep_fn", lambda _s: None)
    return Agent(backend, ToolRegistry(working_dir=str(tmp_path)), **kwargs)


# ---------------------------------------------------------------------------
# compact_history
# ---------------------------------------------------------------------------

def _round(i, size):
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": f"c{i}", "type": "function",
            "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": f"R{i}:" + "x" * size},
    ]


def _pairs_intact(history):
    open_ids = set()
    for msg in history:
        if msg["role"] == "assistant":
            open_ids = {tc["id"] for tc in msg.get("tool_calls") or []}
        elif msg["role"] == "tool":
            assert msg["tool_call_id"] in open_ids, "tool result lost its call"
    return True


class TestCompactHistory:
    HEAD = [{"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "THE TASK"}]

    def test_within_budget_is_untouched(self):
        history = self.HEAD + _round(1, 100)
        out, changed = compact_history(history, 10_000)
        assert out is history and changed is False

    def test_unknown_budget_is_untouched(self):
        history = self.HEAD + _round(1, 100_000)
        assert compact_history(history, 0) == (history, False)

    def test_old_results_are_clipped_first(self):
        history = self.HEAD + sum((_round(i, 6000) for i in range(6)), [])
        budget = estimate_tokens(history) // 2
        out, changed = compact_history(history, budget)
        assert changed and estimate_tokens(out) <= budget
        assert len(out) == len(history)                      # nothing dropped
        assert "characters removed" in out[3]["content"]     # oldest clipped
        assert out[-1]["content"] == history[-1]["content"]  # newest intact
        assert _pairs_intact(out)

    def test_oldest_rounds_are_dropped_with_a_note(self):
        history = self.HEAD + sum((_round(i, 3000) for i in range(30)), [])
        budget = 6000
        out, changed = compact_history(history, budget)
        assert changed and estimate_tokens(out) <= budget
        assert out[:2] == self.HEAD
        assert out[2]["content"].startswith("[Context note: ")
        assert out[-1]["content"] == history[-1]["content"]
        assert _pairs_intact(out)

    def test_note_count_accumulates(self):
        history = self.HEAD + sum((_round(i, 3000) for i in range(30)), [])
        first, _ = compact_history(history, 6000)
        dropped_first = int(first[2]["content"].split()[2])
        grown = first + sum((_round(100 + i, 3000) for i in range(10)), [])
        second, _ = compact_history(grown, 6000)
        notes = [m for m in second if str(m.get("content", "")).startswith("[Context note")]
        assert len(notes) == 1
        assert int(notes[0]["content"].split()[2]) > dropped_first

    def test_one_huge_recent_result_is_clipped_to_fit(self):
        history = self.HEAD + _round(1, 400_000)
        out, changed = compact_history(history, 4000)
        assert changed and estimate_tokens(out) <= 4000
        assert out[:2] == self.HEAD
        assert out[-1]["content"].startswith("R1:")
        assert _pairs_intact(out)

    def test_input_is_not_mutated(self):
        history = self.HEAD + sum((_round(i, 6000) for i in range(6)), [])
        before = json.dumps(history)
        compact_history(history, 3000)
        assert json.dumps(history) == before

    def test_budget_reserves_answer_and_schemas(self):
        assert history_budget(0, []) == 0
        assert history_budget(32768, [], 4096) == 32768 - 4096 - 256
        assert history_budget(131072, [], 4096) > 120_000
        small = history_budget(4096, [], 4096)
        assert 1024 <= small < 4096


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

class TestAgentContext:
    def test_history_is_compacted_to_the_backend_window(self, tmp_path):
        (tmp_path / "big.txt").write_text("line of text\n" * 6000, encoding="utf-8")
        script = [_call("read_file", {"path": "big.txt"}, f"c{i}") for i in range(6)]
        backend = RecordingBackend(script, context_window=16_000)
        result = _agent(backend, tmp_path).run("Summarise big.txt")
        assert result.success
        budget = history_budget(16_000, ToolRegistry(working_dir=str(tmp_path)).schemas)
        for call in backend.calls:
            assert estimate_tokens(call["messages"]) <= budget
            assert call["messages"][0]["role"] == "system"
            assert call["messages"][1]["content"] == "Summarise big.txt"
            assert _pairs_intact(call["messages"])

    def test_unknown_window_sends_history_unchanged(self, tmp_path):
        (tmp_path / "big.txt").write_text("x" * 50_000, encoding="utf-8")
        backend = RecordingBackend([_call("read_file", {"path": "big.txt"}, "c1")])
        _agent(backend, tmp_path).run("task")
        assert len(backend.calls[1]["messages"][-1]["content"]) >= 50_000

    def test_server_overflow_refusal_triggers_compaction(self, tmp_path):
        """Strata-style: the server refuses, the agent shrinks and retries."""
        (tmp_path / "big.txt").write_text("word " * 8000, encoding="utf-8")
        script = [
            {"tool_calls": [{"id": "c1", "name": "read_file",
                             "arguments": {"path": "big.txt"}}]},
            {"content": "It is a file of words."},
        ]
        with SimServer(script, context_window=9000) as sim:
            # context_window=0: the client does not know the limit in advance.
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                result = _agent(be, tmp_path).run("What is in big.txt?")
            bodies = sim.bodies("/chat/completions")
        assert result.success, result.summary
        assert result.summary == "It is a file of words."
        assert len(bodies) >= 3                     # refused at least once
        assert len(json.dumps(bodies[-1]["messages"])) < len(json.dumps(bodies[1]["messages"]))

    def test_malformed_tool_arguments_are_reported_to_the_model(self, tmp_path):
        bad = ChatResponse(content="", input_tokens=5, output_tokens=5, tool_calls=[
            ToolCall(id="tc1", name="read_file", arguments={},
                     error="Malformed tool arguments for read_file")])
        backend = RecordingBackend([bad, ChatResponse(content="recovered")])
        result = _agent(backend, tmp_path).run("task")
        assert result.success and result.summary == "recovered"
        assert result.steps[0].tool_success is False
        tool_msg = backend.calls[1]["messages"][-1]
        assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "tc1"
        assert "not executed" in tool_msg["content"]

    def test_empty_reply_is_retried_with_more_room(self, tmp_path):
        empty = ChatResponse(content="", reasoning="long thought",
                             finish_reason="length")
        backend = RecordingBackend([empty, ChatResponse(content="answer")])
        result = _agent(backend, tmp_path).run("task")
        assert result.success and result.summary == "answer"
        assert backend.calls[0]["max_tokens"] == 8192
        assert backend.calls[1]["max_tokens"] == 16384
        assert "previous reply was empty" in backend.calls[1]["messages"][-1]["content"]

    def test_rejected_request_is_not_retried_and_says_why(self, tmp_path):
        slept = []
        with SimServer(strict_model=True) as sim:
            with OpenAIBackend(sim.v1, "jcoder-qwen27b-r2") as be:
                result = _agent(be, tmp_path, sleep_fn=slept.append).run("task")
            assert len(sim.bodies("/chat/completions")) == 1
        assert not result.success
        assert slept == []
        assert "rejected" in result.summary
        assert "jcoder-qwen27b-r2" in result.summary
        assert "unreachable" not in result.summary.lower()

    def test_unreachable_server_still_says_unreachable_with_cause(self, tmp_path):
        backend = RecordingBackend([ConnectionError("refused")] * 4)
        result = _agent(backend, tmp_path).run("task")
        assert not result.success
        assert "unreachable" in result.summary.lower()
        assert "refused" in result.summary
        assert len(backend.calls) == 4


# ---------------------------------------------------------------------------
# Whole agent runs, one per wire protocol
# ---------------------------------------------------------------------------

def _script():
    return [
        {"reasoning": "I should look at the file first.",
         "tool_calls": [{"id": "call_a", "name": "read_file",
                         "arguments": {"path": "hello.py"}}]},
        {"tool_calls": [{"id": "call_b", "name": "write_file",
                         "arguments": {"path": "out.txt", "content": "done"}}]},
        {"content": "hello.py prints a greeting; I wrote out.txt."},
    ]


@pytest.mark.parametrize("kind", ["openai", "ollama", "anthropic"])
def test_agent_run_end_to_end_over_each_protocol(kind, tmp_path):
    (tmp_path / "hello.py").write_text("print('hello')\n", encoding="utf-8")
    with SimServer(_script(), models=["sim-chat-model"], api_key="sk-sim",
                   context_window=131072) as sim:
        if kind == "openai":
            backend = OpenAIBackend(sim.v1, "auto", api_key="sk-sim", think=False)
            path = "/chat/completions"
        elif kind == "ollama":
            backend = OllamaBackend(sim.origin, "auto", think=False)
            path = "/api/chat"
        else:
            backend = AnthropicBackend(model="sim-chat-model", api_key="sk-sim",
                                       base_url=sim.origin)
            path = "/v1/messages"
        with backend:
            result = _agent(backend, tmp_path).run("Describe hello.py, then write out.txt")
        sent = sim.bodies(path)

    assert result.success, result.summary
    assert result.summary == "hello.py prints a greeting; I wrote out.txt."
    assert [s.tool_name for s in result.steps] == ["read_file", "write_file"]
    assert all(s.tool_success for s in result.steps)
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "done"
    assert len(sent) == 3
    assert "print('hello')" in json.dumps(sent[1]["messages"])
