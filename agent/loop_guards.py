"""
Agent loop guards
-----------------
Small, model-independent checks the agent loop applies around tool calls.
Kept out of core.py to hold that module near the 500-line convention.

* ``CircuitBreaker``       -- disable a tool whose service keeps failing
* ``RepeatGuard``          -- stop a model that repeats one call forever
* ``dedupe_tool_call_ids`` -- every call in a turn needs its own id
* ``completion_summary``   -- only the task_complete tool ends a run
* ``run_guarded``          -- an internal error ends the run, not the caller
* ``skipped_tool_messages`` / ``prepare_resumed_history`` -- keep every
  assistant tool call paired with a tool result, which strict servers require
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Set

from agent.core_recovery import (
    CIRCUIT_BREAKER_THRESHOLD,
    collect_partial_results,
    _truncate,
)

log = logging.getLogger(__name__)

TASK_COMPLETE_TOOL = "task_complete"
TASK_COMPLETE_PREFIX = "TASK_COMPLETE:"
TRUNCATED_ANSWER_NOTE = "[answer cut off at the output limit]"

# Tools that run on this machine.  A failure from one of them is an answer
# ("exit code 1", "file not found", "old_text not found"), not an outage, so
# it must not count toward the circuit breaker: three failing test runs used
# to disable run_command for the rest of the session.
BREAKER_EXEMPT_TOOLS = frozenset({
    "read_file", "write_file", "edit_file", "run_command", "run_tests",
    "search_files", "search_content", "list_directory",
    "git_status", "git_diff", "git_commit", TASK_COMPLETE_TOOL,
})

_SKIPPED_TEXT = "SKIPPED: the task was already marked complete."
_INTERRUPTED_TEXT = (
    "ERROR: the session was interrupted before this tool call returned a "
    "result. Run it again if it is still needed."
)
_RESUME_NUDGE = "Continue the task from where you left off."


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

class CircuitBreaker:
    """Disable tools after consecutive failures."""

    def __init__(self, threshold: int = CIRCUIT_BREAKER_THRESHOLD):
        self._threshold = threshold
        self._consecutive_failures: Dict[str, int] = {}
        self._disabled: Set[str] = set()

    def record_success(self, tool_name: str) -> None:
        self._consecutive_failures[tool_name] = 0

    def record_failure(self, tool_name: str) -> None:
        count = self._consecutive_failures.get(tool_name, 0) + 1
        self._consecutive_failures[tool_name] = count
        if count >= self._threshold:
            self._disabled.add(tool_name)
            log.warning("Circuit breaker tripped for tool: %s", tool_name)

    def record(self, tool_name: str, success: bool) -> None:
        """Record an outcome; local tools never trip the breaker."""
        if success:
            self.record_success(tool_name)
        elif tool_name not in BREAKER_EXEMPT_TOOLS:
            self.record_failure(tool_name)

    def is_disabled(self, tool_name: str) -> bool:
        return tool_name in self._disabled

    @property
    def disabled_tools(self) -> Set[str]:
        return set(self._disabled)

    def reset(self) -> None:
        self._consecutive_failures.clear()
        self._disabled.clear()


# ---------------------------------------------------------------------------
# Repeated identical calls
# ---------------------------------------------------------------------------

class RepeatGuard:
    """Refuse a call the model keeps repeating with the same outcome.

    A call that has run ``allowed`` times in a row with identical arguments
    and an identical result is not run again; the model is told so.  After
    ``max_refusals`` refusals in a row the run should be stopped: the model
    is not reading the answers and every further turn only spends tokens.
    """

    def __init__(self, allowed: int = 3, max_refusals: int = 3):
        self._allowed = allowed
        self._max_refusals = max_refusals
        self.reset()

    def reset(self) -> None:
        self._key: Optional[str] = None
        self._result: Optional[str] = None
        self._count = 0
        self._refusals = 0

    @staticmethod
    def _key_for(name: str, arguments: Any) -> str:
        try:
            args = json.dumps(arguments, sort_keys=True, default=str)
        except (TypeError, ValueError):
            args = repr(arguments)
        return f"{name}\x00{args}"

    def should_refuse(self, name: str, arguments: Any) -> bool:
        """True when this call must not run again (counts the refusal)."""
        if self._key_for(name, arguments) == self._key and self._count >= self._allowed:
            self._refusals += 1
            return True
        return False

    def record(self, name: str, arguments: Any, result_text: str) -> None:
        """Note a call that ran and what it returned."""
        key = self._key_for(name, arguments)
        if key == self._key and result_text == self._result:
            self._count += 1
        else:
            self._key, self._result, self._count = key, result_text, 1
        self._refusals = 0

    @property
    def should_stop(self) -> bool:
        return self._refusals >= self._max_refusals

    def refusal_text(self, name: str) -> str:
        return (
            f"ERROR: '{name}' was already called {self._count} times in a row "
            f"with these exact arguments and returned the same result each "
            f"time. It was not run again. Use the result you already have, "
            f"try a different approach, or call task_complete."
        )

    def stop_summary(self, name: str) -> str:
        return (
            f"Stopped: the model kept repeating the same '{name}' call "
            f"({self._count} identical runs, then {self._refusals} refused "
            f"repeats) without making progress."
        )


# ---------------------------------------------------------------------------
# Tool-call bookkeeping
# ---------------------------------------------------------------------------

def dedupe_tool_call_ids(tool_calls: List[Any]) -> None:
    """Give every tool call in one turn a unique, non-empty id (in place).

    Some servers reuse one id for parallel calls.  The results are matched to
    calls by id, so two calls sharing an id made the next request invalid.
    """
    seen: Set[str] = set()
    for tc in tool_calls:
        call_id = tc.id if isinstance(tc.id, str) else str(tc.id or "")
        if not call_id or call_id in seen:
            call_id = f"call_{uuid.uuid4().hex[:24]}"
        tc.id = call_id
        seen.add(call_id)


def _build_assistant_message(
    content: str, tool_calls: List[Any],
) -> Dict[str, Any]:
    """Build an OpenAI-format assistant message with tool_calls."""
    return {
        "role": "assistant",
        "content": content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, default=str),
                },
            }
            for tc in tool_calls
        ],
    }


def completion_summary(tool_name: str, arguments: Any, success: bool,
                       tool_output: str) -> Optional[str]:
    """Summary when this call ends the run, else None.

    Only a successful ``task_complete`` call ends a run.  Matching on the
    output text alone let any tool finish the task: reading a file whose
    first line is "TASK_COMPLETE: ..." was reported as success.
    """
    if tool_name != TASK_COMPLETE_TOOL or not success:
        return None
    if tool_output.startswith(TASK_COMPLETE_PREFIX):
        return tool_output[len(TASK_COMPLETE_PREFIX):].strip()
    if tool_output.strip():
        return tool_output.strip()
    if isinstance(arguments, dict):
        return str(arguments.get("summary", "") or "").strip()
    return ""


def skipped_tool_messages(tool_calls: List[Any]) -> List[Dict[str, Any]]:
    """Tool results for calls that were not run because the task ended."""
    return [
        {"role": "tool", "tool_call_id": tc.id, "content": _SKIPPED_TEXT}
        for tc in tool_calls
    ]


def final_answer(content: str, truncated: Any) -> str:
    """The summary for a text answer; says so when it was cut off."""
    if truncated is True:
        return f"{content}\n{TRUNCATED_ANSWER_NOTE}"
    return content


def prepare_resumed_history(history: Any, nudge: bool = True) -> List[Dict[str, Any]]:
    """Make a saved history safe to send again.

    * every assistant tool call gets a tool result (a session saved or killed
      mid-turn has calls without one, which strict servers reject);
    * tool results that answer no call are dropped;
    * a history that ends with the assistant's answer gets a short user
      message, because a request must end with something to answer
      (``nudge=False`` when the caller is about to add the user's own).

    Raises ``ValueError`` when ``history`` is not a list of messages.
    """
    if not isinstance(history, list) or not all(isinstance(m, dict) for m in history):
        raise ValueError("history is not a list of messages")

    repaired: List[Dict[str, Any]] = []
    i, n = 0, len(history)
    while i < n:
        msg = history[i]
        i += 1
        role = msg.get("role")
        if role == "tool":
            continue                       # orphan: its call is not before it
        repaired.append(msg)
        calls = msg.get("tool_calls") if role == "assistant" else None
        if not calls:
            continue
        wanted = [c.get("id") for c in calls if isinstance(c, dict)]
        answered: Set[Any] = set()
        while i < n and history[i].get("role") == "tool":
            result = history[i]
            i += 1
            call_id = result.get("tool_call_id")
            if call_id in wanted and call_id not in answered:
                repaired.append(result)
                answered.add(call_id)
        for call_id in wanted:
            if call_id not in answered:
                repaired.append({"role": "tool", "tool_call_id": call_id,
                                 "content": _INTERRUPTED_TEXT})

    last = repaired[-1] if repaired else {}
    if nudge and last.get("role") == "assistant" and not last.get("tool_calls"):
        repaired.append({"role": "user", "content": _RESUME_NUDGE})
    return repaired


def run_guarded(agent: Any, task: str, start_iteration: int) -> Any:
    """Run ``agent``'s loop; an unexpected error ends the run, not the process.

    Without this a bug in a logger, a tool registry or a backend adapter left
    the session marked "active" and gave the caller a traceback instead of a
    result.  KeyboardInterrupt still propagates.  (Lives here, not on Agent,
    to keep core.py near its size convention; it uses Agent's internals.)
    """
    t_start = time.monotonic()
    agent._iteration = start_iteration
    try:
        return agent._iterate(task, start_iteration)
    except Exception as exc:
        log.error("Agent loop stopped on an internal error", exc_info=True)
        summary = (f"Agent stopped on an internal error: "
                   f"{type(exc).__name__}: {_truncate(str(exc), 500)}")
        try:
            agent._log_complete(False, summary, agent._iteration)
        except Exception:
            log.warning("Could not log the failed run", exc_info=True)
        try:
            agent._save(task, "failed", agent._iteration)
        except Exception:
            agent._release_run_slot()
            log.warning("Could not save the failed session", exc_info=True)
        return agent._result(
            False, summary, t_start, agent._iteration,
            partial_results=collect_partial_results(agent._steps),
        )
