"""
Agent Core Loop
----------------
Plan/execute/observe loop that drives JCoder autonomously.

The agent receives a task, then iterates:
  1. Send conversation history + tool schemas to the LLM
  2. If the LLM requests tool calls, execute them and feed results back
  3. If the LLM returns a final text answer (no tool calls), return it
  4. If the task_complete tool is called, return with success
  5. Stop if iteration or token budget is exhausted

Error recovery:
  - Exponential backoff on LLM errors (3 retries: 1s, 2s, 4s); errors the
    server marks as final (bad key, unknown model) are reported at once
  - History compaction so the conversation fits the model's context window
  - Malformed tool arguments are reported back to the model to correct
  - An empty answer (reasoning used the whole budget) is retried with more
    room instead of being returned as success
  - Tool circuit breaker (3 consecutive fails disables a service-backed
    tool for the session) and a guard against one call repeated forever
  - Partial result recovery on max_iterations
  - Graceful degradation on unreachable LLM

Uses OpenAI message format throughout. The AnthropicBackend converts
internally, so this module never needs to care which backend is active.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from agent.history_compaction import compact_history, estimate_tokens, history_budget
from agent.llm_backend import ChatResponse, ContextOverflowError, LLMBackend, ToolCall
from agent.logger import AgentLogger
from agent.session import SessionStore, is_plain_session_id
from agent.tools import ToolRegistry, ToolResult

from agent.core_recovery import (
    CIRCUIT_BREAKER_THRESHOLD,
    LLM_BACKOFF_BASE_S,
    LLM_MAX_RETRIES,
    AgentResult,
    AgentStep,
    call_llm_with_retry,
    collect_partial_results,
    graceful_degradation_summary,
    restore_token_totals,
    save_session,
    _truncate,
)
from agent.loop_guards import (  # noqa: F401  (names re-exported for callers)
    CircuitBreaker,
    RepeatGuard,
    _build_assistant_message,
    completion_summary,
    dedupe_tool_call_ids,
    final_answer,
    prepare_resumed_history,
    run_guarded,
    skipped_tool_messages,
)
from agent.prompts import AGENT_SYSTEM_PROMPT as DEFAULT_SYSTEM_PROMPT

log = logging.getLogger(__name__)

# Answer budget per turn.  4096 (the backend default the loop used to inherit)
# cannot hold one write_file call for a ~300-line file, so the arguments
# arrived cut off.  Backends clamp this to the model's context window.
DEFAULT_RESPONSE_TOKENS = 8192
_MAX_RESPONSE_TOKENS = 32768
_MAX_EMPTY_RETRIES = 2
_MAX_OVERFLOW_COMPACTIONS = 3
_EMPTY_REPLY_NUDGE = (
    "Your previous reply was empty. Reply now with either a tool call or "
    "your final answer, and keep any reasoning brief."
)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """
    Autonomous coding agent that loops: plan -> act -> observe.

    Parameters
    ----------
    backend : LLMBackend
        The LLM to use for planning and reasoning.
    tools : ToolRegistry
        Available tools the agent can invoke.
    system_prompt : str
        System-level instructions for the LLM.
    max_iterations : int
        Hard cap on loop iterations (safety net).
    max_tokens_budget : int
        Combined input+output token budget. Stops when exceeded.
    """

    def __init__(
        self,
        backend: LLMBackend,
        tools: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 50,
        max_tokens_budget: int = 500_000,
        session_store: Optional[SessionStore] = None,
        logger: Optional[AgentLogger] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        context_window: Optional[int] = None,
        max_response_tokens: Optional[int] = None,
    ):
        # context_window: tokens the model can see at once.  Defaults to what
        # the backend reports (0 = unknown: compaction then only happens when
        # the server refuses a request for being too long).
        if context_window is None:
            context_window = getattr(backend, "context_window", 0)
        self._context_window = context_window if isinstance(context_window, int) else 0
        self._max_response_tokens = max_response_tokens or DEFAULT_RESPONSE_TOKENS
        self._backend = backend
        self._tools = tools
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._max_tokens_budget = max_tokens_budget
        self._session_store = session_store
        self._logger = logger
        self._session_id: str = str(uuid.uuid4())
        self._sleep_fn = sleep_fn or time.sleep

        self._history: List[Dict[str, Any]] = []
        self._steps: List[AgentStep] = []
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._run_lock = threading.Lock()
        self._running = False
        self._circuit_breaker = CircuitBreaker()
        self._repeat_guard = RepeatGuard()
        # Optional ``stop_check() -> str``: asked before every model call.  A
        # non-empty answer ends the run there with that text as the reason
        # and leaves the session resumable (the CLI uses it for `detach`).
        self.stop_check: Optional[Callable[[], str]] = None
        self._session_used = False   # a second run() gets its own session id
        self._task = ""              # what the session is filed under
        self._iteration = 0

    # -- Public API --------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        """
        Execute a task autonomously. Returns when the agent finishes,
        signals task_complete, or exhausts its budget.
        """
        self._claim_run_slot()
        try:
            # One session id per task: reusing it made the second run
            # overwrite the first run's saved session and share its log id.
            if self._session_used:
                self._session_id = str(uuid.uuid4())
            self._session_used = True
            # Initialise conversation
            self._task = task
            self._history = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": task},
            ]
            return self._start_turn(task)
        finally:
            self._release_run_slot()

    def chat(self, message: str) -> AgentResult:
        """Continue the current conversation with one more user message.

        For interactive use: unlike ``run()``, the earlier turns stay in the
        history (and are compacted to the context window like any other
        history) and the session id does not change, so a whole chat is one
        saved session, filed under its first message.  Steps, token counters,
        the circuit breaker and the repeat guard start afresh each turn.
        With no conversation yet this is ``run(message)``.
        """
        if not self._history:
            return self.run(message)
        self._claim_run_slot()
        try:
            self._session_used = True
            # A turn that was interrupted may have left calls unanswered.
            self._history = prepare_resumed_history(self._history, nudge=False)
            self._history.append({"role": "user", "content": message})
            return self._start_turn(message)
        finally:
            self._release_run_slot()

    def _start_turn(self, message: str) -> AgentResult:
        """Reset per-turn state and run the loop from iteration 1."""
        self._steps = []
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._circuit_breaker.reset()
        self._repeat_guard.reset()
        if self._logger:
            self._logger.log_task_start(self._session_id, message)
        return run_guarded(self, self._task or message, start_iteration=1)

    def resume(self, session_id: str) -> AgentResult:
        """Resume a previously saved session."""
        if not self._session_store:
            raise RuntimeError("Cannot resume: no session_store configured")

        self._claim_run_slot()
        try:
            data = self._session_store.load(session_id)
            # load() accepts a unique id prefix: keep saving under the full id.
            full_id = data.get("session_id") if isinstance(data, dict) else None
            if isinstance(full_id, str) and full_id.startswith(session_id):
                session_id = full_id
            self._session_id = session_id
            self._session_used = True
            try:
                self._history = prepare_resumed_history(data["history"])
                task = self._task = data["task"]
            except (KeyError, ValueError) as e:
                raise RuntimeError(
                    f"Corrupt session {session_id}: {e!r}"
                ) from e
            self._steps = []
            # Tools disabled in an earlier process must get a fresh chance.
            self._circuit_breaker.reset()
            self._repeat_guard.reset()
            inp, outp = restore_token_totals(data)
            self._total_input_tokens = inp
            self._total_output_tokens = outp

            prior_iterations = data.get("iterations", 0)
            log.info(
                "Resuming session %s (%d prior iterations, %d messages)",
                session_id, prior_iterations, len(self._history),
            )
            return run_guarded(self, task, prior_iterations + 1)
        finally:
            self._release_run_slot()

    @property
    def session_id(self) -> str:
        """Id the current (or next) run is saved and logged under."""
        return self._session_id

    @session_id.setter
    def session_id(self, value: str) -> None:
        """Adopt an existing id; the next ``run()`` keeps it."""
        if not is_plain_session_id(value):
            raise ValueError(f"Not a usable session id: {value!r}")
        with self._run_lock:
            if self._running:
                raise RuntimeError("Cannot change the session id during a run")
            self._session_id = value
            self._session_used = False

    @property
    def step_log(self) -> List[AgentStep]:
        return list(self._steps)

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)

    # -- Core iteration loop -----------------------------------------------

    def _iterate(self, task: str, start_iteration: int = 1) -> AgentResult:
        """Shared iteration loop used by both run() and resume()."""
        t_start = time.monotonic()
        end_iteration = start_iteration + (self._max_iterations - (start_iteration - 1))

        response_tokens = self._max_response_tokens
        empty_replies = 0

        for iteration in range(start_iteration, end_iteration):
            log.info("Iteration %d / %d", iteration, self._max_iterations)
            self._iteration = iteration

            # --- Asked to stop (for example `jcoder detach`)? ---
            stop_reason = self._stop_reason()
            if stop_reason:
                done = max(iteration - 1, 0)
                self._log_complete(False, stop_reason, done)
                self._save(task, "active", done)      # resumable
                return self._result(False, stop_reason, t_start, done)

            # --- Call LLM with retry ---
            response, error = self._call_llm(iteration, response_tokens)
            if response is None:
                partial = collect_partial_results(self._steps)
                summary = graceful_degradation_summary(iteration, partial, error)
                self._log_complete(False, summary, iteration)
                self._save(task, "failed", iteration)
                return self._result(
                    False, summary, t_start, iteration,
                    partial_results=partial,
                )

            self._total_input_tokens += response.input_tokens
            self._total_output_tokens += response.output_tokens

            if self._logger:
                self._logger.log_llm_call(
                    self._session_id,
                    model=getattr(self._backend, "model", "unknown"),
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    elapsed_s=response.elapsed_s,
                )

            # --- Nothing at all: the model spent its budget on reasoning ---
            if not response.has_tool_calls and not (response.content or "").strip():
                empty_replies += 1
                reason = getattr(response, "finish_reason", "") or "unknown"
                thought = len(getattr(response, "reasoning", "") or "")
                if empty_replies > _MAX_EMPTY_RETRIES:
                    msg = (
                        f"Model returned an empty answer {empty_replies} times "
                        f"(finish reason: {reason}; {thought} characters of "
                        f"hidden reasoning). Turn thinking off for this "
                        f"provider (think: false) or raise the answer budget."
                    )
                    self._log_complete(False, msg, iteration)
                    self._save(task, "failed", iteration)
                    return self._result(False, msg, t_start, iteration)
                response_tokens = min(
                    (response_tokens or DEFAULT_RESPONSE_TOKENS) * 2,
                    _MAX_RESPONSE_TOKENS,
                )
                log.warning(
                    "Empty reply (finish reason %s, %d chars of reasoning); "
                    "retrying with max_tokens=%d", reason, thought, response_tokens,
                )
                self._history.append({"role": "user", "content": _EMPTY_REPLY_NUDGE})
                continue

            # --- No tool calls: final answer ---
            if not response.has_tool_calls:
                log.info("Agent returned final answer (no tool calls)")
                # Keep the answer in the saved conversation, and say so when
                # the server cut it off at the output limit.
                self._history.append(
                    {"role": "assistant", "content": response.content})
                answer = final_answer(
                    response.content, getattr(response, "truncated", False))
                self._log_complete(True, answer, iteration)
                self._save(task, "completed", iteration)
                return self._result(True, answer, t_start, iteration)

            # --- Execute tool calls ---
            dedupe_tool_call_ids(response.tool_calls)
            assistant_msg = _build_assistant_message(
                response.content, response.tool_calls,
            )
            self._history.append(assistant_msg)

            completion = self._execute_tool_calls(
                response.tool_calls, task, iteration, t_start,
            )
            if completion is not None:
                return completion

            # --- Checkpoint ---
            self._save(task, "active", iteration)

            # --- Budget check ---
            total_tokens = self._total_input_tokens + self._total_output_tokens
            if total_tokens >= self._max_tokens_budget:
                log.warning(
                    "Token budget exhausted: %d >= %d",
                    total_tokens, self._max_tokens_budget,
                )
                msg = (
                    f"Token budget exhausted after {iteration} iterations "
                    f"({total_tokens:,} tokens used)"
                )
                self._log_complete(False, msg, iteration)
                self._save(task, "failed", iteration)
                return self._result(False, msg, t_start, iteration, timed_out=True)

        # --- Loop exhausted ---
        final_iter = end_iteration - 1
        log.warning("Iteration limit reached: %d", final_iter)
        partial = collect_partial_results(self._steps)
        limit_msg = (
            f"Iteration limit ({self._max_iterations}) reached. "
            f"Last response: "
            f"{_truncate(self._last_assistant_content(), 500)}"
        )
        if partial:
            limit_msg += f" | {len(partial)} partial result(s) recovered"
        self._log_complete(False, limit_msg, final_iter)
        self._save(task, "failed", final_iter)
        return self._result(
            False, limit_msg, t_start, final_iter,
            timed_out=True, partial_results=partial,
        )

    # -- LLM call with context management ----------------------------------

    def _stop_reason(self) -> str:
        """Text from ``stop_check`` when the run should end now, else ""."""
        check = self.stop_check
        if check is None:
            return ""
        try:
            return str(check() or "")
        except Exception as exc:          # a broken hook must not end a run
            log.warning("stop_check failed and was ignored: %s", exc)
            return ""

    def _call_llm(self, iteration: int, response_tokens: Optional[int]):
        """Call the LLM, keeping the history inside the context window.

        Returns ``(response, None)`` or ``(None, error)``.
        """
        schemas = self._tools.schemas
        budget = history_budget(self._context_window, schemas,
                                response_tokens or DEFAULT_RESPONSE_TOKENS)
        self._compact(budget)

        failure: List[BaseException] = []
        for _ in range(_MAX_OVERFLOW_COMPACTIONS + 1):
            failure.clear()
            response = call_llm_with_retry(
                self._backend, self._history, schemas,
                iteration, self._logger, self._session_id, self._sleep_fn,
                max_tokens=response_tokens, failure=failure,
            )
            if response is not None:
                return response, None
            error = failure[-1] if failure else None
            # The server refused the request as too long.  Its tokenizer is
            # the authority, so shrink below our own estimate and try again.
            if not isinstance(error, ContextOverflowError):
                return None, error
            if not self._compact(int(estimate_tokens(self._history) * 0.6)):
                return None, error
        return None, error

    def _compact(self, budget_tokens: int) -> bool:
        """Fit the history to ``budget_tokens``; True when it changed."""
        if budget_tokens <= 0:
            return False
        before = len(self._history)
        self._history, changed = compact_history(self._history, budget_tokens)
        if changed:
            # An earlier result may be gone now: asking again is legitimate.
            self._repeat_guard.reset()
            log.info("History compacted to fit the context: %d -> %d messages, "
                     "~%d tokens", before, len(self._history),
                     estimate_tokens(self._history))
        return changed

    # -- Tool execution ----------------------------------------------------

    def _execute_tool_calls(
        self,
        tool_calls: List[ToolCall],
        task: str,
        iteration: int,
        t_start: float,
    ) -> Optional[AgentResult]:
        """Execute tool calls, returning AgentResult if the run ends."""
        for index, tc in enumerate(tool_calls):
            log.info(
                "  Tool: %s(%s)", tc.name,
                _truncate(json.dumps(tc.arguments), 120),
            )

            if self._logger:
                self._logger.log_tool_call(
                    self._session_id, tc.name, tc.arguments, iteration,
                )

            # Arguments the backend could not decode: tell the model, so it
            # can send the call again, instead of running it with nothing.
            if getattr(tc, "error", ""):
                result_text = (
                    f"ERROR: {tc.error}\nThe call was not executed. Send it "
                    f"again with the arguments as one valid JSON object."
                )
                log.warning("  Undecodable arguments for %s", tc.name)
                self._record_tool_result(tc, result_text, False, 0.0, iteration)
                continue

            # Circuit breaker: skip disabled tools
            if self._circuit_breaker.is_disabled(tc.name):
                result_text = (
                    f"ERROR: Tool '{tc.name}' disabled by circuit "
                    f"breaker ({CIRCUIT_BREAKER_THRESHOLD} consecutive "
                    f"failures)"
                )
                log.warning("  Skipped disabled tool: %s", tc.name)
                self._record_tool_result(tc, result_text, False, 0.0, iteration)
                continue

            # The same call again and again with the same result
            if self._repeat_guard.should_refuse(tc.name, tc.arguments):
                log.warning("  Refused repeated call: %s", tc.name)
                self._record_tool_result(
                    tc, self._repeat_guard.refusal_text(tc.name), False, 0.0,
                    iteration,
                )
                if self._repeat_guard.should_stop:
                    self._history.extend(skipped_tool_messages(tool_calls[index + 1:]))
                    msg = self._repeat_guard.stop_summary(tc.name)
                    self._log_complete(False, msg, iteration)
                    self._save(task, "failed", iteration)
                    return self._result(
                        False, msg, t_start, iteration,
                        partial_results=collect_partial_results(self._steps),
                    )
                continue

            try:
                result = self._tools.execute(tc.name, tc.arguments)
            except Exception as exc:
                log.error(
                    "Tool execution crashed for %s: %s",
                    tc.name, exc, exc_info=True,
                )
                result = ToolResult(
                    success=False, output="",
                    error=f"Tool crashed: {exc}",
                )

            tool_output = result.output or ""
            if not isinstance(tool_output, str):
                tool_output = str(tool_output)

            # Update circuit breaker (failures of local tools do not count)
            self._circuit_breaker.record(tc.name, bool(result.success))

            # Compose result text
            if result.success:
                result_text = tool_output
            else:
                result_text = f"ERROR: {result.error}"
                if tool_output:
                    result_text = f"{tool_output}\nERROR: {result.error}"

            log.info(
                "  Result: success=%s  (%.1fs)  %s",
                result.success, result.elapsed_s,
                _truncate(result_text, 200),
            )

            if self._logger:
                self._logger.log_tool_result(
                    self._session_id, tc.name,
                    result.success, result_text, result.elapsed_s,
                )

            self._record_tool_result(
                tc, result_text, result.success, result.elapsed_s, iteration,
            )
            self._repeat_guard.record(tc.name, tc.arguments, result_text)

            # Check for task completion signal (the task_complete tool only)
            summary = completion_summary(
                tc.name, tc.arguments, bool(result.success), tool_output)
            if summary is not None:
                # Calls after task_complete in the same turn are not run, but
                # each still needs a result or the saved history is invalid.
                self._history.extend(skipped_tool_messages(tool_calls[index + 1:]))
                log.info("Task complete: %s", summary)
                self._log_complete(True, summary, iteration)
                self._save(task, "completed", iteration)
                return self._result(True, summary, t_start, iteration)

        return None

    # -- Helpers -----------------------------------------------------------

    def _record_tool_result(
        self, tc: ToolCall, result_text: str,
        success: bool, elapsed_s: float, iteration: int,
    ) -> None:
        """Append tool result to history and step log."""
        self._history.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": result_text,
        })
        self._steps.append(AgentStep(
            iteration=iteration,
            tool_name=tc.name,
            tool_args=tc.arguments,
            tool_result=result_text,
            tool_success=success,
            elapsed_s=elapsed_s,
        ))

    def _result(
        self, success: bool, summary: str, t_start: float,
        iterations: int, timed_out: bool = False,
        partial_results: Optional[List[str]] = None,
    ) -> AgentResult:
        """Build an AgentResult with current state."""
        return AgentResult(
            success=success,
            summary=summary,
            steps=list(self._steps),
            total_input_tokens=self._total_input_tokens,
            total_output_tokens=self._total_output_tokens,
            total_elapsed_s=time.monotonic() - t_start,
            iterations=iterations,
            timed_out=timed_out,
            partial_results=partial_results or [],
            disabled_tools=sorted(self._circuit_breaker.disabled_tools),
        )

    def _save(self, task: str, status: str, iteration: int) -> None:
        if status in ("completed", "failed"):
            self._release_run_slot()
        save_session(
            self._session_store, self._session_id, task,
            self._history, status, iteration,
            self._total_input_tokens, self._total_output_tokens,
        )

    def _log_complete(
        self, success: bool, summary: str, iteration: int,
    ) -> None:
        if self._logger:
            self._logger.log_task_complete(
                self._session_id, success=success,
                summary=summary,
                total_tokens=(
                    self._total_input_tokens + self._total_output_tokens
                ),
                iterations=iteration,
            )

    def _last_assistant_content(self) -> str:
        for msg in reversed(self._history):
            if msg.get("role") == "assistant" and msg.get("content"):
                return msg["content"]
        return "(no assistant response recorded)"

    @staticmethod
    def _build_assistant_message(
        content: str, tool_calls: List[ToolCall],
    ) -> Dict[str, Any]:
        """Build an OpenAI-format assistant message (delegates to module fn)."""
        return _build_assistant_message(content, tool_calls)

    @staticmethod
    def _graceful_degradation_summary(
        iteration: int, partial_results: List[str],
    ) -> str:
        """Backwards-compat delegate to core_recovery."""
        return graceful_degradation_summary(iteration, partial_results)

    def _claim_run_slot(self) -> None:
        with self._run_lock:
            if self._running:
                raise RuntimeError("Agent is already running a task")
            self._running = True

    def _release_run_slot(self) -> None:
        with self._run_lock:
            self._running = False
