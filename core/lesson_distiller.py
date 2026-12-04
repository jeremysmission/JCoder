"""
Lesson distiller: turn one finished agent run into a few short rules
--------------------------------------------------------------------
One model call after a task.  The model is shown what was asked, the tool
steps with their results, and whether the run succeeded, and is asked for
at most three rules that would help a *different* task.  Failed runs teach
as well as successful ones (arXiv 2610.27495 found lessons from failures
about as useful as lessons from successes).

Each lesson keeps its evidence -- the task, the steps, the outcome and the
model's reason -- so the rule can be checked against what really happened
(WikiTrace, arXiv 2611.14320).  The distiller only proposes: the playbook
curates (core/playbook.py) and the gate decides (core/playbook_gate.py).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.playbook import GLOBAL_SCOPE, Lesson, similarity
from core.outcome_verification import OutcomeEvidence, verified_reward

log = logging.getLogger(__name__)

MAX_LESSONS_PER_RUN = 3

_LANGUAGES = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".mjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".jsx": "javascript", ".go": "go",
    ".rs": "rust", ".java": "java", ".kt": "kotlin", ".cs": "csharp",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".rb": "ruby",
    ".php": "php", ".sh": "shell", ".ps1": "powershell", ".sql": "sql",
}

PROMPT = """You review one finished run of a coding agent and write down what a \
future run of a DIFFERENT task should do differently or keep doing.

Task: {task}
Result: {verdict}
Steps (tool, ok/failed, what came back):
{steps}
Final message: {summary}

Write at most {limit} lessons. Each must be:
- a general rule in the imperative ("Run the tests before ...", "Check that ...")
- useful beyond this exact task; do not restate the task or its answer
- grounded in something that happened in the steps above
If nothing here is worth remembering, return [].

Answer with JSON only, a list of objects:
[{{"rule": "...", "when": "situation where it applies", "kind": "do" or "avoid",
  "scope": "project" (only this codebase) or "language" (this programming language) \
or "global", "why": "what in the steps shows this"}}]"""


FEEDBACK_PROMPT = """A coding agent attempted a task and an automatic judge \
checked its solution with hidden tests.{retry_note}

Task (excerpt): {task}

{attempts}

Write at most {limit} lessons that would make the FIRST attempt succeed on a \
DIFFERENT problem of the same kind. Good lessons name a technique, a check or a \
pitfall ("Read all input at once with sys.stdin and handle every test case", \
"Before coding, compare the algorithm's complexity with the input limits", "Test \
the edge case n = 1 before finishing"). Each must be:
- a general rule in the imperative, at most 30 words
- useful beyond this problem: never restate this problem, its numbers or its answer
- grounded in what went wrong (or what the fix changed) above
If nothing general can be learned, return [].

Answer with JSON only, a list of objects:
[{{"rule": "...", "when": "situation where it applies", "kind": "do" or "avoid",
  "scope": "language" (this programming language) or "global",
  "why": "what in the attempts shows this"}}]"""


def describe_attempts(attempts: Sequence[Dict[str, Any]], code_chars: int = 1500) -> str:
    """Attempts as text: verdict, the judge's feedback, the start of the code."""
    blocks = []
    code_chars = max(0, min(1500, int(code_chars)))
    for i, att in enumerate(list(attempts)[:3], 1):
        head = f"Attempt {i}: {'PASSED' if att.get('ok') else 'FAILED'}"
        if i > 1:
            head += " (made after seeing the feedback above)"
        code = str(att.get("code") or "").strip()
        if len(code) > code_chars:
            code = code[:code_chars] + "\n# ..."
        blocks.append(f"{head}\nJudge: {_short(att.get('detail'), 500)}\n"
                      f"Code:\n```python\n{code or '# (no code written)'}\n```")
    return "\n\n".join(blocks)


def _short(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def describe_steps(steps: Sequence[Any], limit: int = 12) -> str:
    """Tool steps as short lines: name, ok/failed, the start of the result."""
    try:
        from agent.tool_policy import UNTRUSTED_SOURCES
    except Exception:
        UNTRUSTED_SOURCES = {"web_search": "", "web_fetch": "", "rag_query": "",
                             "memory_search": "", "lesson_evidence": ""}
    lines = []
    for step in list(steps)[-limit:]:
        name = getattr(step, "tool_name", "?")
        ok = "ok" if getattr(step, "tool_success", False) else "FAILED"
        args = getattr(step, "tool_args", {}) or {}
        target = args.get("path") or args.get("command") or args.get("query") or ""
        # Text somebody else wrote (web pages, search hits, memories) is not
        # shown: a lesson must not carry an instruction planted in it.
        result = ("(external content not shown)" if name in UNTRUSTED_SOURCES
                  else _short(getattr(step, "tool_result", ""), 160))
        lines.append(f"- {name} {_short(target, 80)} [{ok}] {result}")
    return "\n".join(lines) or "- (no tool steps)"


def step_trail(steps: Sequence[Any]) -> str:
    """"read_file > edit_file > run_tests(failed)" for the evidence record."""
    parts = []
    for step in steps:
        name = getattr(step, "tool_name", "?")
        parts.append(name if getattr(step, "tool_success", False) else f"{name}(failed)")
    return " > ".join(parts)


def languages_of(steps: Sequence[Any], working_dir: str = "", task: str = "") -> List[str]:
    """Languages a run touched: file extensions in its tool arguments, else
    the task text, else the working directory's top-level files."""
    seen: Counter = Counter()
    for step in steps:
        args = getattr(step, "tool_args", {}) or {}
        for key in ("path", "file", "file_path"):
            ext = os.path.splitext(str(args.get(key, "")))[1].lower()
            if ext in _LANGUAGES:
                seen[_LANGUAGES[ext]] += 1
    for ext, lang in _LANGUAGES.items():
        if re.search(re.escape(ext) + r"\b", task.lower()) or re.search(
                r"\b" + re.escape(lang) + r"\b", task.lower()):
            seen[lang] += 1
    if not seen and working_dir and os.path.isdir(working_dir):
        try:
            for name in os.listdir(working_dir)[:300]:
                ext = os.path.splitext(name)[1].lower()
                if ext in _LANGUAGES:
                    seen[_LANGUAGES[ext]] += 1
        except OSError:
            pass
    return [lang for lang, _n in seen.most_common(2)]


def project_scope(working_dir: str) -> str:
    name = os.path.basename(os.path.realpath(working_dir or ".")) or "root"
    return f"project:{name.lower()}"


def scopes_for(working_dir: str, task: str = "", steps: Sequence[Any] = ()) -> List[str]:
    """Scopes whose lessons apply to a run in ``working_dir``."""
    scopes = [project_scope(working_dir)]
    scopes += [f"lang:{lang}" for lang in languages_of(steps, working_dir, task)]
    return scopes


def parse_lessons(text: str) -> List[Dict[str, Any]]:
    """The JSON list in a model reply; tolerant of fences, reasoning and
    prose around it.  Anything unreadable gives []."""
    if not text:
        return []
    try:
        from core.llm_text import strip_reasoning
        text = strip_reasoning(text)
    except Exception:
        pass
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


class LessonDistiller:
    """Asks the model for lessons about one run; returns Lesson candidates."""

    def __init__(self, ask: Callable[[str], str], limit: int = MAX_LESSONS_PER_RUN):
        self.ask = ask
        self.limit = min(MAX_LESSONS_PER_RUN, max(1, int(limit)))

    @classmethod
    def for_backend(cls, backend: Any, max_tokens: int = 700) -> "LessonDistiller":
        """Use an agent LLM backend (agent/llm_backend.py)."""
        def ask(prompt: str) -> str:
            reply = backend.chat([{"role": "user", "content": prompt}],
                                 tools=None, temperature=0.2, max_tokens=max_tokens)
            return getattr(reply, "content", "") or ""
        return cls(ask)

    def distill(self, task: str, result: Any, working_dir: str = ".",
                now: Optional[float] = None) -> List[Lesson]:
        steps = list(getattr(result, "steps", []) or [])
        reported = bool(getattr(result, "success", False))
        verification = getattr(result, "verification", None)
        reward = verified_reward(verification)
        success = None if reward is None else reward == 1.0
        verdict = ("independently PASSED" if success is True else
                   "independently FAILED" if success is False else
                   "unverified correctness (agent reported " +
                   ("completion" if reported else "incompletion") + ")")
        prompt = PROMPT.format(
            task=_short(task, 600),
            verdict=verdict,
            steps=describe_steps(steps),
            summary=_short(getattr(result, "summary", ""), 600),
            limit=self.limit)
        try:
            reply = self.ask(prompt)
        except Exception as exc:
            log.warning("Lesson distiller: %s", exc)
            return []
        lessons = self._lessons(reply, task, success=success, trail=step_trail(steps),
                                outcome=getattr(result, "summary", ""),
                                langs=languages_of(steps, working_dir, task),
                                working_dir=working_dir, now=now)
        for lesson in lessons:
            lesson.evidence[0]["reported_completion"] = reported
            lesson.evidence[0]["verification"] = (verification.to_dict()
                if isinstance(verification, OutcomeEvidence) else {"verdict": "unknown"})
        return lessons

    def distill_attempts(self, task: str, attempts: Sequence[Dict[str, Any]],
                         language: str = "python", now: Optional[float] = None,
                         source: str = "") -> List[Lesson]:
        """Lessons from judged attempts at one task (training on a bank).

        ``attempts`` are dicts with ``ok``, ``detail`` (the judge's feedback)
        and ``code``; a second attempt is a retry made after seeing the first
        one's feedback, so a failed-then-passed pair shows what the fix was
        (contrastive insight, as in ExpeL).  Lessons are language or global
        scope: a scratch folder is not a project.
        """
        attempts = list(attempts)
        if not attempts or any(type(a.get("ok")) is not bool for a in attempts):
            return []
        attempts = attempts[:3]
        retried = len(attempts) > 1
        note = (" It failed, saw the judge's feedback and tried again." if retried else "")
        prompt = FEEDBACK_PROMPT.format(retry_note=note, task=_short(task, 1500),
                                        attempts=describe_attempts(attempts),
                                        limit=self.limit)
        try:
            reply = self.ask(prompt)
        except Exception as exc:
            log.warning("Lesson distiller: %s", exc)
            return []
        verdicts = " > ".join("passed" if a.get("ok") else "failed" for a in attempts)
        return self._lessons(reply, task, success=bool(attempts[-1].get("ok")),
                             trail=f"judged attempts: {verdicts}",
                             outcome=_short(attempts[0].get("detail"), 300) + (
                                 f" | {source}" if source else ""),
                             langs=[language] if language else [], working_dir="",
                             now=now, allow_project=False)

    def _lessons(self, reply: str, task: str, *, success: Optional[bool], trail: str, outcome: Any,
                 langs: List[str], working_dir: str, now: Optional[float],
                 allow_project: bool = True) -> List[Lesson]:
        now = time.time() if now is None else now
        out: List[Lesson] = []
        for item in parse_lessons(reply)[:self.limit]:
            rule = _short(item.get("rule"), 400)
            # A "lesson" that only restates the task teaches nothing new.
            if not rule or similarity(rule, task) >= 0.8:
                continue
            wanted = str(item.get("scope", "")).lower()
            if wanted.startswith("project") and allow_project:
                scope = project_scope(working_dir)
            elif wanted.startswith(("lang", "project")) and langs:
                scope = f"lang:{langs[0]}"
            else:
                scope = GLOBAL_SCOPE
            out.append(Lesson(
                rule=rule, when=_short(item.get("when"), 160),
                kind="avoid" if str(item.get("kind", "")).lower().startswith("avoid") else "do",
                scope=scope,
                evidence=[{"task": _short(task, 400), "success": success,
                           "steps": trail[:400], "outcome": _short(outcome, 400),
                           "why": _short(item.get("why"), 300), "time": now}]))
        return out
