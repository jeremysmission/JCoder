"""
Playbook gate: a lesson is used only after it is shown not to hurt
-----------------------------------------------------------------
Each lesson on probation is tried on a bank of coding tasks that check
themselves (a test script prints PASS).  Every task is solved twice: once
without the lesson (the baseline, computed once per task and reused) and
once with it.  The verdict counts both directions, because a lesson can
fix one task and break another (WikiTrace, arXiv 2611.14320, reports
memory-induced regressions separately for this reason):

  * broke any task that passed without it  -> retired
  * broke nothing, at least one passed, and no unknown checks -> active
  * empty/out-of-scope bank, all failed, unavailable judge -> probation
    (with ``require_gain`` it must also fix at least one task, the stricter
    SkillOpt rule, arXiv 2605.23904; with a small bank that seldom fires,
    so it is off by default)

The default bank is the flywheel experiment's twenty self-checking
challenges (scripts/flywheel_experiment.py), or a JSON file of the same
fields.  Model-written code runs in the isolated sandbox
(scripts/sandbox_exec.py).  Results are only as steady as the model: run
the gate at a low temperature, and treat a one-task difference as weak
evidence.
"""

from __future__ import annotations

import json
import ast
import logging
import os
import secrets
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.playbook import ACTIVE, PROBATION, RETIRED, Lesson, PlaybookStore, rule_words
from core.playbook_provenance import origin_keys, task_fingerprint

log = logging.getLogger(__name__)


@dataclass
class GateTask:
    """A coding task whose test code prints PASS when the solution is right."""

    task_id: str
    title: str
    description: str
    test_code: str
    expected_function: str
    category: str = ""
    # A program task instead of a function task: each test is
    # {"input": stdin text, "output": expected stdout}; compared token by token.
    io_tests: List[Dict[str, str]] = field(default_factory=list)
    time_limit: float = 2.0
    rating: int = 0
    scopes: List[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        """Identity includes the protected checks, not just a reusable display id."""
        return task_fingerprint(self)

    def words(self) -> set:
        return rule_words(" ".join([self.title, self.description, self.category]))

    def prompt(self) -> str:
        if self.io_tests:
            return (f"{self.title}\n\n{self.description}\n\n"
                    f"Write a complete Python 3 program that reads the input from "
                    f"standard input and prints the answer to standard output. Use only "
                    f"the standard library; it must run within {self.time_limit:g} s "
                    f"per test.")
        return (f"{self.title}\n\n{self.description}\n\n"
                f"Define `{self.expected_function}` using only the Python standard "
                f"library.")


@dataclass
class Verdict:
    lesson_id: int
    status: str
    passed_without: int
    passed_with: int
    fixed: List[str] = field(default_factory=list)
    broke: List[str] = field(default_factory=list)
    tasks: List[str] = field(default_factory=list)
    inconclusive: List[str] = field(default_factory=list)
    origins_complete: bool = True

    def note(self) -> str:
        parts = [f"gate: {self.passed_with}/{len(self.tasks)} with, "
                 f"{self.passed_without}/{len(self.tasks)} without"]
        if self.fixed:
            parts.append("fixed " + ", ".join(self.fixed))
        if self.broke:
            parts.append("BROKE " + ", ".join(self.broke))
        if self.inconclusive:
            parts.append("inconclusive " + ", ".join(self.inconclusive))
        if not self.tasks:
            parts.append("no independent in-scope holdout tasks")
        if not self.origins_complete:
            parts.append("legacy origin history incomplete; owner review required")
        elif not self.passed_with:
            parts.append("no passing treatment evidence")
        return "; ".join(parts)


def default_tasks() -> List[GateTask]:
    """The flywheel experiment's two banks (20 self-checking challenges)."""
    from scripts.flywheel_experiment import BANK_A, BANK_B
    return [GateTask(c.challenge_id, c.title, c.description, c.test_code,
                     c.expected_function, c.category) for c in BANK_A + BANK_B]


def load_tasks(path: str) -> List[GateTask]:
    """Tasks from a JSON file.

    Two shapes are read: the GateTask fields (``task_id`` may be ``id``),
    and JCoder's evaluation files (``question`` plus ``execution_tests``
    with ``test_code`` and ``entrypoint``, as in
    ``evaluation/qwen_failure_retest.json``).  Items without a test are
    skipped; a repeated id is kept once.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    out: List[GateTask] = []
    seen = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        tests = item.get("execution_tests") or {}
        test_code = item.get("test_code") or tests.get("test_code") or ""
        function = item.get("expected_function") or tests.get("entrypoint") or ""
        io_tests = item.get("io_tests") or []
        if not io_tests and (not test_code or not function):
            continue
        task_id = str(item.get("task_id") or item.get("id") or len(out))
        if task_id in seen:
            continue
        seen.add(task_id)
        out.append(GateTask(
            task_id=task_id, title=str(item.get("title", "")),
            description=str(item.get("description") or item.get("question") or ""),
            test_code=str(test_code), expected_function=str(function),
            category=str(item.get("category", "")), io_tests=list(io_tests),
            time_limit=float(item.get("time_limit") or 2.0),
            rating=int(item.get("rating") or 0), scopes=list(item.get("scopes") or [])))
    return out


def extract_code(answer: str) -> str:
    """The Python code in a model answer (fenced or plain)."""
    try:
        from core.llm_text import strip_reasoning
        answer = strip_reasoning(answer or "")
    except Exception:
        answer = answer or ""
    if "```python" in answer:
        return answer.split("```python", 1)[1].split("```", 1)[0]
    if "```" in answer:
        return answer.split("```", 1)[1].split("```", 1)[0]
    return answer


def _clip(text: str, limit: int = 300) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + " ..."


def check(code: str, task: GateTask, timeout_s: int = 10) -> "tuple[Optional[bool], str]":
    """Run a solution against the task's tests in the isolated sandbox.

    Returns ``(passed, detail)``; ``detail`` says why it failed (the error,
    or for a program task the first input whose output differed) so a
    failure can be taught from.  Function tasks pass when the test code
    prints PASS; program tasks when every expected output matches token by
    token (spacing and line breaks aside).
    """
    from scripts.sandbox_exec import run_isolated
    if not code.strip():
        return False, "no code was written"
    if task.io_tests:
        if any(not isinstance(test, dict) or
               not isinstance(test.get("input"), str) or
               not isinstance(test.get("output"), str) for test in task.io_tests):
            return None, "program oracle needs explicit string input and output for every test"
        limit = max(2.0, task.time_limit * 3)     # Python is slower than the judge's C++
        for i, test in enumerate(task.io_tests, 1):
            try:
                done = run_isolated(code.strip() + "\n", timeout_s=limit,
                                    stdin=test.get("input", ""))
            except subprocess.TimeoutExpired:
                return None, f"test {i}: took longer than {limit:g} s (inconclusive)"
            except OSError as exc:
                return None, f"test {i}: could not run ({type(exc).__name__})"
            if done.returncode != 0:
                return False, f"test {i}: crashed: {_clip(done.stderr, 400)}"
            if (done.stdout or "").split() != (test.get("output") or "").split():
                return False, (f"test {i}: wrong answer\ninput: {_clip(test.get('input'), 200)}"
                               f"\nexpected: {_clip(test.get('output'), 150)}"
                               f"\ngot: {_clip(done.stdout, 150)}")
        return True, f"all {len(task.io_tests)} tests passed"
    try:
        if not task.test_code.strip() or not task.expected_function.strip():
            return None, "no function/check oracle configured"
        try:
            tree = ast.parse(task.test_code)
        except SyntaxError:
            return None, "function oracle has invalid syntax"
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        if task.expected_function not in names or not any(
                isinstance(node, (ast.Assert, ast.Raise)) for node in ast.walk(tree)):
            return None, "function oracle must exercise its entrypoint and check expectations"
        marker = "JCODER_JUDGE_COMPLETED_" + secrets.token_hex(24)
        # Execute the candidate and protected oracle in a separate namespace.
        # Only oracle output counts; candidate initialization printing PASS or
        # SystemExit(0) cannot impersonate completion of the checks.
        script = (
            "import contextlib, io\n"
            "_exec, _compile, _print = exec, compile, print\n"
            "_capture, _redirect = io.StringIO, contextlib.redirect_stdout\n"
            "_namespace = {'__name__': '__candidate__'}\n"
            "with _redirect(_capture()):\n"
            f"    _exec(_compile({code!r}, '<candidate>', 'exec'), _namespace)\n"
            f"assert callable(_namespace.get({task.expected_function!r})), 'missing entrypoint'\n"
            "_judge_output = _capture()\n"
            "with _redirect(_judge_output):\n"
            f"    _exec(_compile({task.test_code!r}, '<judge>', 'exec'), _namespace)\n"
            "if 'PASS' in _judge_output.getvalue().splitlines():\n"
            f"    _print({marker!r})\n")
        done = run_isolated(script, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return None, f"took longer than {timeout_s} s (inconclusive)"
    except OSError as exc:
        return None, f"could not run ({type(exc).__name__})"
    if done.returncode == 0 and marker in (done.stdout or "").splitlines():
        return True, "test passed"
    return False, _clip(done.stderr or done.stdout or "judge did not complete with PASS", 500)


def passes(code: str, task: GateTask, timeout_s: int = 10) -> Optional[bool]:
    """Run solution + test in the isolated sandbox; True when it prints PASS."""
    return check(code, task, timeout_s)[0]


def code_solver(ask: Callable[[str], str]) -> Callable[[GateTask, str], bool]:
    """Single-shot solver: the model writes the code with the playbook
    lines in the prompt.  Cheap; checks rules about writing code."""
    def solve(task: GateTask, lessons_text: str) -> bool:
        guidance = f"\n\n{lessons_text}\n" if lessons_text else ""
        prompt = (f"Write a Python implementation for the following.\n\n{task.prompt()}"
                  f"{guidance}\n\nRespond with ONLY the Python code.")
        try:
            return passes(extract_code(ask(prompt)), task)
        except Exception as exc:
            log.warning("Gate solver: %s", exc)
            return None
    return solve


def agent_solver(run_agent: Callable[[str, str, str], Any],
                 file_name: str = "solution.py",
                 workdir: Optional[str] = None) -> Callable[[GateTask, str], bool]:
    """Agent solver: the real tool-using agent works in a scratch folder
    with the playbook lines in its system prompt, and must write
    ``solution.py``.  Slower; checks rules about how the agent works.

    ``run_agent(task_text, lessons_text, working_dir)`` runs one task.  With
    ``workdir`` (an agent built for one folder) that folder is emptied
    before every task; otherwise each task gets a new temporary folder.
    """
    from core.playbook_scratch import PlaybookScratch
    scratch = PlaybookScratch(workdir) if workdir else None

    def attempt(task: GateTask, lessons_text: str, wd: str) -> Optional[bool]:
        text = (f"{task.prompt()}\n\nWrite the solution to {file_name} in the "
                f"current folder, then finish.")
        try:
            run_agent(text, lessons_text, wd)
        except Exception as exc:
            log.warning("Gate agent run: %s", exc)
            return None
        path = os.path.join(wd, file_name)
        if not os.path.exists(path):
            return False
        with open(path, encoding="utf-8", errors="replace") as fh:
            return passes(fh.read(), task)

    def solve(task: GateTask, lessons_text: str) -> bool:
        if workdir:
            try:
                return attempt(task, lessons_text, scratch.reset())
            except (OSError, ValueError) as exc:
                log.warning("Gate scratch unavailable: %s", exc)
                return None
        with tempfile.TemporaryDirectory(prefix="jcoder_gate_") as wd:
            return attempt(task, lessons_text, wd)
    return solve


class PlaybookGate:
    """Tries probation lessons on self-checking tasks and promotes or retires them."""

    def __init__(self, store: PlaybookStore, solve: Callable[[GateTask, str], bool],
                 tasks: Optional[Sequence[GateTask]] = None, tasks_per_lesson: int = 5,
                 require_gain: bool = False,
                 progress: Optional[Callable[[str], None]] = None):
        self.store = store
        self.solve = solve
        self.tasks = list(tasks) if tasks is not None else default_tasks()
        self.tasks_per_lesson = max(1, int(tasks_per_lesson))
        self.require_gain = bool(require_gain)
        self.progress = progress or (lambda _msg: None)
        self._baseline: Dict[str, Optional[bool]] = {}

    def tasks_for(self, lesson: Lesson) -> List[GateTask]:
        """The bank's tasks closest to the lesson's words, topped up with the
        rest in bank order, so an unrelated lesson is still checked for harm."""
        words = rule_words(lesson.rule + " " + lesson.when)
        origins = lesson.evidence or []
        if not lesson.origins_complete:
            return []
        known_origins = self.store.origins(lesson.lesson_id) | origin_keys(origins)
        eligible = []
        for task in self.tasks:
            # All current solver adapters ask for Python; other scope claims
            # require an explicitly matching bank rather than accidental transfer.
            if lesson.scope.startswith("lang:") and lesson.scope != "lang:python":
                continue
            if lesson.scope.startswith("project:") and lesson.scope not in task.scopes:
                continue
            if known_origins & origin_keys([{"task_id": task.task_id,
                    "task_fingerprint": task.fingerprint(), "task": task.prompt()}]):
                continue
            eligible.append(task)
        ranked = sorted(eligible, key=lambda t: -len(words & t.words()))
        return ranked[:self.tasks_per_lesson]

    def _solve(self, task: GateTask, text: str) -> Optional[bool]:
        try:
            value = self.solve(task, text)
            return value if type(value) is bool else None
        except Exception as exc:
            log.warning("Gate outcome unavailable: %s", type(exc).__name__)
            return None

    def baseline(self, task: GateTask) -> Optional[bool]:
        key = task.fingerprint()
        if key not in self._baseline:
            self._baseline[key] = self._solve(task, "")
        return self._baseline[key]

    def check(self, lesson: Lesson, apply: bool = True) -> Verdict:
        tasks = self.tasks_for(lesson)
        text = self.store.render([lesson])
        fixed, broke, inconclusive, with_n, without_n = [], [], [], 0, 0
        for task in tasks:
            before = self.baseline(task)
            after = self._solve(task, text)
            if before is None or after is None:
                inconclusive.append(task.task_id)
                continue
            without_n += before
            with_n += after
            if after and not before:
                fixed.append(task.task_id)
            elif before and not after:
                broke.append(task.task_id)
        if broke:
            status = RETIRED
        elif not tasks or not with_n or inconclusive or (self.require_gain and not fixed):
            status = PROBATION
        else:
            status = ACTIVE
        verdict = Verdict(lesson.lesson_id, status, without_n, with_n, fixed, broke,
                          [t.task_id for t in tasks], inconclusive, lesson.origins_complete)
        if apply:
            self.store.set_status(lesson.lesson_id, status, note=verdict.note())
        self.progress(f"{lesson.label}: {status} ({verdict.note()})")
        return verdict

    def run(self, limit: int = 0, lesson_ids: Optional[Sequence[int]] = None,
            apply: bool = True) -> List[Verdict]:
        """Check probation lessons (or the given ids), oldest first."""
        self._baseline.clear()  # never reuse earlier model/config runs' outcomes
        if lesson_ids:
            lessons = [self.store.get(i) for i in lesson_ids]
            lessons = [l for l in lessons if l is not None]
        else:
            lessons = list(reversed(self.store.list(status=PROBATION, limit=1000)))
        if limit:
            lessons = lessons[:limit]
        return [self.check(lesson, apply=apply) for lesson in lessons]
