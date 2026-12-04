"""
Playbook training: learn lessons from judged attempts on a task bank
--------------------------------------------------------------------
The everyday loop (core/lesson_distiller.py) learns from whatever the agent
was asked to do, without knowing whether the result was right.  Training
adds a judge: the agent attempts tasks from a bank with hidden tests
(core/playbook_gate.check), and

1. a passed attempt is saved as a checked answer;
2. a failed attempt is retried once with the judge's feedback (what input
   broke it, what was expected, the error), as Reflexion does;
3. the attempts -- failed first try, and the retry that did or did not fix
   it -- go to the distiller, which writes up to three general lessons.
   A failed-then-fixed pair shows what the fix was (ExpeL's contrastive
   insights); a task passed first time teaches nothing and costs no call.

Lessons start on probation like every other lesson; the gate
(core/playbook_gate.py) decides on *other* tasks whether they are used.
Pick tasks the model passes some of the time: a bank it always passes or
always fails teaches nothing.  ``frontier`` picks them from earlier
results.

Every attempt is appended to an answers file (JSONL): task, verdict, the
judge's feedback, the code.  Passing code is a checked answer that later
evaluations and distillation can reuse.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from core.playbook import PlaybookStore
from core.playbook_gate import GateTask, check

log = logging.getLogger(__name__)

RETRY_TEMPLATE = (
    "Your solution.py failed the hidden tests.\n{detail}\n\n"
    "Find the mistake, fix solution.py (it is still in the current folder) "
    "and check it before you finish.")


@dataclass
class Attempt:
    ok: Optional[bool]
    detail: str
    code: str = ""
    seconds: float = 0.0
    iterations: int = 0
    tokens: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "detail": self.detail, "code": self.code}


@dataclass
class TrainReport:
    tasks: int = 0
    passed_first: int = 0
    fixed_on_retry: int = 0
    failed: int = 0
    lessons_added: List[str] = field(default_factory=list)
    inconclusive: int = 0

    def line(self) -> str:
        return (f"{self.tasks} tasks: {self.passed_first} passed first time, "
                f"{self.fixed_on_retry} fixed after feedback, {self.failed} failed, "
                f"{self.inconclusive} unverified; "
                f"{len(self.lessons_added)} lesson(s) written "
                f"({', '.join(self.lessons_added) or 'none'})")


def agent_attempt_fn(run_agent: Callable[[str, str], Any], workdir: str,
                     file_name: str = "solution.py") -> Callable[..., Attempt]:
    """An attempt function around a real agent working in ``workdir``.

    ``run_agent(text, lessons_text)`` runs one agent task.  A first attempt
    starts from an empty folder; a retry keeps the folder (the agent fixes
    its own file) and is told what the judge saw.
    """
    from core.playbook_scratch import PlaybookScratch
    scratch = PlaybookScratch(workdir)

    def attempt(task: GateTask, lessons_text: str, feedback: str = "") -> Attempt:
        if not feedback:
            scratch.reset()
            text = (f"{task.prompt()}\n\nWrite the solution to {file_name} in the "
                    f"current folder, then finish.")
        else:
            text = f"{task.prompt()}\n\n" + RETRY_TEMPLATE.format(detail=feedback)
        t0 = time.time()
        iterations = tokens = 0
        try:
            result = run_agent(text, lessons_text)
            iterations = int(getattr(result, "iterations", 0) or 0)
            tokens = int(getattr(result, "total_tokens", 0) or 0)
        except Exception as exc:
            log.warning("Training attempt callback: %s", type(exc).__name__)
            # An unavailable/interrupted agent is not a judged wrong solution.
            # Match the gate adapter: do not grade a partial file, retry as a
            # content repair, or distil a failure from a callback exception.
            return Attempt(None, f"agent callback raised {type(exc).__name__}",
                           seconds=round(time.time() - t0, 1),
                           iterations=iterations, tokens=tokens)
        path = os.path.join(workdir, file_name)
        code = ""
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                code = fh.read()
        ok, detail = check(code, task)
        return Attempt(ok, detail, code, round(time.time() - t0, 1), iterations, tokens)
    return attempt


def frontier(results: Iterable[Dict[str, Any]], low: float = 0.2,
             high: float = 0.8) -> Dict[str, float]:
    """Task ids whose pass rate in earlier results lies in [low, high].

    ``results`` are rows with ``task`` and ``pass`` (as written by the A/B
    and training runs).  These are the tasks the model can learn from.
    """
    tally: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for row in results:
        if type(row.get("pass")) is not bool or row.get("attempt") == "retry":
            continue
        tally[str(row["task"])][0] += int(bool(row["pass"]))
        tally[str(row["task"])][1] += 1
    return {task: p / n for task, (p, n) in tally.items() if n and low <= p / n <= high}


class PlaybookTrainer:
    """Attempt, judge, retry with feedback, distil; lessons go on probation."""

    def __init__(self, store: PlaybookStore, distiller: Any,
                 attempt: Callable[..., Attempt],
                 lessons_for: Optional[Callable[[GateTask], str]] = None,
                 retry: bool = True, answers_path: str = "",
                 progress: Optional[Callable[[str], None]] = None, source: str = ""):
        self.store = store
        self.distiller = distiller
        self.attempt = attempt
        self.lessons_for = lessons_for or (lambda _t: "")
        self.retry = retry
        self.answers_path = answers_path
        self.progress = progress or (lambda _m: None)
        self.source = source

    def _save(self, task: GateTask, att: Attempt, kind: str, lessons_text: str) -> None:
        if not self.answers_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.answers_path)), exist_ok=True)
        row = {"task": task.task_id, "rating": task.rating, "category": task.category,
               "attempt": kind, "pass": att.ok, "detail": att.detail[:600],
               "code": att.code[:20000], "seconds": att.seconds,
               "iterations": att.iterations, "tokens": att.tokens,
               "with_playbook": bool(lessons_text), "time": time.time(),
               "source": self.source}
        with open(self.answers_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def train_one(self, task: GateTask, report: TrainReport) -> List[str]:
        lessons_text = self.lessons_for(task)
        first = self.attempt(task, lessons_text)
        self._save(task, first, "first", lessons_text)
        report.tasks += 1
        if first.ok is None:
            report.inconclusive += 1
            self.progress(f"{task.task_id}: unverified ({first.detail})")
            return []
        if first.ok:
            report.passed_first += 1
            self.progress(f"{task.task_id}: passed ({first.seconds:.0f}s)")
            return []
        attempts = [first]
        if self.retry:
            second = self.attempt(task, lessons_text, feedback=first.detail)
            self._save(task, second, "retry", lessons_text)
            attempts.append(second)
        if attempts[-1].ok is None:
            report.inconclusive += 1
            self.progress(f"{task.task_id}: retry unverified")
            return []
        if attempts[-1].ok:
            report.fixed_on_retry += 1
        else:
            report.failed += 1
        added = []
        for lesson in self.distiller.distill_attempts(
                task.prompt(), [a.as_dict() for a in attempts], source=self.source):
            for evidence in lesson.evidence:
                evidence["task_id"] = task.task_id
                evidence["task_fingerprint"] = task.fingerprint()
            kept = self.store.add(lesson)
            if kept is not None:
                added.append(kept.label)
        report.lessons_added.extend(added)
        verdict = "fixed after feedback" if attempts[-1].ok else "failed twice" if \
            self.retry else "failed"
        self.progress(f"{task.task_id}: {verdict}; lessons {', '.join(added) or 'none'}")
        return added

    def train(self, tasks: Sequence[GateTask]) -> TrainReport:
        report = TrainReport()
        for task in tasks:
            try:
                self.train_one(task, report)
            except Exception as exc:          # one bad task must not end the run
                log.warning("Training on %s: %s", task.task_id, exc)
                self.progress(f"{task.task_id}: error {exc}")
        return report


def scratch_dir(prefix: str = "jcoder_train_") -> str:
    return tempfile.mkdtemp(prefix=prefix)
