"""`jcoder agent playbook`: see, curate and check the lessons the agent learned.

  list      lessons with status, scope, how often used and how often it went well
  show      one lesson with the runs it was learned from
  add       write a rule yourself (active at once: you are the reviewer)
  promote / retire / probation   change a lesson's status by hand
  gate      try probation lessons on self-checking coding tasks (uses the model)

Only ``gate`` contacts a model server; the rest read the playbook file.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import ExitStack
from typing import Optional

import click
from rich.console import Console
from rich.table import Table

console = Console()


def _store():
    from core.paths import resolve_data_path
    from core.playbook import PlaybookStore
    return PlaybookStore(resolve_data_path("_playbook/playbook.db"))


def _run_isolated(agent, base_prompt: str, text: str, lessons_text: str,
                  working_dir: Optional[str] = None):
    """Use the same backend with fresh agent state and scratch-only file tools.

    No real project, memory, retrieval, sessions or telemetry are reused. This
    is scratch routing, not an operating-system security boundary for commands.
    """
    from agent.core import Agent
    from agent.tools import ToolRegistry
    if working_dir is None:
        with tempfile.TemporaryDirectory(prefix="jcoder_attempt_") as scratch:
            return _run_isolated(agent, base_prompt, text, lessons_text, scratch)
    original_tools = getattr(agent, "_tools", None)
    tools = ToolRegistry(working_dir=working_dir, allowed_dirs=[working_dir],
                         policy=getattr(original_tools, "policy", None),
                         max_command_timeout_s=getattr(original_tools, "_max_command_timeout_s", None))
    isolated = Agent(
        backend=agent._backend, tools=tools,
        system_prompt=base_prompt + (f"\n\n# Playbook\n{lessons_text}" if lessons_text else ""),
        max_iterations=agent._max_iterations, max_tokens_budget=agent._max_tokens_budget,
        context_window=agent._context_window, max_response_tokens=agent._max_response_tokens,
        sleep_fn=agent._sleep_fn,
    )
    return isolated.run(text)


def _lesson_number(text: str) -> int:
    value = str(text).strip().upper().lstrip("L")
    if not value.isdigit():
        raise click.BadParameter(f"'{text}' is not a lesson id (they look like L3)")
    return int(value)


@click.group("playbook")
def playbook_cmd():
    """Lessons learned from earlier runs: list, check, promote, retire."""


@playbook_cmd.command("list")
@click.option("--status", type=click.Choice(["probation", "active", "retired"]), default=None)
@click.option("--scope", default=None, help="e.g. global, lang:python, project:jcoder")
@click.option("--limit", default=50, type=int)
def list_cmd(status, scope, limit):
    """Lessons, newest first."""
    store = _store()
    lessons = store.list(status=status, scope=scope, limit=limit)
    counts = store.counts()
    console.print(f"Active {counts['active']}, on probation {counts['probation']}, "
                  f"retired {counts['retired']}")
    if not lessons:
        console.print("No lessons yet. They are written after agent runs, and go "
                      "live after `jcoder agent playbook gate` or `promote`.")
        return
    table = Table()
    for name in ("Id", "Status", "Scope", "Rule", "Runs", "Used", "Went well"):
        table.add_column(name)
    for lesson in lessons:
        rule = ("AVOID: " if lesson.kind == "avoid" else "") + lesson.rule
        rate = f"{lesson.successes}/{lesson.uses}" if lesson.uses else "-"
        table.add_row(lesson.label, lesson.status, lesson.scope, rule[:90],
                      str(lesson.support), str(lesson.uses), rate)
    console.print(table)


@playbook_cmd.command("show")
@click.argument("lesson_id")
def show_cmd(lesson_id):
    """One lesson with its evidence."""
    console.print(_store().evidence_text(f"L{_lesson_number(lesson_id)}"), markup=False)


@playbook_cmd.command("add")
@click.argument("rule")
@click.option("--when", "when", default="", help="Situation where the rule applies")
@click.option("--avoid", is_flag=True, help="The rule says what NOT to do")
@click.option("--scope", default="global",
              help="global, lang:<language> or project:<folder name>")
def add_cmd(rule, when, avoid, scope):
    """Write a rule yourself.  It is active at once: you reviewed it."""
    import time
    from core.playbook import ACTIVE, Lesson
    store = _store()
    lesson = store.add(Lesson(rule=rule, when=when, kind="avoid" if avoid else "do",
                              scope=scope, evidence=[{
                                  "task": "(written by the owner)", "success": True,
                                  "why": "owner's rule", "time": time.time()}]))
    if lesson is None:
        raise click.ClickException("Not stored: a rule is 15 to 240 characters of words.")
    store.set_status(lesson.lesson_id, ACTIVE, note="added by the owner")
    console.print(f"[OK] {lesson.label} active: {lesson.rule}")


def _set(lesson_id: str, status: str, note: str) -> None:
    store = _store()
    number = _lesson_number(lesson_id)
    if not store.set_status(number, status, note=note):
        raise click.ClickException(f"No lesson L{number}.")
    console.print(f"[OK] L{number} is now {status}")


@playbook_cmd.command("promote")
@click.argument("lesson_id")
def promote_cmd(lesson_id):
    """Make a lesson active without the gate (you vouch for it)."""
    _set(lesson_id, "active", "promoted by the owner")


@playbook_cmd.command("retire")
@click.argument("lesson_id")
def retire_cmd(lesson_id):
    """Stop using a lesson (kept for the record)."""
    _set(lesson_id, "retired", "retired by the owner")


@playbook_cmd.command("probation")
@click.argument("lesson_id")
def probation_cmd(lesson_id):
    """Send a lesson back to be checked again."""
    _set(lesson_id, "probation", "sent back for checking by the owner")


def run_gate(stack, store, mode: str = "agent", bank: str = "", limit: int = 0,
             tasks_per_lesson: int = 5, require_gain: bool = False,
             apply: bool = True, say=console.print):
    """Gate the probation lessons with the model behind ``stack``.

    ``mode="agent"`` runs the real agent on each task (in a scratch folder,
    with nothing fed to the learning stores); ``mode="code"`` asks the model
    for the code in one reply, which is cheaper.
    """
    from core.playbook_gate import (
        PlaybookGate, agent_solver, code_solver, default_tasks, load_tasks)
    tasks = load_tasks(bank) if bank else default_tasks()
    backend = stack["backend"]
    with ExitStack() as resources:
        if mode == "code":
            def ask(prompt: str) -> str:
                reply = backend.chat([{"role": "user", "content": prompt}], tools=None,
                                     temperature=0.1, max_tokens=1500)
                return getattr(reply, "content", "") or ""
            solve = code_solver(ask)
        else:
            agent = stack["agent"]
            base_prompt = getattr(agent, "_system_prompt", "") or ""
            workdir = resources.enter_context(tempfile.TemporaryDirectory(prefix="jcoder_gate_"))

            def run_agent(text: str, lessons_text: str, wd: str):
                return _run_isolated(agent, base_prompt, text, lessons_text, wd)
            solve = agent_solver(run_agent, workdir=workdir)
        gate = PlaybookGate(store, solve, tasks=tasks, tasks_per_lesson=tasks_per_lesson,
                            require_gain=require_gain, progress=lambda m: say(f"  {m}"))
        return gate.run(limit=limit, apply=apply)


@playbook_cmd.command("gate")
@click.option("--limit", default=0, type=int, help="Check at most this many lessons (0 = all)")
@click.option("--mode", type=click.Choice(["agent", "code"]), default="agent",
              help="agent: the real agent solves each task (default); code: one model reply")
@click.option("--bank", default="", help="JSON file of tasks (default: the flywheel challenges)")
@click.option("--tasks-per-lesson", default=5, type=int)
@click.option("--require-gain", is_flag=True,
              help="Promote only a lesson that fixes a task, not one that merely breaks none")
@click.option("--dry-run", is_flag=True, help="Report verdicts without changing statuses")
@click.option("--provider", default="", help="Model server profile (default: the attached one)")
@click.option("--max-iterations", default=25, type=int)
def gate_cmd(limit, mode, bank, tasks_per_lesson, require_gain, dry_run, provider,
             max_iterations):
    """Try lessons on probation; promote those that break nothing, retire those that do."""
    from cli.agent_cmd import _build_stack
    store = _store()
    waiting = store.counts()["probation"]
    if not waiting:
        console.print("No lessons on probation.")
        return
    console.print(f"Checking {min(waiting, limit) if limit else waiting} lesson(s) "
                  f"in {mode} mode ...")
    workdir = tempfile.mkdtemp(prefix="jcoder_gate_")
    stack = _build_stack(provider=provider, working_dir=workdir,
                         max_iterations=max_iterations)
    verdicts = run_gate(stack, store, mode=mode, bank=bank, limit=limit,
                        tasks_per_lesson=tasks_per_lesson, require_gain=require_gain,
                        apply=not dry_run)
    promoted = sum(1 for v in verdicts if v.status == "active")
    retired = sum(1 for v in verdicts if v.status == "retired")
    console.print(f"\nPromoted {promoted}, retired {retired}, still on probation "
                  f"{len(verdicts) - promoted - retired}" + (" (dry run: nothing changed)"
                                                             if dry_run else ""))
    import shutil
    shutil.rmtree(workdir, ignore_errors=True)


def run_train(stack, store, tasks, retry: bool = True, answers_path: str = "",
              source: str = "", say=console.print):
    """Train on ``tasks`` with the agent behind ``stack``: attempt, judge,
    retry once with the judge's feedback, distil lessons (on probation)."""
    from core.lesson_distiller import LessonDistiller, scopes_for
    from core.playbook_train import PlaybookTrainer, agent_attempt_fn
    agent = stack["agent"]
    base_prompt = getattr(agent, "_system_prompt", "") or ""
    with tempfile.TemporaryDirectory(prefix="jcoder_train_") as workdir:
        def lessons_for(task) -> str:
            chosen = store.select(task.prompt(), ["global", "lang:python"] + list(task.scopes))
            return store.render(chosen)

        attempt = agent_attempt_fn(
            lambda text, lessons_text: _run_isolated(agent, base_prompt, text, lessons_text, workdir),
            workdir)
        trainer = PlaybookTrainer(store, LessonDistiller.for_backend(stack["backend"]), attempt,
                                  lessons_for=lessons_for, retry=retry,
                                  answers_path=answers_path, source=source,
                                  progress=lambda m: say(f"  {m}"))
        return trainer.train(tasks)


@playbook_cmd.command("train")
@click.option("--bank", required=True, help="JSON file of tasks with tests (gate or eval format)")
@click.option("--min-rating", default=0, type=int, help="Only tasks rated at least this")
@click.option("--max-rating", default=0, type=int, help="Only tasks rated at most this")
@click.option("--frontier", "frontier_file", default="",
              help="JSONL of earlier results: train only on tasks passed 20-80% of the time")
@click.option("--limit", default=0, type=int, help="At most this many tasks (0 = all)")
@click.option("--no-retry", is_flag=True, help="Do not retry a failed task with the judge's feedback")
@click.option("--answers", default="", help="JSONL file to append every judged attempt to "
              "(default: data/eval/answers/<bank name>.jsonl)")
@click.option("--provider", default="", help="Model server profile (default: the attached one)")
@click.option("--max-iterations", default=25, type=int)
def train_cmd(bank, min_rating, max_rating, frontier_file, limit, no_retry, answers, provider,
              max_iterations):
    """Learn lessons from judged attempts on a task bank (uses the model).

    The agent attempts each task; a failure is retried once with what the
    judge saw, and the attempts are distilled into lessons on probation.
    Run `agent playbook gate` afterwards to check them on other tasks.
    """
    import json
    import shutil
    from cli.agent_cmd import _build_stack
    from core.paths import resolve_data_path
    from core.playbook_gate import load_tasks
    from core.playbook_train import frontier
    tasks = load_tasks(bank)
    if min_rating or max_rating:
        tasks = [t for t in tasks if min_rating <= t.rating <= (max_rating or 10 ** 6)]
    if frontier_file:
        with open(frontier_file, encoding="utf-8") as fh:
            keep = frontier(json.loads(line) for line in fh if line.strip())
        tasks = [t for t in tasks if t.task_id in keep]
    if limit:
        tasks = tasks[:limit]
    if not tasks:
        raise click.ClickException("No tasks left to train on.")
    name = os.path.splitext(os.path.basename(bank))[0]
    answers = answers or resolve_data_path(f"data/eval/answers/{name}.jsonl")
    workdir = tempfile.mkdtemp(prefix="jcoder_train_")
    stack = _build_stack(provider=provider, working_dir=workdir, max_iterations=max_iterations)
    store = _store()
    console.print(f"Training on {len(tasks)} task(s) from {name}"
                  f"{'' if no_retry else ', with one retry after feedback'} ...")
    try:
        report = run_train(stack, store, tasks, retry=not no_retry, answers_path=answers,
                           source=name)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    console.print(f"\n{report.line()}")
    console.print(f"Attempts saved to {answers}")
    if report.lessons_added:
        console.print("Next: [bold]jcoder agent playbook gate[/bold] checks the new lessons.")
