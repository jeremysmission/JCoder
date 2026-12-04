"""Click CLI commands for the autonomous agent."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _get_agent_config():
    """Load agent config for persistence path lookups (no server probing)."""
    from agent.config_loader import load_agent_config
    return load_agent_config(resolve_provider=False)


def _goals_path() -> str:
    """Config-driven goals persistence path."""
    from core.paths import resolve_data_path
    try:
        return resolve_data_path(_get_agent_config().goals_path)
    except Exception:
        return str(_REPO_ROOT / "data" / "agent_goals.json")


def _session_dir() -> str:
    """Config-driven session directory."""
    from core.paths import resolve_data_path
    try:
        return resolve_data_path(_get_agent_config().session_dir)
    except Exception:
        return str(_REPO_ROOT / "data" / "agent_sessions")


def _db(relative: str) -> str:
    """Self-learning database under the JCoder data root (not the cwd)."""
    from core.paths import resolve_data_path
    return resolve_data_path(relative)


# A typo ("olama") used to surface as a ValueError traceback from deep in
# the backend factory; a choice is rejected up front and the GUI renders it
# as a dropdown.
_BACKEND_CHOICE = click.Choice(["openai", "ollama", "anthropic"])
_FIM_FORMATS = ("auto", "devstral", "codellama", "starcoder", "deepseek",
                "chat", "generic")


def _fim_format_for(model_name: str) -> str:
    """Fill-in-middle token format for a model, from its name.

    The command used to default to Devstral's tokens whatever model was
    loaded; any other model saw them as plain text.
    """
    name = (model_name or "").lower()
    for marker, fmt in (("devstral", "devstral"), ("codestral", "devstral"),
                        ("codellama", "codellama"), ("starcoder", "starcoder"),
                        ("deepseek", "deepseek")):
        if marker in name:
            return fmt
    # Anything else is taken to be a chat model and asked in words: raw
    # "### PREFIX" markers got prose back from them, not code.
    return "chat"


_PROVIDER_HELP = ("Model server profile from config/providers.yaml: auto, strata, "
                  "ollama, llamacpp, lmstudio, vllm, openrouter, openai, anthropic "
                  "(see `jcoder provider list`)")


def _build_stack(backend: str = "", model: str = "", endpoint: str = "",
                 max_iterations: int = 50, working_dir: str = ".",
                 mode: str = "agent", profile: str = "", provider: str = ""):
    """Build the full agent stack via bridge, with CLI overrides.

    Uses create_wired_agent() so telemetry, experience replay,
    meta-cognitive, and active learning are always wired.

    Which model server is used, most specific first: ``--backend`` /
    ``--endpoint`` flags, ``--provider``, $JCODER_PROVIDER, the ``active``
    entry of config/providers.yaml, then the legacy agent.yaml values.
    """
    from agent.config_loader import load_agent_config, apply_profile, override_backend
    from agent.bridge import create_wired_agent
    from core.providers import ProviderError

    backend, model, endpoint = backend or "", model or "", endpoint or ""
    try:
        # Explicit --backend/--endpoint describe a server themselves, so no
        # provider is resolved (and no local ports are probed) for them.
        cfg = load_agent_config(
            provider=provider or None,
            resolve_provider=not (backend or endpoint),
        )
    except ProviderError as exc:
        raise click.ClickException(str(exc)) from exc
    if profile:
        try:
            apply_profile(cfg, profile)
        except KeyError as exc:
            raise click.BadParameter(str(exc.args[0]), param_hint="--profile") from exc
    override_backend(cfg, backend=backend, model=model, endpoint=endpoint)
    if max_iterations != 50:
        cfg.max_iterations = max_iterations
    cfg.working_dir = working_dir
    if mode != "agent" or not profile:
        cfg.mode = mode

    try:
        agent, bridge = create_wired_agent(config=cfg)
    except PermissionError as exc:   # network policy refused the endpoint
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:        # bad safety setting in agent.yaml
        raise click.ClickException(str(exc)) from exc

    # On a terminal the person can approve commands that are off the allowed
    # list; elsewhere (GUI, pipes, autopilot) those commands are refused.
    from cli.approval import install_terminal_approval
    install_terminal_approval(agent)

    # `jcoder detach` in another window stops this agent at its next step.
    # A server named explicitly for this run is the person's one-off choice
    # and is not subject to the saved state.
    import os as _os
    if not (provider or backend or endpoint
            or _os.environ.get("JCODER_PROVIDER") or _os.environ.get("JCODER_BASE_URL")):
        from cli.attach_cmd import detached_stop_check
        agent.stop_check = detached_stop_check(cfg.config_dir or None)

    # Reconstruct a stack-like dict so callers keep working
    stack = {
        "agent": agent,
        "bridge": bridge,
        "backend": agent._backend,
        "config": cfg,
        "session_store": getattr(agent, "_session_store", None),
    }
    return stack


def _prime(stack, task: str, cycle: bool = False) -> None:
    """Give the agent what earlier runs learned about ``task``.

    Does nothing unless ``self_learning.learned_context`` is on in
    agent.yaml.  ``cycle=True`` (study, autopilot) adds what is new since
    the last study cycle.
    """
    bridge = stack.get("bridge")
    if bridge is None or not hasattr(bridge, "prime_agent"):
        return
    added = bridge.prime_agent(task, include_whats_new=cycle)
    if added:
        console.print(f"[dim]Learned context: {len(added)} characters from "
                      f"earlier runs added to the prompt[/dim]")


def _print_session_id(agent) -> None:
    """Say which session this was, so it can be resumed."""
    session_id = getattr(agent, "session_id", None) or getattr(agent, "_session_id", "")
    if session_id:
        console.print(f"[dim]Session: {session_id}  "
                      f"(resume with: jcoder agent resume {session_id})[/dim]")


def _goal_table(title: str, goal_list):
    """Print a Rich table of goals."""
    table = Table(title=title)
    table.add_column("#", style="dim", width=4)
    table.add_column("Priority", width=8)
    table.add_column("Title")
    table.add_column("Status", width=10)
    for i, g in enumerate(goal_list, 1):
        table.add_row(str(i), str(getattr(g, "priority", "-")),
                      str(getattr(g, "title", g)),
                      str(getattr(g, "status", "pending")))
    console.print(table)


@click.group("agent")
@click.pass_context
def agent_cmd(ctx):
    """Autonomous agent commands."""
    # --mock swaps the RAG pipeline's backends only.  It was silently
    # ignored here, so a "mock" agent run used the real model and real tools.
    if (ctx.obj or {}).get("mock") and ctx.invoked_subcommand in _NEEDS_MODEL:
        raise click.UsageError(
            "--mock is not supported by agent commands that run the model "
            "(the agent would use the real backend and real tools)."
        )


_NEEDS_MODEL = {"run", "study", "autopilot", "resume", "complete"}


@agent_cmd.command("run")
@click.argument("task")
@click.option("--profile", default="",
              help="Query profile: code, debug, review, explain, refactor, quick, deep")
@click.option("--mode", default="agent",
              type=click.Choice(["agent", "code", "qa", "review", "explain", "debug", "refactor"]),
              help="Prompt mode (overrides profile mode)")
@click.option("--backend", default=None, type=_BACKEND_CHOICE,
              help="LLM backend protocol (default from config)")
@click.option("--model", default="", help="Model name (default from config)")
@click.option("--endpoint", default="", help="API endpoint URL")
@click.option("--provider", default="", help=_PROVIDER_HELP)
@click.option("--max-iterations", default=50, type=int)
@click.option("--working-dir", default=".", help="Working directory for agent")
@click.option("--verification-plan", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Host-owned checks for this exact task (loaded before running)")
def run(task, profile, mode, backend, model, endpoint, provider, max_iterations,
        working_dir, verification_plan=None):
    """Run the agent on a single TASK."""
    verifier = None
    if verification_plan:
        from core.verification_plan import VerificationPlan
        try:
            verifier = VerificationPlan(verification_plan, task=task, workspace=working_dir)
        except (ValueError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc
    stack = _build_stack(backend, model, endpoint, max_iterations,
                         working_dir, mode, profile, provider=provider)
    if verifier is not None:
        stack["bridge"].outcome_verifier = verifier
    cfg = stack["config"]
    agent = stack["agent"]
    console.print(f"[bold]Agent starting:[/bold] {task[:80]}")
    label = f"profile={profile}" if profile else f"mode={cfg.mode}"
    # Show what is really in use, not which flags happened to be typed.
    served = getattr(stack["backend"], "model", "") or cfg.model or "auto"
    console.print(f"  {label}  provider={cfg.provider or 'agent.yaml'}  "
                  f"backend={cfg.backend}  model={served}  "
                  f"max_iter={cfg.max_iterations}\n")
    _prime(stack, task)
    result = agent.run(task)
    tag = "[bold green][COMPLETED]" if result.success else "[bold red][STOPPED]"
    console.print(f"\n{tag} {result.iterations} iterations, "
                  f"{result.tokens} tokens")
    console.print(f"[bold]Summary:[/bold] {result.summary}")
    # Learning feedback makes several more model calls; the person has the
    # answer on screen before those start.
    bridge = stack.get("bridge")
    if bridge:
        bridge.on_task_complete(task, result)
    evidence = getattr(result, "verification", None)
    console.print(f"[bold]Outcome verification:[/bold] {getattr(evidence, 'verdict', 'unknown')}")
    _print_session_id(agent)
    if result.steps:
        table = Table(title="Steps")
        table.add_column("#", style="dim", width=4)
        table.add_column("Action")
        for i, step in enumerate(result.steps, 1):
            table.add_row(str(i), str(step)[:120])
        console.print(table)
    if not result.success or getattr(evidence, "reward", None) == 0.0:
        raise SystemExit(1)
    if verifier is not None and getattr(evidence, "reward", None) is None:
        raise SystemExit(2)


@agent_cmd.command("study")
@click.argument("topic")
@click.option("--backend", default=None, type=_BACKEND_CHOICE,
              help="LLM backend protocol (default from config)")
@click.option("--model", default="", help="Model name (default from config)")
@click.option("--endpoint", default="", help="API endpoint URL")
@click.option("--provider", default="", help=_PROVIDER_HELP)
def study(topic, backend, model, endpoint, provider):
    """Queue a self-study goal on TOPIC."""
    from agent.goals import GoalQueue, StudyEngine
    stack = _build_stack(backend, model, endpoint, provider=provider)
    goals = GoalQueue(persist_path=_goals_path())
    engine = StudyEngine(agent=stack["agent"], goals=goals,
                         llm_backend=stack["backend"])
    console.print(f"[bold]Generating study goals for:[/bold] {topic}\n")
    _prime(stack, f"study:{topic}", cycle=True)
    result = engine.study(topic)
    bridge = stack.get("bridge")
    if bridge and result:
        bridge.on_task_complete(f"study:{topic}", result)
    if bridge:
        bridge.mark_cycle()  # the next cycle's "what is new" starts here
    queued = goals.list()
    if not queued:
        console.print("[WARN] No goals were queued.")
        return
    _goal_table(f"Queued Goals ({len(queued)})", queued)


@agent_cmd.command("goals")
@click.option("--status", default=None,
              help="Filter by status: pending, in_progress, completed, failed")
def goals(status):
    """List goals in the queue."""
    from agent.goals import GoalQueue
    queue = GoalQueue(persist_path=_goals_path())
    items = queue.list()
    if status:
        status = {"done": "completed"}.get(status, status)   # the old help said "done"
        items = [g for g in items if getattr(g, "status", "pending") == status]
    if not items:
        console.print("No goals found." +
                      (f" (filter: status={status})" if status else ""))
        return
    _goal_table(f"Goal Queue ({len(items)})", items)


@agent_cmd.command("autopilot")
@click.option("--max-goals", default=10, type=int,
              help="Max goals to process before stopping")
@click.option("--backend", default=None, type=_BACKEND_CHOICE,
              help="LLM backend protocol (default from config)")
@click.option("--model", default="", help="Model name (default from config)")
@click.option("--endpoint", default="", help="API endpoint URL")
@click.option("--provider", default="", help=_PROVIDER_HELP)
def autopilot(max_goals, backend, model, endpoint, provider):
    """Run the agent in autonomous study mode."""
    from agent.goals import GoalQueue, StudyEngine
    stack = _build_stack(backend, model, endpoint, provider=provider)
    goals_q = GoalQueue(persist_path=_goals_path())
    engine = StudyEngine(agent=stack["agent"], goals=goals_q,
                         llm_backend=stack["backend"])
    console.print(f"[bold]Autopilot:[/bold] processing up to "
                  f"{max_goals} goals\n")
    _prime(stack, f"autopilot:{max_goals}", cycle=True)
    bridge = stack.get("bridge")

    def _learn(_goal, result) -> None:
        # Every goal the agent ran is fed back, under the goal it ran.
        # run_loop returns nothing, so the single call after the loop that
        # used to stand here never ran: self-study taught the stores nothing.
        if bridge is None or result is None or not hasattr(result, "success"):
            return
        ran = engine.last_goal or _goal
        task = (getattr(ran, "description", "") or getattr(ran, "title", "")
                or f"autopilot:{max_goals}")
        try:
            bridge.on_task_complete(task, result)
        except Exception as exc:  # learning must not stop the study loop
            console.print(f"[yellow][WARN] Learning feedback failed: {exc}[/yellow]")

    engine.run_loop(max_goals=max_goals, on_complete=_learn)
    _gate_after_autopilot(stack)
    if bridge:
        bridge.mark_cycle()  # the next cycle's "what is new" starts here
    from agent.goals import COMPLETED, FAILED, PENDING
    all_g = goals_q.list()
    done = sum(1 for g in all_g if getattr(g, "status", "") == COMPLETED)
    errs = sum(1 for g in all_g if getattr(g, "status", "") == FAILED)
    pend = sum(1 for g in all_g if getattr(g, "status", "") == PENDING)
    console.print(f"\n[bold]Autopilot finished[/bold]")
    console.print(f"  Completed: {done}  Failed: {errs}  Remaining: {pend}")


def _gate_after_autopilot(stack) -> None:
    """Self-study is a session the person started to spend model time on, so
    the lessons it produced are checked at its end (playbook gate), when
    ``self_learning.playbook_gate_after_autopilot`` is on."""
    bridge = stack.get("bridge")
    store = getattr(bridge, "playbook", None)
    if store is None:
        return
    from agent.bridge_factory import _get_self_learning_config
    config = _get_self_learning_config()
    if not config.get("playbook_gate_after_autopilot", True):
        return
    if not store.counts().get("probation"):
        return
    limit = int(config.get("playbook_gate_limit", 5) or 0)
    console.print(f"\n[bold]Checking new lessons[/bold] (up to {limit or 'all'})")
    import tempfile
    from cli.playbook_cmd import run_gate
    workdir = tempfile.mkdtemp(prefix="jcoder_gate_")
    try:
        gate_stack = _build_stack(working_dir=workdir, max_iterations=25)
        run_gate(gate_stack, store, mode="agent", limit=limit)
    except Exception as exc:  # the study session itself already succeeded
        console.print(f"[yellow][WARN] Lesson check skipped: {exc}[/yellow]")
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


@agent_cmd.command("resume")
@click.argument("session_id")
@click.option("--followup", default="", help="Additional instruction to append")
@click.option("--backend", default=None, type=_BACKEND_CHOICE,
              help="LLM backend protocol (default from config)")
@click.option("--model", default="", help="Model name (default from config)")
@click.option("--endpoint", default="", help="API endpoint URL")
@click.option("--provider", default="", help=_PROVIDER_HELP)
def resume(session_id, followup, backend, model, endpoint, provider):
    """Resume a previous agent session."""
    stack = _build_stack(backend, model, endpoint, provider=provider)
    agent = stack["agent"]
    if followup:
        # Inject follow-up into session history before resuming
        session_store = stack["session_store"]
        if session_store:
            data = session_store.load(session_id)
            data["history"].append({"role": "user", "content": followup})
            # Keep the input/output split: saving only the total reset the
            # per-direction counters the resumed run restores from.
            session_store.save(session_id, data["task"], data["history"],
                               status="active",
                               iterations=data.get("iterations", 0),
                               tokens=data.get("total_tokens", 0),
                               input_tokens=data.get("input_tokens"),
                               output_tokens=data.get("output_tokens"))
    console.print(f"[bold]Resuming session:[/bold] {session_id}")
    if followup:
        console.print(f"  Follow-up: {followup[:80]}")
    try:
        result = agent.resume(session_id)
    except FileNotFoundError as exc:
        raise click.ClickException(
            f"No session '{session_id}'. List them with: jcoder agent sessions"
        ) from exc
    bridge = stack.get("bridge")
    if bridge:
        bridge.on_task_complete(f"resume:{session_id}", result)
    tag = "[bold green][OK]" if result.success else "[bold red][FAIL]"
    console.print(f"\n{tag} {result.iterations} iterations, "
                  f"{result.tokens} tokens")
    console.print(f"[bold]Summary:[/bold] {result.summary}")
    if not result.success:
        raise SystemExit(1)


@agent_cmd.command("sessions")
@click.option("--status", default=None, help="Filter: active, completed, failed")
@click.option("--search", default=None, help="Search task descriptions")
@click.option("--delete", default=None, help="Delete a session by ID")
@click.option("--cleanup-days", default=None, type=int,
              help="Delete sessions older than N days")
def sessions(status, search, delete, cleanup_days):
    """List, search, or manage agent sessions."""
    from agent.session import SessionStore
    store = SessionStore(store_dir=_session_dir())
    if delete:
        ok = store.delete(delete)
        console.print(f"[bold green][OK][/bold green] Deleted {delete}" if ok
                      else f"[bold red][FAIL][/bold red] Not found: {delete}")
        return
    if cleanup_days is not None:
        n = store.cleanup(max_age_days=cleanup_days)
        console.print(f"[OK] Cleaned up {n} sessions older than {cleanup_days} days")
        return
    if search:
        items = store.search(search)
    else:
        items = store.list_sessions(status=status)
    if not items:
        console.print("No sessions found.")
        return
    table = Table(title=f"Sessions ({len(items)})")
    # The full id: resume and --delete need it, and the table used to
    # show only the first 12 of 36 characters.
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Task", max_width=50)
    table.add_column("Status", width=10)
    table.add_column("Iters", width=5)
    table.add_column("Updated")
    for s in items:
        table.add_row(s.session_id, s.task[:50],
                      s.status, str(s.iterations),
                      s.updated_at[:19] if s.updated_at else "")
    console.print(table)


@agent_cmd.command("strategies")
def strategies():
    """Show learned strategy rankings from meta-cognitive controller."""
    from core.meta_cognitive import MetaCognitiveController
    meta = MetaCognitiveController(db_path=_db("_meta_cog/agent_controller.db"))
    report = meta.strategy_report()
    best = meta.best_strategy_per_type()
    if not report:
        console.print("No strategy data yet. Run some tasks first.")
        return
    for qtype, arms in sorted(report.items()):
        table = Table(title=f"Query Type: {qtype} (best: {best.get(qtype, '?')})")
        table.add_column("Strategy", width=14)
        table.add_column("Mean Reward", width=12)
        table.add_column("Uses", width=6)
        table.add_column("Avg Latency", width=12)
        table.add_column("Confidence", width=10)
        for strat, info in sorted(arms.items(),
                                   key=lambda x: x[1]["mean_reward"], reverse=True):
            table.add_row(strat, f"{info['mean_reward']:.3f}",
                          str(info["total_uses"]),
                          f"{info['avg_latency_ms']:.0f}ms",
                          f"{info['confidence']:.3f}")
        console.print(table)
        console.print()


@agent_cmd.command("feedback")
@click.argument("query_id")
@click.option("--good", "signal", flag_value="good", help="Mark as good result")
@click.option("--bad", "signal", flag_value="bad", help="Mark as bad result")
@click.option("--note", default="", help="Optional note about the feedback")
def feedback(query_id, signal, note):
    """Give feedback on a query by QUERY_ID (from telemetry)."""
    if not signal:
        console.print("[bold red][FAIL][/bold red] Must specify --good or --bad")
        raise SystemExit(1)

    from core.telemetry import TelemetryStore
    telem = TelemetryStore(db_path=_db("_telemetry/agent_events.db"))

    # Verify query_id exists
    recent = telem.recent(limit=500)
    match = [e for e in recent if e.query_id == query_id]
    if not match:
        console.print(f"[bold red][FAIL][/bold red] query_id '{query_id}' not found "
                      f"in recent telemetry")
        raise SystemExit(1)

    feedback_val = signal if not note else f"{signal}: {note}"
    telem.set_feedback(query_id, feedback_val)
    event = match[0]
    console.print(f"[bold green][OK][/bold green] Feedback '{signal}' set for "
                  f"{query_id}")
    console.print(f"  Query: {event.query_text[:80]}")

    # Feed back into meta-cognitive controller (updates Thompson Sampling arms)
    try:
        from core.meta_cognitive import MetaCognitiveController
        meta = MetaCognitiveController(db_path=_db("_meta_cog/agent_controller.db"))
        reward = 1.0 if signal == "good" else 0.0
        meta.report_outcome(event.query_text, "agent", reward,
                            latency_ms=event.generation_latency_ms)
    except Exception:
        pass  # meta-cog optional

    # For bad feedback, store in experience as negative example for analysis
    if signal == "bad":
        try:
            from core.experience_replay import ExperienceStore
            exp = ExperienceStore(db_path=_db("_experience/agent_replay.db"),
                                  min_confidence=0.0)
            # negative=True: recorded as a failure.  Without it the entry
            # either failed the store's quality gate and was dropped, or
            # passed it and was later replayed as a *successful* example.
            exp.store(exp_id=f"bad_{query_id}", query=event.query_text,
                      answer=f"[BAD] {note or 'User marked as bad'}: "
                             f"{event.answer_snippet}",
                      source_files=event.source_files, confidence=0.0,
                      negative=True)
        except Exception:
            pass  # experience store optional


@agent_cmd.command("telemetry")
@click.option("--limit", default=10, type=int, help="Number of recent events")
@click.option("--failed", is_flag=True, help="Show only failed/bad queries")
def telemetry_cmd(limit, failed):
    """Show recent telemetry events (for feedback targeting)."""
    from core.telemetry import TelemetryStore
    telem = TelemetryStore(db_path=_db("_telemetry/agent_events.db"))

    events = telem.failed_queries(limit=limit) if failed else telem.recent(limit=limit)
    if not events:
        console.print("No telemetry events found.")
        return
    table = Table(title=f"{'Failed' if failed else 'Recent'} Events ({len(events)})")
    table.add_column("ID", style="dim", width=14)
    table.add_column("Query", max_width=50)
    table.add_column("Conf", width=5)
    table.add_column("Feedback", width=10)
    table.add_column("Time")
    for e in events:
        import datetime
        ts = datetime.datetime.fromtimestamp(e.timestamp).strftime("%m-%d %H:%M")
        table.add_row(e.query_id, e.query_text[:50],
                      ("unknown" if e.confidence is None else f"{e.confidence:.1f}"), e.feedback or "-", ts)
    console.print(table)


@agent_cmd.command("complete")
@click.argument("file_path")
@click.option("--line", required=True, type=int, help="Line number for completion")
@click.option("--model-format", default="auto", type=click.Choice(_FIM_FORMATS),
              help="Fill-in-middle token format (auto = from the model name)")
@click.option("--backend", default=None, type=_BACKEND_CHOICE,
              help="LLM backend protocol (default from config)")
@click.option("--model", default="", help="Model name (default from config)")
@click.option("--endpoint", default="", help="API endpoint URL")
@click.option("--provider", default="", help=_PROVIDER_HELP)
def complete(file_path, line, model_format, backend, model, endpoint, provider):
    """Complete code at a specific line in a file."""
    from agent.prompts import FIMFormatter

    target = Path(file_path)
    if not target.is_file():
        console.print(f"[bold red][FAIL][/bold red] File not found: {file_path}")
        raise SystemExit(1)

    source = target.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)

    if line < 1 or line > len(lines) + 1:
        console.print(
            f"[bold red][FAIL][/bold red] Line {line} out of range "
            f"(file has {len(lines)} lines)")
        raise SystemExit(1)

    prefix = "".join(lines[:line - 1])
    suffix = "".join(lines[line - 1:])

    stack = _build_stack(backend, model, endpoint, provider=provider)
    llm = stack["backend"]
    if model_format == "auto":
        model_format = _fim_format_for(getattr(llm, "model", "") or stack["config"].model)
    formatter = FIMFormatter(model_format)
    prompt = formatter.format_completion(prefix, suffix)
    console.print(f"[bold]FIM completion:[/bold] {file_path}:{line}  "
                  f"format={model_format}")

    response = llm.chat(
        [{"role": "user", "content": prompt}],
        tools=[],
    )

    completion = formatter.extract_completion(response.content)
    console.print(f"\n[bold green]Completion:[/bold green]\n{completion}")


from cli.whats_new_cmd import whats_new_cmd  # noqa: E402

agent_cmd.add_command(whats_new_cmd)

from cli.playbook_cmd import playbook_cmd  # noqa: E402

agent_cmd.add_command(playbook_cmd)


# -----------------------------------------------------------------------
# Wire into main CLI by adding to the bottom of cli/commands.py:
#
#   from cli.agent_cmd import agent_cmd      # noqa: E402
#   cli.add_command(agent_cmd)
# -----------------------------------------------------------------------
