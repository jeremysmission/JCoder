"""Interactive chat REPL for the JCoder agent."""

from __future__ import annotations

import uuid
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()

# -- Slash-command help text ------------------------------------------------

_HELP_TEXT = """
[bold]Available commands:[/bold]
  /help               Show this help message
  /quit, /exit        Save session and exit
  /save               Save current session
  /load <session_id>  Load a previous session
  /sessions           List recent sessions
  /clear              Clear conversation history
  /tools              List available tools
  /model              Show current model info

[bold]Input:[/bold]
  Each line is one message, and the conversation carries over between them.
  For a multi-line message (a traceback, a snippet) type ''' on a line of
  its own, paste, and close with ''' on its own line.
  Ctrl+C while the agent is working interrupts that turn, not the session.
"""

_AUTOSAVE_INTERVAL = 5


# -- Build stack (mirrors agent_cmd._build_stack) ---------------------------

def _build_stack(
    backend: str = "",
    model: str = "",
    endpoint: str = "",
    working_dir: str = ".",
    provider: str = "",
):
    """Build the full agent stack via config_loader, with CLI overrides.

    Same resolution order as ``jcoder agent run``: --backend/--endpoint,
    then --provider, $JCODER_PROVIDER, providers.yaml, agent.yaml.  The
    overrides go through ``override_backend`` so the API key and default
    model follow the server actually chosen (assigning ``cfg.backend``
    directly left the key and model of the YAML backend in place).
    """
    from agent.config_loader import (
        build_agent_from_config, load_agent_config, override_backend,
    )
    from core.providers import ProviderError

    backend, model, endpoint = backend or "", model or "", endpoint or ""
    try:
        cfg = load_agent_config(
            provider=provider or None,
            resolve_provider=not (backend or endpoint),
        )
    except ProviderError as exc:
        raise click.ClickException(str(exc)) from exc
    override_backend(cfg, backend=backend, model=model, endpoint=endpoint)
    cfg.working_dir = working_dir
    cfg.mode = "agent"
    try:
        stack = build_agent_from_config(cfg)
    except PermissionError as exc:   # network policy refused the endpoint
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:        # bad safety setting in agent.yaml
        raise click.ClickException(str(exc)) from exc
    from cli.approval import install_terminal_approval
    install_terminal_approval(stack.get("tools"))

    # `jcoder detach` in another window stops this agent at its next step.
    # A server named explicitly for this run is the person's one-off choice
    # and is not subject to the saved state.
    import os as _os
    if not (provider or backend or endpoint
            or _os.environ.get("JCODER_PROVIDER") or _os.environ.get("JCODER_BASE_URL")):
        from cli.attach_cmd import detached_stop_check
        stack["agent"].stop_check = detached_stop_check(cfg.config_dir or None)
    return stack


def _adopt_session_id(agent, session_id: str) -> None:
    """Make the agent save under the REPL's session id.

    The agent saves its own session after every turn; with two different
    ids each conversation was written to two files.
    """
    try:
        agent.session_id = session_id
    except AttributeError:
        agent._session_id = session_id


def _read_message(first_line: str) -> str:
    """Return one message; a line of three quote characters opens a block."""
    fences = ('"' * 3, "'" * 3)
    if first_line not in fences:
        return first_line
    lines = []
    while True:
        line = console.input("[dim]... [/dim]")
        if line.strip() == first_line:
            break
        lines.append(line)
    return "\n".join(lines).strip()


# -- Session helpers --------------------------------------------------------

def _save_session(session_store, session_id, agent, task_label):
    """Persist the current session to disk."""
    if not session_store:
        console.print("[yellow][WARN][/yellow] No session store configured")
        return
    total = agent._total_input_tokens + agent._total_output_tokens
    session_store.save(
        session_id=session_id,
        task=task_label,
        history=agent._history,
        status="active",
        iterations=len(agent._steps),
        tokens=total,
    )
    console.print(f"[dim]Session saved: {session_id}[/dim]")


def _load_session(session_store, session_id, agent):
    """Load a previous session into the agent's state."""
    if not session_store:
        console.print("[yellow][WARN][/yellow] No session store configured")
        return False
    try:
        data = session_store.load(session_id)
    except FileNotFoundError:
        console.print(f"[red][FAIL][/red] Session not found: {session_id}")
        return False
    agent._history = data["history"]
    _adopt_session_id(agent, session_id)
    agent._total_input_tokens = 0
    agent._total_output_tokens = 0
    agent._steps = []
    msg_count = data.get("message_count", len(data["history"]))
    console.print(
        f"[green][OK][/green] Loaded session {session_id} "
        f"({msg_count} messages, status={data['status']})"
    )
    return True


def _list_sessions(session_store):
    """Print a table of recent sessions."""
    if not session_store:
        console.print("[yellow][WARN][/yellow] No session store configured")
        return
    items = session_store.list_sessions(limit=15)
    if not items:
        console.print("No sessions found.")
        return
    table = Table(title=f"Recent Sessions ({len(items)})")
    # Full ids: /load needs the whole id and the table showed 12 characters.
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Task", max_width=50)
    table.add_column("Status", width=10)
    table.add_column("Iters", width=5)
    table.add_column("Updated")
    for s in items:
        table.add_row(
            s.session_id,
            s.task[:50],
            s.status,
            str(s.iterations),
            s.updated_at[:19] if s.updated_at else "",
        )
    console.print(table)


def _list_tools(tools):
    """Print a table of available tools."""
    table = Table(title="Available Tools")
    table.add_column("#", style="dim", width=4)
    table.add_column("Tool Name")
    names = sorted(tools._dispatch.keys())
    for i, name in enumerate(names, 1):
        table.add_row(str(i), name)
    console.print(table)


def _show_model(backend, config):
    """Print current model info."""
    model_name = getattr(backend, "model", "(unknown)")
    endpoint = getattr(backend, "endpoint", getattr(config, "endpoint", ""))
    backend_type = type(backend).__name__
    console.print(f"[bold]Backend:[/bold]  {backend_type}")
    console.print(f"[bold]Model:[/bold]    {model_name}")
    if endpoint:
        console.print(f"[bold]Endpoint:[/bold] {endpoint}")


def _print_banner(model_name, working_dir):
    """Print a welcome banner."""
    console.print()
    console.print("[bold cyan]JCoder Interactive REPL[/bold cyan]")
    console.print(f"  Model:       {model_name}")
    console.print(f"  Working dir: {working_dir}")
    console.print(
        "  Type [bold]/help[/bold] for commands, "
        "[bold]/quit[/bold] to exit."
    )
    console.print()


# -- Main REPL loop --------------------------------------------------------

def _repl_loop(agent, stack, session_id):
    """Core read-eval-print loop."""
    session_store = stack.get("session_store")
    backend = stack["backend"]
    tools = stack["tools"]
    config = stack["config"]
    model_name = getattr(backend, "model", "(unknown)")
    working_dir = getattr(config, "working_dir", ".")

    _print_banner(model_name, working_dir)

    task_count = 0
    task_label = "interactive-repl"

    while True:
        try:
            user_input = console.input("[bold green]>>> [/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print()
            _save_session(session_store, session_id, agent, task_label)
            console.print("[dim]Session saved. Goodbye.[/dim]")
            return

        if not user_input:
            continue

        try:
            user_input = _read_message(user_input)
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Message discarded.[/dim]")
            continue
        if not user_input:
            continue

        # -- Slash commands ------------------------------------------------

        cmd_lower = user_input.lower()

        if cmd_lower in ("/quit", "/exit"):
            _save_session(session_store, session_id, agent, task_label)
            console.print("[dim]Session saved. Goodbye.[/dim]")
            return

        if cmd_lower == "/save":
            _save_session(session_store, session_id, agent, task_label)
            continue

        if cmd_lower.startswith("/load"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print("[red]Usage: /load <session_id>[/red]")
                continue
            target_id = parts[1].strip()
            if _load_session(session_store, target_id, agent):
                session_id = target_id
            continue

        if cmd_lower == "/sessions":
            _list_sessions(session_store)
            continue

        if cmd_lower == "/clear":
            agent._history = []
            agent._steps = []
            agent._total_input_tokens = 0
            agent._total_output_tokens = 0
            task_count = 0
            console.print("[dim]Conversation history cleared.[/dim]")
            continue

        if cmd_lower == "/tools":
            _list_tools(tools)
            continue

        if cmd_lower == "/model":
            _show_model(backend, config)
            continue

        if cmd_lower == "/help":
            console.print(_HELP_TEXT)
            continue

        if user_input.startswith("/"):
            console.print(
                f"[yellow][WARN][/yellow] Unknown command: {user_input.split()[0]}  "
                f"(type /help for available commands)"
            )
            continue

        # -- Run the agent on user input -----------------------------------

        task_label = user_input[:80]
        # chat() continues the conversation; run() starts a new one each
        # time, which made every prompt forget the one before it (and wiped
        # a session just loaded with --session or /load).
        turn = getattr(agent, "chat", None) or agent.run
        try:
            result = turn(user_input)
        except KeyboardInterrupt:
            # Cancels this turn only.  It used to end the REPL without
            # saving, losing everything since the last autosave.
            console.print("\n[yellow]Interrupted.[/yellow] "
                          "Type /quit to exit.")
            _save_session(session_store, session_id, agent, task_label)
            continue
        except Exception as exc:
            console.print(f"[red][FAIL][/red] Agent error: {exc}")
            continue

        # Print the response
        console.print()
        console.print(result.summary)
        console.print()

        # Print summary line
        tag = "[bold green][OK][/bold green]" if result.success else "[bold red][FAIL][/bold red]"
        console.print(
            f"{tag} {result.iterations} iterations, "
            f"{result.tokens:,} tokens"
        )
        console.print()

        # Auto-save every N tasks
        task_count += 1
        if task_count % _AUTOSAVE_INTERVAL == 0:
            _save_session(session_store, session_id, agent, task_label)


# -- Click command ---------------------------------------------------------

@click.command("interactive")
@click.option(
    "--backend", default=None,
    type=click.Choice(["openai", "ollama", "anthropic"]),
    help="LLM backend protocol (default from config)",
)
@click.option("--model", default="", help="Model name (default from config)")
@click.option("--endpoint", default="", help="API endpoint URL")
@click.option("--provider", default="",
              help="Model server profile from config/providers.yaml "
                   "(see `jcoder provider list`)")
@click.option(
    "--working-dir", default=".",
    help="Working directory for the agent",
)
@click.option(
    "--session", "resume_session", default=None,
    help="Session ID to resume",
)
@click.pass_context
def interactive(ctx, backend, model, endpoint, provider, working_dir, resume_session):
    """Start an interactive chat REPL with the JCoder agent."""
    if (ctx.obj or {}).get("mock"):
        raise click.UsageError(
            "--mock is not supported by `interactive` "
            "(the agent would use the real backend and real tools)."
        )
    working_dir = str(Path(working_dir).resolve())

    stack = _build_stack(
        backend=backend,
        model=model,
        endpoint=endpoint,
        working_dir=working_dir,
        provider=provider,
    )

    agent = stack["agent"]
    session_store = stack.get("session_store")

    # Determine session ID: resume existing or generate new
    if resume_session:
        if session_store:
            try:
                data = session_store.load(resume_session)
                agent._history = data["history"]
                session_id = data.get("session_id") or resume_session
                _adopt_session_id(agent, session_id)
                console.print(
                    f"[green][OK][/green] Resumed session: {session_id}"
                )
            except FileNotFoundError:
                console.print(
                    f"[red][FAIL][/red] Session not found: {resume_session}"
                )
                raise SystemExit(1)
        else:
            console.print(
                "[red][FAIL][/red] Cannot resume: no session store configured"
            )
            raise SystemExit(1)
    else:
        session_id = uuid.uuid4().hex[:12]
        _adopt_session_id(agent, session_id)
        console.print(f"[dim]New session: {session_id}[/dim]")

    _repl_loop(agent, stack, session_id)
