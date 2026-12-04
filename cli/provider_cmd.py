"""`jcoder provider ...` -- choose and check the model server JCoder talks to."""

from __future__ import annotations

from typing import Optional

import click
from rich.console import Console
from rich.table import Table

console = Console()


def _config_dir(ctx: click.Context) -> Optional[str]:
    root = ctx.find_root()
    return (root.params or {}).get("config_dir")


@click.group("provider")
def provider_cmd():
    """Model servers: list, test and switch (config/providers.yaml).

    JCoder talks to any OpenAI-compatible server (Strata, llama.cpp,
    LM Studio, vLLM, OpenRouter, OpenAI), native Ollama, or the Anthropic
    API.  A provider profile says where the server is; the model name,
    context size and (for Strata) the API key are read from the server.
    """


@provider_cmd.command("list")
@click.pass_context
def list_cmd(ctx):
    """Show every provider profile and which one is active."""
    import os
    from core.providers import ProviderError, build_provider, load_profiles

    try:
        active, order, profiles = load_profiles(_config_dir(ctx))
    except ProviderError as exc:
        raise click.ClickException(str(exc)) from exc
    in_use = os.environ.get("JCODER_PROVIDER", "").strip() or active

    table = Table(title="Providers  (* = active)")
    table.add_column("", width=1)
    table.add_column("Name", no_wrap=True)
    table.add_column("Protocol", no_wrap=True)
    table.add_column("Address", overflow="fold")
    table.add_column("Model", overflow="fold")
    table.add_column("Key", no_wrap=True)
    table.add_column("Auto", no_wrap=True)
    for name in sorted(profiles):
        try:
            p = build_provider(name, profiles[name])
        except ProviderError as exc:
            table.add_row("", name, "?", f"[red]{exc}[/red]", "", "", "")
            continue
        address = p.base_url or (f"(discovered: {p.discover})" if p.discover else "(unset)")
        if p.api_key:
            key = "set"
        elif p.discover and not os.environ.get(p.api_key_env or "-"):
            key = "auto"      # read from the server's own config at run time
        elif p.api_key_env:
            key = "env" if os.environ.get(p.api_key_env) else "missing"
        else:
            key = "-"
        auto = f"#{order.index(name) + 1}" if name in order else ""
        table.add_row("*" if name == in_use else "", name, p.kind, address,
                      p.model or "auto", key, auto)
    console.print(table)
    source = "$JCODER_PROVIDER" if os.environ.get("JCODER_PROVIDER") else "providers.yaml"
    console.print(f"Active: [bold]{in_use}[/bold] (from {source})")
    from core.providers import ATTACHMENT_FILE, STATE_DETACHED, attachment_summary
    summary = attachment_summary(_config_dir(ctx))
    if summary["decided_by"] == ATTACHMENT_FILE:
        if summary["state"] == STATE_DETACHED:
            console.print("[bold yellow]Detached[/bold yellow]: JCoder will not "
                          "contact any of these until `python main.py attach`.")
        else:
            console.print(f"[bold]Attached[/bold] to [bold]{summary['target']}[/bold] "
                          f"(python main.py attach); this overrides Active above.")
    if in_use == "auto":
        console.print("  auto = first running server in the order shown; "
                      "`jcoder provider test` shows which one that is.")
    elif in_use == "legacy":
        console.print("  legacy = the model settings in agent.yaml / models.yaml.")


@provider_cmd.command("test")
@click.argument("name", required=False)
@click.option("--chat", is_flag=True, default=False,
              help="Also send one short chat request (runs the model).")
@click.pass_context
def test_cmd(ctx, name: Optional[str], chat: bool):
    """Check that provider NAME (default: the active one) answers.

    Reads the server's model list only, so it is safe to run while the
    model is busy.  Add --chat to send one real request.
    """
    from core.providers import probe

    result = probe(name, _config_dir(ctx))
    if not result.ok:
        console.print(f"[bold red][FAIL][/bold red] {name or 'active provider'}: "
                      f"{result.error}")
        raise SystemExit(1)

    p = result.provider
    console.print(f"[bold green][OK][/bold green] {p.name}  ({result.latency_ms:.0f} ms)")
    console.print(f"  protocol : {p.kind}")
    console.print(f"  address  : {p.base_url}")
    console.print(f"  model    : {p.model or '(none)'}")
    console.print(f"  context  : {p.context_window or 'unknown'} tokens")
    console.print(f"  thinking : {'server default' if p.think is None else ('on' if p.think else 'off')}")
    console.print(f"  api key  : {'yes' if p.api_key else 'none'}")
    console.print(f"  source   : {p.source}")
    if result.models:
        shown = ", ".join(result.models[:8])
        more = f" (+{len(result.models) - 8} more)" if len(result.models) > 8 else ""
        console.print(f"  serving  : {shown}{more}")

    if not chat:
        return
    from agent.llm_backend import create_backend_for
    try:
        with create_backend_for(p, timeout_s=120) as backend:
            reply = backend.chat(
                [{"role": "user", "content": "Reply with the single word: ready"}],
                max_tokens=256)
    except Exception as exc:
        console.print(f"[bold red][FAIL][/bold red] chat request: {exc}")
        raise SystemExit(1)
    text = reply.content.strip() or "(empty answer)"
    console.print(f"[bold green][OK][/bold green] chat: {text[:120]!r}  "
                  f"({reply.elapsed_s:.1f}s, {reply.output_tokens} tokens out"
                  f"{', reasoning returned' if reply.reasoning else ''})")


@provider_cmd.command("use")
@click.argument("name")
@click.pass_context
def use_cmd(ctx, name: str):
    """Make NAME the active provider (writes config/providers.yaml).

    NAME is a profile name, `auto` (first running local server) or `legacy`
    (ignore providers and use agent.yaml / models.yaml).
    """
    from core.providers import ProviderError, clear_attachment, set_active

    try:
        path = set_active(name, _config_dir(ctx))
    except ProviderError as exc:
        raise click.ClickException(str(exc)) from exc
    console.print(f"[bold green][OK][/bold green] active provider is now "
                  f"[bold]{name}[/bold]  ({path})")
    # A saved attach/detach state would silently win over this choice.
    if clear_attachment(_config_dir(ctx)):
        console.print("  The saved attach/detach state was cleared, so this "
                      "takes effect now.")
    import os
    if os.environ.get("JCODER_PROVIDER"):
        console.print("[yellow][WARN][/yellow] $JCODER_PROVIDER is set to "
                      f"{os.environ['JCODER_PROVIDER']!r} and takes precedence.")
