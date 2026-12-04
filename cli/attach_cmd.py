"""`jcoder attach` / `jcoder detach` -- connect JCoder to a model server, or not.

JCoder is only ever a client of the model server.  Attaching records which
server to use; detaching records that none may be used.  Neither starts,
stops or reconfigures the server, so a Strata instance that another
application is using is left exactly as it was.
"""

from __future__ import annotations

from typing import Optional

import click
from rich.console import Console
from rich.markup import escape

console = Console()


def _config_dir(ctx: click.Context) -> Optional[str]:
    root = ctx.find_root()
    return (root.params or {}).get("config_dir")


def detached_stop_check(config_dir: Optional[str] = None):
    """A ``stop_check`` for Agent: non-empty once `jcoder detach` has run."""
    from core.providers import is_detached

    def check() -> str:
        if is_detached(config_dir):
            return ("Stopped: JCoder was detached from its model server. "
                    "The session is saved; attach again and resume it to "
                    "continue.")
        return ""

    return check


def _describe_embeddings(console_: Console) -> None:
    """Say where embeddings come from: a chat-only server cannot supply them."""
    try:
        from core.config import load_config
        cfg = load_config(resolve_provider=False)
    except Exception:
        return
    endpoint = (getattr(cfg.embedder, "endpoint", "") or "").strip()
    name = getattr(cfg.embedder, "name", "") or "?"
    where = f"server {endpoint}" if endpoint else "loaded in this process"
    console_.print(f"  embeddings  {escape(name)} ({escape(where)}); "
                   f"keyword search needs none")


@click.command("attach")
@click.argument("target", required=False)
@click.option("--model", default="", help="Model id to ask for (default: what the server serves).")
@click.option("--api-key-env", default="",
              help="For a server address: name of the environment variable holding its key.")
@click.option("--kind", default="", type=click.Choice(["", "openai", "ollama", "anthropic"]),
              help="For a server address: protocol (default openai).")
@click.option("--no-verify", is_flag=True, default=False,
              help="Record the attachment without contacting the server.")
@click.option("--chat", is_flag=True, default=False,
              help="Also send one short test message (uses the model).")
@click.pass_context
def attach_cmd(ctx, target: Optional[str], model: str, api_key_env: str,
               kind: str, no_verify: bool, chat: bool):
    """Attach JCoder to a model server.

    TARGET is a profile from config/providers.yaml (strata, llamacpp,
    lmstudio, ollama, vllm, ...), `auto`, or a server address such as
    http://127.0.0.1:8080/v1.  With no TARGET, JCoder goes back to the
    server it was last attached to, or else picks the first one running.

    Only the server's model list is read, unless --chat is given.  The
    server itself is never started, stopped or changed.
    """
    from core import providers as pv

    config_dir = _config_dir(ctx)
    previous = pv.load_attachment(config_dir)
    try:
        if not target:
            if previous.target:
                target = previous.base_url or previous.provider
                model = model or previous.model
                api_key_env = api_key_env or (previous.api_key_env if previous.base_url else "")
                kind = kind or (previous.kind if previous.base_url else "")
            else:
                found = None if no_verify else pv.auto_detect(config_dir)
                if found is None and not no_verify:
                    raise click.ClickException(
                        "No running model server was found (tried: "
                        + ", ".join(pv.load_profiles(config_dir)[1]) + "). Start "
                        "one, or name it: python main.py attach strata")
                target = found.name if found is not None else pv.AUTO
        if no_verify:
            attachment = pv.attach(target, config_dir, model=model,
                                   api_key_env=api_key_env, kind=kind)
            console.print(f"[bold green][OK][/bold green] Attached to "
                          f"[bold]{escape(attachment.target)}[/bold] (not checked)")
            console.print("  Detach with: python main.py detach")
            return
        # Puts the previous state back when the server does not answer.
        result = pv.attach_checked(target, config_dir, model=model,
                                   api_key_env=api_key_env, kind=kind)
    except pv.ProviderError as exc:
        raise click.ClickException(str(exc)) from exc

    shown = target
    if not result.ok:
        raise click.ClickException(
            f"Could not reach {shown}: {result.error}\n"
            f"Nothing was changed. Start the server and try again, or use "
            f"--no-verify to attach anyway.")

    p = result.provider
    console.print(f"[bold green][OK][/bold green] Attached to [bold]{escape(p.name)}[/bold]")
    place = "this machine" if p.is_local else "another machine"
    console.print(f"  server      {escape(p.base_url)} ({place})")
    context = f"  context {p.context_window}" if p.context_window else ""
    console.print(f"  model       {escape(p.model or '(server default)')}{context}")
    if p.api_key:
        origin = ("read from Strata's own files" if p.discover == "strata"
                  else f"from ${p.api_key_env}" if p.api_key_env else "set")
        console.print(f"  key         {origin}")
    if p.think is not None:
        console.print(f"  thinking    {'on' if p.think else 'off'} "
                      f"(JCODER_THINK=true/false overrides)")
    _describe_embeddings(console)
    console.print(f"  answered in {result.latency_ms:.0f} ms (model list only; "
                  f"no text was generated)")
    console.print("  Detach with: python main.py detach")

    if chat:
        from agent.llm_backend import create_backend_for
        try:
            backend = create_backend_for(p)
            reply = backend.chat(
                [{"role": "user", "content": "Reply with the single word: ready"}],
                tools=[], max_tokens=64)
        except Exception as exc:
            raise click.ClickException(f"Test message failed: {exc}") from exc
        console.print(f"  test reply  {escape((reply.content or '').strip()[:80])}")


@click.command("detach")
@click.option("--forget", is_flag=True, default=False,
              help="Remove the saved state instead: config/providers.yaml decides again.")
@click.pass_context
def detach_cmd(ctx, forget: bool):
    """Detach JCoder from its model server.

    While detached JCoder sends nothing to any model server: commands that
    need the model stop with a message, and an agent that is running stops
    at its next step with its session saved.  Search, indexing and the other
    model-free commands keep working.  The server is not touched.
    """
    from core import providers as pv

    config_dir = _config_dir(ctx)
    if forget:
        removed = pv.clear_attachment(config_dir)
        summary = pv.attachment_summary(config_dir)
        console.print(f"[bold green][OK][/bold green] "
                      f"{'Saved state removed' if removed else 'No saved state'}; "
                      f"{summary['decided_by']} decides: {escape(summary['target'])}")
        return
    previous = pv.attachment_summary(config_dir)
    attachment = pv.detach(config_dir)
    console.print("[bold green][OK][/bold green] Detached. JCoder will not "
                  "contact a model server.")
    if previous["state"] == pv.STATE_ATTACHED and previous["decided_by"] != pv.ATTACHMENT_FILE:
        if previous["decided_by"].startswith("$"):
            console.print(f"[yellow][WARN][/yellow] {previous['decided_by']} is set in "
                          f"this shell and still names a server; unset it.")
    back = attachment.target
    console.print(f"  Attach again with: python main.py attach"
                  f"{'' if back else ' strata'}"
                  + (f"   (goes back to {escape(back)})" if back else ""))


@click.command("status")
@click.option("--check", is_flag=True, default=False,
              help="Also read the server's model list.")
@click.pass_context
def status_cmd(ctx, check: bool):
    """Show whether JCoder is attached to a model server, and to which."""
    from core import providers as pv

    config_dir = _config_dir(ctx)
    summary = pv.attachment_summary(config_dir)
    since = f" since {summary['since']}" if summary["since"] else ""
    if summary["state"] == pv.STATE_DETACHED:
        console.print(f"[bold]Detached[/bold]{since}  (decided by {summary['decided_by']})")
        console.print("  Attach with: python main.py attach")
        return
    console.print(f"[bold]Attached[/bold] to [bold]{escape(summary['target'])}[/bold]"
                  f"{since}  (decided by {summary['decided_by']})")
    if not check:
        console.print("  `python main.py status --check` reads the server's model list.")
        return
    result = pv.probe(None, config_dir)
    if result.ok:
        console.print(f"  [green]up[/green]  {escape(result.summary)}")
    else:
        console.print(f"  [red]not answering[/red]  {escape(result.error)}")
        raise SystemExit(1)
