"""Ask the person at the terminal before the agent runs a risky tool call.

The agent's tool policy (agent/tool_policy.py) decides *which* calls need
approval.  This module supplies the question.  When JCoder is not attached to
a terminal -- the GUI, a pipe, a scheduled run -- there is nobody to ask, no
callback is installed, and the policy refuses those calls instead.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional

from rich.console import Console
from rich.markup import escape

_console = Console()


def _interactive() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def terminal_confirm(console: Optional[Console] = None) -> Optional[Callable[[str, str], bool]]:
    """A ``confirm(tool, description) -> bool`` that prompts, or None."""
    if not _interactive():
        return None
    out = console or _console

    def confirm(tool: str, description: str) -> bool:
        out.print(f"\n[bold yellow]The agent wants to run {escape(tool)}:[/bold yellow]")
        out.print(f"  {escape(description)}")
        try:
            answer = out.input("  Allow? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in ("y", "yes")

    return confirm


def install_terminal_approval(agent_or_tools: Any, console: Optional[Console] = None) -> bool:
    """Give the agent's tools a way to ask. Returns True when one was installed."""
    tools = getattr(agent_or_tools, "_tools", agent_or_tools)
    if tools is None or not hasattr(tools, "set_confirm"):
        return False
    confirm = terminal_confirm(console)
    if confirm is None:
        return False
    tools.set_confirm(confirm)
    return True
