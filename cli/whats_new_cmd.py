"""`jcoder agent whats-new`: what the self-learning stores learned lately.

Reads the learning databases directly; no model server, no index and no
embedder is opened, and a store that does not exist yet is not created.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import click
from rich.console import Console

console = Console()


def _db(relative: str) -> str:
    from core.paths import resolve_data_path
    return resolve_data_path(relative)


def parse_since(text: str) -> Optional[float]:
    """``7d`` / ``12h`` back from now, or a date / time; None when empty.

    Raises click.BadParameter for anything else.
    """
    from core.recency import parse_timestamp

    text = (text or "").strip()
    if not text:
        return None
    unit = text[-1].lower()
    if unit in ("d", "h") and text[:-1].replace(".", "", 1).isdigit():
        seconds = float(text[:-1]) * (86400.0 if unit == "d" else 3600.0)
        return time.time() - seconds
    stamp = parse_timestamp(text)
    if stamp is None:
        raise click.BadParameter(
            f"'{text}' is not a time. Use a date (2026-12-01), a date and "
            "time (2026-12-01T08:00), or an age such as 7d or 12h.",
            param_hint="--since")
    return stamp


class _SavedMemory:
    """The agent memory's saved entries, read without opening the index."""

    def __init__(self, meta_path: Path):
        with open(meta_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        self._entries = loaded if isinstance(loaded, list) else []

    def recent(self, since: Any = None, limit: int = 10):
        from agent.memory_recency import recent_entries
        return recent_entries(self._entries, since, limit)


def open_stores() -> dict:
    """The learning stores that exist on disk, by collect_whats_new name."""
    from core.learning_digest import open_default_stores

    stores = open_default_stores(_db)
    memory_meta = Path(_db("data/indexes/agent_memory.meta.json"))
    if memory_meta.exists():
        try:
            stores["memory"] = _SavedMemory(memory_meta)
        except Exception as exc:
            console.print(f"[yellow][WARN][/yellow] memory: {exc}",
                          markup=True, highlight=False)
    return stores


@click.command("whats-new")
@click.option("--since", "since_text", default="",
              help="Only findings from this time on: a date (2026-12-01), a "
                   "date and time, or an age (7d, 12h). Default: since the "
                   "last study cycle; before the first one, the newest of "
                   "each store.")
@click.option("--limit", default=5, type=int, show_default=True,
              help="Findings per store")
def whats_new_cmd(since_text, limit):
    """Show what the self-learning stores learned lately, newest first."""
    from core.learning_digest import (
        CycleMarker, close_stores, collect_whats_new, format_whats_new)

    since = parse_since(since_text)
    if since is None:
        since = CycleMarker(_db("_experience/agent_cycle.json")).last()
    stores = open_stores()
    if not stores:
        console.print("No self-learning data yet. Run some agent tasks first.")
        return
    try:
        findings = collect_whats_new(since, per_source=max(1, limit), **stores)
    finally:
        close_stores(stores)
    text = format_whats_new(findings, since, max_chars=20_000)
    if not text:
        console.print("Nothing new since then "
                      f"(looked in: {', '.join(sorted(stores))}).")
        return
    # markup=False: findings quote stored text, which may contain brackets.
    console.print(text, markup=False, highlight=False)
