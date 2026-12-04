"""
Recency helpers for the agent's memory
--------------------------------------
Which time a memory entry counts from, how entries about the same task are
ordered, and the "what is new" listing.  Kept apart from agent/memory.py so
they can be used on the saved metadata alone (no index, no embedder).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core import recency as _recency
from core.learning_recency import describe_time, is_since
from core.outcome_verification import load_stored_evidence


def recent_entries(metadata: List[Dict], since: Any = None,
                   limit: int = 10, verified_only: bool = False) -> List[Dict]:
    """Newest memory entries from a metadata list (see AgentMemory.recent).

    Also usable on the saved ``<index>.meta.json`` alone, without opening
    the index -- that is how ``jcoder agent whats-new`` reads it.
    """
    if limit <= 0:
        return []
    entries = [
        m for m in metadata
        if isinstance(m, dict) and is_since(entry_time(m), since)
        and (not verified_only or load_stored_evidence(m.get("verification")).reward is not None)
    ]
    entries = _recency.newest_first(entries, entry_time)
    return [
        {
            "id": m.get("id", ""),
            "content": m.get("content", ""),
            "source_task": m.get("source_task", ""),
            "tags": m.get("tags", []),
            "confidence": m.get("confidence", 1.0),
            "verification": load_stored_evidence(m.get("verification")).to_dict(),
            "source_tasks": m.get("source_tasks") or [m.get("source_task", "")],
            "timestamp": entry_time(m) or "",
            "learned": describe_time(entry_time(m)),
        }
        for m in entries[:limit]
    ]


def entry_time(meta: Dict) -> Optional[str]:
    """When an entry was learned or last confirmed (None when undated)."""
    return meta.get("last_confirmed") or meta.get("timestamp") or None


def newest_first_per_task(results: List[Dict]) -> List[Dict]:
    """Within hits that record the same task, put the newest first.

    Two memories of the same task are two answers to the same question;
    the later one is the current one.  The positions the group holds in
    the ranking stay as they are, only which hit sits where changes, and
    the older ones are marked ``superseded``.
    """
    slots: Dict[str, List[int]] = {}
    for position, hit in enumerate(results):
        key = " ".join(str(hit.get("source_task", "")).lower().split())
        # Notes stored through the memory tool all share one generic task
        # name; they are separate notes, not versions of each other.
        if key and key != "agent_tool_store":
            slots.setdefault(key, []).append(position)
    ordered = list(results)
    for positions in slots.values():
        if len(positions) < 2:
            continue
        members = _recency.newest_first(
            [results[p] for p in positions], lambda hit: hit.get("timestamp"))
        for rank, (position, hit) in enumerate(zip(positions, members)):
            hit["superseded"] = rank > 0
            ordered[position] = hit
    return ordered
