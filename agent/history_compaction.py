"""
History compaction
------------------
Keeps the agent's conversation inside the model's context window.

Why this exists: the agent loop appends every tool result to the history and
never removed anything.  One ``read_file`` can return 100 KB (about 30k
tokens), so on a 32k-context model the second or third tool call overflowed.
What happens next depends on the server, and none of it is good:

* Ollama silently drops the *start* of the prompt -- the system prompt and
  the task itself -- and the model wanders.
* Strata, OpenAI and Anthropic refuse the request ("requests are never
  truncated"), which the loop used to report as "LLM unreachable".

Compaction is deterministic and needs no model call, in this order:

1. clip old tool results (keep the head and tail of each)
2. drop the oldest whole tool rounds, leaving a note that says so
3. clip the remaining large messages to an equal share of the budget

The system prompt and the task are never dropped, and an assistant tool call
is always removed together with its results, because every protocol rejects
a tool result without its call (and a call without its result).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

# Deliberately pessimistic: code and JSON tokenise at ~3 characters per
# token, prose at ~4.  Over-estimating only compacts a little early;
# under-estimating gets the request refused.
CHARS_PER_TOKEN = 3.0

_OLD_RESULT_CHARS = 600        # what an old tool result is clipped to
_MIN_CLIP_CHARS = 400          # never clip a message below this
_KEEP_RECENT_GROUPS = 2        # newest tool rounds left untouched in pass 1/2
_NOTE_PREFIX = "[Context note: "
_NOTE_RE = re.compile(r"^\[Context note: (\d+) earlier step")


def estimate_tokens(obj: Any) -> int:
    """Pessimistic token estimate for messages or tool schemas."""
    if not obj:
        return 0
    try:
        text = json.dumps(obj, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(obj)
    return int(len(text) / CHARS_PER_TOKEN) + 1


def history_budget(context_window: int, tool_schemas: Any,
                   response_tokens: int = 4096) -> int:
    """Tokens the history may use, or 0 when the window is unknown.

    The window also has to hold the tool schemas and the answer.  The answer
    reserve is capped at a quarter of the window so that a small model is
    not left with no room for the conversation at all.
    """
    if not context_window or context_window <= 0:
        return 0
    reserve = min(max(int(response_tokens or 0), 512), max(context_window // 4, 512))
    budget = context_window - reserve - estimate_tokens(tool_schemas) - 256
    return max(budget, context_window // 4)


def _clip(text: str, limit: int) -> str:
    """Shorten ``text`` to about ``limit`` characters, keeping head and tail."""
    limit = max(limit, _MIN_CLIP_CHARS)
    if not isinstance(text, str) or len(text) <= limit:
        return text
    marker = f"\n[... {len(text) - limit} characters removed to fit the context window ...]\n"
    head = (limit * 2) // 3
    return text[:head] + marker + text[len(text) - (limit - head):]


def _split(history: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]],
                                                    List[List[Dict[str, Any]]]]:
    """Split into the protected head and groups that must stay together.

    Head: leading system messages, the first user message (the task), and a
    note left by an earlier compaction.  A group is one assistant message
    with tool calls plus the tool results that answer it; any other message
    is a group of its own.
    """
    head: List[Dict[str, Any]] = []
    i = 0
    while i < len(history) and history[i].get("role") == "system":
        head.append(history[i])
        i += 1
    if i < len(history) and history[i].get("role") == "user":
        head.append(history[i])
        i += 1
    if (i < len(history) and history[i].get("role") == "user"
            and str(history[i].get("content", "")).startswith(_NOTE_PREFIX)):
        head.append(history[i])
        i += 1

    groups: List[List[Dict[str, Any]]] = []
    while i < len(history):
        msg = history[i]
        group = [msg]
        i += 1
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            while i < len(history) and history[i].get("role") == "tool":
                group.append(history[i])
                i += 1
        groups.append(group)
    return head, groups


def _join(head, groups) -> List[Dict[str, Any]]:
    return list(head) + [msg for group in groups for msg in group]


def _clip_tool_results(groups, limit: int) -> None:
    for group in groups:
        for idx, msg in enumerate(group):
            if msg.get("role") == "tool":
                clipped = _clip(msg.get("content", ""), limit)
                if clipped is not msg.get("content"):
                    group[idx] = {**msg, "content": clipped}


def _with_note(head: List[Dict[str, Any]], dropped: int) -> List[Dict[str, Any]]:
    """Head with a single up-to-date note about removed steps."""
    earlier = 0
    kept = []
    for msg in head:
        content = str(msg.get("content", ""))
        match = _NOTE_RE.match(content) if msg.get("role") == "user" else None
        if match:
            earlier += int(match.group(1))
        else:
            kept.append(msg)
    total = earlier + dropped
    if not total:
        return kept
    kept.append({
        "role": "user",
        "content": (
            f"{_NOTE_PREFIX}{total} earlier step(s) of this session were "
            f"removed to fit the model's context window. Their results are "
            f"no longer visible; run a tool again if you need one of them.]"
        ),
    })
    return kept


def compact_history(
    history: List[Dict[str, Any]],
    budget_tokens: int,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return ``(history, changed)`` with ``history`` fitted to the budget.

    The input list and its message dicts are never mutated; a new list is
    returned when anything had to change.
    """
    if budget_tokens <= 0 or estimate_tokens(history) <= budget_tokens:
        return history, False

    head, groups = _split(history)
    groups = [list(group) for group in groups]
    recent_from = max(0, len(groups) - _KEEP_RECENT_GROUPS)

    # 1. Old tool results rarely matter in full; keep their head and tail.
    _clip_tool_results(groups[:recent_from], _OLD_RESULT_CHARS)
    if estimate_tokens(_join(head, groups)) <= budget_tokens:
        return _join(head, groups), True

    # 2. Drop the oldest rounds, one whole round at a time.
    dropped = 0
    while len(groups) > _KEEP_RECENT_GROUPS:
        groups.pop(0)
        dropped += 1
        candidate = _join(_with_note(head, dropped), groups)
        if estimate_tokens(candidate) <= budget_tokens:
            return candidate, True
    head = _with_note(head, dropped)

    # 3. What is left is the task plus the newest rounds.  Give every large
    #    message an equal share of the remaining budget.
    budget_chars = int(budget_tokens * CHARS_PER_TOKEN)
    messages = _join(head, groups)
    for _ in range(4):
        sizes = [len(str(m.get("content") or "")) for m in messages]
        overhead = estimate_tokens(messages) * CHARS_PER_TOKEN - sum(sizes)
        share = int((budget_chars - overhead) / max(1, len(messages)))
        share = max(share, _MIN_CLIP_CHARS)
        # Small messages do not use their share; hand it to the large ones.
        small = [s for s in sizes if s <= share]
        large_n = len(sizes) - len(small)
        if large_n:
            share = max(int((budget_chars - overhead - sum(small)) / large_n),
                        _MIN_CLIP_CHARS)
        messages = [
            m if m.get("role") == "system" or not isinstance(m.get("content"), str)
            else {**m, "content": _clip(m["content"], share)}
            for m in messages
        ]
        if estimate_tokens(messages) <= budget_tokens:
            break
        budget_chars = int(budget_chars * 0.85)
    return messages, True
