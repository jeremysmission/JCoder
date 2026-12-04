"""
Model-output text helpers shared by every LLM client.

Reasoning models (Qwen3.x, DeepSeek-R1, and others) emit their scratch work
either in a separate ``reasoning_content`` field or inline, wrapped in
``<think>...</think>``.  Inline reasoning must be separated before the text
is shown, parsed as JSON, graded, or written into training data -- otherwise
every downstream parser sees a wall of chain-of-thought where it expects an
answer.  This module is the one place that does that separation.
"""

from __future__ import annotations

import json as _json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

_TAG_ALT = "think|thinking|reasoning|thought"

# A tag wrapped in backticks or quotes is the model *talking about* the tag
# (JCoder's own corpus documents Qwen thinking mode), not using it.
_NOT_QUOTED_BEFORE = r"""(?<![`'"])"""
# A code fence right after the closing tag is the start of the answer
# ("</think>```python"), not a quoted tag, so three backticks are allowed.
_NOT_QUOTED_AFTER = r"""(?!['"]|`(?!``))"""

_BLOCK_RE = re.compile(
    _NOT_QUOTED_BEFORE + r"<(" + _TAG_ALT + r")>(.*?)</\1>" + _NOT_QUOTED_AFTER,
    re.DOTALL | re.IGNORECASE,
)
_CLOSE_RE = re.compile(
    _NOT_QUOTED_BEFORE + r"</(" + _TAG_ALT + r")>" + _NOT_QUOTED_AFTER,
    re.IGNORECASE,
)
_LEADING_OPEN_RE = re.compile(r"\s*<(" + _TAG_ALT + r")>", re.IGNORECASE)


def split_reasoning(text: str) -> Tuple[str, str]:
    """Split raw model text into ``(answer, reasoning)``.

    Handles the three shapes seen in practice:

    1. ``<think>...</think>answer``      -- complete block(s) anywhere
    2. ``...reasoning...</think>answer`` -- the chat template pre-opened the
       tag inside the prompt, so only the closing tag appears in the output
    3. ``<think>...``                     -- generation was cut off while
       still thinking: everything is reasoning and the answer is empty

    Text with no reasoning markers is returned unchanged with ``""``.
    """
    if not text or "<" not in text:
        return text or "", ""

    reasoning_parts = []

    def _take(match: "re.Match[str]") -> str:
        reasoning_parts.append(match.group(2).strip())
        return ""

    answer = _BLOCK_RE.sub(_take, text)

    # Shape 2: an orphan closing tag -- everything before it was reasoning.
    close = None
    for close in _CLOSE_RE.finditer(answer):
        pass
    if close is not None:
        reasoning_parts.append(answer[: close.start()].strip())
        answer = answer[close.end():]

    # Shape 3: the reply *starts* with an opening tag that never closed
    # (truncated generation).  Only a leading tag counts: an unclosed tag in
    # the middle of an answer is far more likely to be prose about tags.
    opened = _LEADING_OPEN_RE.match(answer)
    if opened is not None:
        reasoning_parts.append(answer[opened.end():].strip())
        answer = ""

    if not reasoning_parts:
        return text, ""
    return answer.strip(), "\n\n".join(p for p in reasoning_parts if p)


def strip_reasoning(text: str) -> str:
    """Return only the answer portion of raw model text."""
    return split_reasoning(text)[0]


# ---------------------------------------------------------------------------
# Tool calls emitted as text
# ---------------------------------------------------------------------------

_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.DOTALL | re.IGNORECASE)


def extract_text_tool_calls(
    content: str,
    known_tools: Optional[Iterable[str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Recover tool calls a model wrote into its text instead of the API field.

    Qwen/Hermes-style models emit ``<tool_call>{"name": ..., "arguments":
    {...}}</tool_call>``.  A server only lifts that into the structured
    ``tool_calls`` field when its chat-template tool parser is active
    (llama.cpp needs ``--jinja``; a raw ``TEMPLATE {{ .Prompt }}`` Modelfile
    has none).  Without this fallback such a model looks like it "answered"
    with markup and the agent loop stops after one turn.

    Returns ``(content_without_blocks, [{"name": str, "arguments": dict}])``.
    Only names in ``known_tools`` are accepted when it is given, so ordinary
    prose that happens to contain the tag is left alone.
    """
    if not content or "<tool_call>" not in content.lower():
        return content, []

    allowed = set(known_tools) if known_tools is not None else None
    calls: List[Dict[str, Any]] = []

    def _take(match: "re.Match[str]") -> str:
        try:
            obj = _json.loads(match.group(1))
        except ValueError:
            return match.group(0)
        if not isinstance(obj, dict):
            return match.group(0)
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = _json.loads(args)
            except ValueError:
                return match.group(0)
        if not isinstance(name, str) or not isinstance(args, dict):
            return match.group(0)
        if allowed is not None and name not in allowed:
            return match.group(0)
        calls.append({"name": name, "arguments": args})
        return ""

    remaining = _TOOL_CALL_BLOCK_RE.sub(_take, content)
    return (remaining.strip() if calls else content), calls
