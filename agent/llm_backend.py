"""
LLM Backends
------------
One interface -- ``backend.chat(messages, tools, temperature, max_tokens)``
returning a :class:`ChatResponse` -- over the three wire protocols in use:

- OpenAI-compatible ``/chat/completions`` (Strata, llama.cpp, LM Studio,
  vLLM, Ollama's compat layer, OpenRouter, OpenAI, Azure)
- Ollama native ``/api/chat``
- Anthropic ``/v1/messages``

The agent loop builds its history in OpenAI message format; each backend
converts to what its server actually accepts.  Which server and model are
used is decided by :mod:`core.providers`, not here.

Portability notes (the things that break when a model is swapped):

* ``model="auto"`` asks the server what it is serving on first use.
* Reasoning text (``reasoning_content`` or inline ``<think>`` blocks) is
  separated from the answer into ``ChatResponse.reasoning``.
* Tool calls a model wrote as ``<tool_call>`` text are recovered.
* A request field a server rejects (``chat_template_kwargs``, ``tool_choice``,
  ``temperature``, ``max_tokens`` vs ``max_completion_tokens``) is dropped or
  swapped once and remembered, instead of failing every call.
* HTTP errors carry the server's own message, and say whether a retry can
  help, so "model not found" is not reported as "LLM unreachable".
"""

from __future__ import annotations

import ast
import json
import logging
import math
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

import httpx

from core.http_factory import make_client
from core.llm_text import extract_text_tool_calls, split_reasoning

log = logging.getLogger(__name__)

AUTO_MODEL = "auto"
DEFAULT_OLLAMA_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_NUM_CTX = 32768
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_MODEL = "claude-fable-5-2"
ANTHROPIC_VERSION = "2023-06-01"

# Smallest answer budget worth sending when a request has to be shrunk to
# fit the context; below this a thinking model cannot finish a tool call.
_MIN_USEFUL_OUTPUT = 512

# Statuses where the same request may succeed if sent again.
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


# ---------------------------------------------------------------------------
# Response types
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """A single tool invocation requested by the LLM.

    ``error`` is set when the model's arguments could not be decoded.  The
    agent loop reports it back to the model as a failed tool result so the
    model can correct itself, instead of the whole turn being thrown away.
    """
    id: str
    name: str
    arguments: Dict[str, Any]
    error: str = ""


@dataclass
class ChatResponse:
    """Unified response from any backend."""
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    logprobs: List[Dict[str, Any]] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    finish_reason: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def truncated(self) -> bool:
        """True when the server stopped because it ran out of output tokens."""
        return self.finish_reason in ("length", "max_tokens")

    @property
    def self_certainty(self) -> Optional[float]:
        if not self.logprobs:
            return None

        values: list[float] = []
        for entry in self.logprobs:
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("logprob"), (int, float)):
                values.append(float(entry["logprob"]))
                continue
            top = entry.get("top_logprobs")
            if isinstance(top, list):
                for candidate in top:
                    if isinstance(candidate, dict) and isinstance(
                        candidate.get("logprob"), (int, float)
                    ):
                        values.append(float(candidate["logprob"]))
                        break

        if not values:
            return None

        certainty = math.exp(sum(values) / len(values))
        return max(0.0, min(1.0, certainty))


class LLMHTTPError(httpx.HTTPStatusError):
    """HTTP failure from a model server, carrying the server's own message.

    Subclasses ``httpx.HTTPStatusError`` so existing ``except`` clauses keep
    working.  ``retryable`` tells callers whether backing off can help: a 404
    for an unknown model or a 401 for a bad key will fail identically on
    every retry.
    """

    def __init__(self, message: str, *, request: httpx.Request,
                 response: httpx.Response):
        super().__init__(message, request=request, response=response)
        self.status_code = response.status_code
        self.retryable = response.status_code in _RETRYABLE_STATUS


class ContextOverflowError(LLMHTTPError):
    """The request does not fit the model's context window.

    Servers that never truncate (Strata, OpenAI, Anthropic) refuse such a
    request outright.  Retrying it unchanged cannot work; the caller has to
    shorten the conversation.  ``room`` is the largest ``max_tokens`` the
    server said would still fit, when it said so.
    """

    def __init__(self, message: str, *, request: httpx.Request,
                 response: httpx.Response, room: Optional[int] = None):
        super().__init__(message, request=request, response=response)
        self.retryable = False
        self.room = room


_OVERFLOW_RE = re.compile(
    r"context window|context length|context_length_exceeded|context limit"
    r"|maximum context|prompt is too long|too many tokens|exceeds the context",
    re.IGNORECASE)
# "at most 1234 here" / "send max_tokens 1234 or less" (Strata), and
# "... > 1234 maximum" style hints are deliberately not parsed: only an
# explicit statement of the room left is trusted.
_OVERFLOW_ROOM_RE = re.compile(
    r"(?:at most|max_tokens)\s+(\d+)\s*(?:here|or less)", re.IGNORECASE)


def _overflow_room(response: httpx.Response) -> Optional[int]:
    """If ``response`` is a context-overflow refusal, the room left (or -1).

    Returns ``None`` when the response is some other error.
    """
    if response.status_code not in (400, 413, 422):
        return None
    detail = _error_text(response)
    if not _OVERFLOW_RE.search(detail):
        return None
    match = _OVERFLOW_ROOM_RE.search(detail)
    return int(match.group(1)) if match else -1


def _raise_overflow(response: httpx.Response, *, what: str, room: int) -> None:
    raise ContextOverflowError(
        f"{what} refused the request: {_error_text(response)}",
        request=response.request, response=response,
        room=room if room >= 0 else None,
    )


class LLMResponseError(RuntimeError):
    """The server answered 200 but the body was not a usable completion."""
    retryable = True


def _error_text(response: httpx.Response) -> str:
    """Best-effort extraction of the server's error message."""
    try:
        body = response.json()
    except ValueError:
        return (response.text or "").strip()[:500]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("error") or err)[:500]
        return str(err)[:500]
    return str(body)[:500]


def _raise_for_status(response: httpx.Response, *, what: str) -> None:
    if response.status_code < 400:
        return
    detail = _error_text(response)
    raise LLMHTTPError(
        f"{what} returned HTTP {response.status_code}: {detail or '(no body)'}",
        request=response.request, response=response,
    )


_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _decode_tool_arguments(args: Any, *, tool_name: str) -> Dict[str, Any]:
    """Normalize LLM tool arguments into a dict with clear errors.

    Small models (and heavily quantised ones) routinely emit almost-JSON:
    trailing commas, single quotes, Python ``True``/``None``.  Those are
    repaired; anything still unparseable raises ``ValueError``.
    """
    if args in (None, ""):
        return {}

    parsed = args
    if isinstance(args, str):
        text = args.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            parsed = None
            for attempt in (
                lambda: json.loads(_TRAILING_COMMA_RE.sub(r"\1", text)),
                lambda: ast.literal_eval(text),
            ):
                try:
                    parsed = attempt()
                    break
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    continue
            if parsed is None:
                raise ValueError(
                    f"Malformed tool arguments for {tool_name or 'tool'}: {exc.msg}"
                ) from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Tool arguments for {tool_name or 'tool'} must decode to an object"
        )
    return parsed


def _new_call_id() -> str:
    return f"call_{uuid4().hex[:16]}"


def _parse_tool_call(call_id: str, name: str, raw_args: Any) -> ToolCall:
    """Build a ToolCall, turning undecodable arguments into a reportable error."""
    try:
        return ToolCall(id=call_id or _new_call_id(), name=name,
                        arguments=_decode_tool_arguments(raw_args, tool_name=name))
    except ValueError as exc:
        return ToolCall(id=call_id or _new_call_id(), name=name, arguments={},
                        error=f"{exc}. Raw arguments: {str(raw_args)[:300]}")


def _tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names = []
    for t in tools or []:
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name"):
            names.append(fn["name"])
    return names


def _text_of(content: Any) -> str:
    """Flatten message content that some servers return as a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return "" if content is None else str(content)


def _estimate_tokens(obj: Any) -> int:
    """Rough token count (~4 chars/token) for servers that omit usage."""
    try:
        return max(1, len(json.dumps(obj, default=str)) // 4)
    except (TypeError, ValueError):
        return 1


def _fit_max_tokens(max_tokens: int, context_window: int,
                    messages: Any, tools: Any = None) -> int:
    """Keep the answer budget inside a known context window.

    Servers that never truncate refuse ``prompt + max_tokens > context``
    after tokenising the whole prompt, which wastes a round trip.  The
    prompt size is only estimated here (with a 30% safety margin), so this
    is a first guess; the server's own refusal still corrects it exactly.
    When almost nothing would be left the value is passed through unchanged
    so the server's refusal reaches the caller, who must shorten the history.
    """
    if not context_window or not max_tokens:
        return max_tokens
    prompt = int(_estimate_tokens([messages, tools or []]) * 1.3) + 64
    room = context_window - prompt
    if room < _MIN_USEFUL_OUTPUT:
        return max_tokens
    return min(max_tokens, room)


def _is_auto(model: str) -> bool:
    return (model or "").strip().lower() in ("", AUTO_MODEL)


# ---------------------------------------------------------------------------
# Abstract backend
# ---------------------------------------------------------------------------

class LLMBackend(ABC):
    """Base class for LLM backends."""

    model: str = ""
    #: Context size of the served model in tokens; 0 means unknown.  The
    #: agent loop uses it to compact history before a request overflows.
    context_window: int = 0

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        """Send a chat completion request, optionally with tool definitions."""

    @abstractmethod
    def close(self):
        """Release resources."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ---------------------------------------------------------------------------
# OpenAI-compatible backend
# ---------------------------------------------------------------------------

class OpenAIBackend(LLMBackend):
    """
    Works with any OpenAI-compatible /chat/completions endpoint.

    ``think`` controls reasoning on servers that honour the Qwen-style
    ``chat_template_kwargs.enable_thinking`` switch (Strata, llama.cpp, vLLM);
    ``None`` leaves the server default alone.  ``extra_body`` is merged into
    every request for server-specific options.
    """

    # Optional fields, in the order they are sacrificed when a server
    # rejects a request with a 400/422 that names one of them.
    _OPTIONAL_FIELDS = ("chat_template_kwargs", "tool_choice", "temperature")

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 900.0,
        *,
        context_window: int = 0,
        think: Optional[bool] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ):
        self.endpoint = (endpoint or "").rstrip("/")
        self.model = model
        self.context_window = int(context_window or 0)
        self._api_key = api_key
        self._think = think
        self._extra_body = dict(extra_body or {})
        self._headers = dict(headers or {})
        self._dropped: set = set()
        # Newer OpenAI models (gpt-5+, gpt-4.1, o-series) require
        # max_completion_tokens.  This is only the opening guess: a server
        # that rejects it gets the other key on the retry.
        new_style = any((model or "").startswith(p)
                        for p in ("gpt-5", "gpt-4.1", "o1", "o3", "o4"))
        self._token_key = "max_completion_tokens" if new_style else "max_tokens"
        self._client = make_client(timeout_s=timeout_s, connect_timeout_s=15.0,
                                   for_url=self.endpoint)

    # -- helpers -----------------------------------------------------------

    def _auth_headers(self) -> Dict[str, str]:
        headers = dict(self._headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _resolve_model(self) -> str:
        """Turn ``model="auto"`` into the id the server is actually serving."""
        if not _is_auto(self.model):
            return self.model
        resp = self._client.get(f"{self.endpoint}/models", headers=self._auth_headers())
        _raise_for_status(resp, what=f"GET {self.endpoint}/models")
        body = resp.json()
        items = body.get("data") if isinstance(body, dict) else body
        names = [m.get("id") for m in (items or []) if isinstance(m, dict) and m.get("id")]
        from core.providers import pick_model
        chosen = pick_model(names)
        if not chosen:
            raise LLMResponseError(
                f"{self.endpoint}/models lists no models; set a model name explicitly")
        log.info("Model auto-selected from %s: %s", self.endpoint, chosen)
        self.model = chosen
        return chosen

    def _build_payload(self, messages, tools, temperature, max_tokens) -> Dict[str, Any]:
        max_tokens = _fit_max_tokens(max_tokens, self.context_window, messages, tools)
        payload: Dict[str, Any] = {
            "model": self._resolve_model(),
            "messages": messages,
            "temperature": temperature,
            self._token_key: max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self._think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self._think)}
        for key, value in self._extra_body.items():
            if isinstance(value, dict) and isinstance(payload.get(key), dict):
                payload[key] = {**payload[key], **value}
            else:
                payload[key] = value
        for key in self._dropped:
            payload.pop(key, None)
        return payload

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST with one-time adaptation to what this server accepts."""
        url = f"{self.endpoint}/chat/completions"
        headers = self._auth_headers()
        shrunk = False
        for _ in range(len(self._OPTIONAL_FIELDS) + 3):
            resp = self._client.post(url, json=payload, headers=headers)
            if resp.status_code not in (400, 422):
                _raise_for_status(resp, what=f"POST {url}")
                return resp.json()

            room = _overflow_room(resp)
            if room is not None:
                # The server will not truncate.  If it said how much output
                # still fits and that is a usable amount, ask for exactly
                # that; otherwise the conversation itself must shrink.
                asked = payload.get(self._token_key) or 0
                if _MIN_USEFUL_OUTPUT <= room < asked and not shrunk:
                    payload[self._token_key] = room
                    shrunk = True
                    log.info("%s: max tokens %d does not fit the context; "
                             "retrying with %d", self.endpoint, asked, room)
                    continue
                _raise_overflow(resp, what=f"POST {url}", room=room)

            detail = _error_text(resp).lower()
            other = ("max_completion_tokens" if self._token_key == "max_tokens"
                     else "max_tokens")
            if self._token_key in payload and (
                    other in detail or self._token_key in detail):
                # Either "use max_completion_tokens instead" or "unknown
                # parameter max_completion_tokens": swap to the other key.
                payload[other] = payload.pop(self._token_key)
                self._token_key = other
                log.info("%s: switching token limit field to %s", self.endpoint, other)
                continue
            dropped = next((f for f in self._OPTIONAL_FIELDS
                            if f in payload and (f in detail or (
                                f == "chat_template_kwargs"
                                and "enable_thinking" in detail))), None)
            if dropped is None:
                _raise_for_status(resp, what=f"POST {url}")
            payload.pop(dropped)
            self._dropped.add(dropped)
            log.info("%s rejected %r; continuing without it", self.endpoint, dropped)
        _raise_for_status(resp, what=f"POST {url}")
        return resp.json()

    # -- API ---------------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        t0 = time.monotonic()
        payload = self._build_payload(messages, tools, temperature, max_tokens)
        data = self._post(payload)

        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            err = data.get("error") if isinstance(data, dict) else data
            raise LLMResponseError(
                f"{self.endpoint} returned no choices: {str(err)[:300]}")
        choice = choices[0] or {}
        msg = choice.get("message") or {}

        tool_calls = [
            _parse_tool_call(tc.get("id", ""),
                             (tc.get("function") or {}).get("name", ""),
                             (tc.get("function") or {}).get("arguments", "{}"))
            for tc in msg.get("tool_calls") or []
        ]

        content, inline_reasoning = split_reasoning(_text_of(msg.get("content")))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        reasoning = reasoning if isinstance(reasoning, str) else ""
        reasoning = reasoning or inline_reasoning

        if not tool_calls and tools:
            content, text_calls = extract_text_tool_calls(content, _tool_names(tools))
            tool_calls = [ToolCall(id=_new_call_id(), name=c["name"],
                                   arguments=c["arguments"]) for c in text_calls]

        usage = data.get("usage") or {}
        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens") or _estimate_tokens(messages),
            output_tokens=(usage.get("completion_tokens")
                           or _estimate_tokens([content, reasoning])),
            elapsed_s=time.monotonic() - t0,
            raw=data,
            reasoning=reasoning,
            finish_reason=choice.get("finish_reason") or "",
        )

    def close(self):
        self._client.close()


# ---------------------------------------------------------------------------
# Anthropic backend (Messages API and compatible servers)
# ---------------------------------------------------------------------------

class AnthropicBackend(LLMBackend):
    """
    Anthropic Messages API with native tool use.

    ``base_url`` defaults to api.anthropic.com but any server speaking the
    Messages protocol works (Strata exposes ``/v1/messages`` too).
    """

    API_URL = DEFAULT_ANTHROPIC_BASE_URL + "/v1/messages"

    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        api_key: str = "",
        timeout_s: float = 900.0,
        max_retries: int = 2,
        *,
        base_url: str = "",
        context_window: int = 0,
        headers: Optional[Dict[str, str]] = None,
    ):
        self.model = model or DEFAULT_ANTHROPIC_MODEL
        self.context_window = int(context_window or 0)
        base = (base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        for suffix in ("/v1/messages", "/v1"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        self.base_url = base
        self.API_URL = base + "/v1/messages"
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._headers = dict(headers or {})
        self._send_temperature = True
        self._client = make_client(timeout_s=timeout_s, connect_timeout_s=15.0,
                                   retries=max_retries, for_url=base)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        t0 = time.monotonic()

        # Every system message contributes; keeping only the last one silently
        # dropped earlier instructions.
        system_parts = [_text_of(m.get("content")) for m in messages
                        if m.get("role") == "system"]
        conv_messages = [m for m in messages if m.get("role") != "system"]

        headers = {
            **self._headers,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if self._api_key:
            headers["x-api-key"] = self._api_key

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._convert_messages(conv_messages),
            "max_tokens": max_tokens,
        }
        if self._send_temperature:
            payload["temperature"] = temperature
        system_text = "\n\n".join(p for p in system_parts if p)
        if system_text:
            payload["system"] = system_text
        if tools:
            payload["tools"] = self._convert_tools(tools)

        resp = self._client.post(self.API_URL, json=payload, headers=headers)
        if (resp.status_code == 400 and "temperature" in payload
                and "temperature" in _error_text(resp).lower()):
            # Some models accept only their default sampling settings.
            self._send_temperature = False
            payload.pop("temperature")
            log.info("%s rejected 'temperature'; continuing without it", self.model)
            resp = self._client.post(self.API_URL, json=payload, headers=headers)
        room = _overflow_room(resp)
        if room is not None:
            _raise_overflow(resp, what=f"POST {self.API_URL}", room=room)
        _raise_for_status(resp, what=f"POST {self.API_URL}")
        data = resp.json()

        content_text = ""
        reasoning = ""
        tool_calls = []
        for block in data.get("content") or []:
            kind = block.get("type")
            if kind == "text":
                content_text += block.get("text", "")
            elif kind == "thinking":
                reasoning += block.get("thinking", "")
            elif kind == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.get("id") or _new_call_id(),
                    name=block.get("name", ""),
                    arguments=block.get("input") or {},
                ))

        usage = data.get("usage") or {}
        return ChatResponse(
            content=content_text,
            tool_calls=tool_calls,
            model=data.get("model", self.model),
            input_tokens=usage.get("input_tokens") or _estimate_tokens(messages),
            output_tokens=usage.get("output_tokens") or _estimate_tokens(content_text),
            elapsed_s=time.monotonic() - t0,
            raw=data,
            reasoning=reasoning,
            finish_reason=data.get("stop_reason") or "",
        )

    def _convert_messages(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Convert OpenAI-style messages to Anthropic format.

        Consecutive same-role turns are merged: the Messages protocol wants
        strictly alternating roles, and every ``tool_result`` answering one
        assistant turn must sit in the single user message that follows it.
        """
        result: List[Dict[str, Any]] = []

        def _append(role: str, blocks: List[Dict[str, Any]]) -> None:
            if result and result[-1]["role"] == role:
                result[-1]["content"].extend(blocks)
            else:
                result.append({"role": role, "content": list(blocks)})

        for m in messages:
            role = m["role"]
            if role == "tool":
                _append("user", [{
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", ""),
                    "content": _text_of(m.get("content")),
                }])
            elif role == "assistant" and m.get("tool_calls"):
                blocks: List[Dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": _text_of(m["content"])})
                for tc in m["tool_calls"]:
                    fn = tc.get("function", tc)
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": _decode_tool_arguments(
                            fn.get("arguments", {}),
                            tool_name=fn.get("name", ""),
                        ),
                    })
                _append("assistant", blocks)
            else:
                # Empty text blocks are rejected by the API.
                text = _text_of(m.get("content")) or "(empty)"
                _append("user" if role != "assistant" else "assistant",
                        [{"type": "text", "text": text}])

        # Plain single-text turns go back to the compact string form.
        for msg in result:
            blocks = msg["content"]
            if len(blocks) == 1 and blocks[0].get("type") == "text":
                msg["content"] = blocks[0]["text"]
        return result

    def _convert_tools(
        self, tools: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Convert OpenAI tool format to Anthropic tool format."""
        result = []
        for t in tools:
            fn = t.get("function", t)
            result.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters")
                or {"type": "object", "properties": {}},
            })
        return result

    def close(self):
        self._client.close()


# ---------------------------------------------------------------------------
# Native Ollama backend (/api/chat with think control)
# ---------------------------------------------------------------------------

class OllamaBackend(LLMBackend):
    """
    Native Ollama /api/chat backend.

    The OpenAI-compatible /v1/chat/completions endpoint silently ignores
    ``think: false``, causing Qwen3.6 to burn 13x tokens on hidden reasoning.
    This backend uses the native /api/chat endpoint which respects it.
    """

    def __init__(
        self,
        endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
        model: str = AUTO_MODEL,
        timeout_s: float = 900.0,
        think: Optional[bool] = False,
        *,
        api_key: str = "",
        context_window: int = 0,
        headers: Optional[Dict[str, str]] = None,
    ):
        base = (endpoint or DEFAULT_OLLAMA_ENDPOINT).rstrip("/").removesuffix("/v1")
        self.endpoint = base.rstrip("/")
        self.model = model
        self.context_window = int(context_window or 0)
        self._think = think
        self._headers = dict(headers or {})
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._client = make_client(timeout_s=timeout_s, connect_timeout_s=15.0,
                                   for_url=self.endpoint)

    def _resolve_model(self) -> str:
        if not _is_auto(self.model):
            return self.model
        resp = self._client.get(f"{self.endpoint}/api/tags", headers=self._headers)
        _raise_for_status(resp, what=f"GET {self.endpoint}/api/tags")
        names = [m.get("name") or m.get("model")
                 for m in (resp.json().get("models") or []) if isinstance(m, dict)]
        from core.providers import pick_model
        chosen = pick_model([n for n in names if n])
        if not chosen:
            raise LLMResponseError(
                f"Ollama at {self.endpoint} has no models. Import one with "
                f"`ollama create NAME -f Modelfile` or `ollama pull NAME`.")
        log.info("Model auto-selected from Ollama: %s", chosen)
        self.model = chosen
        return chosen

    @staticmethod
    def _to_native_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """OpenAI-format history -> what /api/chat accepts.

        The native API requires tool-call ``arguments`` to be a JSON *object*.
        The agent history stores them as a JSON *string* (the OpenAI
        convention), which Ollama rejects with HTTP 400 on the second turn of
        every tool-using run.  Tool results are also tagged with the tool's
        name, which newer Ollama versions use to pair them up.
        """
        names_by_id: Dict[str, str] = {}
        native: List[Dict[str, Any]] = []
        for m in messages:
            out = dict(m)
            if m.get("role") == "assistant" and m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function") or {})
                    try:
                        fn["arguments"] = _decode_tool_arguments(
                            fn.get("arguments"), tool_name=fn.get("name", ""))
                    except ValueError:
                        fn["arguments"] = {}
                    if tc.get("id"):
                        names_by_id[tc["id"]] = fn.get("name", "")
                    calls.append({**tc, "function": fn})
                out["tool_calls"] = calls
                out["content"] = _text_of(m.get("content"))
            elif m.get("role") == "tool":
                out["content"] = _text_of(m.get("content"))
                name = names_by_id.get(m.get("tool_call_id", ""))
                if name:
                    out.setdefault("tool_name", name)
            native.append(out)
        return native

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        t0 = time.monotonic()

        ollama_tools = None
        if tools:
            ollama_tools = []
            for t in tools:
                fn = t.get("function", t)
                ollama_tools.append({
                    "type": "function",
                    "function": {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {}),
                    },
                })

        payload: Dict[str, Any] = {
            "model": self._resolve_model(),
            "messages": self._to_native_messages(messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.context_window or DEFAULT_OLLAMA_NUM_CTX,
            },
        }
        if self._think is not None:
            payload["think"] = bool(self._think)
        if ollama_tools:
            payload["tools"] = ollama_tools

        url = f"{self.endpoint}/api/chat"
        resp = self._client.post(url, json=payload, headers=self._headers)
        if (resp.status_code == 400 and "think" in payload
                and "think" in _error_text(resp).lower()):
            # Models without a thinking mode reject the field outright.
            self._think = None
            payload.pop("think")
            log.info("%s does not support 'think'; continuing without it", self.model)
            resp = self._client.post(url, json=payload, headers=self._headers)
        _raise_for_status(resp, what=f"POST {url}")
        data = resp.json()

        msg = data.get("message") or {}
        tool_calls = [
            _parse_tool_call(tc.get("id", ""),
                             (tc.get("function") or {}).get("name", ""),
                             (tc.get("function") or {}).get("arguments", {}))
            for tc in msg.get("tool_calls") or []
        ]

        content, inline_reasoning = split_reasoning(_text_of(msg.get("content")))
        reasoning = msg.get("thinking") or inline_reasoning
        if not tool_calls and tools:
            content, text_calls = extract_text_tool_calls(content, _tool_names(tools))
            tool_calls = [ToolCall(id=_new_call_id(), name=c["name"],
                                   arguments=c["arguments"]) for c in text_calls]

        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            model=data.get("model", self.model),
            input_tokens=data.get("prompt_eval_count") or _estimate_tokens(messages),
            output_tokens=data.get("eval_count") or _estimate_tokens([content, reasoning]),
            elapsed_s=time.monotonic() - t0,
            raw=data,
            reasoning=reasoning if isinstance(reasoning, str) else "",
            finish_reason=data.get("done_reason") or "",
        )

    def close(self):
        self._client.close()


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def create_backend(
    backend_type: str = "openai",
    endpoint: str = "",
    model: str = AUTO_MODEL,
    api_key: str = "",
    timeout_s: float = 900.0,
    think: Optional[bool] = False,
    *,
    context_window: int = 0,
    extra_body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> LLMBackend:
    """
    Create an LLM backend by wire protocol.

    backend_type:
        "openai"    -- any OpenAI-compatible server (Strata, llama.cpp,
                       LM Studio, vLLM, OpenRouter, OpenAI, Azure)
        "ollama"    -- native Ollama /api/chat (honours think:false)
        "anthropic" -- Anthropic Messages API, or a compatible server via
                       ``endpoint``

    ``model="auto"`` (the default) asks the server what it is serving.
    Prefer :func:`create_backend_for` with a resolved provider; this
    signature stays for direct use from scripts.

    ``think`` is passed to Ollama as given.  For OpenAI-compatible servers
    only ``True`` is forwarded here (``False`` is this function's legacy
    default and must not start sending an extra field to strict servers);
    use a provider profile to switch thinking off explicitly.
    """
    if backend_type == "ollama":
        return OllamaBackend(
            endpoint=endpoint or DEFAULT_OLLAMA_ENDPOINT,
            model=model,
            timeout_s=timeout_s,
            think=think,
            api_key=api_key,
            context_window=context_window,
            headers=headers,
        )
    elif backend_type == "openai":
        return OpenAIBackend(
            endpoint=endpoint or (DEFAULT_OLLAMA_ENDPOINT + "/v1"),
            model=model,
            api_key=api_key,
            timeout_s=timeout_s,
            context_window=context_window,
            think=True if think else None,
            extra_body=extra_body,
            headers=headers,
        )
    elif backend_type == "anthropic":
        return AnthropicBackend(
            model="" if _is_auto(model) else model,
            api_key=api_key,
            timeout_s=timeout_s,
            base_url=endpoint,
            context_window=context_window,
            headers=headers,
        )
    else:
        raise ValueError(f"Unknown backend type: {backend_type!r}")


def create_backend_for(provider: Any, timeout_s: Optional[float] = None) -> LLMBackend:
    """Create the backend for a resolved :class:`core.providers.Provider`."""
    timeout = timeout_s if timeout_s is not None else provider.timeout_s
    if provider.kind == "ollama":
        return OllamaBackend(
            endpoint=provider.base_url, model=provider.model, timeout_s=timeout,
            think=provider.think, api_key=provider.api_key,
            context_window=provider.context_window, headers=provider.headers,
        )
    if provider.kind == "anthropic":
        return AnthropicBackend(
            model="" if _is_auto(provider.model) else provider.model,
            api_key=provider.api_key, timeout_s=timeout,
            base_url=provider.base_url,
            context_window=provider.context_window, headers=provider.headers,
        )
    return OpenAIBackend(
        endpoint=provider.base_url, model=provider.model,
        api_key=provider.api_key, timeout_s=timeout,
        context_window=provider.context_window, think=provider.think,
        extra_body=provider.extra_body, headers=provider.headers,
    )
