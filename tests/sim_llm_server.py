"""
Simulated model server for tests -- no GPU, no model, no network.

Speaks the three wire protocols JCoder supports so the whole provider layer
can be exercised end to end against real HTTP:

  OpenAI-compatible   GET /v1/models, POST /v1/chat/completions, POST /v1/embeddings
  Ollama native       GET /api/tags,  POST /api/chat
  Anthropic           GET /v1/models, POST /v1/messages

It is deliberately *strict* in the ways real servers are, because those are
the places clients break when the model behind them is swapped:

  * an API key can be required (401 without it, like Strata)
  * OpenAI tool-call ``arguments`` must be a JSON *string*
  * Ollama tool-call ``arguments`` must be a JSON *object*
  * every ``tool`` message must answer a tool call the assistant made
  * unknown request fields can be rejected with HTTP 400 (``reject_fields``)
  * ``max_tokens`` can be rejected in favour of ``max_completion_tokens``
  * a context window can be enforced the way Strata does it: a request whose
    prompt plus ``max_tokens`` does not fit is refused, not truncated
  * an unknown ``model`` can be refused (Strata ``--strict-model``, OpenAI)

Replies are scripted.  Each entry of ``script`` is a dict, or a callable
taking the request body and returning one::

    {"content": "...", "reasoning": "...", "think_inline": False,
     "tool_calls": [{"name": "read_file", "arguments": {"path": "a.py"}}],
     "finish_reason": "stop", "status": 200, "error": "..."}

When the script runs out the server answers ``default_reply``.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Union

Reply = Union[Dict[str, Any], Callable[[Dict[str, Any]], Dict[str, Any]]]


class SimServer:
    """A scripted fake LLM server bound to an ephemeral loopback port."""

    def __init__(
        self,
        script: Optional[List[Reply]] = None,
        *,
        models: Optional[List[str]] = None,
        api_key: str = "",
        default_reply: Optional[Dict[str, Any]] = None,
        reject_fields: Optional[List[str]] = None,
        require_max_completion_tokens: bool = False,
        embedding_dim: int = 8,
        context_window: int = 0,
        strict_model: bool = False,
        aliases: Optional[Dict[str, str]] = None,
    ):
        self.script: List[Reply] = list(script or [])
        self.models = list(models if models is not None else ["sim-chat-model"])
        self.api_key = api_key
        self.default_reply = default_reply or {"content": "ok"}
        self.reject_fields = set(reject_fields or [])
        self.require_max_completion_tokens = require_max_completion_tokens
        self.embedding_dim = embedding_dim
        self.context_window = context_window
        self.strict_model = strict_model
        self.aliases = dict(aliases or {})      # alias -> real model id
        self.requests: List[Dict[str, Any]] = []   # {"method","path","headers","body"}
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        kwargs={"poll_interval": 0.02}, daemon=True)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "SimServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "SimServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- addresses ---------------------------------------------------------

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def v1(self) -> str:
        return self.origin + "/v1"

    # -- inspection --------------------------------------------------------

    def bodies(self, path_suffix: str) -> List[Dict[str, Any]]:
        """Request bodies received on paths ending with ``path_suffix``."""
        return [r["body"] for r in self.requests if r["path"].endswith(path_suffix)]

    def last_body(self, path_suffix: str) -> Dict[str, Any]:
        found = self.bodies(path_suffix)
        assert found, f"no request received on *{path_suffix}"
        return found[-1]

    # -- scripted replies --------------------------------------------------

    def _next_reply(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            entry = self.script.pop(0) if self.script else self.default_reply
        return entry(body) if callable(entry) else dict(entry)

    def _model_entries(self) -> List[Dict[str, Any]]:
        """Model list in the shape Strata returns (context fields, aliases)."""
        def entry(model_id: str, alias_of: str = "") -> Dict[str, Any]:
            item: Dict[str, Any] = {"id": model_id, "object": "model",
                                    "owned_by": "sim",
                                    "status": {"value": "loaded"}}
            if self.context_window:
                item.update(context_length=self.context_window,
                            max_model_len=self.context_window,
                            meta={"n_ctx": self.context_window})
            if alias_of:
                item["alias_of"] = alias_of
            return item
        return ([entry(m) for m in self.models]
                + [entry(a, real) for a, real in self.aliases.items()])

    @staticmethod
    def estimate_tokens(messages: Any) -> int:
        """Deterministic stand-in for a tokenizer (~4 characters per token)."""
        return len(json.dumps(messages, default=str)) // 4

    # -- protocol validation (mirrors real server strictness) --------------

    @staticmethod
    def _validate_openai_messages(messages: Any) -> Optional[str]:
        if not isinstance(messages, list) or not messages:
            return "messages must be a non-empty array"
        open_calls: set = set()
        for i, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if not tc.get("id"):
                        return f"messages[{i}].tool_calls[].id is required"
                    args = (tc.get("function") or {}).get("arguments")
                    if not isinstance(args, str):
                        return (f"messages[{i}].tool_calls[].function.arguments "
                                f"must be a JSON string")
                    try:
                        json.loads(args or "{}")
                    except ValueError:
                        return f"messages[{i}] tool arguments are not valid JSON"
                    open_calls.add(tc["id"])
            elif role == "tool":
                call_id = msg.get("tool_call_id")
                if not call_id or call_id not in open_calls:
                    return f"messages[{i}]: tool message has no matching tool_call_id"
                if not isinstance(msg.get("content"), str):
                    return f"messages[{i}]: tool content must be a string"
            elif role not in ("system", "user", "developer"):
                return f"messages[{i}]: unknown role {role!r}"
        return None

    @staticmethod
    def _validate_ollama_messages(messages: Any) -> Optional[str]:
        if not isinstance(messages, list) or not messages:
            return "messages must be a non-empty array"
        for i, msg in enumerate(messages):
            for tc in msg.get("tool_calls") or []:
                args = (tc.get("function") or {}).get("arguments")
                if not isinstance(args, dict):
                    # Same failure real Ollama reports for a JSON-string value.
                    return ("json: cannot unmarshal string into Go struct field "
                            "ToolCallFunction.arguments of type api.ToolCallFunctionArguments")
        return None

    @staticmethod
    def _validate_anthropic_messages(body: Dict[str, Any]) -> Optional[str]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return "messages: at least one message is required"
        if "max_tokens" not in body:
            return "max_tokens: field required"
        if messages[0].get("role") != "user":
            return "messages: first message must use the user role"
        pending: set = set()
        for i, msg in enumerate(messages):
            role = msg.get("role")
            if role not in ("user", "assistant"):
                return f"messages.{i}.role: must be user or assistant"
            if i and messages[i - 1].get("role") == role:
                return f"messages.{i}: roles must alternate"
            blocks = msg.get("content")
            blocks = blocks if isinstance(blocks, list) else []
            if role == "assistant":
                pending = {b["id"] for b in blocks if b.get("type") == "tool_use"}
            else:
                answered = {b.get("tool_use_id") for b in blocks
                            if b.get("type") == "tool_result"}
                if pending and not pending <= answered:
                    return (f"messages.{i}: tool_use ids were found without "
                            f"tool_result blocks immediately after")
                pending = set()
        return None

    # -- HTTP handler ------------------------------------------------------

    def _make_handler(self):
        sim = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args) -> None:  # keep test output clean
                return

            def _send(self, status: int, payload: Any) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorised(self) -> bool:
                if not sim.api_key:
                    return True
                auth = self.headers.get("Authorization", "")
                given = auth[7:].strip() if auth.lower().startswith("bearer ") \
                    else self.headers.get("x-api-key", "")
                return given == sim.api_key

            def _record(self, body: Any) -> None:
                sim.requests.append({
                    "method": self.command, "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })

            def do_GET(self) -> None:  # noqa: N802
                self._record(None)
                path = self.path.split("?")[0]
                if path == "/api/tags":
                    return self._send(200, {"models": [{"name": m, "model": m}
                                                       for m in sim.models]})
                if path in ("/health", "/api/version"):
                    return self._send(200, {"status": "ok", "version": "sim"})
                if not self._authorised():
                    return self._send(401, {"error": {
                        "type": "authentication_error",
                        "message": "missing or wrong API key"}})
                if path == "/v1/models":
                    return self._send(200, {"object": "list",
                                            "data": sim._model_entries()})
                self._send(404, {"error": {"message": f"no route {path}"}})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    self._record(None)
                    return self._send(400, {"error": {"message": "invalid JSON body"}})
                self._record(body)
                path = self.path.split("?")[0]

                if path == "/api/chat":
                    return self._ollama_chat(body)
                if not self._authorised():
                    return self._send(401, {"error": {
                        "type": "authentication_error",
                        "message": "missing or wrong API key"}})
                if path == "/v1/chat/completions":
                    return self._openai_chat(body)
                if path == "/v1/messages":
                    return self._anthropic_messages(body)
                if path == "/v1/embeddings":
                    return self._embeddings(body)
                self._send(404, {"error": {"message": f"no route {path}"}})

            # -- OpenAI ----------------------------------------------------

            def _openai_chat(self, body: Dict[str, Any]) -> None:
                for name in sim.reject_fields:
                    if name in body:
                        return self._send(400, {"error": {
                            "message": f"Unrecognized request argument supplied: {name}",
                            "param": name, "type": "invalid_request_error"}})
                if sim.require_max_completion_tokens and "max_tokens" in body:
                    return self._send(400, {"error": {
                        "message": "Unsupported parameter: 'max_tokens' is not "
                                   "supported with this model. Use "
                                   "'max_completion_tokens' instead.",
                        "param": "max_tokens", "type": "invalid_request_error"}})
                problem = sim._validate_openai_messages(body.get("messages"))
                if problem:
                    return self._send(400, {"error": {"message": problem}})
                asked = body.get("model")
                if sim.strict_model and asked not in sim.models                         and asked not in sim.aliases:
                    return self._send(404, {"error": {
                        "message": f"The model '{asked}' does not exist",
                        "type": "invalid_request_error",
                        "code": "model_not_found"}})
                if sim.context_window:
                    prompt = sim.estimate_tokens(body.get("messages"))
                    max_new = int(body.get("max_tokens")
                                  or body.get("max_completion_tokens") or 0)
                    if prompt + max_new > sim.context_window:
                        room = max(0, sim.context_window - prompt)
                        return self._send(400, {"error": {
                            "message": "request exceeds the context window: "
                                       f"prompt ({prompt} tokens) + max tokens "
                                       f"({max_new}) exceeds the context "
                                       f"({sim.context_window}); requests are "
                                       "never truncated. Send a smaller "
                                       f"max_tokens (at most {room} here)",
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded"}})

                reply = sim._next_reply(body)
                if reply.get("status", 200) != 200:
                    return self._send(reply["status"], {"error": {
                        "message": reply.get("error", "simulated failure")}})

                content = reply.get("content", "")
                reasoning = reply.get("reasoning", "")
                message: Dict[str, Any] = {"role": "assistant"}
                if reasoning and reply.get("think_inline"):
                    content = f"<think>\n{reasoning}\n</think>\n\n{content}"
                elif reasoning:
                    message["reasoning_content"] = reasoning
                message["content"] = content if (content or not reply.get("tool_calls")) else None
                calls = reply.get("tool_calls") or []
                if calls:
                    message["tool_calls"] = [{
                        "id": tc.get("id", f"call_{i}"),
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"] if isinstance(tc["arguments"], str)
                            else json.dumps(tc["arguments"]),
                        },
                    } for i, tc in enumerate(calls)]
                payload: Dict[str, Any] = {
                    "id": "chatcmpl-sim", "object": "chat.completion",
                    "model": body.get("model", sim.models[0] if sim.models else "sim"),
                    "choices": [{
                        "index": 0, "message": message,
                        "finish_reason": reply.get(
                            "finish_reason", "tool_calls" if calls else "stop"),
                    }],
                }
                if not reply.get("omit_usage"):
                    payload["usage"] = {
                        "prompt_tokens": reply.get("prompt_tokens", 11),
                        "completion_tokens": reply.get("completion_tokens", 7),
                    }
                self._send(200, payload)

            def _embeddings(self, body: Dict[str, Any]) -> None:
                inputs = body.get("input")
                inputs = [inputs] if isinstance(inputs, str) else list(inputs or [])
                data = []
                for i, text in enumerate(inputs):
                    seed = sum(ord(c) for c in text) or 1
                    vec = [((seed * (j + 3)) % 97) / 97.0 + 0.01
                           for j in range(sim.embedding_dim)]
                    data.append({"index": i, "object": "embedding", "embedding": vec})
                self._send(200, {"object": "list", "data": data,
                                 "model": body.get("model", "sim-embed")})

            # -- Ollama ----------------------------------------------------

            def _ollama_chat(self, body: Dict[str, Any]) -> None:
                problem = sim._validate_ollama_messages(body.get("messages"))
                if problem:
                    return self._send(400, {"error": problem})
                if body.get("model") not in sim.models:
                    return self._send(404, {"error":
                                            f"model '{body.get('model')}' not found"})
                reply = sim._next_reply(body)
                if reply.get("status", 200) != 200:
                    return self._send(reply["status"],
                                      {"error": reply.get("error", "simulated failure")})
                message: Dict[str, Any] = {"role": "assistant",
                                           "content": reply.get("content", "")}
                if reply.get("reasoning"):
                    message["thinking"] = reply["reasoning"]
                if reply.get("tool_calls"):
                    message["tool_calls"] = [{"function": {
                        "name": tc["name"], "arguments": tc["arguments"]}}
                        for tc in reply["tool_calls"]]
                self._send(200, {
                    "model": body["model"], "message": message, "done": True,
                    "done_reason": reply.get("finish_reason", "stop"),
                    "prompt_eval_count": reply.get("prompt_tokens", 11),
                    "eval_count": reply.get("completion_tokens", 7),
                })

            # -- Anthropic -------------------------------------------------

            def _anthropic_messages(self, body: Dict[str, Any]) -> None:
                problem = sim._validate_anthropic_messages(body)
                if problem:
                    return self._send(400, {"type": "error", "error": {
                        "type": "invalid_request_error", "message": problem}})
                for name in sim.reject_fields:
                    if name in body:
                        return self._send(400, {"type": "error", "error": {
                            "type": "invalid_request_error",
                            "message": f"{name}: this parameter is not supported "
                                       f"for this model"}})
                reply = sim._next_reply(body)
                if reply.get("status", 200) != 200:
                    return self._send(reply["status"], {"type": "error", "error": {
                        "type": "api_error",
                        "message": reply.get("error", "simulated failure")}})
                blocks: List[Dict[str, Any]] = []
                if reply.get("reasoning"):
                    blocks.append({"type": "thinking", "thinking": reply["reasoning"]})
                if reply.get("content"):
                    blocks.append({"type": "text", "text": reply["content"]})
                for i, tc in enumerate(reply.get("tool_calls") or []):
                    blocks.append({"type": "tool_use", "id": tc.get("id", f"toolu_{i}"),
                                   "name": tc["name"], "input": tc["arguments"]})
                self._send(200, {
                    "id": "msg_sim", "type": "message", "role": "assistant",
                    "model": body.get("model", "sim"), "content": blocks,
                    "stop_reason": reply.get(
                        "finish_reason",
                        "tool_use" if reply.get("tool_calls") else "end_turn"),
                    "usage": {"input_tokens": reply.get("prompt_tokens", 11),
                              "output_tokens": reply.get("completion_tokens", 7)},
                })

        return Handler
