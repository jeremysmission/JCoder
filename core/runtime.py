"""Runtime Module: the RAG pipeline's connection to the chat model."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from .config import ModelConfig
from .http_factory import is_loopback_url, make_client
from .llm_text import split_reasoning
from .network_gate import NetworkGate

log = logging.getLogger(__name__)

# Judge and scoring calls ask for a handful of tokens ("0.7", "YES").  A
# thinking model spends that whole budget inside <think> and the caller gets
# "", so reasoning is switched off for answers this short.
_VERDICT_TOKENS = 256

DEFAULT_SYSTEM_PROMPT = (
    "You are a code assistant. Answer the user's question using ONLY "
    "the provided context. If the context does not contain enough "
    "information, say so. Cite source files when possible."
)


@dataclass
class GenerationResult:
    """Structured runtime output with optional token logprob metadata."""

    text: str
    logprobs: List[dict[str, Any]] = field(default_factory=list)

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


class Runtime:
    """
    Responsible ONLY for talking to the LLM endpoint.

    Speaks the OpenAI-compatible /chat/completions API, so it works with any
    server that does (Strata, llama.cpp, LM Studio, vLLM, Ollama's /v1,
    OpenRouter, OpenAI).  Which server is used comes from ``config``, which
    ``core.config.apply_provider`` fills from the active provider.
    """

    def __init__(
        self,
        config: ModelConfig,
        timeout: int = 120,
        gate: NetworkGate = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        system_prompt: str = None,
        max_context_tokens: int = 8192,
        api_key: str = "",
    ):
        self.endpoint = (config.endpoint or "").rstrip("/")
        if not self.endpoint:
            # A config that never went through a provider.  There is no
            # built-in server to fall back to (it used to be Ollama on
            # localhost:11434); say so instead of failing later on a URL
            # with no host.
            from .providers import ProviderError
            raise ProviderError(
                "No chat model server is configured: the LLM endpoint is "
                "empty. Load the config with core.config.load_config() or "
                "call core.config.ensure_provider(config) first; both take "
                "the server from the active provider (`python main.py "
                "provider list`)."
            )
        self.model_name = config.name
        # Fail fast when nothing is listening, however long generation may take.
        self._client = make_client(timeout_s=timeout, connect_timeout_s=15.0,
                                   for_url=self.endpoint)
        self._gate = gate
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._max_context_tokens = max_context_tokens
        # An explicit argument wins; otherwise the key the provider supplied.
        self._api_key = api_key or getattr(config, "api_key", "") or ""
        self._think: Optional[bool] = getattr(config, "think", None)
        self._extra_body: Dict[str, Any] = dict(getattr(config, "extra_body", None) or {})
        self._token_key = "max_tokens"
        self._dropped: set = set()
        # Local servers accept (or ignore) the thinking switch; a hosted API
        # is only sent it when the provider profile sets `think` explicitly.
        self._local = is_loopback_url(self.endpoint)

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def _resolve_model(self) -> str:
        """Turn ``model: auto`` into the id the server is actually serving."""
        if (self.model_name or "").strip().lower() not in ("", "auto"):
            return self.model_name
        url = f"{self.endpoint}/models"
        if self._gate:
            self._gate.guard(url)
        response = self._client.get(url, headers=self._headers())
        response.raise_for_status()
        body = response.json()
        items = body.get("data") if isinstance(body, dict) else body
        from .providers import pick_model
        chosen = pick_model([m["id"] for m in (items or [])
                             if isinstance(m, dict) and m.get("id")])
        if not chosen:
            raise ValueError(f"{url} lists no models; set the model name explicitly")
        log.info("Model auto-selected from %s: %s", self.endpoint, chosen)
        self.model_name = chosen
        return chosen

    def _post(self, url: str, payload: Dict[str, Any]) -> httpx.Response:
        """POST, adapting once to request fields this server does not accept.

        Servers differ on ``max_tokens`` vs ``max_completion_tokens`` and on
        the Qwen thinking switch; what is learned is remembered so later
        calls do not pay for the rejected attempt again.
        """
        for _ in range(3):
            response = self._client.post(url, json=payload, headers=self._headers())
            if response.status_code not in (400, 422):
                return response
            try:
                detail = str(response.json()).lower()
            except ValueError:
                detail = (response.text or "").lower()
            if "max_completion_tokens" in detail and "max_tokens" in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                self._token_key = "max_completion_tokens"
            elif "chat_template_kwargs" in payload and (
                    "chat_template_kwargs" in detail or "enable_thinking" in detail):
                payload.pop("chat_template_kwargs")
                self._dropped.add("chat_template_kwargs")
            else:
                return response
            log.info("%s rejected a request field; retrying adapted", self.endpoint)
        return response

    def generate(
        self,
        question: str,
        context_chunks: List[str],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Send question + retrieved context to the model.
        Returns the model's text response.

        Per-call overrides for temperature/max_tokens/system_prompt
        take precedence over instance defaults.
        """
        prompt = system_prompt or self._system_prompt
        out_tokens = max_tokens if max_tokens is not None else self._max_tokens

        # Enforce context budget (~4 chars/token).
        # Reserve room for: system prompt, question, separators, output tokens.
        chars_per_token = 4
        overhead_tokens = (
            len(prompt) // chars_per_token       # system prompt
            + len(question) // chars_per_token   # user question
            + out_tokens                         # reserved for generation output
            + 100                                # separators + framing
        )
        budget_tokens = max(0, self._max_context_tokens - overhead_tokens)
        budget_chars = budget_tokens * chars_per_token
        separator = "\n\n---\n\n"
        sep_chars = len(separator)

        trimmed = []
        total = 0
        for chunk in context_chunks:
            needed = len(chunk) + (sep_chars if trimmed else 0)
            if total + needed > budget_chars:
                remaining = budget_chars - total - (sep_chars if trimmed else 0)
                if remaining > 200:
                    trimmed.append(chunk[:remaining])
                break
            trimmed.append(chunk)
            total += needed
        context_block = separator.join(trimmed)

        payload = {
            "model": self._resolve_model(),
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion:\n{question}",
                },
            ],
            "temperature": temperature if temperature is not None else self._temperature,
            self._token_key: out_tokens,
        }
        think = self._think
        if out_tokens <= _VERDICT_TOKENS and (think is not None or self._local):
            think = False
        if think is not None and "chat_template_kwargs" not in self._dropped:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        payload.update(self._extra_body)

        url = f"{self.endpoint}/chat/completions"
        if self._gate:
            self._gate.guard(url)
        response = self._post(url, payload)
        response.raise_for_status()

        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            # Reasoning models put scratch work inline; callers parse, grade
            # and store this text, so only the answer may leave here.
            answer, reasoning = split_reasoning(content) if isinstance(content, str) else ("", "")
            if not answer.strip():
                hidden = reasoning or choice["message"].get("reasoning_content") or ""
                if hidden:
                    log.warning(
                        "Model returned no answer, only %d characters of "
                        "reasoning (finish reason: %s). Raise max_tokens or "
                        "turn thinking off for this provider.",
                        len(hidden), choice.get("finish_reason"),
                    )
            return answer
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            log.error(
                "Unexpected LLM response structure: %s -- raw keys: %s",
                exc,
                list(data.keys()) if isinstance(data, dict) else type(data).__name__,
            )
            raise ValueError(
                f"LLM response missing expected fields: {exc}"
            ) from exc

    def generate_with_logprobs(
        self,
        question: str,
        context_chunks: List[str],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """Best-effort logprob-aware generation with graceful fallback."""
        text = self.generate(
            question,
            context_chunks,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return GenerationResult(text=text, logprobs=[])

    def close(self):
        """Release HTTP connection pool."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
