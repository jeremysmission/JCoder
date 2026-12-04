"""Which model server a script talks to: the provider layer.

The default is always the active model server (config/providers.yaml, the
attach state, JCODER_PROVIDER / JCODER_BASE_URL / JCODER_API_KEY; ``auto``
tries Strata first).  Ollama is used only when it is named.  Importing this
module has no side effects; a provider is only resolved when
``resolve_chat_target()`` is called, which a script does inside ``main()``
(resolving probes local ports).

Order of precedence:

  1. ``--endpoint URL``           native Ollama API at that URL
  2. ``--provider NAME``          that profile from config/providers.yaml
                                  (``ollama`` and ``legacy`` name Ollama)
  3. the script's endpoint environment variable (JCODER_OLLAMA_ENDPOINT)
                                  native Ollama API at that URL -- unless
                                  JCoder is detached: an ambient variable
                                  is not a one-off choice, so the script
                                  stops like in 4
  4. the active provider

Only an explicit provider ``legacy`` (flag, JCODER_PROVIDER or
providers.yaml) selects the native Ollama API at a script's old default
(http://localhost:11434 with its old model).

``--model`` (or the script's model environment variable) names the model on
either path; without it the server's own model is used.

A ``ProviderError`` from the provider layer -- JCoder detached, no model
server running, an unusable profile, a missing API key -- is printed as it
is and the script exits with status 2.  Nothing falls back to a hardcoded
server.

Embedding scripts ask ``embedding_server()``: providers.yaml does not cover
embeddings (Strata serves none), so that is the embedder of
config/models.yaml + config/ports.yaml, or JCODER_EMBED_URL.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.llm_text import strip_reasoning

EXIT_PROVIDER_ERROR = 2

# Answer budget on the provider path when a script's native budget is too
# small for a model that reasons before it answers.
PROVIDER_MAX_TOKENS = 4096


@dataclass
class ChatTarget:
    """Where a script sends its prompts.

    ``backend`` is a backend from ``agent.llm_backend.create_backend_for``;
    ``None`` means the script's own native Ollama request at ``endpoint``.
    """

    model: str
    endpoint: str
    backend: Any = None
    provider: str = ""
    kind: str = "ollama"
    api_key: str = ""

    @property
    def native(self) -> bool:
        return self.backend is None

    def headers(self) -> Optional[Dict[str, str]]:
        """Bearer header for the native Ollama path (``--api-key-env``)."""
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None

    def chat(self, prompt: str, system: str = "", temperature: float = 0.1,
             max_tokens: int = PROVIDER_MAX_TOKENS) -> Any:
        """One user turn through the provider backend; returns its response."""
        if self.backend is None:
            raise RuntimeError("ChatTarget.chat needs a provider backend; "
                               "the native Ollama path builds its own request")
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.backend.chat(messages, tools=None, temperature=temperature,
                                 max_tokens=max_tokens)

    def complete(self, prompt: str, system: str = "", temperature: float = 0.1,
                 max_tokens: int = PROVIDER_MAX_TOKENS) -> str:
        """The visible answer (reasoning removed) from the provider backend."""
        resp = self.chat(prompt, system=system, temperature=temperature,
                         max_tokens=max_tokens)
        return strip_reasoning(getattr(resp, "content", "") or "")

    def describe(self) -> str:
        if self.native:
            return f"native Ollama API at {self.endpoint} (model={self.model})"
        return f"provider {self.provider} at {self.endpoint} (model={self.model})"

    def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def add_provider_arguments(parser, legacy_model: str, legacy_endpoint: str,
                           model_flag: str = "--model", model_dest: str = "model",
                           model_env: str = "", endpoint_env: str = "") -> None:
    """Add ``--provider``, the model flag, ``--endpoint`` and ``--api-key-env``."""
    env_model = f" or ${model_env}" if model_env else ""
    env_endpoint = f" (also ${endpoint_env})" if endpoint_env else ""
    parser.add_argument(
        "--provider", default=None,
        help="Provider profile from config/providers.yaml (default: the active "
             "model server; 'ollama' or 'legacy' to use Ollama)")
    parser.add_argument(
        model_flag, dest=model_dest, default=None,
        help=f"Model name{env_model} (default: the model the server serves; "
             f"{legacy_model} only with provider 'legacy' or --endpoint)")
    parser.add_argument(
        "--endpoint", default=None,
        help=f"URL of an Ollama server{env_endpoint}: use its native API for this "
             f"run instead of the active model server (provider 'legacy' uses "
             f"{legacy_endpoint})")
    parser.add_argument(
        "--api-key-env", default="",
        help="Env var holding a bearer key for --endpoint (Ollama path only)")


def provider_error_exit(exc: BaseException) -> None:
    """Print a provider error as it is and exit with status 2."""
    print(str(exc), file=sys.stderr, flush=True)
    raise SystemExit(EXIT_PROVIDER_ERROR)


def provider_failure_exit(exc: BaseException, provider_name: Optional[str] = "") -> None:
    """End a script after provider resolution failed.  Never falls back.

    A ``ProviderError`` (detached, unusable profile, missing key) is printed
    as it is, exit status 2; anything else is reported as a failure, 1.
    """
    try:
        from core.providers import ProviderError
    except Exception:  # the provider layer itself is broken
        ProviderError = ()  # type: ignore[assignment]
    if ProviderError and isinstance(exc, ProviderError):
        provider_error_exit(exc)
    if provider_name:
        print(f"[FAIL] Provider {provider_name!r} is not usable: {exc}", flush=True)
    else:
        print(f"[FAIL] Provider resolution failed: {exc}", flush=True)
    raise SystemExit(1)


def stop_if_detached() -> None:
    """Exit 2 with the provider layer's message when JCoder is detached.

    Reads the saved state only (no network).  Other provider errors are not
    this function's business.
    """
    import core.providers as providers

    detached = getattr(providers, "ProviderDetached", None)
    if detached is None:
        return
    try:
        providers.select_provider(None)
    except detached as exc:
        provider_error_exit(exc)
    except providers.ProviderError:
        pass


def resolve_provider_or_exit(name: Optional[str] = None, resolve_model: bool = True) -> Any:
    """``core.providers.resolve_provider`` for a script's ``main()``.

    Returns the provider, or ``None`` for the legacy configuration.  Any
    ``ProviderError`` (including "JCoder is detached ...") ends the script
    with that message and status 2.
    """
    from core.providers import ProviderError, resolve_provider

    try:
        return resolve_provider(name or None, resolve_model=resolve_model)
    except ProviderError as exc:
        provider_error_exit(exc)


def backend_or_exit(provider_name: Optional[str], timeout_s: Optional[float] = None,
                    ) -> Tuple[Any, Any]:
    """``(backend, provider)`` for the provider, or ``(None, None)`` for legacy."""
    provider = resolve_provider_or_exit(provider_name)
    if provider is None:
        return None, None
    from agent.llm_backend import create_backend_for
    from core.providers import ProviderError

    try:
        return create_backend_for(provider, timeout_s=timeout_s), provider
    except ProviderError as exc:
        provider_error_exit(exc)


def chat_target_or_raise(*, legacy_model: str, legacy_endpoint: str,
                         provider: Optional[str] = None, model: Optional[str] = None,
                         endpoint: Optional[str] = None, api_key_env: str = "",
                         model_env: str = "", endpoint_env: str = "",
                         timeout_s: Optional[float] = None) -> ChatTarget:
    """Pick the server; a ``ProviderError`` is raised, not turned into an exit.

    For code that is imported rather than run (a library call must not end
    the process).  Scripts use :func:`resolve_chat_target`.
    """
    import core.providers as providers

    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    env_model = os.environ.get(model_env, "").strip() if model_env else ""
    env_endpoint = os.environ.get(endpoint_env, "").strip() if endpoint_env else ""
    model = (model or "").strip() or env_model
    endpoint = (endpoint or "").strip()
    if not endpoint and not provider and env_endpoint:
        detached = getattr(providers, "ProviderDetached", None)
        if detached is not None:
            try:
                providers.select_provider(None)  # saved state only, no network
            except detached:
                raise
            except providers.ProviderError:
                pass  # not about being detached: the named endpoint decides
        endpoint = env_endpoint

    if not endpoint:
        # None only for an explicit provider "legacy"; "no server running"
        # and "detached" are ProviderErrors and reach the caller.
        resolved = providers.resolve_provider(provider or None, resolve_model=True)
        if resolved is not None:
            from agent.llm_backend import create_backend_for

            backend = create_backend_for(resolved, timeout_s=timeout_s)
            if model:
                backend.model = model
            else:
                model = getattr(backend, "model", "") or getattr(resolved, "model", "")
            return ChatTarget(
                model=model, endpoint=getattr(resolved, "base_url", ""),
                backend=backend, provider=getattr(resolved, "name", ""),
                kind=getattr(resolved, "kind", "openai"),
            )
    return ChatTarget(
        model=model or legacy_model,
        endpoint=(endpoint or legacy_endpoint).rstrip("/"),
        api_key=api_key,
    )


def resolve_chat_target(*, legacy_model: str, legacy_endpoint: str,
                        provider: Optional[str] = None, model: Optional[str] = None,
                        endpoint: Optional[str] = None, api_key_env: str = "",
                        model_env: str = "", endpoint_env: str = "",
                        timeout_s: Optional[float] = None,
                        announce: bool = True) -> ChatTarget:
    """Pick the server for this run.  Call from ``main()`` only.

    Any ``ProviderError`` (detached, no model server running, unusable
    profile) is printed as it is and ends the script with status 2.
    """
    from core.providers import ProviderError

    try:
        target = chat_target_or_raise(
            legacy_model=legacy_model, legacy_endpoint=legacy_endpoint,
            provider=provider, model=model, endpoint=endpoint,
            api_key_env=api_key_env, model_env=model_env,
            endpoint_env=endpoint_env, timeout_s=timeout_s)
    except ProviderError as exc:
        provider_error_exit(exc)
    if announce:
        print(f"[OK] Model server: {target.describe()}", flush=True)
    return target


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def embedding_server() -> Tuple[str, str, int]:
    """``(base_url, model, dimension)`` of the embedding server to use.

    ``base_url`` is OpenAI-style and ends in ``/v1`` (append
    ``/embeddings``).  ``$JCODER_EMBED_URL`` (a server root) and
    ``$JCODER_EMBED_MODEL`` win; otherwise it is the embedder JCoder itself
    uses: ``embedder`` in config/models.yaml with its port in
    config/ports.yaml, or ``$JCODER_EMBEDDER_ENDPOINT``.  No script names a
    server or model of its own.  The chat provider is not consulted.
    """
    from core.config import load_config

    embedder = load_config(None, resolve_provider=False).embedder
    root = os.environ.get("JCODER_EMBED_URL", "").strip().rstrip("/")
    if root:
        base_url = root if root.endswith("/v1") else root + "/v1"
    else:
        base_url = (embedder.endpoint or "").strip().rstrip("/")
    model = os.environ.get("JCODER_EMBED_MODEL", "").strip() or embedder.name
    if not base_url or not model:
        print("[FAIL] No embedding server is configured: set JCODER_EMBED_URL "
              "(and JCODER_EMBED_MODEL) or the embedder in config/models.yaml",
              file=sys.stderr, flush=True)
        raise SystemExit(1)
    return base_url, model, int(embedder.dimension or 768)
