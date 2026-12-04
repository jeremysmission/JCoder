"""
Model providers -- the single place JCoder decides which AI it talks to.

Why this exists
---------------
JCoder used to name its model in five different files (models.yaml,
ports.yaml, three keys in agent.yaml) plus hardcoded fallbacks in code, and
every one of them assumed Ollama on localhost:11434.  Swapping the model
meant editing all of them and still left the embedder, cascade and doctor
pointing at the old server.

A *provider* is one named profile: where the server is, which wire protocol
it speaks, which model to ask for and how to authenticate.  Everything that
talks to an LLM resolves the active provider from here.

Three wire protocols cover every server in practical use:

  openai     -- /v1/chat/completions (Strata, llama.cpp server, LM Studio,
                vLLM, Ollama's compat layer, OpenRouter, OpenAI, Azure...)
  ollama     -- Ollama's native /api/chat
  anthropic  -- /v1/messages

Selecting a provider (first match wins)
---------------------------------------
  1. explicit name passed by the caller (CLI ``--provider``)
  2. ``JCODER_PROVIDER`` environment variable
  3. ``active:`` in config/providers.yaml
  4. ``legacy`` -- the old agent.yaml / models.yaml / ports.yaml values

Special names:
  auto    -- probe the ``auto_order`` list and use the first server that is
             actually up and serving a chat model
  legacy  -- ignore this module entirely (pre-provider behaviour)

Zero-config override: setting ``JCODER_BASE_URL`` (plus optionally
``JCODER_MODEL``, ``JCODER_API_KEY``, ``JCODER_PROVIDER_KIND``) points JCoder
at any OpenAI-compatible server without touching a file.

``model: auto`` asks the server what it is serving (GET /models) instead of
hardcoding a name, so a newly loaded model is picked up with no edits.

Secrets never live in this repo: keys come from an environment variable
named by ``api_key_env`` or, for Strata, from the local Strata instance
config that the Strata app itself wrote.  Keys are excluded from ``repr``
and from :meth:`Provider.describe`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yaml

from core.http_factory import fast_local_url, is_loopback_url

log = logging.getLogger(__name__)

KIND_OPENAI = "openai"
KIND_OLLAMA = "ollama"
KIND_ANTHROPIC = "anthropic"
KINDS = (KIND_OPENAI, KIND_OLLAMA, KIND_ANTHROPIC)

LEGACY = "legacy"
AUTO = "auto"
ENV_PROFILE = "env"

PROVIDERS_FILE = "providers.yaml"

# Attach / detach.  ``jcoder attach`` and ``jcoder detach`` write a small
# state file next to providers.yaml (not tracked by git).  Detached means
# JCoder sends nothing to any model server: no probe, no request.
ATTACHMENT_FILE = "attachment.json"
DETACHED = "none"
_DETACHED_NAMES = {"none", "detached", "off"}
STATE_ATTACHED = "attached"
STATE_DETACHED = "detached"
ATTACHED_URL_PROFILE = "attached"
DETACHED_MESSAGE = (
    "JCoder is detached from its model server, so nothing was sent. "
    "Attach it with `python main.py attach` (or pass --provider NAME for "
    "this one command)."
)
ANTHROPIC_VERSION = "2023-06-01"

_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "[::1]"}
# Model ids that are never the chat model when a server lists several.
_NON_CHAT_HINTS = ("embed", "rerank", "bge-", "e5-", "whisper", "tts", "clip")

DEFAULT_AUTO_ORDER = ["strata", "llamacpp", "lmstudio", "vllm", "ollama"]
NO_SERVER_MESSAGE = (
    "No model server is running. Start Strata and load a model (or another "
    "server from `python main.py provider list`), then run the command again. "
    "To use the old agent.yaml / models.yaml settings on purpose, pass "
    "--provider legacy."
)

# Built-in profiles.  config/providers.yaml overrides or extends these, so the
# file only needs to state what differs from the defaults.
PRESETS: Dict[str, Dict[str, Any]] = {
    "strata": {
        "kind": KIND_OPENAI,
        "discover": "strata",
        "model": AUTO,
        "api_key_env": "STRATA_API_KEY",
        "think": False,
        "description": "Strata engine (address, key and model auto-discovered)",
    },
    "ollama": {
        "kind": KIND_OLLAMA,
        "base_url": "http://127.0.0.1:11434",
        "model": AUTO,
        "think": False,
        "description": "Ollama native API",
    },
    "llamacpp": {
        "kind": KIND_OPENAI,
        "base_url": "http://127.0.0.1:8080/v1",
        "model": AUTO,
        "description": "llama.cpp llama-server",
    },
    "lmstudio": {
        "kind": KIND_OPENAI,
        "base_url": "http://127.0.0.1:1234/v1",
        "model": AUTO,
        "description": "LM Studio local server",
    },
    "vllm": {
        "kind": KIND_OPENAI,
        "base_url": "http://127.0.0.1:8000/v1",
        "model": AUTO,
        "description": "vLLM OpenAI-compatible server",
    },
    "openrouter": {
        "kind": KIND_OPENAI,
        "base_url": "https://openrouter.ai/api/v1",
        "model": "",
        "api_key_env": "OPENROUTER_API_KEY",
        "description": "OpenRouter (remote)",
    },
    "openai": {
        "kind": KIND_OPENAI,
        "base_url": "https://api.openai.com/v1",
        "model": "",
        "api_key_env": "OPENAI_API_KEY",
        "description": "OpenAI API (remote)",
    },
    "anthropic": {
        "kind": KIND_ANTHROPIC,
        "base_url": "https://api.anthropic.com",
        "model": "claude-fable-5-2",
        "api_key_env": "ANTHROPIC_API_KEY",
        "description": "Anthropic Messages API (remote)",
    },
}


class ProviderError(RuntimeError):
    """A provider could not be resolved or reached."""


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------

class ProviderDetached(ProviderError):
    """The user detached JCoder: callers must stop, not fall back."""

    def __init__(self, message: str = DETACHED_MESSAGE):
        super().__init__(message)


class NoModelServer(ProviderError):
    """``auto`` found nothing running: callers must stop, not fall back.

    Until 2026-12 this case fell back to the legacy agent.yaml values, which
    name an Ollama model.  A user who runs Strata then got an Ollama error
    about a model they never pulled, instead of "Strata is not running".
    """

    def __init__(self, message: str = NO_SERVER_MESSAGE):
        super().__init__(message)


def is_loopback_host(host: str) -> bool:
    """True for names/addresses that never leave this machine."""
    from core.network_gate import is_loopback_host as _impl

    return _impl(host)


# One implementation of the loopback helpers lives in http_factory so the
# runtime, embedder and reranker (which do not go through a Provider) get the
# same localhost -> 127.0.0.1 speed-up.
prefer_ipv4_loopback = fast_local_url


def normalize_base_url(kind: str, url: str) -> str:
    """Canonical base URL for a wire protocol.

    openai     -> ends with the API root (``/v1`` is appended to a bare origin)
    ollama     -> bare origin (a trailing ``/v1`` is removed)
    anthropic  -> bare origin (``/v1`` or ``/v1/messages`` is removed)
    """
    url = prefer_ipv4_loopback((url or "").strip().rstrip("/"))
    if not url:
        return ""
    if kind == KIND_OLLAMA:
        return url[:-3].rstrip("/") if url.endswith("/v1") else url
    if kind == KIND_ANTHROPIC:
        for suffix in ("/v1/messages", "/v1"):
            if url.endswith(suffix):
                return url[: -len(suffix)].rstrip("/")
        return url
    # openai-compatible: a bare origin means the conventional /v1 root
    try:
        path = urlparse(url).path
    except ValueError:
        path = ""
    return url + "/v1" if path in ("", "/") else url


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

@dataclass
class Provider:
    """One resolved (or resolvable) model endpoint."""

    name: str
    kind: str = KIND_OPENAI
    base_url: str = ""
    model: str = AUTO
    api_key: str = field(default="", repr=False)
    api_key_env: str = ""
    context_window: int = 0          # 0 = unknown / use caller default
    think: Optional[bool] = None     # None = leave the server default alone
    extra_body: Dict[str, Any] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    timeout_s: float = 900.0
    discover: str = ""               # "strata" -> fill in from a live instance
    description: str = ""
    source: str = ""                 # where this profile was resolved from

    def __post_init__(self) -> None:
        self.kind = (self.kind or KIND_OPENAI).strip().lower()
        if self.kind not in KINDS:
            raise ProviderError(
                f"Provider {self.name!r}: unknown kind {self.kind!r} "
                f"(expected one of {', '.join(KINDS)})"
            )
        self.base_url = normalize_base_url(self.kind, self.base_url)
        self.model = (self.model or "").strip()

    # -- derived -----------------------------------------------------------

    @property
    def chat_base_url(self) -> str:
        """OpenAI-compatible API root (``.../v1``) for this provider.

        Ollama exposes one next to its native API, which is what the RAG
        runtime and the embedder speak.
        """
        if self.kind == KIND_OLLAMA and self.base_url:
            return self.base_url + "/v1"
        return self.base_url

    @property
    def is_local(self) -> bool:
        return is_loopback_url(self.base_url)

    @property
    def needs_model_discovery(self) -> bool:
        return self.model.lower() in ("", AUTO)

    @property
    def needs_discovery(self) -> bool:
        return bool(self.discover) and not self.base_url

    def auth_headers(self) -> Dict[str, str]:
        """HTTP headers carrying this provider's credentials."""
        headers = dict(self.headers)
        if self.kind == KIND_ANTHROPIC:
            headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
            if self.api_key:
                headers["x-api-key"] = self.api_key
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def describe(self) -> Dict[str, Any]:
        """Human-facing summary with the key masked -- safe to print or log."""
        return {
            "name": self.name,
            "kind": self.kind,
            "base_url": self.base_url or "(discovered at run time)",
            "model": self.model or AUTO,
            "api_key": mask_secret(self.api_key) if self.api_key else (
                f"(unset: ${self.api_key_env})" if self.api_key_env else "(none)"),
            "context_window": self.context_window or "(server default)",
            "think": "server default" if self.think is None else self.think,
            "local": self.is_local,
            "source": self.source,
        }


def mask_secret(value: str) -> str:
    """Show enough of a secret to recognise it, never enough to use it."""
    if not value:
        return ""
    return "****" if len(value) <= 8 else f"{value[:4]}...{value[-2:]}"


# ---------------------------------------------------------------------------
# Profile loading
# ---------------------------------------------------------------------------

def _default_config_dir() -> Path:
    env = os.environ.get("JCODER_CONFIG_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "config"


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ProviderError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ProviderError(f"{path} must contain a mapping at the top level")
    return data


def load_profiles(
    config_dir: Optional[os.PathLike] = None,
) -> Tuple[str, List[str], Dict[str, Dict[str, Any]]]:
    """Read config/providers.yaml merged over the built-in presets.

    Returns ``(active, auto_order, profiles)``.  When the file is absent the
    active profile is ``legacy`` so an existing checkout behaves exactly as
    it did before providers existed.
    """
    cfg_dir = Path(config_dir) if config_dir else _default_config_dir()
    raw = _read_yaml(cfg_dir / PROVIDERS_FILE)

    profiles: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in PRESETS.items()}
    for name, spec in (raw.get("providers") or {}).items():
        if not isinstance(spec, dict):
            raise ProviderError(f"providers.{name} must be a mapping")
        merged = dict(profiles.get(str(name), {}))
        merged.update(spec)
        profiles[str(name)] = merged

    raw_active = raw.get("active") if raw else None
    if raw_active is False:
        # YAML reads a bare `off`, `no` or `false` as a boolean.
        active = DETACHED
    else:
        active = str(raw_active or LEGACY).strip()
    order = raw.get("auto_order") or DEFAULT_AUTO_ORDER
    auto_order = [str(n) for n in order if str(n) in profiles]
    return active, auto_order, profiles


def available_profiles(config_dir: Optional[os.PathLike] = None) -> List[str]:
    """Names accepted by ``--provider`` / ``JCODER_PROVIDER``."""
    _, _, profiles = load_profiles(config_dir)
    return [AUTO, *sorted(profiles), LEGACY]


def _as_bool(value: Any) -> Optional[bool]:
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("", "default", "auto", "none", "null"):
        return None
    return text in ("1", "true", "yes", "on")


def build_provider(name: str, spec: Dict[str, Any], source: str = "") -> Provider:
    """Turn a raw profile mapping into a :class:`Provider` (no network I/O)."""
    key_env = str(spec.get("api_key_env") or "")
    # An inline key is supported for throwaway setups but an env var wins so
    # a secret never has to be written into the repo.
    api_key = os.environ.get(key_env, "") if key_env else ""
    if not api_key:
        api_key = str(spec.get("api_key") or "")
    return Provider(
        name=name,
        kind=str(spec.get("kind") or KIND_OPENAI),
        base_url=str(spec.get("base_url") or spec.get("endpoint") or ""),
        model=str(spec.get("model") if spec.get("model") is not None else AUTO),
        api_key=api_key,
        api_key_env=key_env,
        context_window=int(spec.get("context_window") or 0),
        think=_as_bool(spec.get("think")),
        extra_body=dict(spec.get("extra_body") or {}),
        headers={str(k): str(v) for k, v in (spec.get("headers") or {}).items()},
        timeout_s=float(spec.get("timeout_s") or 900.0),
        discover=str(spec.get("discover") or ""),
        description=str(spec.get("description") or ""),
        source=source or f"{PROVIDERS_FILE}:{name}",
    )


def _apply_env_overrides(provider: Provider) -> Provider:
    """Layer the generic JCODER_* knobs over whichever profile was chosen."""
    changes: Dict[str, Any] = {}
    base = os.environ.get("JCODER_BASE_URL", "").strip()
    if base:
        changes["base_url"] = normalize_base_url(provider.kind, base)
        changes["discover"] = ""
    model = os.environ.get("JCODER_MODEL", "").strip()
    if model:
        changes["model"] = model
    key = os.environ.get("JCODER_API_KEY", "").strip()
    if key:
        changes["api_key"] = key
    ctx = os.environ.get("JCODER_CONTEXT_WINDOW", "").strip()
    if ctx.isdigit():
        changes["context_window"] = int(ctx)
    think = os.environ.get("JCODER_THINK", os.environ.get("JCODER_OLLAMA_THINK", "")).strip()
    if think:
        changes["think"] = _as_bool(think)
    if not changes:
        return provider
    return replace(provider, source=provider.source + " +env", **changes)


# ---------------------------------------------------------------------------
# Attach / detach
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Attachment:
    """What ``jcoder attach`` / ``jcoder detach`` last recorded.

    ``state`` is "" when neither was ever run (providers.yaml decides),
    "attached" or "detached".  An attachment names a profile, or carries the
    address of a server given on the command line.  It never holds a key:
    only the name of the environment variable that does.
    """

    state: str = ""
    provider: str = ""
    base_url: str = ""
    kind: str = ""
    model: str = ""
    api_key_env: str = ""
    since: str = ""

    @property
    def target(self) -> str:
        return self.base_url or self.provider


def attachment_path(config_dir: Optional[os.PathLike] = None) -> Path:
    cfg_dir = Path(config_dir) if config_dir else _default_config_dir()
    return cfg_dir / ATTACHMENT_FILE


def load_attachment(config_dir: Optional[os.PathLike] = None) -> Attachment:
    """Read the saved state.  A missing or damaged file means "never set"."""
    path = attachment_path(config_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Attachment()
    except (OSError, ValueError) as exc:
        log.warning("Ignoring unreadable %s: %s", path, exc)
        return Attachment()
    if not isinstance(raw, dict):
        return Attachment()
    state = str(raw.get("state") or "").strip().lower()
    if state not in (STATE_ATTACHED, STATE_DETACHED):
        return Attachment()
    text = {k: str(raw.get(k) or "").strip()
            for k in ("provider", "base_url", "kind", "model", "api_key_env", "since")}
    if state == STATE_ATTACHED and not (text["provider"] or text["base_url"]):
        return Attachment()
    return Attachment(state=state, **text)


def _save_attachment(attachment: Attachment,
                     config_dir: Optional[os.PathLike] = None) -> Path:
    path = attachment_path(config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {k: v for k, v in vars(attachment).items() if v}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _now_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def attach(
    target: str,
    config_dir: Optional[os.PathLike] = None,
    model: str = "",
    api_key_env: str = "",
    kind: str = "",
) -> Attachment:
    """Record that JCoder should use ``target`` from now on.

    ``target`` is a profile name, ``auto``, or the address of a server
    (``http://127.0.0.1:9000/v1``).  Nothing is contacted here; use
    :func:`probe` to check the server.  A key is never stored: pass the name
    of the environment variable that holds it.
    """
    target = (target or "").strip()
    if not target:
        raise ProviderError("attach needs a profile name or a server address")
    if kind and kind not in KINDS:
        raise ProviderError(f"Unknown protocol {kind!r} (use one of {', '.join(KINDS)})")
    if "://" in target:
        kind = kind or KIND_OPENAI
        attachment = Attachment(
            state=STATE_ATTACHED, provider=ATTACHED_URL_PROFILE,
            base_url=normalize_base_url(kind, target), kind=kind,
            model=model.strip(), api_key_env=api_key_env.strip(), since=_now_stamp())
    else:
        if target.lower() in _DETACHED_NAMES or target.lower() == LEGACY:
            raise ProviderError(
                f"{target!r} is not a model server. Use `python main.py detach` "
                f"to stop using one.")
        names = available_profiles(config_dir)
        if target not in names:
            raise ProviderError(
                f"Unknown provider {target!r}. Available: {', '.join(names)}, "
                f"or give a server address such as http://127.0.0.1:8080/v1")
        if api_key_env or kind:
            raise ProviderError(
                "--api-key-env and --kind apply to a server address; for a "
                f"profile, set them in {PROVIDERS_FILE}")
        attachment = Attachment(state=STATE_ATTACHED, provider=target,
                                model=model.strip(), since=_now_stamp())
    _save_attachment(attachment, config_dir)
    reset_discovery_cache()
    return attachment


def detach(config_dir: Optional[os.PathLike] = None) -> Attachment:
    """Record that JCoder must not use any model server."""
    previous = load_attachment(config_dir)
    attachment = Attachment(
        state=STATE_DETACHED,
        # Remembered so `attach` with no argument can go back to it.
        provider=previous.provider,
        base_url=previous.base_url, kind=previous.kind, model=previous.model,
        api_key_env=previous.api_key_env, since=_now_stamp())
    _save_attachment(attachment, config_dir)
    reset_discovery_cache()
    return attachment


def clear_attachment(config_dir: Optional[os.PathLike] = None) -> bool:
    """Forget attach/detach: providers.yaml decides again.  True if removed."""
    try:
        attachment_path(config_dir).unlink()
    except FileNotFoundError:
        return False
    reset_discovery_cache()
    return True


def is_detached(config_dir: Optional[os.PathLike] = None) -> bool:
    """True when the saved state says "detached".  No network, one small read.

    Long-running work (an agent run, a batch) calls this between model calls
    so `jcoder detach` in another window stops it at the next step.
    """
    return load_attachment(config_dir).state == STATE_DETACHED


def attachment_summary(config_dir: Optional[os.PathLike] = None) -> Dict[str, str]:
    """What decides the model server right now, without contacting anything."""
    env_name = os.environ.get("JCODER_PROVIDER", "").strip()
    env_url = os.environ.get("JCODER_BASE_URL", "").strip()
    attachment = load_attachment(config_dir)
    try:
        active, _order, _profiles = load_profiles(config_dir)
    except ProviderError:
        active = LEGACY
    if env_name:
        state = STATE_DETACHED if env_name.lower() in _DETACHED_NAMES else STATE_ATTACHED
        return {"state": state, "target": env_name, "decided_by": "$JCODER_PROVIDER",
                "since": ""}
    if env_url:
        return {"state": STATE_ATTACHED, "target": env_url,
                "decided_by": "$JCODER_BASE_URL", "since": ""}
    if attachment.state:
        return {"state": attachment.state, "target": attachment.target,
                "decided_by": ATTACHMENT_FILE, "since": attachment.since}
    state = STATE_DETACHED if active.lower() in _DETACHED_NAMES else STATE_ATTACHED
    return {"state": state, "target": active, "decided_by": PROVIDERS_FILE, "since": ""}


def select_provider(
    name: Optional[str] = None,
    config_dir: Optional[os.PathLike] = None,
) -> Optional[Provider]:
    """Choose the active profile.  No network I/O, no discovery.

    Returns ``None`` for ``legacy`` (caller keeps its old config values) and
    a placeholder provider named ``auto`` when detection is requested; pass
    the result to :func:`materialize` to make it concrete.
    """
    active, _order, profiles = load_profiles(config_dir)
    chosen = (name or os.environ.get("JCODER_PROVIDER") or "").strip()

    if not chosen and os.environ.get("JCODER_BASE_URL", "").strip():
        kind = os.environ.get("JCODER_PROVIDER_KIND", KIND_OPENAI)
        return _apply_env_overrides(Provider(
            name=ENV_PROFILE, kind=kind, model=AUTO,
            source="environment (JCODER_BASE_URL)",
        ))

    # An explicit name (flag or $JCODER_PROVIDER) is a one-off choice and
    # wins over the saved attach/detach state.
    attached_model = ""
    origin = ""
    if not chosen:
        attachment = load_attachment(config_dir)
        if attachment.state == STATE_DETACHED:
            raise ProviderDetached()
        if attachment.state == STATE_ATTACHED:
            origin = f"attached ({ATTACHMENT_FILE})"
            attached_model = attachment.model
            if attachment.base_url:
                key_env = attachment.api_key_env
                return _apply_env_overrides(Provider(
                    name=attachment.provider or ATTACHED_URL_PROFILE,
                    kind=attachment.kind or KIND_OPENAI,
                    base_url=attachment.base_url,
                    model=attachment.model or AUTO,
                    api_key=os.environ.get(key_env, "") if key_env else "",
                    api_key_env=key_env,
                    source=origin,
                ))
            chosen = attachment.provider
            if chosen.lower() != AUTO and chosen not in profiles:
                raise ProviderError(
                    f"JCoder is attached to {chosen!r}, which is no longer a "
                    f"profile in {PROVIDERS_FILE}. Run `python main.py attach` "
                    f"again or `python main.py detach`."
                )

    chosen = chosen or active or LEGACY
    if chosen.lower() in _DETACHED_NAMES:
        raise ProviderDetached()
    if chosen.lower() == LEGACY:
        return None
    if chosen.lower() == AUTO:
        return Provider(name=AUTO, source="auto-detect")
    if chosen not in profiles:
        raise ProviderError(
            f"Unknown provider {chosen!r}. Available: "
            f"{', '.join(available_profiles(config_dir))}"
        )
    provider = build_provider(chosen, profiles[chosen])
    if attached_model:
        provider = replace(provider, model=attached_model)
    if origin:
        provider = replace(provider, source=origin)
    return _apply_env_overrides(provider)


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------

def _tcp_open(host: str, port: int, timeout: float = 0.35) -> bool:
    """Cheap liveness check.  A closed loopback port on Windows otherwise
    costs a two second connect timeout per probe."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _url_reachable(url: str, timeout: float = 0.35) -> bool:
    try:
        parts = urlparse(url)
    except ValueError:
        return False
    host = parts.hostname
    if not host:
        return False
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return _tcp_open(host, port, timeout)


def _http_get_json(url: str, headers: Dict[str, str], timeout: float,
                   local: bool) -> Tuple[int, Any]:
    """GET returning ``(status, json-or-None)``.  Never raises on HTTP status."""
    from core.http_factory import make_client

    # trust_env=False for loopback: a system HTTP(S)_PROXY must not capture
    # requests that are meant for a server on this machine.
    with make_client(timeout_s=timeout, connect_timeout_s=min(timeout, 2.0),
                     retries=0, trust_env=not local, headers=headers,
                     for_url=url) as client:
        resp = client.get(url)
        try:
            body = resp.json()
        except ValueError:
            body = None
        return resp.status_code, body


@dataclass
class ModelInfo:
    """One entry of a server's model list."""
    id: str
    context_window: int = 0     # 0 = the server did not say
    loaded: bool = True
    alias_of: str = ""


def _context_of(entry: Dict[str, Any]) -> int:
    """Context size from whichever field this server uses to report it.

    Strata sends ``context_length``/``max_model_len``/``meta.n_ctx``, vLLM
    ``max_model_len``, llama.cpp ``meta.n_ctx_train``, OpenRouter
    ``context_length``.
    """
    meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
    limit = entry.get("limit") if isinstance(entry.get("limit"), dict) else {}
    for value in (entry.get("context_length"), entry.get("max_context_length"),
                  entry.get("max_model_len"), entry.get("context_window"),
                  limit.get("context"), meta.get("n_ctx"), meta.get("n_ctx_train")):
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 0


def list_model_info(provider: Provider, timeout: float = 5.0) -> List[ModelInfo]:
    """Ask the server which models it is serving, with their context sizes."""
    if not provider.base_url:
        raise ProviderError(f"Provider {provider.name!r} has no base_url")
    if provider.kind == KIND_OLLAMA:
        url = provider.base_url + "/api/tags"
    elif provider.kind == KIND_ANTHROPIC:
        url = provider.base_url + "/v1/models"
    else:
        url = provider.base_url + "/models"

    try:
        status, body = _http_get_json(url, provider.auth_headers(), timeout,
                                      provider.is_local)
    except Exception as exc:  # connection refused, timeout, TLS...
        raise ProviderError(
            f"{provider.name}: cannot reach {url} ({type(exc).__name__}: {exc})"
        ) from exc

    if status in (401, 403):
        hint = f" (set ${provider.api_key_env})" if provider.api_key_env else ""
        raise ProviderError(f"{provider.name}: {url} rejected the API key{hint}")
    if status >= 400:
        raise ProviderError(f"{provider.name}: {url} returned HTTP {status}")

    infos: List[ModelInfo] = []
    if provider.kind == KIND_OLLAMA:
        for m in (body or {}).get("models") or []:
            if isinstance(m, dict) and (m.get("name") or m.get("model")):
                infos.append(ModelInfo(id=m.get("name") or m.get("model")))
        return infos

    items = body.get("data") if isinstance(body, dict) else body
    for m in items or []:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        state = m.get("status")
        state = state.get("value") if isinstance(state, dict) else state
        infos.append(ModelInfo(
            id=str(m["id"]),
            context_window=_context_of(m),
            loaded=str(state or "loaded").lower() not in ("unloaded", "error"),
            alias_of=str(m.get("alias_of") or ""),
        ))
    return infos


def list_models(provider: Provider, timeout: float = 5.0) -> List[str]:
    """Ids of the models the server is serving."""
    return [m.id for m in list_model_info(provider, timeout=timeout)]


def pick_model(models: List[str], preferred: str = "") -> str:
    """Choose the chat model from a server's model list."""
    if not models:
        return ""
    if preferred and preferred in models:
        return preferred
    for name in models:
        low = name.lower()
        if not any(hint in low for hint in _NON_CHAT_HINTS):
            return name
    return models[0]


def has_chat_model(models: List[str]) -> bool:
    """True when at least one listed model is not an embedding/reranker model."""
    return any(
        not any(hint in name.lower() for hint in _NON_CHAT_HINTS) for name in models
    )


def _with_server_facts(provider: Provider, infos: List[ModelInfo]) -> Provider:
    """Fill in model id and context window from the server's own listing."""
    # Aliases duplicate a real entry; unloaded models cannot answer.
    usable = ([m for m in infos if m.loaded and not m.alias_of]
              or [m for m in infos if m.loaded] or infos)
    model = provider.model
    if provider.needs_model_discovery:
        model = pick_model([m.id for m in usable])
        if not model:
            raise ProviderError(
                f"{provider.name}: {provider.base_url} is up but serves no models")
    context = provider.context_window
    if not context:
        context = next((m.context_window for m in infos if m.id == model), 0)
    if model == provider.model and context == provider.context_window:
        return provider
    return replace(provider, model=model, context_window=context)


def ensure_model(provider: Provider, timeout: float = 5.0) -> Provider:
    """Resolve ``model: auto`` (and an unknown context size) from the server."""
    if not provider.needs_model_discovery and provider.context_window:
        return provider
    try:
        infos = list_model_info(provider, timeout=timeout)
    except ProviderError:
        if provider.needs_model_discovery:
            raise
        return provider  # the model is named; context size is a nicety
    return _with_server_facts(provider, infos)


# ---------------------------------------------------------------------------
# Strata discovery
# ---------------------------------------------------------------------------

@dataclass
class StrataInstance:
    """A running Strata server found on this machine."""
    base_url: str
    model: str = AUTO
    api_key: str = field(default="", repr=False)
    context_window: int = 0
    auth_ok: bool = True
    source: str = ""


_strata_cache_lock = threading.Lock()
_strata_cache: Tuple[float, Optional[StrataInstance]] = (0.0, None)
_STRATA_CACHE_TTL_S = 20.0


def _strata_runtime_dirs() -> List[Path]:
    """Folders where the Strata app publishes ``*.ready.json`` files."""
    dirs: List[Path] = []
    env = os.environ.get("STRATA_RUNTIME_DIR")
    if env:
        dirs.append(Path(env))
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Strata" / "runtime")
    else:
        xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        dirs.append(Path(xdg) / "strata" / "runtime")
        dirs.append(Path.home() / "Library" / "Application Support" / "Strata" / "runtime")
    return [d for d in dirs if d.is_dir()]


def _strata_instance_dirs() -> List[Path]:
    """Folders holding Strata's per-instance run configs (port, key, args)."""
    dirs: List[Path] = []
    env = os.environ.get("STRATA_DATA_DIR")
    if env:
        dirs.append(Path(env) / "native-instances")
    dirs.append(Path.home() / ".strata" / "data" / "native-instances")
    return [d for d in dirs if d.is_dir()]


def _load_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _strata_instance_configs(port: int) -> List[dict]:
    """Instance configs bound to ``port``, most recently written first."""
    found: List[Tuple[float, dict]] = []
    for folder in _strata_instance_dirs():
        for path in folder.glob("*.json"):
            data = _load_json(path)
            if not data or int(data.get("port") or 0) != port:
                continue
            try:
                found.append((path.stat().st_mtime, data))
            except OSError:
                continue
    return [d for _, d in sorted(found, key=lambda item: item[0], reverse=True)]


def _arg_value(args: Any, flag: str) -> str:
    """Value following ``flag`` in a Strata argv list, or ''."""
    if not isinstance(args, list):
        return ""
    for i, item in enumerate(args[:-1]):
        if item == flag:
            return str(args[i + 1])
    return ""


def _probe_strata_key(base_url: str, keys: List[str], timeout: float) -> Tuple[str, bool]:
    """Find the key the live server accepts.  Returns ``(key, accepted)``.

    Several saved instance configs can name the same port with different
    keys; only the one the running server was started with works, so each
    candidate is checked against the server instead of trusting file order.
    """
    seen = set()
    for key in [*keys, ""]:
        if key in seen:
            continue
        seen.add(key)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            status, _ = _http_get_json(base_url + "/models", headers, timeout, True)
        except Exception:
            return "", False
        if status == 200:
            return key, True
        if status not in (401, 403):
            return "", False
    return "", False


def discover_strata(timeout: float = 2.0, use_cache: bool = True) -> Optional[StrataInstance]:
    """Locate a running Strata server without hardcoding its port or key.

    Order: ``STRATA_URL`` (explicit), then the ``*.ready.json`` files the
    Strata app writes when a model finishes loading.  A ready file left
    behind by a killed process is ignored because the port is checked.
    """
    global _strata_cache
    explicit = (os.environ.get("STRATA_URL") or os.environ.get("STRATA_BASE_URL") or "").strip()
    if explicit:
        return StrataInstance(
            base_url=normalize_base_url(KIND_OPENAI, explicit),
            model=os.environ.get("STRATA_MODEL", AUTO),
            api_key=os.environ.get("STRATA_API_KEY", ""),
            source="environment (STRATA_URL)",
        )

    now = time.monotonic()
    if use_cache:
        with _strata_cache_lock:
            stamp, cached = _strata_cache
            if cached is not None and now - stamp < _STRATA_CACHE_TTL_S:
                return cached

    ready_files: List[Tuple[float, Path]] = []
    for folder in _strata_runtime_dirs():
        for path in folder.glob("*.ready.json"):
            try:
                ready_files.append((path.stat().st_mtime, path))
            except OSError:
                continue

    result: Optional[StrataInstance] = None
    for _, path in sorted(ready_files, key=lambda item: item[0], reverse=True):
        ready = _load_json(path)
        if not ready or ready.get("api_state") not in (None, "ready"):
            continue
        host = str(ready.get("bound_host") or "127.0.0.1")
        if host in ("0.0.0.0", "::", "[::]"):     # bound to every interface
            host = "127.0.0.1"
        port = int(ready.get("bound_port") or 0)
        api_url = str(ready.get("api_url") or (f"http://{host}:{port}" if port else ""))
        # A ready file is a hint left on disk, not a trusted setting: the
        # saved keys are only ever offered to a server on this machine.
        if api_url and not is_loopback_url(api_url):
            log.warning("Ignoring Strata ready file that points off this "
                        "machine: %s", api_url)
            continue
        if not api_url or not _url_reachable(api_url):
            continue  # stale ready file
        base_url = normalize_base_url(KIND_OPENAI, api_url)
        port = port or (urlparse(api_url).port or 0)

        configs = _strata_instance_configs(port)
        candidates = [os.environ.get("STRATA_API_KEY", "")]
        candidates += [str(c.get("api_key") or "") for c in configs]
        key, accepted = _probe_strata_key(base_url, [k for k in candidates if k], timeout)

        context = 0
        for cfg in configs:
            value = _arg_value(cfg.get("args"), "--max-context")
            if value.isdigit():
                context = int(value)
                break
        result = StrataInstance(
            base_url=base_url,
            model=str(ready.get("model_id") or AUTO),
            api_key=key,
            context_window=context,
            auth_ok=accepted,
            source=f"Strata ready file ({path.name})",
        )
        break

    with _strata_cache_lock:
        _strata_cache = (now, result)
    return result


def reset_discovery_cache() -> None:
    """Forget cached discovery results (tests, and after a server restart)."""
    global _strata_cache
    with _strata_cache_lock:
        _strata_cache = (0.0, None)


# ---------------------------------------------------------------------------
# Materialisation and auto-detect
# ---------------------------------------------------------------------------

def _materialize_strata(provider: Provider) -> Provider:
    inst = discover_strata()
    if inst is None:
        raise ProviderError(
            "No running Strata server found. Start a model in Strata, or set "
            "STRATA_URL (and STRATA_API_KEY) to point at one."
        )
    if not inst.auth_ok and not provider.api_key:
        raise ProviderError(
            f"Strata is running at {inst.base_url} but no saved API key was "
            f"accepted. Set STRATA_API_KEY to the key shown in the Strata app."
        )
    return replace(
        provider,
        base_url=inst.base_url,
        model=inst.model if provider.needs_model_discovery else provider.model,
        api_key=provider.api_key or inst.api_key,
        context_window=provider.context_window or inst.context_window,
        source=f"{provider.source} via {inst.source}",
    )


def auto_detect(config_dir: Optional[os.PathLike] = None) -> Optional[Provider]:
    """First profile in ``auto_order`` whose server is up with a chat model."""
    _active, order, profiles = load_profiles(config_dir)
    for name in order:
        try:
            candidate = _apply_env_overrides(build_provider(name, profiles[name]))
            if candidate.discover == "strata" and not candidate.base_url:
                candidate = _materialize_strata(candidate)
            elif not candidate.base_url or not _url_reachable(candidate.base_url):
                continue
            infos = list_model_info(candidate, timeout=2.0)
            # pick_model() falls back to the first entry so a server the user
            # *named* still works; auto-detect must not settle on a server
            # that only serves an embedding model (Ollama with just
            # nomic-embed-text pulled) and then send it chat requests.
            if not has_chat_model([m.id for m in infos if m.loaded] or
                                  [m.id for m in infos]):
                continue
            candidate = _with_server_facts(candidate, infos)
            log.info("Provider auto-detect: using %s (%s, model=%s)",
                     name, candidate.base_url, candidate.model)
            return replace(candidate, source=f"auto-detect -> {candidate.source}")
        except ProviderError as exc:
            log.debug("Provider auto-detect: %s skipped: %s", name, exc)
    return None


def materialize(
    provider: Optional[Provider],
    config_dir: Optional[os.PathLike] = None,
    resolve_model: bool = False,
) -> Optional[Provider]:
    """Make a selected provider concrete (discovery, auto-detect, model id).

    Returns ``None`` only when ``provider`` is ``None`` (``legacy`` was
    chosen).  ``auto`` finding no server raises :class:`NoModelServer`.
    """
    if provider is None:
        return None
    if provider.name == AUTO and not provider.base_url:
        provider = auto_detect(config_dir)
        if provider is None:
            raise NoModelServer()
    elif provider.discover == "strata" and not provider.base_url:
        provider = _materialize_strata(provider)
    if resolve_model:
        provider = ensure_model(provider)
    return provider


def resolve_provider(
    name: Optional[str] = None,
    config_dir: Optional[os.PathLike] = None,
    resolve_model: bool = False,
) -> Optional[Provider]:
    """select + materialize.  ``None`` means "use the legacy configuration"."""
    return materialize(select_provider(name, config_dir), config_dir,
                       resolve_model=resolve_model)


# ---------------------------------------------------------------------------
# Health check (doctor, GUI "Test connection")
# ---------------------------------------------------------------------------

@dataclass
class ProbeResult:
    ok: bool
    provider: Optional[Provider] = None
    models: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""
    detached: bool = False

    @property
    def summary(self) -> str:
        if self.detached:
            return "detached (no model server in use)"
        if not self.ok:
            return self.error or "unreachable"
        p = self.provider
        shown = ", ".join(self.models[:4]) + (" ..." if len(self.models) > 4 else "")
        return (f"{p.kind} @ {p.base_url}  model={p.model}  "
                f"{self.latency_ms:.0f} ms  serving: {shown or '(none listed)'}")


def probe(name: Optional[str] = None,
          config_dir: Optional[os.PathLike] = None,
          timeout: float = 5.0) -> ProbeResult:
    """Resolve a provider and confirm its server answers.  Never raises."""
    t0 = time.perf_counter()
    try:
        provider = resolve_provider(name, config_dir)
        if provider is None:
            return ProbeResult(ok=False, error=(
                "legacy configuration in use (agent.yaml / models.yaml); "
                "no provider to test"))
        infos = list_model_info(provider, timeout=timeout)
        models = [m.id for m in infos]
        if infos:
            provider = _with_server_facts(provider, infos)
        return ProbeResult(ok=True, provider=provider, models=models,
                           latency_ms=(time.perf_counter() - t0) * 1000)
    except ProviderDetached as exc:
        return ProbeResult(ok=False, error=str(exc), detached=True)
    except ProviderError as exc:
        return ProbeResult(ok=False, error=str(exc),
                           latency_ms=(time.perf_counter() - t0) * 1000)
    except Exception as exc:  # never let a health check crash its caller
        return ProbeResult(ok=False, error=f"{type(exc).__name__}: {exc}",
                           latency_ms=(time.perf_counter() - t0) * 1000)


def attach_checked(
    target: str,
    config_dir: Optional[os.PathLike] = None,
    model: str = "",
    api_key_env: str = "",
    kind: str = "",
    timeout: float = 5.0,
) -> ProbeResult:
    """:func:`attach`, then read the server's model list to confirm it.

    When the server does not answer, the previous state is put back, so a
    failed attach never leaves JCoder pointing at a dead address.  Only the
    model list is read; nothing is generated.  Raises ProviderError for a
    target that makes no sense; returns the probe result otherwise.
    """
    previous = load_attachment(config_dir)
    attach(target, config_dir, model=model, api_key_env=api_key_env, kind=kind)
    result = probe(None, config_dir, timeout=timeout)
    if not result.ok:
        if previous.state:
            _save_attachment(previous, config_dir)
        else:
            clear_attachment(config_dir)
        reset_discovery_cache()
    return result


def set_active(name: str, config_dir: Optional[os.PathLike] = None) -> Path:
    """Persist ``active: NAME`` in providers.yaml, keeping its comments."""
    cfg_dir = Path(config_dir) if config_dir else _default_config_dir()
    if name not in available_profiles(cfg_dir):
        raise ProviderError(
            f"Unknown provider {name!r}. Available: "
            f"{', '.join(available_profiles(cfg_dir))}"
        )
    path = cfg_dir / PROVIDERS_FILE
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    line = f"active: {name}"
    if re.search(r"(?m)^active\s*:.*$", text):
        text = re.sub(r"(?m)^active\s*:.*$", line, text, count=1)
    else:
        text = line + "\n" + text
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path
