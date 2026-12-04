"""
Agent Configuration Loader
---------------------------
Reads agent.yaml and memory.yaml, merges into a typed AgentConfig,
then provides a one-call factory to build the complete agent stack.

Entry points:
  load_agent_config() -- parse YAML into AgentConfig dataclass
  build_agent_from_config() -- create Agent + all subsystems
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from agent.config_yaml_helpers import (
    _discover_fts5_indexes,
    _find_config_dir,
    _load_fts5_index,
    _load_yaml,
    _resolve_backend_defaults,
    default_api_key_env,
)
from core.paths import resolve_data_path

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """Typed agent configuration -- merged from agent.yaml + memory.yaml."""

    # Core
    backend: str = "openai"
    model: str = ""
    endpoint: str = ""
    api_key_env: str = ""  # env var name for API key
    max_iterations: int = 50
    max_tokens_budget: int = 500_000
    working_dir: str = "."
    mode: str = "agent"
    temperature: float = 0.1
    top_k: int = 10
    ollama_think: bool = False

    # Filled from the active provider (core.providers); empty for legacy
    # agent.yaml configuration.  The key never appears in repr()/logs, and it
    # is only ever sent to the endpoint it was resolved for (key_endpoint).
    provider: str = ""
    api_key: str = field(default="", repr=False)
    key_endpoint: str = field(default="", repr=False)
    context_window: int = 0
    think: Optional[bool] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict, repr=False)
    config_dir: str = ""

    # Memory
    memory_enabled: bool = True
    memory_index_name: str = "agent_memory"
    memory_index_dir: str = "data/indexes"
    memory_knowledge_dir: str = "data/agent_knowledge"
    auto_ingest: bool = True
    dedup_threshold: float = 0.95

    # Persistence
    goals_path: str = "data/agent_goals.json"
    session_enabled: bool = True
    session_dir: str = "data/agent_sessions"

    # Logging
    logging_enabled: bool = True
    log_dir: str = "logs/agent"

    # Embedder (optional -- enables dense vector search alongside FTS5)
    embedder_enabled: bool = False
    embedder_endpoint: str = "http://localhost:11434/v1"
    embedder_model: str = "nomic-embed-text"
    embedder_code_model: str = ""
    embedder_text_model: str = ""
    embedder_dimension: int = 768
    embedder_timeout: int = 120

    # Federated search
    federated_enabled: bool = True
    federated_rrf_k: int = 60
    federated_index_weights: Dict[str, float] = field(default_factory=dict)
    # {"indexes": [...] or "*", "half_life_days", "strength", "floor"}; empty = off
    federated_recency: Dict[str, Any] = field(default_factory=dict)
    federated_data_dir: str = ""  # directory containing FTS5 .fts5.db files

    # Safety
    allowed_dirs: List[str] = field(default_factory=list)
    max_command_timeout_s: int = 120
    # The whole agent.safety block, for agent.tool_policy.ToolPolicy.
    safety: Dict[str, Any] = field(default_factory=dict)
    # The whole agent.skills block, for agent.skills.SkillSettings.
    skills: Dict[str, Any] = field(default_factory=dict)


def apply_provider(config: AgentConfig, name: Optional[str] = None,
                   config_dir: Optional[str] = None) -> Optional[Any]:
    """Point the agent at a provider from config/providers.yaml.

    ``name`` None uses $JCODER_PROVIDER, then the file's ``active`` entry.
    Returns the resolved provider, or None when the legacy agent.yaml values
    stay in force (``legacy`` was chosen).  Anything else that stops a
    provider from being applied raises ``core.providers.ProviderError``
    (detached, ``auto`` finding no running server, an unreachable or unknown
    provider, a broken providers.yaml): the agent.yaml endpoint is never a
    silent stand-in for a server that is not there.
    """
    from core.providers import ProviderError, resolve_provider

    try:
        provider = resolve_provider(name, config_dir or config.config_dir or None)
    except ProviderError:
        # Detached, nothing running, Strata unreachable, a broken
        # providers.yaml: all are reported.  agent.yaml names an Ollama
        # model and used to be the silent stand-in for every one of them.
        raise
    if provider is None:
        return None

    config.provider = provider.name
    config.backend = provider.kind
    config.model = provider.model or "auto"
    config.endpoint = provider.base_url
    config.api_key = provider.api_key
    config.api_key_env = provider.api_key_env
    config.key_endpoint = provider.base_url
    config.context_window = provider.context_window
    config.think = provider.think
    if provider.think is not None:
        config.ollama_think = bool(provider.think)
    config.extra_body = dict(provider.extra_body)
    config.headers = dict(provider.headers)
    log.info("Agent provider: %s", provider.describe())
    return provider


def resolve_api_key(config: AgentConfig) -> str:
    """The API key to send to ``config.endpoint`` (may be empty).

    A key discovered for one server (for example Strata's) is bound to that
    server's address.  If the endpoint was changed afterwards -- a CLI
    ``--endpoint`` override -- that key is not sent to the new address; the
    environment variable belonging to the new endpoint is consulted instead.
    """
    same_endpoint = (
        (config.endpoint or "").rstrip("/") == (config.key_endpoint or "").rstrip("/")
    )
    if config.api_key and same_endpoint:
        return config.api_key
    env_name = config.api_key_env if same_endpoint or not config.key_endpoint else ""
    env_name = env_name or default_api_key_env(config.backend, config.endpoint)
    return os.environ.get(env_name, "") if env_name else ""


def _guard_endpoint(config: AgentConfig) -> None:
    """Apply the network policy (config/default.yaml) to the agent's LLM.

    The RAG runtime always went through the NetworkGate; the agent backend
    did not, so ``network.mode: localhost`` did not actually keep agent
    traffic on this machine.  Loopback endpoints are always allowed.
    """
    from core.http_factory import is_loopback_url

    url = config.endpoint
    if not url and config.backend == "anthropic":
        from agent.llm_backend import DEFAULT_ANTHROPIC_BASE_URL as url  # noqa: N811
    if not url or is_loopback_url(url):
        return
    try:
        from core.config import load_config
        from core.network_gate import NetworkGate
        net = load_config(config.config_dir or None, resolve_provider=False).network
        gate = NetworkGate(mode=net.mode, allowlist=net.allowlist)
    except Exception as exc:  # unreadable policy must not hide the real error
        log.warning("Network policy could not be read (%s); not enforced", exc)
        return
    gate.guard(url)


def override_backend(config: AgentConfig, backend: str = "", model: str = "",
                     endpoint: str = "") -> AgentConfig:
    """Apply an explicit backend / model / endpoint choice to a loaded config.

    Used for the JCODER_AGENT_* environment variables and the CLI flags.
    Changing the backend or the endpoint means a *different server*, so
    everything that described the old one is reset: the model name and
    endpoint fall back to the new backend's defaults from agent.yaml, and
    the provider's key, context size and thinking switch are dropped.
    Previously ``--backend anthropic`` kept the Ollama model name and
    endpoint and could only fail.
    """
    if backend and backend != config.backend:
        raw = dict(_load_yaml(
            _find_config_dir(config.config_dir or None) / "agent.yaml"
        ).get("agent", {}))
        raw.update(backend=backend, model="", endpoint="")
        (config.backend, config.model,
         config.endpoint, config.api_key_env) = _resolve_backend_defaults(raw)
        if backend == "anthropic" and config.model.startswith("anthropic/"):
            # agent.yaml's api_model may be written OpenRouter-style.
            config.model = config.model.split("/", 1)[1]
        _forget_server_facts(config)
    if endpoint and endpoint.rstrip("/") != (config.endpoint or "").rstrip("/"):
        config.endpoint = endpoint
        config.api_key_env = default_api_key_env(config.backend, endpoint)
        _forget_server_facts(config)
    if model:
        config.model = model
    return config


def _forget_server_facts(config: AgentConfig) -> None:
    config.provider = ""
    config.api_key = ""
    config.key_endpoint = ""
    config.context_window = 0
    config.think = None
    config.extra_body = {}
    config.headers = {}


def load_agent_config(config_dir: Optional[str] = None,
                      resolve_provider: bool = True,
                      provider: Optional[str] = None) -> AgentConfig:
    """Load agent configuration from YAML files.

    Reads config/agent.yaml and config/memory.yaml, merges into a
    single AgentConfig, then applies the active provider from
    config/providers.yaml (see :func:`apply_provider`).

    Environment variables override everything:
      JCODER_PROVIDER, JCODER_BASE_URL, JCODER_MODEL, JCODER_API_KEY
      JCODER_AGENT_BACKEND, JCODER_AGENT_MODEL, JCODER_AGENT_ENDPOINT

    ``resolve_provider=False`` skips provider resolution (which may probe
    local ports) for callers that only need paths and limits.  ``provider``
    names one explicitly (CLI ``--provider``) and fails loudly if it cannot
    be resolved.
    """
    d = _find_config_dir(config_dir)

    agent_raw = _load_yaml(d / "agent.yaml").get("agent", {})
    memory_raw = _load_yaml(d / "memory.yaml").get("memory", {})

    backend, model, endpoint, api_key_env = _resolve_backend_defaults(agent_raw)
    safety = agent_raw.get("safety", {})

    # Federated search (from memory.yaml)
    mem_yaml = _load_yaml(d / "memory.yaml")
    fed_raw = mem_yaml.get("federated_search", {})
    fed_indexes = fed_raw.get("indexes", {})
    fed_weights = {
        name: float(idx_cfg.get("weight", 1.0))
        for name, idx_cfg in fed_indexes.items()
    } if isinstance(fed_indexes, dict) else {}

    # Embedder (from memory.yaml -- collocated with memory/federated settings)
    emb_raw = mem_yaml.get("embedder", {})

    cfg = AgentConfig(
        backend=backend,
        model=model,
        endpoint=endpoint,
        api_key_env=api_key_env,
        max_iterations=agent_raw.get("max_iterations", 50),
        max_tokens_budget=agent_raw.get("max_tokens_budget", 500_000),
        working_dir=agent_raw.get("working_dir", "."),
        mode="agent",
        ollama_think=bool(agent_raw.get("ollama_think", False)),
        # Memory (from memory.yaml)
        memory_enabled=True,
        memory_index_name=memory_raw.get("index_name", "agent_memory"),
        memory_index_dir=memory_raw.get("index_dir", "data/indexes"),
        memory_knowledge_dir=memory_raw.get("knowledge_dir", "data/agent_knowledge"),
        auto_ingest=memory_raw.get("auto_ingest", True),
        dedup_threshold=memory_raw.get("dedup_threshold", 0.95),
        # Embedder (from memory.yaml)
        embedder_enabled=emb_raw.get("enabled", False),
        embedder_endpoint=emb_raw.get("endpoint", "http://localhost:11434/v1"),
        embedder_model=emb_raw.get("model", "nomic-embed-text"),
        embedder_code_model=emb_raw.get("code_model", ""),
        embedder_text_model=emb_raw.get("text_model", ""),
        embedder_dimension=emb_raw.get("dimension", 768),
        embedder_timeout=emb_raw.get("timeout", 120),
        # Federated search (from memory.yaml)
        federated_enabled=bool(fed_raw),
        federated_rrf_k=fed_raw.get("rrf_k", 60),
        federated_index_weights=fed_weights,
        federated_recency=dict(fed_raw.get("recency") or {}),
        federated_data_dir=fed_raw.get("data_dir", ""),
        # Persistence (from agent.yaml)
        goals_path=agent_raw.get("goals_path", "data/agent_goals.json"),
        session_dir=agent_raw.get("session_dir", "data/agent_sessions"),
        # Safety (from agent.yaml)
        allowed_dirs=safety.get("allowed_dirs", []),
        max_command_timeout_s=safety.get("max_command_timeout_s", 120),
        safety=dict(safety or {}),
        skills=dict(agent_raw.get("skills") or {}),
        config_dir=str(d),
    )

    if provider:
        apply_provider(cfg, provider, config_dir=str(d))
    elif resolve_provider:
        apply_provider(cfg, config_dir=str(d))

    # Environment variable overrides (deployment flexibility)
    override_backend(
        cfg,
        backend=os.environ.get("JCODER_AGENT_BACKEND", ""),
        model=os.environ.get("JCODER_AGENT_MODEL", ""),
        endpoint=os.environ.get("JCODER_AGENT_ENDPOINT", ""),
    )
    env_think = os.environ.get("JCODER_OLLAMA_THINK")
    if env_think:
        cfg.ollama_think = env_think.strip().lower() in {"1", "true", "yes", "on"}

    return cfg


# ---------------------------------------------------------------------------
# Profile loader
# ---------------------------------------------------------------------------

def load_profiles(config_dir: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Load query profiles from config/profiles.yaml.

    Returns a dict of {profile_name: {mode, temperature, max_iterations, top_k, description}}.
    Returns empty dict if the file is missing.
    """
    d = _find_config_dir(config_dir)
    raw = _load_yaml(d / "profiles.yaml")
    return raw.get("profiles", {})


def apply_profile(config: AgentConfig, profile_name: str,
                  config_dir: Optional[str] = None) -> AgentConfig:
    """Apply a named profile's settings to an AgentConfig.

    Overwrites mode, temperature, max_iterations, and top_k.
    Returns the modified config (same object, mutated in place).
    Raises KeyError if the profile name is not found.
    """
    profiles = load_profiles(config_dir)
    if profile_name not in profiles:
        available = ", ".join(sorted(profiles.keys())) or "(none)"
        raise KeyError(
            f"Unknown profile {profile_name!r}. Available: {available}"
        )
    p = profiles[profile_name]
    config.mode = p.get("mode", config.mode)
    config.temperature = float(p.get("temperature", config.temperature))
    config.max_iterations = int(p.get("max_iterations", config.max_iterations))
    config.top_k = int(p.get("top_k", config.top_k))
    return config


# ---------------------------------------------------------------------------
# One-call factory
# ---------------------------------------------------------------------------

def _with_skills(system_prompt: str, skills: Any, context_window: int,
                 mode: str) -> str:
    """The system prompt plus the list of skills (agent mode only)."""
    if mode != "agent" or not skills:
        return system_prompt
    section = skills.prompt_section(context_window)
    return f"{system_prompt.rstrip()}\n\n{section}\n" if section else system_prompt


def build_agent_from_config(
    config: Optional[AgentConfig] = None,
    backend: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build the complete agent stack from config.

    Returns a dict with all wired components::

        {
            "agent": Agent,
            "backend": LLMBackend,
            "tools": ToolRegistry,
            "memory": AgentMemory or None,
            "session_store": SessionStore or None,
            "logger": AgentLogger or None,
            "prompt_builder": PromptBuilder,
            "config": AgentConfig,
        }

    Graceful degradation: if memory, session, or logging fail to
    initialise, they are set to None with a warning instead of
    crashing the whole stack.

    An explicit backend is used as-is without constructing the configured
    model transport or resolving its unused credentials. Other optional
    subsystems still follow config; this does not disable embedding/memory.
    """
    if config is None:
        config = load_agent_config()

    # -- LLM backend -------------------------------------------------------
    if backend is None:
        # Only resolve credentials/policy for an endpoint that will be used.
        # A caller-supplied backend already owns its transport and must not
        # construct or contact an unrelated configured model first.
        _guard_endpoint(config)
        api_key = resolve_api_key(config)
        from agent.llm_backend import create_backend

        think = config.think if config.think is not None else config.ollama_think
        extra_body = dict(config.extra_body)
        if config.backend == "openai" and config.think is False:
            # Qwen-style servers think by default; the switch travels in
            # the request body and is dropped after a rejecting response.
            template = dict(extra_body.get("chat_template_kwargs") or {})
            template.setdefault("enable_thinking", False)
            extra_body["chat_template_kwargs"] = template

        backend = create_backend(
            backend_type=config.backend,
            endpoint=config.endpoint,
            model=config.model,
            api_key=api_key,
            think=think,
            context_window=config.context_window,
            extra_body=extra_body,
            headers=config.headers,
        )

    # -- Embedder (optional) -----------------------------------------------
    embedder = _build_embedder(config)

    # -- Memory (optional) -------------------------------------------------
    memory = None
    if config.memory_enabled:
        try:
            from agent.memory import AgentMemory
            memory = AgentMemory(
                embedding_engine=embedder,
                index_dir=resolve_data_path(config.memory_index_dir),
                index_name=config.memory_index_name,
                knowledge_dir=resolve_data_path(config.memory_knowledge_dir),
            )
            mode = "dual-embedding" if embedder else "FTS5-only"
            log.info("[OK] Agent memory initialised (%s)", mode)
        except Exception as exc:
            log.warning("[WARN] Agent memory unavailable: %s", exc)

    # -- Federated search (optional) ---------------------------------------
    federated = None
    if config.federated_enabled:
        try:
            federated = _build_federated(config, embedder)
            if federated:
                log.info("[OK] Federated search: %d indexes", len(federated.list_indexes()))
        except Exception as exc:
            log.warning("[WARN] Federated search unavailable: %s", exc)

    # -- Session store (optional) ------------------------------------------
    session_store = None
    if config.session_enabled:
        try:
            from agent.session import SessionStore
            session_store = SessionStore(store_dir=resolve_data_path(config.session_dir))
            log.info("[OK] Session store: %s", config.session_dir)
        except Exception as exc:
            log.warning("[WARN] Session store unavailable: %s", exc)

    # -- Logger (optional) -------------------------------------------------
    agent_logger = None
    if config.logging_enabled:
        try:
            from agent.logger import AgentLogger
            agent_logger = AgentLogger(log_dir=resolve_data_path(config.log_dir))
            log.info("[OK] Agent logger: %s", config.log_dir)
        except Exception as exc:
            log.warning("[WARN] Agent logger unavailable: %s", exc)

    # -- Prompt builder ----------------------------------------------------
    from agent.prompts import PromptBuilder
    prompt_builder = PromptBuilder(mode=config.mode)

    # -- RAG callback (connects federated search to agent's rag_query tool) --
    rag_callback = None
    if federated:
        def rag_callback(query: str) -> str:
            return format_rag_results(federated, query, config.top_k)
        log.info("[OK] RAG callback wired to federated search")

    # -- Tool registry -----------------------------------------------------
    from agent.tools import ToolRegistry
    from agent.tool_policy import ToolPolicy
    # A bad safety setting stops the agent from starting: falling back to a
    # looser policy because of a typo would be the wrong failure.
    policy = ToolPolicy.from_config(getattr(config, "safety", None))

    # -- Skills (agent/skills.py) -------------------------------------------
    # A bad setting stops start-up like a bad safety setting does; a folder
    # that cannot be read only means no skills.
    from agent.skills import SkillLibrary, SkillSettings
    skill_settings = SkillSettings.from_config(getattr(config, "skills", None))
    try:
        skills = SkillLibrary.from_settings(skill_settings)
    except Exception as exc:
        log.warning("[WARN] Skills not loaded: %s", exc)
        skills = SkillLibrary()
    if skills:
        log.info("[OK] %d skill(s) available", len(skills))

    tools = ToolRegistry(
        working_dir=config.working_dir,
        allowed_dirs=config.allowed_dirs or [],
        memory=memory,
        rag_callback=rag_callback,
        max_command_timeout_s=config.max_command_timeout_s,
        policy=policy,
        skills=skills if skills else None,
    )

    # -- Agent core --------------------------------------------------------
    from agent.core import Agent
    agent = Agent(
        backend=backend,
        tools=tools,
        system_prompt=_with_skills(
            prompt_builder.build_messages("_bootstrap")[0]["content"],
            skills, config.context_window or 0, config.mode),
        max_iterations=config.max_iterations,
        max_tokens_budget=config.max_tokens_budget,
        session_store=session_store,
        logger=agent_logger,
        context_window=config.context_window or None,
    )

    return {
        "agent": agent,
        "backend": backend,
        "tools": tools,
        "skills": skills,
        "memory": memory,
        "embedder": embedder,
        "federated": federated,
        "session_store": session_store,
        "logger": agent_logger,
        "prompt_builder": prompt_builder,
        "config": config,
    }


# ---------------------------------------------------------------------------
# Federated search builder
# ---------------------------------------------------------------------------

def _build_embedder(config: AgentConfig):
    """Build a DualEmbeddingEngine from config, or return None.

    Returns None if embedder is disabled or the embedding server is
    unreachable.  The probe inside DualEmbeddingEngine sets internal
    flags so it degrades gracefully even if one model is missing.
    """
    if not config.embedder_enabled:
        return None

    try:
        from core.config import ModelConfig
        from core.embedding_engine import DualEmbeddingEngine

        model_cfg = ModelConfig(
            name=config.embedder_model,
            endpoint=config.embedder_endpoint,
            dimension=config.embedder_dimension,
            code_model=config.embedder_code_model or None,
            text_model=config.embedder_text_model or None,
        )
        engine = DualEmbeddingEngine(model_cfg, timeout=config.embedder_timeout)

        if not engine._code_ok and not engine._text_ok:
            log.warning("[WARN] Embedder configured but no models responded; "
                        "falling back to FTS5-only")
            engine.close()
            return None

        models = []
        if engine._code_ok:
            models.append(f"code={model_cfg.code_model or model_cfg.name}")
        if engine._text_ok:
            models.append(f"text={model_cfg.text_model or model_cfg.name}")
        log.info("[OK] DualEmbeddingEngine: %s", ", ".join(models))
        return engine
    except Exception as exc:
        log.warning("[WARN] Embedder init failed: %s", exc)
        return None


_RAG_PASSAGE_CHARS = 2400


def format_rag_results(federated, query: str, top_k: int) -> str:
    """Knowledge-base search for the agent's ``rag_query`` tool.

    Searches wider than it returns, drops near-duplicates, widens hits from
    document libraries with their neighbouring passages, and labels every
    passage with where it is from (document, section, pages) so the agent
    can cite it.  Older indexes come back as before, one chunk per hit.
    """
    from core.context_builder import ContextOptions, build_context, citation

    results = federated.search(query, top_k=max(top_k * 3, 20))
    if not results:
        return "[No relevant chunks found in knowledge base]"
    candidates = []
    for r in results:
        meta = dict(r.metadata) if r.metadata else {}
        meta.setdefault("content", r.content)
        meta.setdefault("source_path", r.source)
        meta["federated_index"] = r.index_name
        candidates.append(meta)
    passages = build_context(
        candidates, top_k,
        ContextOptions(order="rank", max_passage_chars=_RAG_PASSAGE_CHARS),
        fetch=getattr(federated, "neighbors", None))
    lines = []
    for i, p in enumerate(passages, 1):
        text = str(p.get("content", ""))
        if len(text) > _RAG_PASSAGE_CHARS:
            text = text[:_RAG_PASSAGE_CHARS].rstrip() + " ..."
        lines.append(
            f"[{i}] {citation(p)} ({p.get('federated_index', '')})\n"
            f"{text}\n"
            f"Source: {p.get('source_path', '')}"
        )
    return "\n\n".join(lines)


def _build_federated(config: AgentConfig, embedding_engine=None):
    """Build a FederatedSearch from discovered FTS5 indexes.

    Returns None if no indexes are found or FederatedSearch cannot be created.
    When embedding_engine is provided, FederatedSearch can use dense vectors
    alongside FTS5 for hybrid retrieval.
    """
    from core.federated_search import FederatedSearch

    # Determine data directories to scan for FTS5 files
    scan_dirs: List[str] = []
    if config.federated_data_dir:
        scan_dirs.append(resolve_data_path(config.federated_data_dir))
    # Also scan the memory index_dir (agent_memory lives here)
    if config.memory_index_dir:
        scan_dirs.append(resolve_data_path(config.memory_index_dir))

    # Discover all FTS5 databases across scan directories
    all_indexes: Dict[str, str] = {}
    for d in scan_dirs:
        if os.path.isdir(d):
            all_indexes.update(_discover_fts5_indexes(d))

    if not all_indexes:
        log.info("[WARN] No FTS5 indexes found; federated search disabled")
        return None

    fed = FederatedSearch(embedding_engine=embedding_engine, rrf_k=config.federated_rrf_k,
                          recency=config.federated_recency or None)

    for name, db_path in sorted(all_indexes.items()):
        try:
            idx = _load_fts5_index(db_path, name)
            chunk_count = getattr(idx, "_fts5_chunk_count", 0) or len(idx.metadata)
            if chunk_count == 0:
                log.warning("[WARN] Skipping empty index: %s", name)
                continue
            weight = config.federated_index_weights.get(name, 1.0)
            fed.add_index(name, idx, weight=weight)
            log.info("[OK] Federated index: %s (%d chunks, weight=%.1f)",
                     name, chunk_count, weight)
        except Exception as exc:
            log.warning("[WARN] Failed to load index %s: %s", name, exc)

    if not fed.list_indexes():
        return None
    return fed
