"""Configuration loader -- reads split YAML files, exposes typed dataclasses."""

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Settings for a single model behind an OpenAI-compatible endpoint."""
    name: str
    endpoint: str = ""
    dimension: Optional[int] = None
    enabled: bool = True
    quantization: str = ""
    tensor_parallel: int = 1
    max_model_len: int = 32768
    # Dual-embedding support: optional specialized models for code vs text.
    # When set, DualEmbeddingEngine uses these instead of the primary `name`.
    # If unset, the primary model handles both content types.
    code_model: Optional[str] = None
    text_model: Optional[str] = None
    # Filled from the active provider (core.providers).  The key is kept out
    # of repr so it cannot leak into logs or tracebacks.
    api_key: str = field(default="", repr=False)
    think: Optional[bool] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)
    provider: str = ""


@dataclass
class RetrievalConfig:
    top_k: int = 50
    rerank_top_n: int = 10
    rrf_k: int = 60
    # Context building (core/context_builder.py): what happens between
    # "search returned these" and "the model reads them".
    context_builder: bool = True      # False = plain top N in rank order
    mmr_lambda: float = 0.7           # 1.0 = no variety selection
    neighbor_window: int = 1          # passages before/after a hit; 0 = off
    max_passage_chars: int = 3600
    context_order: str = "edges"      # "edges" (best at both ends) or "rank"
    # Cross-encoder rerank in this process for document libraries and
    # federated search (FlashRank on the CPU; needs its model on disk).
    local_rerank: bool = False


@dataclass
class ChunkingConfig:
    max_chars: int = 4000
    strategy: str = "tree_sitter"


@dataclass
class StorageConfig:
    data_dir: str = "data"
    index_dir: str = "data/indexes"


@dataclass
class NetworkConfig:
    """Network access control policy."""
    mode: str = "localhost"
    allowlist: List[str] = field(default_factory=list)


@dataclass
class HarvesterConfig:
    """Research harvester settings."""
    out_dir: str = "_harvested"
    cache_dir: str = ".harvest_cache"
    user_agent: str = "JCoder-Harvester/1.0"
    timeout_s: int = 30
    max_bytes: int = 10_000_000
    min_interval_s: float = 1.0
    retries: int = 2
    backoff_s: float = 2.0
    github_repos: List[str] = field(default_factory=list)
    pypi_packages: List[str] = field(default_factory=list)
    hn_queries: List[str] = field(default_factory=list)
    arxiv_queries: List[str] = field(default_factory=list)


@dataclass
class ResearchConfig:
    """Advanced research pipeline settings."""
    prisma_enabled: bool = True
    credibility_scoring: bool = True
    devils_advocate: bool = False
    claim_verification: bool = False
    satellite_cutoff: float = 0.3
    drone_cutoff: float = 0.5
    max_deep_dive: int = 5
    max_counter_queries: int = 3
    max_verify_claims: int = 5
    synthesis_max_themes: int = 8
    output_dir: str = "_research"


@dataclass
class PoliciesConfig:
    """Hard caps enforced at runtime."""
    max_parallel_requests: int = 4
    max_context_tokens: int = 8192
    max_generation_tokens: int = 800
    max_chunks_retrieved: int = 30
    max_rerank_n: int = 50
    embed_batch_size: int = 16
    rerank_batch_size: int = 32
    gpu_memory_safety_margin_mb: int = 2048
    gpu_memory_utilization: float = 0.85
    timeout_embed_ms: int = 30000
    timeout_retrieve_ms: int = 10000
    timeout_rerank_ms: int = 30000
    timeout_generate_ms: int = 120000
    eval_temperature: float = 0.0
    benchmark_hash_verify: bool = True
    benchmark_hash_manifest: str = "config/benchmark_hashes.json"


@dataclass
class JCoderConfig:
    """Top-level config aggregating all subsystems."""
    # No server is baked in: the chat model comes from the active provider
    # (apply_provider / ensure_provider).  The old default named an Ollama
    # model on localhost:11434, so a config built without a provider talked
    # to Ollama; Runtime now refuses an empty endpoint with a clear message.
    llm: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="auto",
        endpoint="",
    ))
    embedder: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="nomic-embed-text",
        endpoint="http://localhost:11434/v1",
        dimension=768,
    ))
    reranker: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="Qwen/Qwen3-Reranker-4B",
        endpoint="http://localhost:8002/v1",
    ))
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    policies: PoliciesConfig = field(default_factory=PoliciesConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    harvester: HarvesterConfig = field(default_factory=HarvesterConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    evolver_seed: int = 1337
    # Resolved core.providers.Provider for the LLM, or None for legacy config.
    provider: Optional[Any] = field(default=None, repr=False)
    config_dir: str = ""
    provider_resolved: bool = False


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _find_config_dir(explicit_dir: Optional[str] = None) -> Path:
    """Locate the config directory."""
    if explicit_dir:
        return Path(explicit_dir)
    env = os.environ.get("JCODER_CONFIG_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "config"


def _load_yaml(path: Path) -> dict:
    """Load a YAML file, return empty dict if missing."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ms_to_seconds(ms: int) -> float:
    """Convert milliseconds to seconds. Minimum 1.0 to avoid zero-timeout bugs."""
    import math
    return float(max(1, math.ceil(ms / 1000)))


def _build_model_config(model_raw: dict, port: int, role: str = "") -> ModelConfig:
    """Merge model definition with its port to produce a ModelConfig.

    The server is ``http://localhost:<port>/v1`` unless the model entry has
    an ``endpoint`` or ``JCODER_<ROLE>_ENDPOINT`` is set (ROLE is LLM,
    EMBEDDER or RERANKER) -- a server on another host, behind a path prefix
    or on https could not be expressed before.
    """
    env_endpoint = os.environ.get(f"JCODER_{role.upper()}_ENDPOINT", "").strip() if role else ""
    endpoint = (env_endpoint or str(model_raw.get("endpoint") or "").strip()
                or f"http://localhost:{port}/v1")
    return ModelConfig(
        name=model_raw.get("name", ""),
        endpoint=endpoint,
        dimension=model_raw.get("dimension"),
        enabled=model_raw.get("enabled", True),
        quantization=model_raw.get("quantization", ""),
        tensor_parallel=model_raw.get("tensor_parallel", 1),
        max_model_len=model_raw.get("max_model_len", 32768),
        code_model=model_raw.get("code_model"),
        text_model=model_raw.get("text_model"),
    )


def _section(cls, raw: Optional[dict], name: str):
    """Build one config section, naming the offending key on a typo.

    ``StorageConfig(**raw)`` on a misspelt key raised a bare ``TypeError``
    from inside the dataclass, for every command including ``--help``.
    """
    if not raw:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"default.yaml: section '{name}' must be a mapping")
    valid = list(getattr(cls, "__dataclass_fields__", {}))
    unknown = sorted(k for k in raw if k not in valid)
    if unknown:
        raise ValueError(
            f"default.yaml: unknown key(s) in '{name}': {', '.join(map(str, unknown))}. "
            f"Valid keys: {', '.join(valid)}"
        )
    return cls(**raw)


def _build_policies(raw: dict) -> PoliciesConfig:
    """Flatten nested policies.yaml into PoliciesConfig."""
    conc = raw.get("concurrency", {})
    ctx = raw.get("context", {})
    batch = raw.get("batching", {})
    gpu = raw.get("gpu", {})
    timeouts = raw.get("timeouts_ms", {})
    ev = raw.get("eval", {})
    return PoliciesConfig(
        max_parallel_requests=conc.get("max_parallel_requests", 4),
        max_context_tokens=ctx.get("max_context_tokens", 8192),
        max_generation_tokens=ctx.get("max_generation_tokens", 800),
        max_chunks_retrieved=ctx.get("max_chunks_retrieved", 30),
        max_rerank_n=ctx.get("max_rerank_n", 50),
        embed_batch_size=batch.get("embed_batch_size", 16),
        rerank_batch_size=batch.get("rerank_batch_size", 32),
        gpu_memory_safety_margin_mb=gpu.get("memory_safety_margin_mb", 2048),
        gpu_memory_utilization=gpu.get("memory_utilization", 0.85),
        timeout_embed_ms=timeouts.get("embed", 30000),
        timeout_retrieve_ms=timeouts.get("retrieve", 10000),
        timeout_rerank_ms=timeouts.get("rerank", 30000),
        timeout_generate_ms=timeouts.get("generate", 120000),
        eval_temperature=ev.get("temperature", 0.0),
        benchmark_hash_verify=ev.get("benchmark_hash_verify", True),
        benchmark_hash_manifest=ev.get("benchmark_hash_manifest", "config/benchmark_hashes.json"),
    )


def apply_provider(
    config: "JCoderConfig",
    name: Optional[str] = None,
    config_dir: Optional[str] = None,
) -> Optional[Any]:
    """Point ``config.llm`` at the active provider (see core.providers).

    Returns the resolved provider, or ``None`` when the legacy
    models.yaml/ports.yaml values stay in force -- which happens only when
    ``legacy`` was chosen (by name, $JCODER_PROVIDER, ``active: legacy``, or
    a config directory with no providers.yaml).

    Everything else that stops a provider from being applied raises
    ``core.providers.ProviderError``: detached, ``auto`` finding no running
    server, an unknown or unreachable provider, a broken providers.yaml, or
    a provider that speaks the Anthropic protocol.  The legacy values name
    an Ollama model on port 11434, and they used to be the silent stand-in
    for all of these; a user running Strata then got an Ollama error about
    a model they never pulled instead of the real reason.
    """
    from core.providers import KIND_ANTHROPIC, ProviderError, resolve_provider

    config.provider_resolved = True
    try:
        provider = resolve_provider(name, config_dir or config.config_dir or None)
    except ProviderError:
        # Detached is the user's decision, "nothing is running" is a fact to
        # report, and a provider that cannot be resolved is a mistake to
        # fix: none of them is worked around by contacting the legacy
        # endpoint.  (ProviderDetached and NoModelServer are ProviderErrors.)
        config.provider_resolved = False
        raise
    if provider is None:
        return None
    if provider.kind == KIND_ANTHROPIC:
        # Runtime speaks /chat/completions; an Anthropic provider is usable
        # by the agent backend only.
        config.provider_resolved = False
        raise ProviderError(
            f"Provider {provider.name!r} uses the Anthropic protocol, which "
            "the RAG commands (ask, evaluate, research, ...) do not speak. "
            "Run them against an OpenAI-compatible server instead: set "
            "JCODER_PROVIDER=strata for one command, or switch with "
            "`python main.py provider use strata` (`python main.py provider "
            "list` shows the choices). JCODER_PROVIDER=legacy uses "
            "models.yaml / ports.yaml on purpose."
        )

    config.llm = replace(
        config.llm,
        name=provider.model or "auto",
        endpoint=provider.chat_base_url,
        api_key=provider.api_key,
        think=provider.think,
        extra_body=dict(provider.extra_body),
        max_model_len=provider.context_window or config.llm.max_model_len,
        provider=provider.name,
    )
    config.provider = provider
    return provider


def ensure_provider(config: "JCoderConfig") -> "JCoderConfig":
    """Resolve the provider once, the first time something needs the LLM.

    The CLI loads its config on every invocation, including for commands
    that never talk to a model; probing local ports there would slow all of
    them down.  Commands that build a Runtime call this first.
    """
    if not config.provider_resolved:
        apply_provider(config)
    return config


def load_config(
    config_dir: Optional[str] = None,
    resolve_provider: bool = True,
) -> JCoderConfig:
    """
    Load config from split YAML files:
      ports.yaml   -- port assignments
      models.yaml  -- model names, dimensions, quantization
      policies.yaml -- hard caps and timeouts
      default.yaml -- storage, chunking, retrieval (legacy single-file support)
      providers.yaml -- which model server the LLM settings point at

    ``resolve_provider=False`` skips provider resolution (which may probe
    local ports) for callers that only need paths and policies; call
    :func:`apply_provider` before building anything that talks to the LLM.
    """
    d = _find_config_dir(config_dir)

    # Report which config files are present
    expected_files = ["ports.yaml", "models.yaml", "policies.yaml", "default.yaml"]
    missing = [f for f in expected_files if not (d / f).exists()]
    if missing:
        _log.warning(
            "Config files not found in %s: %s — using defaults",
            d, ", ".join(missing),
        )

    ports = _load_yaml(d / "ports.yaml")
    models = _load_yaml(d / "models.yaml")
    policies_raw = _load_yaml(d / "policies.yaml")
    default = _load_yaml(d / "default.yaml")

    # Build model configs by merging model definitions with ports
    llm = _build_model_config(
        models.get("llm", {}),
        ports.get("llm", 8000),
        "llm",
    )
    embedder = _build_model_config(
        models.get("embedder", {}),
        ports.get("embedder", 8001),
        "embedder",
    )
    reranker = _build_model_config(
        models.get("reranker", {}),
        ports.get("reranker", 8002),
        "reranker",
    )

    # Retrieval, chunking, storage, network, harvester from default.yaml
    retrieval_raw = default.get("retrieval", {})
    chunking_raw = default.get("chunking", {})
    storage_raw = default.get("storage", {})
    network_raw = default.get("network", {})
    harvester_raw = default.get("harvester", {})
    research_raw = default.get("research", {})
    evolver_raw = default.get("evolver", {})

    from core.paths import resolve_data_path

    # Relative storage paths used to follow the current directory: running
    # `jcoder ask` from another folder could not find the indexes and left an
    # empty data/indexes behind there.
    storage = _section(StorageConfig, storage_raw, "storage")
    storage.data_dir = resolve_data_path(storage.data_dir)
    storage.index_dir = resolve_data_path(storage.index_dir)
    research = _section(ResearchConfig, research_raw, "research")
    research.output_dir = resolve_data_path(research.output_dir)

    config = JCoderConfig(
        llm=llm,
        embedder=embedder,
        reranker=reranker,
        retrieval=_section(RetrievalConfig, retrieval_raw, "retrieval"),
        chunking=_section(ChunkingConfig, chunking_raw, "chunking"),
        storage=storage,
        policies=_build_policies(policies_raw),
        network=_section(NetworkConfig, network_raw, "network"),
        harvester=_section(HarvesterConfig, harvester_raw, "harvester"),
        research=research,
        evolver_seed=evolver_raw.get("seed", 1337) if evolver_raw else 1337,
        config_dir=str(d),
    )
    if resolve_provider:
        apply_provider(config, config_dir=str(d))
    return config
