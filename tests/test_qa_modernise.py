"""Regression tests for the "dated API" sweep.

Each test pins a replacement for something that newer Python or library
releases deprecated:

* SQLite connections left for the garbage collector to close (reported as
  ``ResourceWarning: unclosed database`` since Python 3.13);
* ``verify=<path>`` handed to httpx (deprecated in httpx 0.28);
* ``.zst`` reading that required the third-party ``pyzstd`` even on
  Python 3.14, where Zstandard is in the standard library;
* dependency metadata: the NVML binding by its maintained name, and the
  two packages the legacy Office parsers import.

No network, no model, files only under ``tmp_path``.
"""

from __future__ import annotations

import ast
import gc
import shutil
import sqlite3
import ssl
import sys
import types
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# SQLite: per-operation connections are closed, not left to the collector
# ---------------------------------------------------------------------------

def _is_sqlite_connect(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "connect"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in ("sqlite3", "_sqlite3")
    )


def _has_factory(call: ast.Call) -> bool:
    return any(kw.arg == "factory" for kw in call.keywords)


def _python_files():
    for folder in ("core", "ingestion"):
        yield from sorted((ROOT / folder).glob("*.py"))
    yield ROOT / "research" / "harvester.py"


def test_closing_connection_commits_and_closes(tmp_path):
    from core.sqlite_owner import ClosingConnection

    db = tmp_path / "a.db"
    with sqlite3.connect(str(db), factory=ClosingConnection) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")  # closed by the with block

    with sqlite3.connect(str(db), factory=ClosingConnection) as check:
        assert check.execute("SELECT x FROM t").fetchall() == [(1,)]


def test_closing_connection_rolls_back_and_closes_on_error(tmp_path):
    from core.sqlite_owner import ClosingConnection

    db = tmp_path / "a.db"
    with sqlite3.connect(str(db), factory=ClosingConnection) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")

    with pytest.raises(RuntimeError, match="boom"):
        with sqlite3.connect(str(db), factory=ClosingConnection) as conn:
            conn.execute("INSERT INTO t VALUES (1)")
            raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")

    with sqlite3.connect(str(db), factory=ClosingConnection) as check:
        assert check.execute("SELECT COUNT(*) FROM t").fetchone() == (0,)


def test_no_with_block_leaves_a_sqlite_connection_open():
    """``with sqlite3.connect(...)`` does not close; the factory must be used.

    Covers both spellings found in the code base: the direct ``with`` and a
    ``_connect()`` helper whose result is used as ``with self._connect()``.
    """
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    if _is_sqlite_connect(item.context_expr) and not _has_factory(item.context_expr):
                        offenders.append(f"{rel}:{node.lineno} with sqlite3.connect(...)")
            if isinstance(node, ast.FunctionDef) and node.name == "_connect":
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Return) and sub.value is not None
                            and _is_sqlite_connect(sub.value) and not _has_factory(sub.value)):
                        offenders.append(f"{rel}:{sub.lineno} _connect() returns a plain connection")
    assert not offenders, (
        "pass factory=ClosingConnection (core.sqlite_owner) so the connection "
        "is closed when its with-block ends:\n  " + "\n  ".join(offenders)
    )


def _noop(*_args, **_kwargs):
    return 0.0


_STORES = [
    ("core.active_learner", "ActiveLearner", {"generate_fn": _noop}),
    ("core.adversarial_self_play", "AdversarialSelfPlay", {"runtime": None, "answer_fn": _noop}),
    ("core.ast_graph", "ASTGraph", {}),
    ("core.continual_learner", "ContinualLearner", {"eval_fn": _noop}),
    ("core.experience_replay", "ExperienceStore", {}),
    ("core.knowledge_graph", "CodeKnowledgeGraph", {}),
    ("core.ledger", "ExperimentLedger", {}),
    ("core.lessons_index", "LessonsIndex", {}),
    ("core.meta_cognitive", "MetaCognitiveController", {}),
    ("core.procedural_memory", "ProceduralMemory", {}),
    ("core.prompt_evolver", "PromptEvolver", {"runtime": None, "eval_fn": _noop}),
    ("core.quality_diversity", "QualityDiversityArchive", {}),
    ("core.rapid_digest", "RapidDigester", {"runtime": None}),
    ("core.research_sources", "ResearchStore", {}),
    ("core.star_reasoner", "STaRReasoner", {"runtime": None}),
    ("core.stigmergy", "StigmergicBooster", {}),
    ("core.strategy_evolver", "StrategyEvolver", {}),
]


@pytest.mark.parametrize("module_name, class_name, kwargs", _STORES,
                         ids=[s[1] for s in _STORES])
def test_store_connections_are_closed_after_use(tmp_path, module_name, class_name, kwargs):
    import importlib

    cls = getattr(importlib.import_module(module_name), class_name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        store = cls(db_path=str(tmp_path / "store.db"), **kwargs)
        with store._connect() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
        del conn, store
        gc.collect()
    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    # Python 3.13+ warns about every connection that was never closed.
    assert not leaked, [str(w.message) for w in leaked]


def test_harvester_cache_closes_its_connections(tmp_path):
    from research.harvester import ResponseCache

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cache = ResponseCache(str(tmp_path / "cache"))
        cache.put("https://example.org/a", "etag", "", 200, b"body")
        assert cache.get("https://example.org/a")["etag"] == "etag"
        gc.collect()
    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaked, [str(w.message) for w in leaked]
    # Nothing holds the database: on Windows an open handle blocks this.
    shutil.rmtree(tmp_path / "cache")


def test_telemetry_store_dropped_without_close_closes_its_connection(tmp_path):
    from core.telemetry import TelemetryStore

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        store = TelemetryStore(str(tmp_path / "telemetry.db"))
        conn = store._connect()
        assert conn.execute("SELECT COUNT(*) FROM query_events").fetchone() == (0,)
        del store
        gc.collect()
        # The finalizer closed it; nothing was left for the collector.
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
        del conn
        gc.collect()
    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaked, [str(w.message) for w in leaked]


def test_telemetry_store_close_still_lets_threads_reconnect(tmp_path):
    from core.telemetry import TelemetryStore

    store = TelemetryStore(str(tmp_path / "telemetry.db"))
    first = store._connect()
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        first.execute("SELECT 1")
    second = store._connect()  # a fresh connection after close()
    assert second is not first
    assert second.execute("SELECT 1").fetchone() == (1,)
    store.close()


# ---------------------------------------------------------------------------
# httpx: a CA bundle path becomes an SSLContext
# ---------------------------------------------------------------------------

def _ca_bundle(tmp_path: Path) -> Path:
    certifi = pytest.importorskip("certifi")
    bundle = tmp_path / "corp-ca.pem"
    shutil.copyfile(certifi.where(), bundle)
    return bundle


def test_verify_path_is_converted_to_ssl_context(tmp_path):
    from core.http_factory import _verify_for_httpx

    bundle = _ca_bundle(tmp_path)
    assert isinstance(_verify_for_httpx(str(bundle)), ssl.SSLContext)
    # A directory is a capath; it need not contain anything to build.
    assert isinstance(_verify_for_httpx(str(tmp_path)), ssl.SSLContext)
    assert _verify_for_httpx(True) is True
    assert _verify_for_httpx(False) is False
    ready = ssl.create_default_context()
    assert _verify_for_httpx(ready) is ready


@pytest.mark.parametrize("env_name", ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"])
def test_make_client_with_ca_bundle_env_raises_no_deprecation(tmp_path, monkeypatch, env_name):
    """httpx 0.28 warns on ``verify=<str>``; the env bundle must not reach it as a string."""
    from core.http_factory import make_client

    for name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(env_name, str(_ca_bundle(tmp_path)))

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        client = make_client(trust_env=False)
    try:
        assert client is not None
    finally:
        client.close()


def test_make_client_explicit_bundle_path_raises_no_deprecation(tmp_path):
    from core.http_factory import make_client

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        client = make_client(verify=str(_ca_bundle(tmp_path)), trust_env=False)
    client.close()


# ---------------------------------------------------------------------------
# Zstandard: standard library on Python 3.14+, pyzstd before that
# ---------------------------------------------------------------------------

def test_zstd_is_available_without_pyzstd_on_python_314():
    from ingestion import sanitizer_archives

    if sys.version_info >= (3, 14):
        assert sanitizer_archives.zstd is not None
    else:
        pytest.importorskip("pyzstd")
        assert sanitizer_archives.zstd is not None


def test_reddit_zst_dump_is_read(tmp_path):
    from ingestion import sanitizer_archives
    from ingestion.sanitizer_archives import ArchiveProcessorMixin

    zstd = sanitizer_archives.zstd
    if zstd is None:
        pytest.skip("no Zstandard module (needs pyzstd before Python 3.14)")

    dump = tmp_path / "RS_test.zst"
    with zstd.open(dump, "wt", encoding="utf-8") as fh:
        fh.write('{"id": "a"}\n{"id": "b"}\n')

    stats = types.SimpleNamespace(skipped_files=[])
    lines = ArchiveProcessorMixin()._reddit_line_reader(dump, stats)
    assert lines is not None
    assert list(lines) == ['{"id": "a"}\n', '{"id": "b"}\n']
    assert stats.skipped_files == []


# ---------------------------------------------------------------------------
# Dependency metadata
# ---------------------------------------------------------------------------

def _pyproject() -> dict:
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _names(requirements) -> set:
    import re

    return {re.split(r"[<>=!~;\[ ]", r, maxsplit=1)[0].strip().lower() for r in requirements}


def test_nvml_binding_is_the_maintained_distribution():
    """``import pynvml`` comes from nvidia-ml-py, the binding PyTorch asks for."""
    extras = _pyproject()["project"]["optional-dependencies"]
    embed = _names(extras["embed"])
    assert "nvidia-ml-py" in embed
    assert "pynvml" not in embed


def test_legacy_office_parsers_have_declared_dependencies():
    """ingestion/office_xls_parser.py and office_ppt_parser.py import these."""
    extras = _pyproject()["project"]["optional-dependencies"]
    ingest = _names(extras["ingest"])
    assert {"olefile", "xlrd"} <= ingest
    listed = _names(
        line for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    assert {"olefile", "xlrd"} <= listed


# ---------------------------------------------------------------------------
# Ollama is a choice, not the default: the RAG config never falls back to it
# ---------------------------------------------------------------------------

_LEGACY_OLLAMA = {
    "models.yaml": 'llm:\n  name: "jcoder-qwen27b-r2"\n',
    "ports.yaml": "llm: 11434\nembedder: 11434\n",
}


def _config_dir(tmp_path: Path, providers_yaml: str, monkeypatch) -> str:
    """A config dir whose legacy files point at Ollama, plus providers.yaml."""
    for name in ("JCODER_PROVIDER", "JCODER_BASE_URL", "JCODER_MODEL",
                 "JCODER_LLM_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    for name, text in _LEGACY_OLLAMA.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "providers.yaml").write_text(providers_yaml, encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize("providers_yaml, expected", [
    ("active: nosuch\n", "Unknown provider"),
    ("active: anthropic\n", "Anthropic protocol"),
], ids=["unknown-provider", "anthropic-protocol"])
def test_rag_config_does_not_fall_back_to_ollama(tmp_path, monkeypatch, providers_yaml, expected):
    """These used to log a warning and return the models.yaml Ollama endpoint."""
    from core.config import ensure_provider, load_config
    from core.providers import ProviderError

    cfg_dir = _config_dir(tmp_path, providers_yaml, monkeypatch)
    with pytest.raises(ProviderError, match=expected):
        load_config(cfg_dir)

    # The lazy path the CLI uses fails the same way, and can be retried.
    config = load_config(cfg_dir, resolve_provider=False)
    with pytest.raises(ProviderError, match=expected):
        ensure_provider(config)
    assert config.provider_resolved is False
    assert config.provider is None


def test_ollama_still_works_when_it_is_named(tmp_path, monkeypatch):
    from core.config import load_config

    named = ('active: box\nproviders:\n  box:\n    kind: ollama\n'
             '    base_url: "http://127.0.0.1:11434"\n    model: "some-model"\n')
    config = load_config(_config_dir(tmp_path, named, monkeypatch))
    assert config.llm.endpoint == "http://127.0.0.1:11434/v1"
    assert config.llm.name == "some-model"
    assert config.llm.provider == "box"


def test_legacy_by_name_keeps_the_models_yaml_values(tmp_path, monkeypatch):
    from core.config import load_config

    cfg_dir = _config_dir(tmp_path, "active: nosuch\n", monkeypatch)
    monkeypatch.setenv("JCODER_PROVIDER", "legacy")
    config = load_config(cfg_dir)
    assert config.provider is None
    assert config.llm.name == "jcoder-qwen27b-r2"
    assert config.llm.endpoint == "http://localhost:11434/v1"


def test_bare_config_has_no_built_in_chat_server():
    """The dataclass default used to be an Ollama model on localhost:11434."""
    from core.config import JCoderConfig

    llm = JCoderConfig().llm
    assert llm.endpoint == ""
    assert llm.name == "auto"


def test_runtime_refuses_an_unconfigured_endpoint():
    from core.config import JCoderConfig
    from core.providers import ProviderError
    from core.runtime import Runtime

    with pytest.raises(ProviderError, match="No chat model server is configured"):
        Runtime(JCoderConfig().llm)


def test_loading_config_does_not_export_ollama_server_settings(tmp_path, monkeypatch):
    """OLLAMA_FLASH_ATTENTION configures the Ollama *server*; JCoder starts none."""
    import os

    from core.config import load_config

    monkeypatch.delenv("OLLAMA_FLASH_ATTENTION", raising=False)
    monkeypatch.setenv("JCODER_PROVIDER", "legacy")
    load_config(str(tmp_path))
    assert "OLLAMA_FLASH_ATTENTION" not in os.environ
