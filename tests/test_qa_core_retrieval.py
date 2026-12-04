"""Regression tests for defects found in the core retrieval/storage review.

Plain pytest: no model, no GPU, no network. Every file and database lives
under tmp_path. FlashRank is always stubbed so no cross-encoder is loaded.
"""

from __future__ import annotations

import os
import sqlite3
import stat
import threading
import time

import httpx
import numpy as np
import pytest

import core.fusion as fusion
from core.config import StorageConfig
from core.federated_search import FederatedSearch
from core.index_engine import IndexEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DOCS = [
    {
        "id": "c1",
        "content": 'def my_func(self):\n    print("hello world")\n    return 1',
        "source_path": "core/a.py",
    },
    {
        "id": "c2",
        "content": "class MockReranker:\n    pass",
        "source_path": "core/b.py",
    },
    {
        "id": "c3",
        "content": "timeout budget settings",
        "source_path": "notes/c.txt",
    },
]


@pytest.fixture(autouse=True)
def _no_flashrank_model(monkeypatch):
    """Never let a test construct a real FlashRank ranker."""
    monkeypatch.setattr(fusion, "_get_flashrank", lambda: None)


@pytest.fixture
def closing():
    """Close registered objects at teardown (Windows keeps open DBs locked)."""
    items = []
    yield items.append
    for obj in reversed(items):
        try:
            obj.close()
        except Exception:
            pass


def _storage(tmp_path) -> StorageConfig:
    return StorageConfig(data_dir=str(tmp_path), index_dir=str(tmp_path))


def _sparse_engine(tmp_path, name: str, docs) -> IndexEngine:
    eng = IndexEngine(dimension=8, storage=_storage(tmp_path), sparse_only=True)
    eng.add_vectors(np.zeros((len(docs), 8), dtype=np.float32), list(docs))
    eng.save(name)
    return eng


def _lazy_engine(tmp_path, db_file: str) -> IndexEngine:
    """Engine wired the way agent.config_yaml_helpers._load_fts5_index does."""
    eng = IndexEngine(dimension=8, storage=_storage(tmp_path), sparse_only=True)
    eng._db_path = str(tmp_path / db_file)
    eng._fts_conn = None
    eng.metadata = []
    return eng


class _StubEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_single(self, text):
        self.calls += 1
        return np.ones(8, dtype=np.float32)


# ---------------------------------------------------------------------------
# Federated search
# ---------------------------------------------------------------------------

def test_federated_lazy_index_returns_hits_when_embedder_present(tmp_path, closing):
    closing(_sparse_engine(tmp_path, "small", DOCS))

    lazy_plain = _lazy_engine(tmp_path, "small.fts5.db")
    lazy_embed = _lazy_engine(tmp_path, "small.fts5.db")
    closing(lazy_plain)
    closing(lazy_embed)

    fed_plain = FederatedSearch(embedding_engine=None)
    fed_plain.add_index("small", lazy_plain)
    fed_embed = FederatedSearch(embedding_engine=_StubEmbedder())
    fed_embed.add_index("small", lazy_embed)
    closing(fed_plain)
    closing(fed_embed)

    plain = fed_plain.search("hello world", top_k=5)
    with_embedder = fed_embed.search("hello world", top_k=5)

    assert len(plain) >= 1
    assert len(with_embedder) == len(plain)


def test_federated_survives_contentless_fts5_table(tmp_path, closing):
    db = tmp_path / "forge.fts5.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE VIRTUAL TABLE chunks USING fts5("
        "chunk_id, source_path, text, content='')"
    )
    conn.execute(
        "INSERT INTO chunks(chunk_id, source_path, text) "
        "VALUES ('k1', 'a.py', 'hello world example')"
    )
    conn.commit()
    conn.close()

    eng = _lazy_engine(tmp_path, "forge.fts5.db")
    closing(eng)
    # Contentless tables cannot return text; rows without content are dropped.
    assert eng.search_fts5_direct("hello", 3) == []

    fed = FederatedSearch(embedding_engine=None)
    fed.add_index("forge", eng)
    closing(fed)
    assert fed.search("hello", top_k=3) == []


def test_federated_tolerates_none_content_in_metadata():
    class _Idx:
        index = None
        metadata = []
        count = 1

        def search_fts5_direct(self, query, k, min_quality=0):
            return [(1.0, {"id": "x", "content": None, "source_path": "a.py"})]

    fed = FederatedSearch(embedding_engine=None)
    fed.add_index("odd", _Idx())
    results = fed.search("anything", top_k=3)
    assert len(results) == 1
    assert results[0].content == ""


def test_federated_cache_sees_index_updates(tmp_path, closing):
    eng = IndexEngine(dimension=4, storage=_storage(tmp_path), sparse_only=True)
    closing(eng)
    eng.add_vectors(
        np.zeros((1, 4), dtype=np.float32),
        [{"id": "1", "content": "alpha beta", "source_path": "a"}],
    )
    eng.save("m")

    fed = FederatedSearch(embedding_engine=None)
    fed.add_index("m", eng)
    closing(fed)
    assert fed.search("gamma") == []

    eng.add_vectors(
        np.zeros((1, 4), dtype=np.float32),
        [{"id": "2", "content": "gamma delta", "source_path": "b"}],
    )
    eng.save("m")

    assert len(fed.search("gamma")) == 1


def test_federated_close_releases_index_connections(tmp_path, closing):
    eng = _sparse_engine(tmp_path, "locky", DOCS)
    closing(eng)
    fed = FederatedSearch(embedding_engine=None)
    fed.add_index("locky", eng)
    assert fed.search("hello")
    assert eng._fts_conn is not None

    fed.close()

    assert eng._fts_conn is None
    # The engine reopens lazily, so it stays usable after close().
    assert eng.search_keywords("hello", 3)


# ---------------------------------------------------------------------------
# IndexEngine
# ---------------------------------------------------------------------------

def test_quoted_identifier_in_query_still_matches(tmp_path, closing):
    eng = _sparse_engine(tmp_path, "quotes", DOCS)
    closing(eng)

    hits = eng.search_keywords('what does "my_func" do', 5)

    assert hits, "double quotes in the query must not kill the keyword search"
    assert eng.metadata[hits[0][0]]["id"] == "c1"
    assert eng.search_keywords('"', 5) == []
    assert not eng._fts5_error_logged


def test_sanitize_never_emits_unbalanced_quotes():
    for raw in ('say "hi"', '"', 'x" OR "y', '""a""b'):
        sanitized = IndexEngine._sanitize_fts5_query(raw)
        assert sanitized.count('"') % 2 == 0
        for part in sanitized.split(" OR "):
            assert part.startswith('"') and part.endswith('"')
            assert '"' not in part[1:-1]


def test_sanitize_drops_stopwords_but_never_empties_query():
    assert (
        IndexEngine._sanitize_fts5_query("how do I read a file in python")
        == '"read" OR "file" OR "python"'
    )
    # A query made only of stopwords keeps its tokens.
    assert IndexEngine._sanitize_fts5_query("what is this") == (
        '"what" OR "is" OR "this"'
    )


def test_stopword_only_query_still_searches(tmp_path, closing):
    docs = [{"id": "s1", "content": "what is this thing", "source_path": "s.txt"}]
    eng = _sparse_engine(tmp_path, "stop", docs)
    closing(eng)
    assert eng.search_keywords("what is this", 3)


def test_readonly_index_file_is_searchable_on_first_query(tmp_path, closing):
    db = tmp_path / "ro.fts5.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE VIRTUAL TABLE chunks USING fts5(search_content, source_path, chunk_id)"
    )
    conn.execute("INSERT INTO chunks VALUES ('hello world', 'a.py', 'c1')")
    conn.commit()
    conn.close()
    os.chmod(db, stat.S_IREAD)
    try:
        ro_probe = sqlite3.connect(str(db))
        try:
            ro_probe.execute("PRAGMA journal_mode=WAL")
            writable = True
        except sqlite3.OperationalError:
            writable = False
        finally:
            ro_probe.close()
        if writable:
            pytest.skip("platform/user ignores the read-only bit")

        eng = _lazy_engine(tmp_path, "ro.fts5.db")
        closing(eng)
        first = eng.search_fts5_direct("hello", 3)
        assert [meta["id"] for _score, meta in first] == ["c1"]
        eng.close()
    finally:
        os.chmod(db, stat.S_IREAD | stat.S_IWRITE)


def test_add_vectors_rejects_metadata_length_mismatch(tmp_path, closing):
    eng = IndexEngine(dimension=4, storage=_storage(tmp_path), sparse_only=True)
    closing(eng)
    with pytest.raises(ValueError, match="metadata"):
        eng.add_vectors(
            np.eye(3, 4, dtype=np.float32),
            [{"id": "x", "content": "only one"}],
        )
    assert eng.metadata == []


def test_loaded_index_dimension_mismatch_is_reported_clearly(tmp_path, closing):
    from core import index_engine as ie

    if ie.faiss is None:
        pytest.skip("faiss not installed")

    built = IndexEngine(dimension=8, storage=_storage(tmp_path))
    closing(built)
    built.add_vectors(np.eye(3, 8, dtype=np.float32), list(DOCS))
    built.save("dense8")

    other = IndexEngine(dimension=16, storage=_storage(tmp_path))
    closing(other)
    other.load("dense8")

    with pytest.raises(ValueError, match="dimension"):
        other.search_vectors(np.ones(16, dtype=np.float32), 2)
    with pytest.raises(ValueError, match="dimension"):
        other.add_vectors(
            np.ones((1, 16), dtype=np.float32), [{"id": "z", "content": "z"}]
        )
    # The right dimension still works.
    assert other.search_vectors(np.eye(3, 8, dtype=np.float32)[0], 1)[0][0] == 0


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

class _FakeRerankRequest:
    def __init__(self, query, passages):
        self.query = query
        self.passages = passages


def test_rerank_candidates_sends_chunk_content(monkeypatch):
    seen = {}

    class _Ranker:
        def rerank(self, request):
            seen["passages"] = request.passages
            # Reverse the order so a real rerank is observable.
            n = len(request.passages)
            return [
                {"id": p["id"], "score": float(i)}
                for i, p in zip(range(n, 0, -1), reversed(request.passages))
            ]

    monkeypatch.setattr(fusion, "HAS_FLASHRANK", True)
    monkeypatch.setattr(fusion, "RerankRequest", _FakeRerankRequest)
    monkeypatch.setattr(fusion, "_get_flashrank", lambda: _Ranker())

    candidates = [(0.5, dict(doc)) for doc in DOCS]
    out = fusion.rerank_candidates("hello", candidates, 3)

    assert [p["text"] for p in seen["passages"]] == [d["content"] for d in DOCS]
    assert [meta["id"] for _score, meta in out] == ["c3", "c2", "c1"]


def test_rerank_candidates_falls_back_when_ranker_unavailable(monkeypatch):
    monkeypatch.setattr(fusion, "HAS_FLASHRANK", True)
    monkeypatch.setattr(fusion, "RerankRequest", _FakeRerankRequest)
    monkeypatch.setattr(fusion, "_get_flashrank", lambda: None)

    candidates = [(0.9, dict(DOCS[0])), (0.5, dict(DOCS[1])), (0.1, dict(DOCS[2]))]
    assert fusion.rerank_candidates("hello", candidates, 2) == candidates[:2]


def test_flashrank_is_not_constructed_when_model_is_not_cached(monkeypatch, tmp_path):
    if not fusion.HAS_FLASHRANK:
        pytest.skip("flashrank not installed")

    built = []

    class _Ranker:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

    monkeypatch.undo()  # drop the autouse stub: exercise the real loader
    monkeypatch.setattr(fusion, "Ranker", _Ranker)
    monkeypatch.setattr(fusion, "_FLASHRANK_RANKER", None)
    monkeypatch.setattr(fusion, "_FLASHRANK_UNAVAILABLE", False)
    monkeypatch.setattr(fusion, "_FLASHRANK_CACHE_DIR", str(tmp_path))

    # Model directory absent: constructing Ranker would download it.
    assert fusion._get_flashrank() is None
    assert fusion._get_flashrank() is None
    assert built == []

    # An empty model directory (an interrupted download) is not a model.
    (tmp_path / fusion._FLASHRANK_MODEL).mkdir()
    monkeypatch.setattr(fusion, "_FLASHRANK_UNAVAILABLE", False)
    assert fusion._get_flashrank() is None
    assert built == []

    # Model file present: the ranker is built once, from the local copy.
    (tmp_path / fusion._FLASHRANK_MODEL / "model.onnx").write_bytes(b"")
    monkeypatch.setattr(fusion, "_FLASHRANK_UNAVAILABLE", False)
    ranker = fusion._get_flashrank()
    assert isinstance(ranker, _Ranker)
    assert fusion._get_flashrank() is ranker
    assert len(built) == 1
    assert built[0][1]["cache_dir"] == str(tmp_path)


def test_dbsf_single_result_is_not_scored_as_missing():
    fused = fusion.dbsf_fusion([(0, 0.9), (1, 0.5), (2, 0.1)], [(7, 12.0)])
    assert fused[7] == pytest.approx(0.5)
    equal = fusion.dbsf_fusion([], [(7, 3.0), (8, 3.0)])
    assert equal == {7: pytest.approx(0.5), 8: pytest.approx(0.5)}


# ---------------------------------------------------------------------------
# Retrieval engine / orchestrator
# ---------------------------------------------------------------------------

def test_retrieval_falls_back_to_fused_order_when_reranker_fails():
    from core.retrieval_engine import RetrievalEngine

    class _Index:
        def hybrid_search(self, vector, query, k):
            return [(0.9, {"id": "a", "content": "A"}), (0.5, {"id": "b", "content": "B"})]

    class _BrokenReranker:
        enabled = True

        def rerank(self, query, documents, top_n=10):
            raise httpx.ConnectError("reranker down")

    engine = RetrievalEngine(
        embedder=_StubEmbedder(),
        index=_Index(),
        reranker=_BrokenReranker(),
        top_k=5,
        rerank_top_n=1,
    )
    assert [c["id"] for c in engine.retrieve("q")] == ["a"]


def test_federated_retrieval_falls_back_when_reranker_fails():
    from core.federated_search import SearchResult
    from core.retrieval_engine import RetrievalEngine

    class _Fed:
        def list_indexes(self):
            return [{"name": "x"}]

        def search(self, query, top_k=10):
            return [
                SearchResult(content="A", source="a.py", index_name="x", score=0.9),
                SearchResult(content="B", source="b.py", index_name="x", score=0.5),
            ]

    class _BrokenReranker:
        enabled = True

        def rerank(self, query, documents, top_n=10):
            raise RuntimeError("bad response")

    engine = RetrievalEngine(
        embedder=_StubEmbedder(),
        index=None,
        reranker=_BrokenReranker(),
        rerank_top_n=1,
        federated=_Fed(),
    )
    assert [c["content"] for c in engine.retrieve("q")] == ["A"]


def test_orchestrator_timeout_does_not_wait_for_the_worker():
    from core.orchestrator import Orchestrator

    release = threading.Event()

    class _SlowRetriever:
        def retrieve(self, question):
            release.wait(5.0)
            return []

    orch = Orchestrator(_SlowRetriever(), runtime=None, timeout=0.2)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="exceeded"):
            orch.answer("q")
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert elapsed < 2.0


# ---------------------------------------------------------------------------
# Eval guard
# ---------------------------------------------------------------------------

def test_benchmark_hash_survives_line_ending_conversion(tmp_path):
    from core.eval_guard import save_hashes, verify_hashes

    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir()
    bench = eval_dir / "benchmark_set.json"
    manifest = tmp_path / "hashes.json"
    lf = b'[\n  {"id": 1, "question": "q"}\n]\n'
    crlf = lf.replace(b"\n", b"\r\n")

    # Sealed with CRLF, checked out with LF (the state of this repo).
    bench.write_bytes(crlf)
    save_hashes(str(eval_dir), hash_path=str(manifest))
    bench.write_bytes(lf)
    assert verify_hashes(str(eval_dir), hash_path=str(manifest)) is None

    # Sealed with LF, checked out with CRLF.
    save_hashes(str(eval_dir), hash_path=str(manifest))
    bench.write_bytes(crlf)
    assert verify_hashes(str(eval_dir), hash_path=str(manifest)) is None

    # A real content change is still caught.
    bench.write_bytes(lf.replace(b'"q"', b'"changed"'))
    error = verify_hashes(str(eval_dir), hash_path=str(manifest))
    assert error is not None and "tampered" in error


# ---------------------------------------------------------------------------
# Experience replay
# ---------------------------------------------------------------------------

_CODE_ANSWER = (
    "def parse_config(path):\n"
    "    import yaml\n"
    "    return yaml.safe_load(open(path))  # padding padding padding"
)


def test_experience_retrieve_requires_keyword_overlap(tmp_path):
    from core.experience_replay import ExperienceStore

    store = ExperienceStore(str(tmp_path / "exp.db"))
    assert store.store("e1", "how to parse yaml config file", _CODE_ANSWER, ["a.py"], 0.9)

    assert store.retrieve("kubernetes pod networking latency") == []
    assert [e.exp_id for e in store.retrieve("parse yaml settings")] == ["e1"]


def test_experience_retrieve_scores_rows_beyond_the_top_100(tmp_path):
    from core.experience_replay import ExperienceStore

    store = ExperienceStore(str(tmp_path / "exp.db"))
    for i in range(120):
        store.store(f"hi{i}", f"topic{i} zebra{i}", _CODE_ANSWER, [], 0.95)
    store.store("needle", "unique_needle_keyword haystack", _CODE_ANSWER, [], 0.61)

    found = store.retrieve("unique_needle_keyword haystack", top_k=3)
    assert [e.exp_id for e in found] == ["needle"]


# ---------------------------------------------------------------------------
# AST graph
# ---------------------------------------------------------------------------

def _write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _make_pkg(root):
    _write(
        root / "pkg" / "a.py",
        "def helper():\n    return 1\n\n"
        "class A:\n    def close(self):\n        return 1\n\n"
        "class B:\n    def close(self):\n        return 2\n\n"
        "async def fetch():\n    return helper()\n",
    )
    _write(
        root / "pkg" / "b.py",
        "from pkg.a import helper\n\n\ndef caller():\n    return helper()\n",
    )


def test_blast_radius_finds_cross_file_callers(tmp_path, monkeypatch):
    from core.ast_graph import ASTGraph

    proj = tmp_path / "proj"
    _make_pkg(proj)
    monkeypatch.chdir(proj)

    graph = ASTGraph(str(tmp_path / "ast.db"))
    graph.index_directory("pkg")

    assert [r["file"] for r in graph.blast_radius("pkg/a.py")] == ["pkg/b.py"]
    assert graph.blast_radius("pkg/b.py") == []


def test_index_directory_ignores_dot_components_above_the_root(tmp_path, monkeypatch):
    from core.ast_graph import ASTGraph

    proj = tmp_path / "proj"
    _make_pkg(proj)
    _write(proj / "pkg" / ".hidden" / "skipped.py", "def nope():\n    pass\n")

    # Relative path that climbs with "..".
    monkeypatch.chdir(proj / "pkg")
    graph = ASTGraph(str(tmp_path / "ast_rel.db"))
    assert graph.index_directory("../pkg") > 0

    # Absolute path below a dot-directory.
    dotted = tmp_path / ".venvs" / "proj"
    _make_pkg(dotted)
    graph_abs = ASTGraph(str(tmp_path / "ast_abs.db"))
    assert graph_abs.index_directory(str(dotted / "pkg")) > 0

    # Dot-directories inside the indexed tree are still skipped.
    conn = sqlite3.connect(str(tmp_path / "ast_rel.db"))
    try:
        names = {row[0] for row in conn.execute("SELECT name FROM nodes")}
    finally:
        conn.close()
    assert "nope" not in names


def test_ast_graph_keeps_async_functions_and_same_named_methods(tmp_path, monkeypatch):
    from core.ast_graph import ASTGraph

    proj = tmp_path / "proj"
    _make_pkg(proj)
    monkeypatch.chdir(proj)

    graph = ASTGraph(str(tmp_path / "ast.db"))
    returned = graph.index_file("pkg/a.py")

    conn = sqlite3.connect(str(tmp_path / "ast.db"))
    try:
        funcs = conn.execute(
            "SELECT name, line_start FROM nodes WHERE kind = 'function' ORDER BY line_start"
        ).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    finally:
        conn.close()

    assert funcs == [("helper", 1), ("close", 5), ("close", 9), ("fetch", 12)]
    assert returned == total
    # The async function's call edge is recorded too.
    assert {c["name"] for c in graph.find_callers("helper")} == {"fetch"}


# ---------------------------------------------------------------------------
# Download manager
# ---------------------------------------------------------------------------

def _downloader(tmp_path, handler, **kwargs):
    from core.download_manager import DownloadManager

    kwargs.setdefault("max_retries", 3)
    kwargs.setdefault("retry_delay_s", 0.01)
    downloader = DownloadManager(tmp_path / "cache", **kwargs)
    downloader._client.close()
    downloader._client = httpx.Client(transport=httpx.MockTransport(handler))
    return downloader


def test_download_does_not_retry_non_retryable_status(tmp_path):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(404, text="nope", request=request)

    with _downloader(tmp_path, handler) as downloader:
        result = downloader.download_file("https://example.invalid/missing.bin", "m/missing.bin")

    assert result.ok is False
    assert len(calls) == 1
    assert result.attempts == 1


def test_download_still_retries_retryable_status(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, text="busy", request=request)
        return httpx.Response(200, content=b"payload", request=request)

    with _downloader(tmp_path, handler) as downloader:
        result = downloader.download_file("https://example.invalid/f.bin", "m/f.bin")

    assert result.ok is True
    assert len(calls) == 3
    assert result.path.read_bytes() == b"payload"


def test_sha_mismatch_keeps_existing_file_and_downloads_once(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, content=b"corrupt bytes", request=request)

    with _downloader(tmp_path, handler) as downloader:
        final = downloader.cache_root / "m" / "f.bin"
        final.parent.mkdir(parents=True)
        final.write_bytes(b"known good copy")

        result = downloader.download_file(
            "https://example.invalid/f.bin",
            "m/f.bin",
            expected_sha256="00" * 32,
            overwrite=True,
        )
        quarantine = downloader.cache_root / "_staging" / "quarantine" / "m"

        assert result.ok is False
        assert "sha256 mismatch" in result.error
        assert len(calls) == 1
        assert final.read_bytes() == b"known good copy"
        assert sorted(p.name for p in quarantine.iterdir()) == ["f.bin", "f.bin.reason"]


def test_http_416_completion_is_recorded_in_ledger(tmp_path):
    def handler(request):
        return httpx.Response(416, request=request)

    with _downloader(tmp_path, handler) as downloader:
        part = downloader._staging.incoming_path("r/file.txt")
        part.write_bytes(b"complete body")

        result = downloader.download_file("https://example.invalid/file.txt", "r/file.txt")

        assert result.ok is True
        assert result.path.read_bytes() == b"complete body"
        record = downloader._ledger.latest_success("r/file.txt")
        assert record is not None
        assert record.bytes_written == len(b"complete body")


@pytest.mark.parametrize(
    "bad",
    ["../escaped.bin", "a/../../escaped.bin", "C:/jcoder_qa_must_not_exist/x.txt"],
)
def test_download_rejects_paths_outside_cache_root(tmp_path, bad):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, content=b"x", request=request)

    with _downloader(tmp_path, handler) as downloader:
        with pytest.raises(ValueError, match="unsafe"):
            downloader.download_file("https://example.invalid/f.bin", bad)

    assert calls == []
    assert not (tmp_path / "escaped.bin").exists()


def test_download_accepts_ordinary_relative_paths():
    from pathlib import Path

    from core.download_manager import _to_relative_path

    assert _to_relative_path("nested/file.txt") == "nested/file.txt"
    assert _to_relative_path(Path("nested") / "file.txt") == "nested/file.txt"
    assert _to_relative_path("/nested/file.txt") == "nested/file.txt"


# ---------------------------------------------------------------------------
# Knowledge graph
# ---------------------------------------------------------------------------

def _relations(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return set(
            conn.execute(
                "SELECT source_id, target_id, relation_type FROM relations"
            ).fetchall()
        )
    finally:
        conn.close()


_KG_CHUNKS = [
    {
        "id": "1",
        "source_path": "a.py",
        "content": (
            "def first():\n    return 1\n\n"
            "def second():\n    return 2\n\n"
            "def uses_later():\n    return defined_later()\n"
        ),
    },
    {"id": "2", "source_path": "b.py", "content": "def defined_later():\n    return 3\n"},
]


def test_kg_definition_is_not_recorded_as_a_call(tmp_path):
    from core.knowledge_graph import CodeKnowledgeGraph

    kg = CodeKnowledgeGraph(str(tmp_path / "kg.db"))
    kg.build_from_chunks(_KG_CHUNKS)
    rels = _relations(tmp_path / "kg.db")

    assert ("a.py::first", "a.py::second", "calls") not in rels
    assert ("a.py::second", "a.py::uses_later", "calls") not in rels


def test_kg_resolves_calls_to_entities_from_later_chunks(tmp_path):
    from core.knowledge_graph import CodeKnowledgeGraph

    kg = CodeKnowledgeGraph(str(tmp_path / "kg.db"))
    kg.build_from_chunks(_KG_CHUNKS)

    assert ("a.py::uses_later", "b.py::defined_later", "calls") in _relations(tmp_path / "kg.db")


def test_kg_query_fills_top_k_past_non_entity_nodes(tmp_path):
    from core.knowledge_graph import CodeKnowledgeGraph

    kg = CodeKnowledgeGraph(str(tmp_path / "kg.db"))
    kg.build_from_chunks([
        {
            "id": "1",
            "source_path": "a.py",
            "content": (
                "from x import widget_one\n"
                "from x import widget_two\n"
                "from x import widget_three\n"
            ),
        }
    ])

    # The hub node "a.py::*" outranks every seed but is not an entity.
    results = kg.query("widget", top_k=1)
    assert len(results) == 1
    assert results[0]["name"].startswith("widget_")


def test_kg_build_does_not_open_a_connection_per_row(tmp_path):
    from core.knowledge_graph import CodeKnowledgeGraph

    kg = CodeKnowledgeGraph(str(tmp_path / "kg.db"))
    opened = []
    real_connect = kg._connect

    def counting_connect():
        opened.append(1)
        return real_connect()

    kg._connect = counting_connect
    chunks = [
        {
            "id": str(i),
            "source_path": f"f{i}.py",
            "content": "\n".join(
                f"def fn_{i}_{j}():\n    return fn_{i}_{(j + 1) % 5}()" for j in range(5)
            ),
        }
        for i in range(6)
    ]
    stats = kg.build_from_chunks(chunks)

    assert stats["entities"] == 30
    assert stats["relations"] == 30
    assert len(opened) <= 5


# ---------------------------------------------------------------------------
# Research helpers
# ---------------------------------------------------------------------------

class _StubRuntime:
    def __init__(self, reply="SUPPORTS"):
        self.reply = reply

    def generate(self, **kwargs):
        return self.reply


def test_source_scorer_handles_null_fields():
    from core.source_scorer import SourceScorer

    paper = {"title": None, "abstract": None, "source": None, "url": None}
    for scorer in (SourceScorer(runtime=None), SourceScorer(runtime=_StubRuntime("0.8"))):
        score = scorer.score(paper, "retrieval augmented generation")
        assert 0.0 <= score.composite <= 1.0

    assert SourceScorer(runtime=_StubRuntime("0.8")).score(paper, "q").relevance == 0.8


def test_claim_verifier_handles_null_abstract_with_runtime():
    from core.claim_verifier import ClaimVerifier

    verifier = ClaimVerifier(
        runtime=_StubRuntime("SUPPORTS"),
        fetch_fn=lambda q: [
            {"title": "One", "abstract": None},
            {"title": "Two", "abstract": None, "snippet": "from snippet"},
        ],
    )
    result = verifier.verify("transformers improve translation")
    assert len(result.corroborating_sources) == 2
    assert result.verified is True


def test_claim_verifier_heuristic_handles_null_abstract():
    from core.claim_verifier import ClaimVerifier

    verifier = ClaimVerifier(
        runtime=None,
        fetch_fn=lambda q: [
            {"title": "transformers improve translation quality", "abstract": None},
        ],
    )
    result = verifier.verify("transformers improve translation quality")
    assert len(result.corroborating_sources) == 1


def test_triage_counts_multiword_high_signal_keywords():
    from core.layered_triage import LayeredTriage

    triage = LayeredTriage()
    plain = triage._satellite_pass([{"title": "A plain system", "year": 2020}], "zzz")[0]
    multi = triage._satellite_pass(
        [{"title": "A state-of-the-art self-improving meta-learning system", "year": 2020}],
        "zzz",
    )[0]
    # Substrings of longer words must not count ("rag" inside "storage").
    inner = triage._satellite_pass([{"title": "A storage average system", "year": 2020}], "zzz")[0]

    assert multi.satellite_score == pytest.approx(plain.satellite_score + 0.20, abs=1e-3)
    assert inner.satellite_score == plain.satellite_score


# ---------------------------------------------------------------------------
# Code tree
# ---------------------------------------------------------------------------

def test_code_tree_does_not_return_failed_generation_as_answer():
    from core.code_tree import CodeTreeSearch

    calls = []

    def exploding(problem, strategy):
        calls.append(strategy)
        raise RuntimeError("connection refused")

    result = CodeTreeSearch(exploding, beam_width=3, max_depth=3).search("sort a list")

    assert result.answer == ""
    assert result.selected_score == 0.0
    assert result.total_nodes == 3
    assert len(calls) == 3  # failed nodes are not refined


def test_code_tree_prefers_real_code_over_failed_generation():
    from core.code_tree import CodeTreeSearch

    good = "def sort_list(items):\n    return sorted(items)\n"

    def flaky(problem, strategy):
        if strategy == "direct implementation":
            return good
        raise RuntimeError("connection refused")

    result = CodeTreeSearch(flaky, beam_width=3, max_depth=1).search("sort a list")
    assert result.answer == good


# ---------------------------------------------------------------------------
# SQLite owners / stores
# ---------------------------------------------------------------------------

def test_sqlite_owner_releases_connections_of_finished_threads(tmp_path):
    from core.sqlite_owner import SQLiteConnectionOwner

    owner = SQLiteConnectionOwner(tmp_path / "own.db")
    try:
        owner.connect().execute("CREATE TABLE IF NOT EXISTS t (x)")
        owner.connect().commit()

        def work():
            owner.connect().execute("SELECT 1").fetchall()

        peak = 0
        for _ in range(40):
            thread = threading.Thread(target=work)
            thread.start()
            thread.join()
            peak = max(peak, len(owner._registry._all_conns))

        # 41 threads used the owner; finished ones are swept in batches.
        assert peak <= owner._registry._PRUNE_THRESHOLD
        # The calling thread's own connection is untouched.
        owner.connect().execute("INSERT INTO t VALUES (1)")
        owner.connect().commit()
        assert owner.connect().execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
    finally:
        owner.close()


def test_telemetry_close_closes_connections_from_other_threads(tmp_path):
    from core.telemetry import TelemetryStore

    store = TelemetryStore(str(tmp_path / "tel.db"))
    outcome = {}
    ready = threading.Event()
    closed = threading.Event()

    def worker():
        conn = store._connect()
        store.recent(1)
        ready.set()
        closed.wait(5.0)
        try:
            conn.execute("SELECT 1")
            outcome["still_open"] = True
        except sqlite3.ProgrammingError:
            outcome["still_open"] = False

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert ready.wait(5.0)
        store.close()
    finally:
        closed.set()
        thread.join()

    assert outcome == {"still_open": False}
    # The store reopens on demand after close().
    assert store.recent(1) == []
    store.close()


def test_persistent_memory_search_survives_punctuation(tmp_path):
    from core.persistent_memory import PersistentMemory

    memory = PersistentMemory(db_path=tmp_path / "pm.db")
    try:
        memory.record_interaction(
            "s1",
            "How do I fix the import error in index_engine?",
            "Use a relative import and re-run the tests.",
        )
        for query in (
            "How do I fix the import error?",
            "import error.",
            "fix import-error",
            "what's the import error",
            'import "error"',
            "import AND error",
            "import (error)",
        ):
            assert len(memory.recall(query)) == 1, query
        # Still AND semantics: an unknown word excludes the row.
        assert memory.recall("banana import") == []
        assert memory.recall("?!") == []
    finally:
        memory.close()


def test_persistent_memory_restore_keeps_fts_index_consistent(tmp_path):
    from core.persistent_memory import MemoryEntry, SQLiteMemoryBackend

    backend = SQLiteMemoryBackend(tmp_path / "pm.db")
    try:
        backend.store(MemoryEntry("a", "s", "interaction", "alpha quicksort", "r1"))
        backend.store(MemoryEntry("b", "s", "interaction", "gamma heapsort", "r2"))
        backend.store(MemoryEntry("a", "s", "interaction", "beta mergesort", "r3"))

        conn = backend._conn
        stale = conn.execute(
            "SELECT rowid FROM memory_fts WHERE memory_fts MATCH 'quicksort'"
        ).fetchall()
        assert stale == []
        # Raises "database disk image is malformed" when the index has orphans.
        conn.execute("INSERT INTO memory_fts(memory_fts, rank) VALUES('integrity-check', 1)")
        assert [r.entry.query for r in backend.search("mergesort")] == ["beta mergesort"]
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 2
    finally:
        backend.close()


def test_session_summary_counts_every_entry(tmp_path):
    from core.persistent_memory import MemoryEntry, SQLiteMemoryBackend

    backend = SQLiteMemoryBackend(tmp_path / "pm.db")
    try:
        for i in range(130):
            backend.store(
                MemoryEntry(f"m{i}", "big", "interaction", f"q{i}", "r", quality_score=1.0)
            )
        assert backend.summarize_session("big")["entry_count"] == 130
    finally:
        backend.close()


def test_lessons_retrieve_survives_operators_and_hyphenated_category(tmp_path):
    from core.lessons_index import LessonsIndex

    lessons = LessonsIndex(str(tmp_path / "lessons.fts5.db"))
    lessons.store_attempt(
        "Implement binary search over a sorted array",
        "def bs(a, t):\n    return -1",
        True,
        category="array",
    )

    assert len(lessons.retrieve("binary search sorted array", category="array")) == 1
    assert len(lessons.retrieve("binary search sorted array", category="dynamic-programming")) == 1
    assert len(lessons.retrieve("Return the index if found AND the array is sorted")) == 1
    assert len(lessons.retrieve("search NOT found")) == 1
    assert lessons.retrieve("zebra giraffe") == []
