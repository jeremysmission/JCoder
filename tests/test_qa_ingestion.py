"""Regression tests for defects found in the ingestion/ and tools/ QA review.

Plain pytest: no model, no GPU, no network. Every file and database lives
under tmp_path.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from core.config import StorageConfig
from ingestion.corpus_pipeline import CorpusPipeline
from ingestion.dedup import MinHashDedup


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _storage(tmp_path: Path) -> StorageConfig:
    idx = tmp_path / "store" / "indexes"
    idx.mkdir(parents=True, exist_ok=True)
    return StorageConfig(data_dir=str(tmp_path / "store"), index_dir=str(idx))


def _md_dir(tmp_path: Path, n: int, name: str = "src") -> Path:
    src = tmp_path / name
    src.mkdir()
    for i in range(n):
        (src / f"doc{i:03d}.md").write_text(
            f"# Doc {i}\n\nUnique body number {i} about subject {i * 7919} "
            f"alpha{i} beta{i} gamma{i} delta{i}.\n",
            encoding="utf-8", newline="\n")
    return src


def _meta(storage: StorageConfig, name: str) -> list:
    path = os.path.join(storage.index_dir, name + ".meta.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fts_rows(storage: StorageConfig, name: str) -> int:
    conn = sqlite3.connect(os.path.join(storage.index_dir, name + ".fts5.db"))
    try:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _indexed_files(storage: StorageConfig, name: str) -> set:
    return {os.path.basename(m["source_path"]) for m in _meta(storage, name)}


def _checkpoint(storage: StorageConfig, name: str) -> set:
    path = os.path.join(storage.data_dir, "checkpoints",
                        f"{name}_checkpoint.json")
    with open(path, "r", encoding="utf-8") as f:
        return {os.path.basename(p) for p in json.load(f)}


class _OneHotEmbedder:
    """Deterministic stand-in for the embedding engine (no model)."""

    def __init__(self, dimension: int = 32, fail_on_calls=()):
        self.dimension = dimension
        self.fail_on_calls = set(fail_on_calls)
        self.calls = 0
        self.slots: dict = {}

    def vector(self, text: str) -> np.ndarray:
        slot = self.slots.setdefault(text, len(self.slots))
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[slot] = 1.0
        return vec

    def embed(self, texts):
        self.calls += 1
        if self.calls in self.fail_on_calls:
            raise RuntimeError("embedding server hiccup")
        return np.stack([self.vector(t) for t in texts])


class _InterruptingScanner:
    """PII-scanner stand-in that aborts the run on a marked file."""

    class _Result:
        def __init__(self, text):
            self.findings = []
            self.clean_text = text

    def scan(self, text):
        if "STOP-HERE" in text:
            raise KeyboardInterrupt()
        return self._Result(text)


# ---------------------------------------------------------------------------
# corpus_pipeline: resume / checkpoint / dedup / embedding failure
# ---------------------------------------------------------------------------

class TestPipelineResume:

    def test_resume_keeps_chunks_of_checkpointed_files(self, tmp_path):
        """A resumed run must add to the saved index, not replace it."""
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 5)
        CorpusPipeline(storage_config=st).ingest_markdown_docs(
            str(src), "docs", max_files=3)
        assert len(_indexed_files(st, "docs")) == 3

        CorpusPipeline(storage_config=st).ingest_markdown_docs(str(src), "docs")
        assert len(_indexed_files(st, "docs")) == 5
        assert _fts_rows(st, "docs") == len(_meta(st, "docs"))

        # Nothing new to ingest: the index must survive untouched.
        s3 = CorpusPipeline(storage_config=st).ingest_markdown_docs(
            str(src), "docs")
        assert s3.files_processed == 0 and s3.files_skipped == 5
        assert len(_indexed_files(st, "docs")) == 5
        assert _fts_rows(st, "docs") == len(_meta(st, "docs"))

    def test_resume_keeps_vectors_aligned(self, tmp_path):
        """Resumed dense index: FAISS row i is still metadata[i]."""
        from core.index_engine import IndexEngine
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 6)
        emb = _OneHotEmbedder()
        for max_files in (2, 0):
            CorpusPipeline(embedding_engine=emb, storage_config=st,
                           batch_size=2, dimension=emb.dimension,
                           ).ingest_markdown_docs(str(src), "docs",
                                                  max_files=max_files)
        eng = IndexEngine(dimension=emb.dimension, storage=st)
        eng.load("docs")
        try:
            assert eng.index.ntotal == len(eng.metadata) == 6
            for meta in eng.metadata:
                hits = eng.search_vectors(emb.vector(meta["content"]), 1)
                assert eng.metadata[hits[0][0]]["content"] == meta["content"]
        finally:
            eng.close()

    def test_checkpoint_without_index_reingests(self, tmp_path):
        """A checkpoint whose index is gone must not skip every file."""
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 4)
        CorpusPipeline(storage_config=st).ingest_markdown_docs(str(src), "docs")
        for ext in (".meta.json", ".fts5.db", ".faiss"):
            path = os.path.join(st.index_dir, "docs" + ext)
            if os.path.exists(path):
                os.remove(path)
        stats = CorpusPipeline(storage_config=st).ingest_markdown_docs(
            str(src), "docs")
        assert stats.files_processed == 4
        assert len(_indexed_files(st, "docs")) == 4

    def test_interrupted_run_checkpoint_matches_saved_index(self, tmp_path):
        """Files listed in a checkpoint must have their chunks on disk."""
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 6)
        marked = src / "doc004.md"
        good = marked.read_text(encoding="utf-8")
        marked.write_text(good + "STOP-HERE\n", encoding="utf-8", newline="\n")

        pipe = CorpusPipeline(storage_config=st,
                              pii_scanner=_InterruptingScanner())
        pipe._PERSIST_EVERY_FILES = 2
        with pytest.raises(KeyboardInterrupt):
            pipe.ingest_markdown_docs(str(src), "docs")

        done = _checkpoint(st, "docs")
        assert done == {"doc000.md", "doc001.md", "doc002.md", "doc003.md"}
        assert done <= _indexed_files(st, "docs")

        marked.write_text(good, encoding="utf-8", newline="\n")
        CorpusPipeline(storage_config=st).ingest_markdown_docs(str(src), "docs")
        assert len(_indexed_files(st, "docs")) == 6

    def test_full_rebuild_replaces_stale_checkpoint(self, tmp_path):
        """resume=False rebuilds; a later resume must not trust the old list."""
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 4)
        CorpusPipeline(storage_config=st).ingest_markdown_docs(str(src), "docs")
        CorpusPipeline(storage_config=st).ingest_markdown_docs(
            str(src), "docs", max_files=1, resume=False)
        assert len(_indexed_files(st, "docs")) == 1
        CorpusPipeline(storage_config=st).ingest_markdown_docs(str(src), "docs")
        assert len(_indexed_files(st, "docs")) == 4


class TestPipelineDedupState:

    def test_rebuild_ignores_persisted_dedup_of_replaced_index(self, tmp_path):
        """Dedup state on disk must not empty an index rebuilt from scratch."""
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 4)
        persist = str(tmp_path / "store" / "checkpoints" / "docs_dedup.json")
        for _ in range(2):
            stats = CorpusPipeline(
                storage_config=st, dedup=MinHashDedup(persist_path=persist),
            ).ingest_markdown_docs(str(src), "docs", resume=False)
            assert stats.chunks_created == 4
            assert len(_meta(st, "docs")) == 4

    def test_resume_still_dedups_against_earlier_files(self, tmp_path):
        """Resuming keeps the persisted dedup state (no duplicate re-added)."""
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 3)
        persist = str(tmp_path / "store" / "checkpoints" / "docs_dedup.json")
        CorpusPipeline(
            storage_config=st, dedup=MinHashDedup(persist_path=persist),
        ).ingest_markdown_docs(str(src), "docs")
        copy = (src / "doc000.md").read_text(encoding="utf-8")
        (src / "zz_copy.md").write_text(copy, encoding="utf-8", newline="\n")
        stats = CorpusPipeline(
            storage_config=st, dedup=MinHashDedup(persist_path=persist),
        ).ingest_markdown_docs(str(src), "docs")
        assert stats.files_processed == 1 and stats.chunks_created == 0
        assert len(_meta(st, "docs")) == 3


class TestPipelineEmbeddingFailure:

    def test_failed_batch_keeps_vectors_aligned_with_metadata(self, tmp_path):
        """A failed embedding batch must not shift later chunks' vectors."""
        from core.index_engine import IndexEngine
        st = _storage(tmp_path)
        src = _md_dir(tmp_path, 6)
        emb = _OneHotEmbedder(fail_on_calls={2})
        stats = CorpusPipeline(
            embedding_engine=emb, storage_config=st, batch_size=2,
            dimension=emb.dimension,
        ).ingest_markdown_docs(str(src), "docs")

        assert stats.chunks_created == 6
        assert stats.chunks_embedded == 4
        assert any("embedding failed" in e for e in stats.errors)

        eng = IndexEngine(dimension=emb.dimension, storage=st)
        eng.load("docs")
        try:
            assert eng.index.ntotal == len(eng.metadata) == 6
            # Chunks of the last (successful) batch still find themselves.
            for meta in eng.metadata[4:]:
                hits = eng.search_vectors(emb.vector(meta["content"]), 1)
                assert eng.metadata[hits[0][0]]["content"] == meta["content"]
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------

def _similar_pair():
    """Two texts whose estimated Jaccard lies between the cross-format
    threshold (0.6) and the default threshold (0.8)."""
    import random
    rng = random.Random(3)
    words = [f"w{i}" for i in range(4000)]
    base_words = rng.sample(words, 200)
    base = " ".join(base_words)
    variant = " ".join(base_words[:165] + rng.sample(words, 35))
    d = MinHashDedup()
    sim = MinHashDedup.jaccard_similarity(
        d._minhash(d._shingle(base)), d._minhash(d._shingle(variant)))
    assert 0.6 <= sim < 0.8, sim
    return base, variant


class TestDedup:

    def test_stem_rule_skips_chunks_of_the_same_file(self):
        base, variant = _similar_pair()
        d = MinHashDedup()
        assert d.add(base, source_path="repo/src/handlers.py") is True
        assert d.add(variant, source_path="repo/src/handlers.py") is True
        assert d.stats().cross_format_dupes == 0

    def test_stem_rule_skips_same_named_files_of_one_format(self):
        base, variant = _similar_pair()
        d = MinHashDedup()
        assert d.add(base, source_path="a/README.md") is True
        assert d.add(variant, source_path="b/README.md") is True

    def test_stem_rule_still_catches_other_formats(self):
        base, variant = _similar_pair()
        d = MinHashDedup()
        assert d.add(base, source_path="docs/report.docx") is True
        assert d.add(variant, source_path="docs/report.pdf") is False
        assert d.stats().cross_format_dupes == 1

    def test_stem_rule_survives_save_and_load(self, tmp_path):
        base, variant = _similar_pair()
        persist = str(tmp_path / "dedup.json")
        d1 = MinHashDedup(persist_path=persist)
        assert d1.add(base, source_path="a/notes.md") is True
        d1.save()
        d2 = MinHashDedup(persist_path=persist)
        assert d2.add(variant, source_path="b/notes.md") is True
        d3 = MinHashDedup(persist_path=persist)
        assert d3.add(variant, source_path="b/notes.pdf") is False

    def test_pipeline_keeps_similar_sections_of_one_file(self, tmp_path):
        base, variant = _similar_pair()
        st = _storage(tmp_path)
        src = tmp_path / "src"
        src.mkdir()
        (src / "notes.md").write_text(
            f"## One\n{base}\n\n## Two\n{variant}\n",
            encoding="utf-8", newline="\n")
        stats = CorpusPipeline(
            storage_config=st, dedup=MinHashDedup(),
        ).ingest_markdown_docs(str(src), "docs")
        assert stats.chunks_created == 2

    def test_text_that_normalizes_to_nothing_is_not_merged(self):
        d = MinHashDedup()
        assert d.add("42\n17\n") is True
        assert d.add("1999\n2024\n") is True      # different numbers: kept
        assert d.add("42\n17\n") is False         # same text again: dropped

    def test_result_dedup_keeps_distinct_numeric_results(self):
        from ingestion.result_dedup import deduplicate_results
        results = [{"content": "42"}, {"content": "1999"}, {"content": "42"}]
        assert [r["content"] for r in deduplicate_results(results)] == [
            "42", "1999"]

    def test_corrupt_state_file_does_not_crash(self, tmp_path):
        persist = tmp_path / "dedup.json"
        for damaged in ('{"content_hashes": ["ab', "[]",
                        '{"num_perm": 128, "content_hashes": []}'):
            persist.write_text(damaged, encoding="utf-8")
            d = MinHashDedup(persist_path=str(persist))
            assert d.add("still works after a damaged state file") is True

    def test_save_replaces_state_file_atomically(self, tmp_path, monkeypatch):
        persist = tmp_path / "dedup.json"
        d = MinHashDedup(persist_path=str(persist))
        d.add("first run content alpha bravo charlie")
        d.save()
        before = persist.read_text(encoding="utf-8")

        def boom(*_a, **_k):
            raise OSError("disk full")

        d.add("second run content delta echo foxtrot")
        monkeypatch.setattr(json, "dumps", boom)
        with pytest.raises(OSError):
            d.save()
        monkeypatch.undo()
        assert persist.read_text(encoding="utf-8") == before
        assert json.loads(before)["stats"]["unique"] == 1


# ---------------------------------------------------------------------------
# pii_scanner
# ---------------------------------------------------------------------------

class TestPIIScanner:

    def test_many_findings_scan_in_linear_time(self):
        import time
        from ingestion.pii_scanner import PIIScanner
        text = "\n".join(
            f'mail{i}@corp{i}.io  tok = "aB3dE5gH7jK9mN1pQ3sT5vW7yZ{i:04d}"'
            for i in range(1500))
        t0 = time.perf_counter()
        result = PIIScanner().scan(text)
        elapsed = time.perf_counter() - t0
        assert len(result.findings) == 1500
        assert [f.line for f in result.findings[:3]] == [1, 2, 3]
        assert elapsed < 20, f"scan took {elapsed:.1f}s"

    def test_long_token_without_at_sign_scans_in_linear_time(self):
        import time
        from ingestion.pii_scanner import PIIScanner
        t0 = time.perf_counter()
        result = PIIScanner().scan("x" * 200000)
        elapsed = time.perf_counter() - t0
        assert result.is_clean
        assert elapsed < 20, f"scan took {elapsed:.1f}s"

    def test_email_still_detected_and_redacted(self):
        from ingestion.pii_scanner import PIIScanner
        result = PIIScanner().scan("contact: jane.doe+dev@corp-mail.io today")
        assert result.clean_text == "contact: [REDACTED_EMAIL] today"

    def test_redaction_replaces_only_the_secret_value(self):
        from ingestion.pii_scanner import PIIScanner
        result = PIIScanner().scan("pwd = 'd'\npassword = 'password'\n")
        assert result.clean_text == (
            "pwd = '[REDACTED_PASSWORD]'\npassword = '[REDACTED_PASSWORD]'\n")

    def test_password_pattern_does_not_span_lines(self):
        from ingestion.pii_scanner import PIIScanner
        code = ('pw = getpass("Password: ")\n'
                'user = input("Name: ")\nprint(user)\n')
        result = PIIScanner().scan(code)
        assert result.clean_text == code


# ---------------------------------------------------------------------------
# parsers / sanitizer
# ---------------------------------------------------------------------------

def _ppt_record(rec_type: int, payload: bytes, container: bool = False) -> bytes:
    import struct
    return struct.pack("<HHI", 0x000F if container else 0x0000,
                       rec_type, len(payload)) + payload


class TestParsers:

    def test_ppt_text_inside_containers_is_extracted(self):
        from ingestion.office_ppt_parser import PptParser
        chars = _ppt_record(0x0FA0, "Quarterly results".encode("utf-16-le"))
        ansi = _ppt_record(0x0FA8, b"Revenue up")
        top = _ppt_record(0x0FA8, b"Top level")
        slide = _ppt_record(0x0FF0, chars + ansi, container=True)
        document = _ppt_record(0x03E8, slide, container=True)
        assert PptParser._extract_ppt_text_records(document + top) == [
            "Quarterly results", "Revenue up", "Top level"]

    def test_ppt_truncated_stream_does_not_crash(self):
        from ingestion.office_ppt_parser import PptParser
        chars = _ppt_record(0x0FA8, b"kept text")
        data = _ppt_record(0x03E8, chars, container=True) + b"\x0f\x00\xe8"
        assert PptParser._extract_ppt_text_records(data) == ["kept text"]

    def test_sanitizer_keeps_prose_after_the_word_signed(self):
        from ingestion.sanitizer import SanitizationStats
        from ingestion.sanitizer_text import _strip_pii
        stats = SanitizationStats()
        text = "A signed integer overflow is undefined behaviour in C."
        assert _strip_pii(text, stats) == text
        assert "Jane" not in _strip_pii("Approved and signed, Jane Doe", stats)


_POSTS_XML = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" Title="Python merge dicts" Tags="&lt;python&gt;&lt;dict&gt;" AcceptedAnswerId="2" />
  <row Id="2" PostTypeId="2" ParentId="1" Score="10" CreationDate="2024-01-01T00:00:00.000" Body="&lt;p&gt;Use unpacking.&lt;/p&gt;&lt;pre&gt;&lt;code&gt;{**a, **b}
&lt;/code&gt;&lt;/pre&gt;" />
</posts>
"""


class TestSanitizer:

    @staticmethod
    def _run(tmp_path, raw):
        from ingestion.sanitizer import SanitizationConfig, SanitizationPipeline
        clean = tmp_path / "clean"
        pipeline = SanitizationPipeline(SanitizationConfig(
            enabled=True, clean_archive_dir=str(clean),
            langdetect_threshold=0.8))
        _run_dir, stats, _log = pipeline.run(str(raw), index_name="qa")
        return clean, stats

    def test_zipped_stackexchange_posts_are_processed(self, tmp_path):
        import zipfile
        raw = tmp_path / "raw"
        se = raw / "stackexchange"
        se.mkdir(parents=True)
        with zipfile.ZipFile(se / "askubuntu.zip", mode="w") as zf:
            zf.writestr("Posts.xml", _POSTS_XML)
        clean, stats = self._run(tmp_path, raw)
        assert stats.entries_written == 1, (stats.skipped_files, stats.errors)
        produced = [p for p in clean.rglob("*.md") if "askubuntu_q1" in p.name]
        assert produced, [p.name for p in clean.rglob("*.md")]
        assert not list(clean.glob("jcoder_arc_*"))

    def test_unhandled_file_type_is_reported(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        (raw / "dump.zst").write_bytes(b"\x28\xb5\x2f\xfd" + b"\x00" * 16)
        _clean, stats = self._run(tmp_path, raw)
        assert any("dump.zst" in s for s in stats.skipped_files), \
            stats.skipped_files


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------

def _load_tool(name: str):
    """Import tools/<name>.py (tools/ is not a package)."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_qa_tool_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fts_count(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


class TestTools:

    def test_importing_two_tools_keeps_stdout_usable(self):
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        code = (
            "import gc, importlib.util, sys\n"
            "def load(n):\n"
            "    s = importlib.util.spec_from_file_location(n, 'tools/' + n + '.py')\n"
            "    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
            "for n in ('fts5_demo', 'wiki_builder_v2', 'build_faiss_indexes'):\n"
            "    load(n); gc.collect()\n"
            "print('stdout-still-open')\n"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                              capture_output=True, text=True, timeout=180,
                              env=env)
        assert proc.returncode == 0, proc.stderr[-800:]
        assert "stdout-still-open" in proc.stdout

    def test_fts5_demo_as_script_indexes_source_code(self, tmp_path):
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        code = (
            "import runpy, sys\n"
            "sys.path[:] = [p for p in sys.path if p not in ('', '.')]\n"
            "ns = runpy.run_path(sys.argv[1], run_name='fts5_demo_probe')\n"
            "print('py-indexed' if '.py' in ns['INDEX_EXTENSIONS'] else 'py-missing')\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", code, str(root / "tools" / "fts5_demo.py")],
            cwd=str(tmp_path), capture_output=True, text=True, timeout=180,
            env=env)
        assert proc.returncode == 0, proc.stderr[-800:]
        assert "py-indexed" in proc.stdout

    def test_fts5_demo_warns_about_unreadable_file(self, tmp_path, monkeypatch,
                                                   capsys):
        demo = _load_tool("fts5_demo")
        (tmp_path / "good.md").write_text("readable file content " * 5,
                                          encoding="utf-8")
        (tmp_path / "locked.md").write_text("unreadable file content " * 5,
                                            encoding="utf-8")
        real_read = Path.read_text

        def fake_read(self, *a, **k):
            if self.name == "locked.md":
                raise PermissionError("access denied")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", fake_read)
        chunks = list(demo.crawl_and_chunk(str(tmp_path)))
        monkeypatch.undo()
        err = capsys.readouterr().err
        assert {c["source_path"] for c in chunks} == {"good.md"}
        assert "[WARN]" in err and "locked.md" in err and "access denied" in err
        assert err.isascii()

    def test_wiki_builder_warns_about_unreadable_file(self, tmp_path,
                                                      monkeypatch, capsys):
        wiki = _load_tool("wiki_builder_v2")
        (tmp_path / "good.md").write_text("# Good\nreadable text here\n",
                                          encoding="utf-8")
        (tmp_path / "locked.md").write_text("# Locked\nhidden text\n",
                                            encoding="utf-8")
        real_read = Path.read_text

        def fake_read(self, *a, **k):
            if self.name == "locked.md":
                raise PermissionError("access denied")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", fake_read)
        entries = wiki.crawl(str(tmp_path))
        monkeypatch.undo()
        err = capsys.readouterr().err
        by_name = {e.filename: e for e in entries}
        assert by_name["good.md"].content
        assert by_name["locked.md"].summary == "(could not read)"
        assert "[WARN]" in err and "locked.md" in err and "access denied" in err
        assert err.isascii()

    def test_pending_ingest_keeps_index_when_run_yields_nothing(
            self, tmp_path, monkeypatch):
        iap = _load_tool("ingest_all_pending")
        monkeypatch.setattr(iap, "INDEX_DIR", tmp_path)
        builder = iap.FTS5Builder("demo")
        builder.add("first build content with enough characters", "src:0")
        assert builder.finish()[0] == 1
        db = tmp_path / "demo.fts5.db"
        assert _fts_count(db) == 1

        # A second build that reads nothing must not wipe the index.
        iap.FTS5Builder("demo").finish()
        assert _fts_count(db) == 1

        # An interrupted build (never finished) must not touch it either.
        abandoned = iap.FTS5Builder("demo")
        abandoned.add("half-finished build content, never committed", "src:1")
        abandoned.conn.close()
        assert _fts_count(db) == 1

        # A completed build replaces it.
        again = iap.FTS5Builder("demo")
        again.add("replacement content number one, long enough", "src:2")
        again.add("replacement content number two, long enough", "src:3")
        assert again.finish()[0] == 2
        assert _fts_count(db) == 2
        assert not (tmp_path / "demo.fts5.db.building").exists()

    def test_pending_ingest_empty_run_creates_no_index(self, tmp_path,
                                                       monkeypatch):
        iap = _load_tool("ingest_all_pending")
        monkeypatch.setattr(iap, "INDEX_DIR", tmp_path)
        assert iap.FTS5Builder("empty").finish() == (0, 0.0)
        assert not (tmp_path / "empty.fts5.db").exists()

    def test_pending_ingest_jsonl_skips_non_object_lines(self, tmp_path):
        iap = _load_tool("ingest_all_pending")
        path = tmp_path / "data.jsonl"
        path.write_text('[1, 2, 3]\n"text"\n42\n\n{"q": "kept question"}\n',
                        encoding="utf-8", newline="\n")
        rows = list(iap._read_jsonl_texts(path, ["q"]))
        assert [text for _id, text in rows] == ["kept question"]

    def test_ingest_datasets_tolerates_blank_and_bad_lines(self, tmp_path,
                                                           monkeypatch):
        ds = _load_tool("ingest_datasets")
        downloads = tmp_path / "downloads"
        (downloads / "ds1000").mkdir(parents=True)
        good = json.dumps({"prompt": "How do I pivot a DataFrame?",
                           "reference_code": "df.pivot()",
                           "metadata": {"library": "Pandas", "problem_id": 7}})
        (downloads / "ds1000" / "ds1000.jsonl").write_text(
            good + "\n\n{broken\n[1]\n", encoding="utf-8", newline="\n")
        monkeypatch.setattr(ds, "DOWNLOADS_DIR", str(downloads))
        index_dir = tmp_path / "indexes"
        index_dir.mkdir()
        result = ds.ingest_ds1000(str(index_dir))
        assert result.get("status") == "OK", result

    def test_faiss_discovery_survives_unreadable_fts5_file(self, tmp_path):
        bf = _load_tool("build_faiss_indexes")
        (tmp_path / "broken.fts5.db").write_bytes(b"")
        conn = sqlite3.connect(str(tmp_path / "good.fts5.db"))
        conn.execute("CREATE VIRTUAL TABLE chunks "
                     "USING fts5(search_content, source_path, chunk_id)")
        conn.execute("INSERT INTO chunks VALUES ('some text', 'a.py', 'id1')")
        conn.commit()
        conn.close()
        targets = bf.discover_targets(str(tmp_path), max_chunks=1000)
        assert [t[0] for t in targets] == ["good"]


# ---------------------------------------------------------------------------
# corpus_pipeline: entry parsing
# ---------------------------------------------------------------------------

_ENTRY_WITH_TRICKY_CODE = """# Deploy config

- source_kind: generic
- language: yaml

## Technical Explanation
How to write the config.

## Code
```yaml
---
- language: not-the-language
- code: not-the-code
## a comment inside the code
replicas: 3
```

---

# Second entry

- language: python

## Code
```python
print("second")
```
"""


class TestParseEntries:

    def test_separators_inside_code_fences_do_not_split_entries(self):
        from ingestion.corpus_pipeline import _parse_entries
        entries = _parse_entries(_ENTRY_WITH_TRICKY_CODE)
        assert [e["title"] for e in entries] == ["Deploy config", "Second entry"]
        first = entries[0]
        assert first["language"] == "yaml"
        assert first["explanation"] == "How to write the config."
        for kept in ("---", "## a comment inside the code", "replicas: 3"):
            assert kept in first["code"]
        assert 'print("second")' in entries[1]["code"]

    def test_plain_entries_parse_as_before(self):
        from ingestion.corpus_pipeline import _parse_entries
        text = ("# add function\n\n- language: python\n- repo: test/repo\n\n"
                "## Documentation\n\nAdd two numbers.\n\n## Code\n\n"
                "def add(a, b): return a + b\n\n---\n\n# main function\n\n"
                "- language: rust\n\n## Code\n\nfn main() {}\n")
        assert _parse_entries(text) == [
            {"title": "add function", "language": "python",
             "repo": "test/repo", "explanation": "Add two numbers.",
             "code": "def add(a, b): return a + b"},
            {"title": "main function", "language": "rust",
             "code": "fn main() {}"},
        ]


# ---------------------------------------------------------------------------
# scripts/ingest_repo_knowledge.py
# ---------------------------------------------------------------------------

def _load_repo_script():
    """Import scripts/ingest_repo_knowledge.py (scripts/ is not a package)."""
    import importlib.util
    import sys
    key = "_qa_ingest_repo_knowledge"
    if key in sys.modules:
        return sys.modules[key]
    path = (Path(__file__).resolve().parents[1] / "scripts"
            / "ingest_repo_knowledge.py")
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


_SAMPLE_CODE = (
    "class InvoiceParser:\n"
    "    def parse_total(self, raw_text: str) -> float:\n"
    "        return float(raw_text.split(':')[-1])\n"
)


def _sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "invoice_parser.py").write_text(
        _SAMPLE_CODE * 3, encoding="utf-8", newline="\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "Guide.md").write_text(
        "# Guide\n\nSet safety_margin_mb in config/default.yaml before a run. "
        "Questions go to maintainer@corp-mail.io.\n",
        encoding="utf-8", newline="\n")
    return repo


class TestRepoKnowledgeScript:

    def test_read_files_skips_secrets_binaries_big_files_and_caches(self, tmp_path):
        import collections
        mod = _load_repo_script()
        repo = _sample_repo(tmp_path)
        (repo / ".env.txt").write_text("TOKEN=abc123 " * 10, encoding="utf-8")
        (repo / "secrets.yaml").write_text("db_password: hunter2-long-value\n" * 5,
                                           encoding="utf-8")
        (repo / "credentials.json").write_text('{"k": "v"} ' * 10,
                                               encoding="utf-8")
        (repo / "blob.txt").write_bytes(b"binary\x00payload " * 20)
        (repo / "huge.md").write_text("x" * (mod.MAX_FILE_BYTES + 1),
                                      encoding="utf-8")
        for hidden in (".git", "__pycache__", "venv", "node_modules"):
            (repo / hidden).mkdir()
            (repo / hidden / "inside.py").write_text(
                "print('must not be indexed')\n" * 5, encoding="utf-8")
        stats = collections.Counter()
        files = mod.read_files([str(repo)], stats)
        assert sorted(Path(f["path"]).name for f in files) == [
            "Guide.md", "invoice_parser.py"]
        assert stats["skipped_secret_file"] == 3
        assert stats["skipped_binary"] == 1
        assert stats["skipped_too_large"] == 1

    def test_read_files_redacts_pii_before_indexing(self, tmp_path):
        import collections
        mod = _load_repo_script()
        stats = collections.Counter()
        files = mod.read_files([str(_sample_repo(tmp_path) / "docs")], stats)
        assert len(files) == 1
        assert "maintainer@corp-mail.io" not in files[0]["text"]
        assert "[REDACTED_EMAIL]" in files[0]["text"]
        assert stats["files_with_redactions"] == 1

    def test_read_files_accepts_a_base_inside_a_dot_folder(self, tmp_path):
        mod = _load_repo_script()
        base = tmp_path / ".snapshots" / "repo"
        base.mkdir(parents=True)
        (base / "notes.md").write_text("plain notes " * 10, encoding="utf-8")
        assert len(mod.read_files([str(base)])) == 1

    def test_read_files_decodes_legacy_windows_text(self, tmp_path):
        mod = _load_repo_script()
        text = "Launchers – optional operator tools, café style. " * 3
        (tmp_path / "legacy.md").write_bytes(text.encode("cp1252"))
        (tmp_path / "bom.md").write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
        files = mod.read_files([str(tmp_path)], scrub=False)
        assert [f["text"] for f in files] == [text, text]

    def test_chunk_text_has_no_chunk_that_only_repeats_the_tail(self):
        mod = _load_repo_script()
        step = mod.CHUNK_SIZE - mod.CHUNK_OVERLAP
        assert len(mod.chunk_text("a" * mod.CHUNK_SIZE, "f.py")) == 1
        assert len(mod.chunk_text("a" * (mod.CHUNK_SIZE + 1), "f.py")) == 2
        text = "".join(chr(65 + i % 26) for i in range(3 * mod.CHUNK_SIZE))
        chunks = mod.chunk_text(text, "f.py")
        rebuilt = chunks[0]["text"] + "".join(
            c["text"][mod.CHUNK_OVERLAP:] for c in chunks[1:])
        assert rebuilt == text
        assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
        assert len(chunks) == 1 + -(-(len(text) - mod.CHUNK_SIZE) // step)

    def test_lazy_loaded_index_returns_original_text(self, tmp_path):
        """Indexes over 1 MB are served straight from the FTS5 file: the text
        handed to the model must be the source text, not its search form."""
        from core.federated_search import FederatedSearch
        from core.index_discovery import _open_fts5_index
        mod = _load_repo_script()
        chunks = mod.chunk_text(_SAMPLE_CODE, "repo/src/invoice_parser.py")
        assert mod.build_fts5(chunks, "repo_a", tmp_path) == len(chunks)
        (tmp_path / "repo_a.meta.json").unlink()      # force the lazy path

        engine = _open_fts5_index(str(tmp_path / "repo_a.fts5.db"), "repo_a")
        assert engine is not None and engine.metadata == []
        fed = FederatedSearch(embedding_engine=None)
        fed.add_index("repo_a", engine)
        try:
            for query in ("InvoiceParser", "parse total", "raw_text"):
                hits = fed.search(query, top_k=3)
                assert hits, query
                assert hits[0].content == _SAMPLE_CODE
                assert hits[0].source == "repo/src/invoice_parser.py"
        finally:
            engine.close()

    def test_manifest_build_loads_through_index_engine(self, tmp_path, capsys):
        from core.index_engine import IndexEngine
        mod = _load_repo_script()
        repo = _sample_repo(tmp_path)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"sample_repo": {
            "paths": [str(repo / "src"), str(repo / "docs")],
            "description": "sample"}}), encoding="utf-8")
        index_dir = tmp_path / "indexes"
        mod.main(["--manifest", str(manifest), "--fts5-only",
                  "--index-dir", str(index_dir)])
        capsys.readouterr()

        assert not (index_dir / "sample_repo.faiss").exists()
        assert not (index_dir / "sample_repo.fts5.db.building").exists()
        eng = IndexEngine(dimension=768, sparse_only=True, storage=StorageConfig(
            data_dir=str(index_dir), index_dir=str(index_dir)))
        eng.load("sample_repo")
        try:
            assert len(eng.metadata) == _fts_count(index_dir / "sample_repo.fts5.db")
            hits = eng.search_keywords("safety margin", 3)
            assert hits
            assert eng.metadata[hits[0][0]]["source_path"].endswith("Guide.md")
        finally:
            eng.close()

    def test_manifest_rejects_entries_without_paths(self, tmp_path):
        mod = _load_repo_script()
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"x": {"description": "no paths"}}),
                       encoding="utf-8")
        with pytest.raises(ValueError):
            mod.load_manifest(str(bad))

    def test_rebuild_sets_aside_vectors_of_older_chunks(self, tmp_path):
        mod = _load_repo_script()
        old = mod.chunk_text("old text " * 40, "a.md")
        mod.build_fts5(old, "idx", tmp_path)
        (tmp_path / "idx.faiss").write_bytes(b"vectors-for-old-chunks")

        mod.build_fts5(old, "idx", tmp_path)          # same chunks: keep
        assert (tmp_path / "idx.faiss").exists()

        mod.build_fts5(mod.chunk_text("new text " * 40, "a.md"), "idx", tmp_path)
        assert not (tmp_path / "idx.faiss").exists()
        assert (tmp_path / "idx.faiss.stale").read_bytes() == b"vectors-for-old-chunks"

    def test_faiss_only_embeds_existing_chunks_in_order(self, tmp_path,
                                                        monkeypatch, capsys):
        import faiss
        import core.embedding_engine as embedding_engine
        mod = _load_repo_script()
        repo = _sample_repo(tmp_path)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"sample_repo": {
            "paths": [str(repo)]}}), encoding="utf-8")
        index_dir = tmp_path / "indexes"
        mod.main(["--manifest", str(manifest), "--fts5-only",
                  "--index-dir", str(index_dir)])
        db_before = (index_dir / "sample_repo.fts5.db").read_bytes()

        seen = []

        class FakeEngine:                     # stands in for the real model
            def __init__(self, config=None, **_kw):
                self.config = config

            def embed(self, texts):
                seen.extend(texts)
                out = np.zeros((len(texts), 768), dtype=np.float32)
                for row, text in enumerate(texts):
                    out[row, len(text) % 768] = 1.0
                return out

        monkeypatch.setenv("JCODER_EMBED_DEVICE", "cpu")
        monkeypatch.setattr(embedding_engine, "EmbeddingEngine", FakeEngine)
        mod.main(["--manifest", str(manifest), "--faiss-only",
                  "--index-dir", str(index_dir)])
        capsys.readouterr()

        meta = json.loads((index_dir / "sample_repo.meta.json").read_text(
            encoding="utf-8"))
        assert seen == [m["content"] for m in meta]
        assert faiss.read_index(str(index_dir / "sample_repo.faiss")).ntotal == len(meta)
        assert (index_dir / "sample_repo.fts5.db").read_bytes() == db_before
