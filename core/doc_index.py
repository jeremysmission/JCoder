"""
Document index (schema 2)
-------------------------
The on-disk format for book and document libraries: one SQLite file that
holds the passages, where each came from, the keyword index over them and
the abbreviations the documents define.

Non-programmer explanation:
Older JCoder indexes kept every passage in one big JSON file that had to be
read into memory, and stored only a search-normalised copy of the text.
This format keeps everything in one database that is read on demand:

  documents   one row per file (title, pages, when it was added, its hash)
  chunks_raw  one row per passage: the text as written, its breadcrumb
              ("Book > Chapter > Section"), pages and position in the file
  chunks      the keyword index over chunks_raw (SQLite FTS5 with word
              stemming, so "antennas" finds "antenna"); the breadcrumb is
              indexed as its own, more heavily weighted, column
  glossary    abbreviations defined in the text ("PRF" = "pulse repetition
              frequency"), used to widen searches

Files can be added and removed one at a time, so a library is filled up
gradually and a new version of a document replaces the old one.

The file name and the ``chunks`` table are the same as before, so index
discovery, federated search and the agent find these indexes unchanged.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 2

# bm25 weights for the FTS columns (search_content, heading, source_path,
# chunk_id).  A query word in the section breadcrumb says more about what a
# passage is about than the same word once in its body.
BM25_WEIGHTS = (1.0, 2.0, 0.5, 0.0)

_CAMEL_1 = re.compile(r"([a-z])([A-Z])")
_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SEPARATORS = re.compile(r"[_\-./\\:]")


def normalize_for_search(text: str) -> str:
    """Same normalisation as ``core.index_engine._normalize_for_search``.

    Kept here as well so this module has no import cycle with the engine;
    a test asserts the two stay identical.
    """
    out = _SEPARATORS.sub(" ", text or "")
    out = _CAMEL_1.sub(r"\1 \2", out)
    out = _CAMEL_2.sub(r"\1 \2", out)
    return out.lower()


def _indexed_row(content: str, context: str, source_path: str) -> Tuple[str, str, str]:
    """What goes into the keyword index for one passage.

    A pure function of the stored columns: removing a passage from an
    external-content FTS5 table needs exactly the text that was indexed.
    """
    return (
        normalize_for_search(content),
        normalize_for_search(context),
        normalize_for_search(os.path.splitext(os.path.basename(source_path or ""))[0]),
    )


def is_document_index(conn: sqlite3.Connection) -> bool:
    """True when the database is a schema-2 document index."""
    try:
        row = conn.execute(
            "SELECT value FROM index_info WHERE key = 'schema_version'").fetchone()
    except sqlite3.Error:
        return False
    try:
        return row is not None and int(row[0]) >= SCHEMA_VERSION
    except (TypeError, ValueError):
        return False


def read_info(conn: sqlite3.Connection) -> Dict[str, str]:
    """All ``index_info`` settings ({} for an index without the table)."""
    try:
        return {key: value for key, value in conn.execute(
            "SELECT key, value FROM index_info")}
    except sqlite3.Error:
        return {}


class DocIndexWriter:
    """Creates and updates a schema-2 document index.

    One writer at a time per file.  Every ``add_document`` /
    ``remove_document`` is its own transaction: an interrupted run leaves
    the documents added so far intact and searchable.
    """

    def __init__(self, db_path: str, stemming: bool = True):
        self.db_path = db_path
        self._stemming = stemming
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
        existed = os.path.exists(db_path) and os.path.getsize(db_path) > 0
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA busy_timeout=30000")
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass
        if existed and not is_document_index(self._conn):
            tables = {r[0] for r in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
            if tables:
                self._conn.close()
                raise ValueError(
                    f"{db_path} is an index in the older format; choose another "
                    f"library name or rebuild it")
        self._create()

    # -- schema ------------------------------------------------------------

    def _create(self) -> None:
        conn = self._conn
        tokenizer = ("porter unicode61 remove_diacritics 2" if self._stemming
                     else "unicode61 remove_diacritics 2")
        with conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS index_info(key TEXT PRIMARY KEY, value TEXT)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS documents("
                "doc_id TEXT PRIMARY KEY, title TEXT, source_path TEXT, "
                "file_hash TEXT, family TEXT, pages INTEGER, chunks INTEGER, "
                "chars INTEGER, file_mtime REAL, ingested_at REAL, meta TEXT)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chunks_raw("
                "rowid INTEGER PRIMARY KEY, search_content TEXT, heading TEXT, "
                "source_path TEXT, chunk_id TEXT, doc_id TEXT, seq INTEGER, "
                "page_start INTEGER, page_end INTEGER, ingested_at REAL)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_raw_doc ON chunks_raw(doc_id, seq)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_raw_id ON chunks_raw(chunk_id)")
            existing = conn.execute(
                "SELECT name FROM sqlite_master WHERE name = 'chunks'").fetchone()
            if existing is None:
                conn.execute(
                    "CREATE VIRTUAL TABLE chunks USING fts5("
                    "search_content, heading, source_path, chunk_id UNINDEXED, "
                    "content='chunks_raw', content_rowid='rowid', "
                    f"tokenize='{tokenizer}')")
                weights = ", ".join(f"{w:.1f}" for w in BM25_WEIGHTS)
                # Stored in the database: every "ORDER BY rank" uses it.
                conn.execute(
                    "INSERT INTO chunks(chunks, rank) VALUES('rank', ?)",
                    (f"bm25({weights})",))
            conn.execute(
                "CREATE TABLE IF NOT EXISTS glossary("
                "short TEXT, long TEXT, count INTEGER, "
                "PRIMARY KEY(short, long))")
            conn.execute(
                "INSERT OR IGNORE INTO index_info(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),))
            conn.execute(
                "INSERT OR IGNORE INTO index_info(key, value) VALUES('tokenizer', ?)",
                (tokenizer,))
            conn.execute(
                "INSERT OR IGNORE INTO index_info(key, value) VALUES('created_at', ?)",
                (str(time.time()),))

    # -- info --------------------------------------------------------------

    def set_info(self, key: str, value: Any) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO index_info(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)))

    def info(self) -> Dict[str, str]:
        return read_info(self._conn)

    def documents(self) -> List[Dict[str, Any]]:
        """Every document in the index, newest first."""
        cursor = self._conn.execute(
            "SELECT doc_id, title, source_path, file_hash, family, pages, chunks, "
            "chars, file_mtime, ingested_at, meta FROM documents "
            "ORDER BY ingested_at DESC, title")
        names = [d[0] for d in cursor.description]
        out = []
        for row in cursor.fetchall():
            entry = dict(zip(names, row))
            try:
                entry["meta"] = json.loads(entry["meta"] or "{}")
            except ValueError:
                entry["meta"] = {}
            out.append(entry)
        return out

    def has_file_hash(self, file_hash: str) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM documents WHERE file_hash = ? LIMIT 1",
            (file_hash,)).fetchone() is not None

    def document_ids_for(self, source_path: str = "", family: str = "") -> List[str]:
        """Documents stored for a path, or for a version family."""
        if family:
            rows = self._conn.execute(
                "SELECT doc_id FROM documents WHERE family = ?", (family,))
        else:
            rows = self._conn.execute(
                "SELECT doc_id FROM documents WHERE source_path = ?", (source_path,))
        return [r[0] for r in rows.fetchall()]

    def chunk_count(self) -> int:
        return int(self._conn.execute("SELECT count(*) FROM chunks_raw").fetchone()[0])

    # -- writing -----------------------------------------------------------

    def add_document(self, document: Dict[str, Any], chunks: Sequence[Dict[str, Any]],
                     acronyms: Optional[Dict[Tuple[str, str], int]] = None) -> int:
        """Store one document and its passages. Returns the passages stored.

        A document with the same ``doc_id`` is replaced.
        """
        doc_id = document["doc_id"]
        now = float(document.get("ingested_at") or time.time())
        self.remove_document(doc_id)
        conn = self._conn
        with conn:
            start = conn.execute(
                "SELECT coalesce(max(rowid), 0) FROM chunks_raw").fetchone()[0]
            raw_rows = []
            fts_rows = []
            for offset, chunk in enumerate(chunks, 1):
                rowid = start + offset
                content = chunk.get("content", "")
                context = chunk.get("context", "")
                path = chunk.get("source_path", document.get("source_path", ""))
                raw_rows.append((
                    rowid, content, context, path, chunk.get("id", ""), doc_id,
                    int(chunk.get("seq", offset - 1)),
                    int(chunk.get("page_start") or 0), int(chunk.get("page_end") or 0),
                    now,
                ))
                fts_rows.append((rowid, *_indexed_row(content, context, path),
                                 chunk.get("id", "")))
            conn.executemany(
                "INSERT INTO chunks_raw(rowid, search_content, heading, source_path, "
                "chunk_id, doc_id, seq, page_start, page_end, ingested_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", raw_rows)
            conn.executemany(
                "INSERT INTO chunks(rowid, search_content, heading, source_path, chunk_id) "
                "VALUES(?, ?, ?, ?, ?)", fts_rows)
            conn.execute(
                "INSERT INTO documents(doc_id, title, source_path, file_hash, family, "
                "pages, chunks, chars, file_mtime, ingested_at, meta) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, document.get("title", ""), document.get("source_path", ""),
                 document.get("file_hash", ""), document.get("family", ""),
                 int(document.get("pages") or 0), len(raw_rows),
                 sum(len(r[1]) for r in raw_rows),
                 float(document.get("file_mtime") or 0.0), now,
                 json.dumps(document.get("meta") or {}, default=str)))
            for (short, long_form), count in (acronyms or {}).items():
                conn.execute(
                    "INSERT INTO glossary(short, long, count) VALUES(?, ?, ?) "
                    "ON CONFLICT(short, long) DO UPDATE SET count = count + excluded.count",
                    (short, long_form, int(count)))
            self._touch(conn)
        return len(raw_rows)

    def remove_document(self, doc_id: str) -> List[int]:
        """Delete a document. Returns the rowids removed (for the vector file)."""
        conn = self._conn
        rows = conn.execute(
            "SELECT rowid, search_content, heading, source_path, chunk_id "
            "FROM chunks_raw WHERE doc_id = ?", (doc_id,)).fetchall()
        with conn:
            for rowid, content, context, path, chunk_id in rows:
                conn.execute(
                    "INSERT INTO chunks(chunks, rowid, search_content, heading, "
                    "source_path, chunk_id) VALUES('delete', ?, ?, ?, ?, ?)",
                    (rowid, *_indexed_row(content or "", context or "", path or ""),
                     chunk_id))
            conn.execute("DELETE FROM chunks_raw WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            if rows:
                self._touch(conn)
        return [r[0] for r in rows]

    @staticmethod
    def _touch(conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT count(*) FROM chunks_raw").fetchone()[0]
        for key, value in (("chunk_count", str(count)), ("updated_at", str(time.time()))):
            conn.execute(
                "INSERT INTO index_info(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))

    def optimize(self) -> None:
        """Merge the keyword index's segments (after a large batch of adds)."""
        with self._conn:
            self._conn.execute("INSERT INTO chunks(chunks) VALUES('optimize')")

    def iter_rows(self, after_rowid: int = 0, batch: int = 512
                  ) -> Iterable[List[Tuple[int, str, str]]]:
        """Yield batches of ``(rowid, breadcrumb, text)`` in rowid order."""
        last = after_rowid
        while True:
            rows = self._conn.execute(
                "SELECT rowid, heading, search_content FROM chunks_raw "
                "WHERE rowid > ? ORDER BY rowid LIMIT ?", (last, batch)).fetchall()
            if not rows:
                return
            yield [(r[0], r[1] or "", r[2] or "") for r in rows]
            last = rows[-1][0]

    def all_rowids(self) -> List[int]:
        return [r[0] for r in self._conn.execute(
            "SELECT rowid FROM chunks_raw ORDER BY rowid")]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "DocIndexWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# -- reading (used by IndexEngine) -----------------------------------------

_ROW_COLUMNS = (
    "r.rowid, r.chunk_id, r.search_content, r.source_path, r.heading, r.doc_id, "
    "r.seq, r.page_start, r.page_end, r.ingested_at, d.title")


def _row_to_meta(row: Sequence[Any]) -> Dict[str, Any]:
    (rowid, chunk_id, content, path, context, doc_id, seq, page_start, page_end,
     ingested_at, title) = row
    return {
        "id": chunk_id or str(rowid),
        "rowid": rowid,
        "content": content or "",
        "source_path": path or "",
        "context": context or "",
        "doc_id": doc_id or "",
        "doc_title": title or "",
        "seq": seq if seq is not None else 0,
        "page_start": page_start or 0,
        "page_end": page_end or 0,
        "ingested_at": ingested_at or 0.0,
    }


def fetch_rows(conn: sqlite3.Connection, rowids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Passages by rowid, as metadata dicts keyed by rowid."""
    out: Dict[int, Dict[str, Any]] = {}
    ids = [int(r) for r in rowids]
    for start in range(0, len(ids), 500):
        part = ids[start:start + 500]
        marks = ",".join("?" * len(part))
        for row in conn.execute(
                f"SELECT {_ROW_COLUMNS} FROM chunks_raw r "
                f"LEFT JOIN documents d ON d.doc_id = r.doc_id "
                f"WHERE r.rowid IN ({marks})", part):
            out[row[0]] = _row_to_meta(row)
    return out


def fetch_neighbors(conn: sqlite3.Connection, doc_id: str, seq: int,
                    before: int, after: int) -> List[Dict[str, Any]]:
    """The passages around position ``seq`` of a document, in reading order."""
    rows = conn.execute(
        f"SELECT {_ROW_COLUMNS} FROM chunks_raw r "
        f"LEFT JOIN documents d ON d.doc_id = r.doc_id "
        f"WHERE r.doc_id = ? AND r.seq BETWEEN ? AND ? ORDER BY r.seq",
        (doc_id, int(seq) - max(0, before), int(seq) + max(0, after))).fetchall()
    return [_row_to_meta(row) for row in rows]


def load_glossary(conn: sqlite3.Connection, limit: int = 5000) -> Dict[str, List[str]]:
    """``{SHORT: [long forms, most used first]}`` from the index's glossary."""
    out: Dict[str, List[str]] = {}
    try:
        rows = conn.execute(
            "SELECT short, long FROM glossary ORDER BY count DESC LIMIT ?", (limit,))
        for short, long_form in rows:
            forms = out.setdefault(str(short).upper(), [])
            if long_form not in forms and len(forms) < 3:
                forms.append(long_form)
    except sqlite3.Error:
        return {}
    return out
