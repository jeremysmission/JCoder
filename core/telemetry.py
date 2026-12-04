"""
Telemetry
---------
SQLite-backed logging for every query, retrieval, and outcome.
Foundation for all self-learning feedback loops.

Records: query text, retrieved chunk IDs, scores, answer snippet,
latency, and optional user feedback signal. Enables:
- Failure analysis (which queries consistently fail?)
- Confidence calibration (are high-score retrievals actually good?)
- Curriculum generation (hard queries become training data)
- Drift detection (is retrieval quality degrading over time?)
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import weakref
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class QueryEvent:
    """Single query through the pipeline."""
    query_id: str
    query_text: str
    timestamp: float
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    chunk_ids: List[str] = field(default_factory=list)
    chunk_scores: List[float] = field(default_factory=list)
    source_files: List[str] = field(default_factory=list)
    answer_snippet: str = ""
    confidence: Optional[float] = None  # None means unmeasured, not failure.
    reflection_relevant: float = 0.0
    reflection_supported: float = 0.0
    reflection_useful: float = 0.0
    feedback: Optional[str] = None  # "good" | "bad" | None
    outcome_verdict: str = "unknown"
    verifier_id: str = ""
    outcome_independent: bool = False


def _close_connections(conns: list, lock: threading.Lock) -> None:
    """Close every ``(thread_ref, connection)`` in ``conns`` and empty it."""
    with lock:
        pending = [conn for _thread_ref, conn in conns]
        conns.clear()
    for conn in pending:
        try:
            conn.close()
        except sqlite3.Error:
            pass


class TelemetryStore:
    """Append-only query telemetry for self-learning feedback loops."""

    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        # Every open connection with a weak reference to its thread, so
        # close() can release the ones other threads opened.
        self._conns_lock = threading.Lock()
        self._all_conns: list = []
        # A store that is dropped without close() still closes its
        # connections explicitly; leaving them to the garbage collector is
        # reported as "ResourceWarning: unclosed database" since Python 3.13.
        # The list is only ever mutated in place so this sees the live one.
        self._finalizer = weakref.finalize(
            self, _close_connections, self._all_conns, self._conns_lock)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        local = self._local
        conn = getattr(local, "conn", None)
        if conn is None:
            # check_same_thread=False: close() runs on the caller's thread
            # and must be able to close connections opened elsewhere.
            conn = sqlite3.connect(
                str(self.db_path), timeout=30.0, check_same_thread=False,
            )
            conn.execute("PRAGMA busy_timeout=30000")
            local.conn = conn
            with self._conns_lock:
                # Drop entries of finished threads so the list stays small.
                alive = []
                for thread_ref, old in self._all_conns:
                    thread = thread_ref()
                    if thread is not None and thread.is_alive():
                        alive.append((thread_ref, old))
                        continue
                    try:
                        old.close()
                    except sqlite3.Error:
                        pass
                alive.append((weakref.ref(threading.current_thread()), conn))
                self._all_conns[:] = alive
        return conn

    def close(self) -> None:
        """Close all thread-local database connections."""
        with self._conns_lock:
            conns = [conn for _thread_ref, conn in self._all_conns]
            self._all_conns.clear()
            # A fresh thread-local makes every thread reconnect on next use
            # instead of finding its closed connection.
            self._local = threading.local()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS query_events (
                    query_id TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    retrieval_latency_ms REAL,
                    generation_latency_ms REAL,
                    chunk_ids_json TEXT,
                    chunk_scores_json TEXT,
                    source_files_json TEXT,
                    answer_snippet TEXT,
                    confidence REAL,
                    reflection_relevant REAL,
                    reflection_supported REAL,
                    reflection_useful REAL,
                    feedback TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_ts
                ON query_events(timestamp)
            """)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(query_events)")}
            for name, declaration in {
                "outcome_verdict": "TEXT NOT NULL DEFAULT 'unknown'",
                "verifier_id": "TEXT NOT NULL DEFAULT ''",
                "outcome_independent": "INTEGER NOT NULL DEFAULT 0",
            }.items():
                if name not in columns:
                    conn.execute(f"ALTER TABLE query_events ADD COLUMN {name} {declaration}")
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_confidence
                ON query_events(confidence)
            """)
            conn.commit()

    def log(self, event: QueryEvent) -> None:
        """Write a single query event."""
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO query_events
                (query_id, query_text, timestamp, retrieval_latency_ms,
                 generation_latency_ms, chunk_ids_json, chunk_scores_json,
                 source_files_json, answer_snippet, confidence,
                 reflection_relevant, reflection_supported, reflection_useful,
                 feedback, outcome_verdict, verifier_id, outcome_independent)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event.query_id, event.query_text, event.timestamp,
                event.retrieval_latency_ms, event.generation_latency_ms,
                json.dumps(event.chunk_ids),
                json.dumps(event.chunk_scores),
                json.dumps(event.source_files),
                event.answer_snippet[:500],
                event.confidence,
                event.reflection_relevant,
                event.reflection_supported,
                event.reflection_useful,
                event.feedback,
                event.outcome_verdict, event.verifier_id, int(event.outcome_independent),
            ))
            conn.commit()

    def set_feedback(self, query_id: str, feedback: str) -> None:
        """Update feedback for a logged query (user signal)."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE query_events SET feedback=? WHERE query_id=?",
                (feedback, query_id),
            )
            conn.commit()

    # Every listing is newest first.  ``since`` (epoch seconds or an ISO
    # time) keeps only events from that time on: what is new since the
    # last cycle.

    def low_confidence_queries(self, threshold: float = 0.3,
                                limit: int = 100,
                                since: Any = None) -> List[QueryEvent]:
        """Return queries where confidence was below threshold."""
        return self._query_by_confidence("<=", threshold, limit, since)

    def high_confidence_queries(self, threshold: float = 0.7,
                                 limit: int = 100,
                                 since: Any = None) -> List[QueryEvent]:
        """Return queries where confidence was above threshold."""
        return self._query_by_confidence(">=", threshold, limit, since)

    def failed_queries(self, limit: int = 100,
                       since: Any = None) -> List[QueryEvent]:
        """Return queries with negative feedback."""
        with self._connect() as conn:
            cur = conn.execute(
                # "bad: <note>" is how `jcoder agent feedback --bad --note`
                # writes it; matching only the bare word lost every
                # feedback that came with an explanation.
                "SELECT * FROM query_events "
                "WHERE (feedback='bad' OR feedback LIKE 'bad:%') "
                "AND timestamp >= ? ORDER BY timestamp DESC LIMIT ?",
                (self._cutoff(since), limit),
            )
            return [self._row_to_event(r) for r in cur.fetchall()]

    def recent(self, limit: int = 50, since: Any = None) -> List[QueryEvent]:
        """Return most recent query events."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM query_events WHERE timestamp >= ? "
                "ORDER BY timestamp DESC LIMIT ?",
                (self._cutoff(since), limit),
            )
            return [self._row_to_event(r) for r in cur.fetchall()]

    @staticmethod
    def _cutoff(since: Any) -> float:
        """``since`` as epoch seconds; 0 (everything) when not given."""
        from core.recency import parse_timestamp
        return parse_timestamp(since) or 0.0

    def stats(self) -> Dict[str, Any]:
        """Aggregate stats for monitoring."""
        with self._connect() as conn:
            cur = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    AVG(confidence) as avg_confidence,
                    AVG(retrieval_latency_ms) as avg_retrieval_ms,
                    AVG(generation_latency_ms) as avg_gen_ms,
                    SUM(CASE WHEN feedback='good' OR feedback LIKE 'good:%'
                             THEN 1 ELSE 0 END) as good,
                    SUM(CASE WHEN feedback='bad' OR feedback LIKE 'bad:%'
                             THEN 1 ELSE 0 END) as bad,
                    COUNT(confidence) as measured_confidence_count,
                    SUM(CASE WHEN outcome_independent=1 AND TRIM(verifier_id)<>''
                             AND outcome_verdict IN ('passed','failed') THEN 1 ELSE 0 END)
                             as verified_outcomes
                FROM query_events
            """)
            row = cur.fetchone()
        if not row or row[0] == 0:
            return {"total": 0}
        return {
            "total": row[0],
            "avg_confidence": round(row[1] or 0, 3),
            "avg_retrieval_ms": round(row[2] or 0, 1),
            "avg_generation_ms": round(row[3] or 0, 1),
            "feedback_good": row[4] or 0,
            "feedback_bad": row[5] or 0,
            "measured_confidence_count": row[6] or 0,
            "verified_outcomes": row[7] or 0,
            "unknown_outcomes": row[0] - (row[7] or 0),
        }

    def _query_by_confidence(self, op: str, threshold: float,
                              limit: int, since: Any = None) -> List[QueryEvent]:
        if op not in {"<=", ">="}:
            raise ValueError(f"Unsupported confidence operator: {op}")
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM query_events WHERE confidence {op} ? "
                "AND timestamp >= ? ORDER BY timestamp DESC LIMIT ?",
                (threshold, self._cutoff(since), limit),
            )
            return [self._row_to_event(r) for r in cur.fetchall()]

    @staticmethod
    def _row_to_event(row) -> QueryEvent:
        return QueryEvent(
            query_id=row[0],
            query_text=row[1],
            timestamp=row[2],
            retrieval_latency_ms=row[3] or 0.0,
            generation_latency_ms=row[4] or 0.0,
            chunk_ids=json.loads(row[5]) if row[5] else [],
            chunk_scores=json.loads(row[6]) if row[6] else [],
            source_files=json.loads(row[7]) if row[7] else [],
            answer_snippet=row[8] or "",
            confidence=row[9],
            reflection_relevant=row[10] or 0.0,
            reflection_supported=row[11] or 0.0,
            reflection_useful=row[12] or 0.0,
            feedback=row[13],
            outcome_verdict=row[14], verifier_id=row[15],
            outcome_independent=bool(row[16]),
        )

    MAX_ROWS = 100_000

    def prune_old(self, keep: int = 0) -> int:
        """Delete oldest rows beyond *keep* (defaults to MAX_ROWS).

        Returns the number of rows deleted.
        """
        keep = keep or self.MAX_ROWS
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM query_events WHERE query_id NOT IN "
                "(SELECT query_id FROM query_events "
                "ORDER BY timestamp DESC LIMIT ?)",
                (keep,),
            )
            conn.commit()
            return cur.rowcount
