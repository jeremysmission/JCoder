"""Reusable per-thread SQLite connection owner for core modules."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import weakref
from pathlib import Path

log = logging.getLogger(__name__)

_JOURNAL_MODE_INITIALIZED: set[tuple[str, str]] = set()
_JOURNAL_MODE_LOCK = threading.Lock()


class ClosingConnection(sqlite3.Connection):
    """SQLite connection that is closed when its ``with`` block ends.

    ``with sqlite3.connect(path) as conn:`` commits or rolls back, but it
    does not close: the connection used to stay open until the garbage
    collector found it.  Python 3.13 started reporting that as
    ``ResourceWarning: unclosed database``, and on Windows the open handle
    keeps the database file locked in the meantime.  Passing this class as
    ``factory=`` keeps the commit/rollback and adds the explicit close::

        with sqlite3.connect(path, factory=ClosingConnection) as conn:
            conn.execute(...)
        # committed (or rolled back) and closed here

    Use it for one-connection-per-operation code.  A connection that must
    outlive its ``with`` block belongs to :class:`SQLiteConnectionOwner`.
    """

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class _SQLiteConnectionRegistry:
    # Dead-thread connections are swept once this many are tracked, so a
    # process that keeps starting short-lived threads does not accumulate
    # one open handle per thread that ever touched the database.
    _PRUNE_THRESHOLD = 8

    def __init__(
        self,
        db_path: str | Path,
        timeout: float,
        *,
        journal_mode: str = "WAL",
        synchronous: str = "NORMAL",
    ) -> None:
        self._db_path = Path(db_path)
        self._timeout = timeout
        self._journal_mode = journal_mode
        self._synchronous = synchronous
        self._lock = threading.Lock()
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []
        # Parallel to _all_conns: weak reference to each owning thread.
        self._conn_threads: list[weakref.ref] = []

    def _prune_dead_threads(self) -> None:
        """Close connections whose owning thread has finished (lock held)."""
        keep_conns: list[sqlite3.Connection] = []
        keep_threads: list[weakref.ref] = []
        for conn, thread_ref in zip(self._all_conns, self._conn_threads):
            thread = thread_ref()
            if thread is not None and thread.is_alive():
                keep_conns.append(conn)
                keep_threads.append(thread_ref)
                continue
            try:
                conn.close()
            except sqlite3.Error:
                log.debug("SQLite connection close failed", exc_info=True)
        self._all_conns = keep_conns
        self._conn_threads = keep_threads

    def connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            with self._lock:
                conn = getattr(self._local, "conn", None)
                if conn is None:
                    if len(self._all_conns) >= self._PRUNE_THRESHOLD:
                        self._prune_dead_threads()
                    conn = sqlite3.connect(
                        str(self._db_path),
                        timeout=self._timeout,
                        check_same_thread=False,
                    )
                    db_key = str(self._db_path.resolve())
                    for attempt in range(20):
                        try:
                            journal_key = (db_key, self._journal_mode)
                            if self._journal_mode:
                                with _JOURNAL_MODE_LOCK:
                                    needs_journal_mode = (
                                        journal_key not in _JOURNAL_MODE_INITIALIZED
                                    )
                                if needs_journal_mode:
                                    conn.execute(
                                        f"PRAGMA journal_mode={self._journal_mode}"
                                    )
                                    with _JOURNAL_MODE_LOCK:
                                        _JOURNAL_MODE_INITIALIZED.add(journal_key)
                            if self._synchronous:
                                conn.execute(
                                    f"PRAGMA synchronous={self._synchronous}"
                                )
                            conn.execute("PRAGMA busy_timeout=30000")
                            break
                        except sqlite3.OperationalError as exc:
                            if "locked" in str(exc).lower() and attempt < 19:
                                time.sleep(0.02 * (attempt + 1))
                                continue
                            conn.close()
                            raise
                    self._local.conn = conn
                    self._all_conns.append(conn)
                    self._conn_threads.append(
                        weakref.ref(threading.current_thread())
                    )
        return conn

    def close(self) -> None:
        with self._lock:
            conns = self._all_conns
            self._all_conns = []
            self._conn_threads = []
            self._local = threading.local()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                log.debug("SQLite connection close failed", exc_info=True)


class SQLiteConnectionOwner:
    """Provide one SQLite connection per thread with shared cleanup."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        timeout: float = 30.0,
        journal_mode: str = "WAL",
        synchronous: str = "NORMAL",
    ):
        self._registry = _SQLiteConnectionRegistry(
            db_path,
            timeout,
            journal_mode=journal_mode,
            synchronous=synchronous,
        )
        self._finalizer = weakref.finalize(
            self,
            _SQLiteConnectionRegistry.close,
            self._registry,
        )

    def connect(self) -> sqlite3.Connection:
        return self._registry.connect()

    def close(self) -> None:
        self._registry.close()
