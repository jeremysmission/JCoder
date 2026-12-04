"""
Procedural memory
-----------------
Remembers, per situation ("state"), which procedure ("action") was tried
and how it turned out, so the next time the same situation comes up the
agent can see what worked and what did not.

One row per (state, action): doing the same thing again in the same state
replaces the row, so the newest outcome is the one on record.  Every row
carries the time it was written; ``recall`` returns newest first,
``recall_ranked`` prefers what worked and, between equals, what is recent
(core/recency.py), and ``recent(since=...)`` lists what is new.
"""

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from core import recency as _recency
from core.learning_recency import RecencyPolicy, is_since
from core.sqlite_owner import ClosingConnection
from core.outcome_verification import OutcomeEvidence


@dataclass
class ProceduralExperience:
    state_hash: str
    action: str
    outcome: str
    success: bool
    metadata: Dict[str, object] = field(default_factory=dict)
    timestamp: float = 0.0  # epoch seconds; filled in when read back

    @property
    def verification(self) -> OutcomeEvidence:
        """Legacy success flags are observations, not independent evidence."""
        raw = self.metadata.get("verification") if isinstance(self.metadata, dict) else None
        if isinstance(raw, OutcomeEvidence):
            return raw
        if isinstance(raw, dict):
            try:
                return OutcomeEvidence(**raw)
            except (TypeError, ValueError):
                pass
        return OutcomeEvidence(details="No usable stored host verification")


class ProceduralMemory:
    """Stores action/outcome pairs keyed by state hash for PRAXIS-style recall."""

    # A failure counts for this much of a success when ranking procedures.
    FAILURE_SCORE = 0.5

    def __init__(
        self,
        db_path: str = "_procedural_memory/memory.db",
        recency_half_life_days: float = _recency.DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = _recency.DEFAULT_STRENGTH,
        recency_floor: float = _recency.DEFAULT_FLOOR,
    ):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self.recency = RecencyPolicy(
            recency_half_life_days, recency_strength, recency_floor)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._path), factory=ClosingConnection)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiences (
                    state_hash TEXT,
                    action TEXT,
                    outcome TEXT,
                    success INTEGER,
                    metadata_json TEXT,
                    timestamp REAL DEFAULT (strftime('%s','now')),
                    PRIMARY KEY (state_hash, action)
                )
                """
            )
            conn.commit()

    @staticmethod
    def state_key(text: str) -> str:
        """Key for a situation described in words (a task, a question).

        Case and spacing do not matter, so the same task typed twice lands
        on the same key and its earlier outcomes can be found again.
        """
        normalized = " ".join((text or "").lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def store(self, experience: ProceduralExperience) -> None:
        # The time is written here, with sub-second precision: the column
        # default has whole seconds only, which left "newest first"
        # undefined for rows stored within the same second.
        stamp = experience.timestamp or time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiences
                (state_hash, action, outcome, success, metadata_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    experience.state_hash,
                    experience.action,
                    experience.outcome,
                    1 if experience.success else 0,
                    json.dumps(experience.metadata),
                    stamp,
                ),
            )
            conn.commit()

    def recall(self, state_hash: str, max_results: int = 5,
               since: Any = None, verified_only: bool = False) -> List[ProceduralExperience]:
        """What was tried in this state, newest first.

        ``since`` (epoch seconds or ISO time) keeps only what was stored
        at or after that time.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT state_hash, action, outcome, success, metadata_json,
                       timestamp, rowid
                FROM experiences
                WHERE state_hash = ?
                """,
                (state_hash,),
            ).fetchall()
        found = self._newest(rows, since)
        if verified_only:
            found = [exp for exp in found if exp.verification.reward is not None]
        return found[:max(0, max_results)]

    def recall_ranked(self, state_hash: str, max_results: int = 5,
                      now: Optional[float] = None,
                      verified_only: bool = False) -> List[ProceduralExperience]:
        """What was tried in this state, most useful first.

        A procedure that worked outranks one that failed; recency then
        scales the score, so of two that worked the recent one comes first,
        while an old success still beats a fresh failure.
        """
        found = self.recall(state_hash, max_results=10_000, verified_only=verified_only)
        ranked = self.recency.rerank(
            found,
            score_of=lambda e: (1.0 if e.verification.reward == 1.0 else self.FAILURE_SCORE)
                if verified_only else (1.0 if e.success else self.FAILURE_SCORE),
            time_of=lambda e: e.timestamp or None,
            now=now,
        )
        return [exp for _score, exp in ranked[:max(0, max_results)]]

    def recent(self, since: Any = None,
               limit: int = 20, verified_only: bool = False) -> List[ProceduralExperience]:
        """Newest entries across all states: the "what is new" view."""
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT state_hash, action, outcome, success, metadata_json, "
                "timestamp, rowid FROM experiences"
            ).fetchall()
        found = self._newest(rows, since)
        if verified_only:
            found = [exp for exp in found if exp.verification.reward is not None]
        return found[:limit]

    @staticmethod
    def _newest(rows, since: Any) -> List[ProceduralExperience]:
        """Rows as experiences, newest first (time, then insertion order)."""
        dated = []
        for row in rows:
            stamp = _recency.parse_timestamp(row[5]) or 0.0
            if not is_since(stamp or None, since):
                continue
            dated.append((stamp, row[6], ProceduralExperience(
                state_hash=row[0],
                action=row[1],
                outcome=row[2],
                success=bool(row[3]),
                metadata=json.loads(row[4]) if row[4] else {},
                timestamp=stamp,
            )))
        dated.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [exp for _stamp, _rowid, exp in dated]

    MAX_ENTRIES = 10_000

    def prune_old(self, keep: int = 0) -> int:
        """Delete oldest entries beyond *keep* (defaults to MAX_ENTRIES).

        Returns the number of rows deleted.
        """
        keep = keep or self.MAX_ENTRIES
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM experiences WHERE rowid NOT IN "
                "(SELECT rowid FROM experiences "
                "ORDER BY timestamp DESC LIMIT ?)",
                (keep,),
            )
            conn.commit()
            return cur.rowcount
