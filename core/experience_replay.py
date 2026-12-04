"""
Experience Replay (Prompt Memory)
------------------------------------------------
Stores successful query-answer trajectories and injects them as
in-context examples for similar future queries. No training,
no weight updates -- pure prompt engineering with memory.

Stored examples change prompts, not model weights. Relevance and priority are
ranking heuristics, not evidence that an answer is correct or that performance
improved. Callers are responsible for independent outcome validation.

Storage: SQLite (consistent with other JCoder modules).
Retrieval: Keyword overlap scoring (fast, no embedding needed), blended
with recency (core/recency.py) so that what was learned lately surfaces
first without hiding older experience.

Failures are kept too (``store(..., negative=True)``), but apart: they are
never handed out as "successful" examples, only on request
(``include_failures=True``) and in the "what is new" list (``recent``).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core import recency as _recency
from core.learning_recency import RecencyPolicy, describe_time, is_since
from core.sqlite_owner import ClosingConnection
from core.outcome_verification import OutcomeEvidence

SUCCESS = "success"
FAILURE = "failure"
# Answers stored as failures before the ``outcome`` column existed.
_LEGACY_FAILURE_PREFIXES = ("[BAD]", "[FAIL]")
_COLUMNS = (
    "exp_id, query, answer, source_files_json, confidence, timestamp, "
    "use_count, keywords, q_value, pass_count, fail_count, p2value, outcome, verification_json"
)


@dataclass
class Experience:
    """A stored successful interaction."""
    exp_id: str
    query: str
    answer: str
    source_files: List[str]
    confidence: float
    timestamp: float
    use_count: int = 0
    q_value: float = 0.0
    pass_count: int = 0
    fail_count: int = 0
    p2value: float = 0.0
    outcome: str = SUCCESS   # "success" | "failure"
    score: float = 0.0       # relevance blended with recency, set by retrieve()
    superseded: int = 0      # older experiences for the same question, hidden
    verification: OutcomeEvidence = field(default_factory=OutcomeEvidence)

    @property
    def is_failure(self) -> bool:
        return self.outcome == FAILURE or self.fail_count > 0 or self.verification.reward == 0.0


class ExperienceStore:
    """
    Stores and retrieves successful past interactions for few-shot injection.

    Legacy direct writes retain confidence/code quality filters for compatibility;
    those filters do not verify correctness. Production prompt consumers should
    request verified_only=True and writers should include typed host evidence.
    """

    MAX_EXPERIENCES = 1000  # Keep store bounded

    def __init__(
        self,
        db_path: str,
        min_confidence: float = 0.6,
        q_learning_rate: float = 0.2,
        q_value_weight: float = 0.3,
        p2value_alpha: float = 0.5,
        near_miss_boost: float = 1.3,
        recency_half_life_days: float = _recency.DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = _recency.DEFAULT_STRENGTH,
        recency_floor: float = _recency.DEFAULT_FLOOR,
    ):
        for name, value in (("min_confidence", min_confidence),
                            ("q_learning_rate", q_learning_rate),
                            ("q_value_weight", q_value_weight),
                            ("p2value_alpha", p2value_alpha)):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite in [0, 1]")
        if not math.isfinite(near_miss_boost) or near_miss_boost < 0:
            raise ValueError("near_miss_boost must be finite and nonnegative")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_confidence = min_confidence
        self.q_learning_rate = q_learning_rate
        self.q_value_weight = q_value_weight
        self.p2value_alpha = p2value_alpha
        self.near_miss_boost = near_miss_boost
        # Recency is a bias on the ranking, never a filter (strength 0 = off).
        self.recency = RecencyPolicy(
            recency_half_life_days, recency_strength, recency_floor)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), factory=ClosingConnection)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiences (
                    exp_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    source_files_json TEXT,
                    confidence REAL,
                    timestamp REAL,
                    use_count INTEGER DEFAULT 0,
                    keywords TEXT,
                    q_value REAL DEFAULT 0.0
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_exp_confidence
                ON experiences(confidence DESC)
            """)
            conn.commit()
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(experiences)").fetchall()
            }
            if "q_value" not in cols:
                conn.execute(
                    "ALTER TABLE experiences ADD COLUMN q_value REAL DEFAULT 0.0"
                )
            if "pass_count" not in cols:
                conn.execute(
                    "ALTER TABLE experiences ADD COLUMN pass_count INTEGER DEFAULT 0"
                )
            if "fail_count" not in cols:
                conn.execute(
                    "ALTER TABLE experiences ADD COLUMN fail_count INTEGER DEFAULT 0"
                )
            if "p2value" not in cols:
                conn.execute(
                    "ALTER TABLE experiences ADD COLUMN p2value REAL DEFAULT 0.0"
                )
            if "outcome" not in cols:
                # NULL on rows written before the column existed: those are
                # read as failures only when the answer carries an old
                # "[BAD]" / "[FAIL]" marker (see _row_to_experience).
                conn.execute("ALTER TABLE experiences ADD COLUMN outcome TEXT")
            if "verification_json" not in cols:
                # Legacy confidence is not retrospective independent evidence.
                conn.execute("ALTER TABLE experiences ADD COLUMN verification_json TEXT")
            conn.commit()

    def compute_p2value(
        self,
        confidence: float,
        pass_count: int = 0,
        fail_count: int = 0,
    ) -> float:
        """Compute P2Value priority score blending confidence with test pass rate.

        When no test results exist (pass_count + fail_count == 0), returns
        raw confidence.  Otherwise blends using ``p2value_alpha``:

            base = alpha * confidence + (1 - alpha) * pass_rate

        If ``fail_count == 1`` (near-miss), applies ``near_miss_boost``.
        Result is capped at 1.0.
        """
        if (not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0
                or any(isinstance(c, bool) or not isinstance(c, int) or c < 0
                       for c in (pass_count, fail_count))):
            raise ValueError("confidence must be finite in [0, 1] and test counts nonnegative integers")
        total = pass_count + fail_count
        if total == 0:
            return float(confidence)
        pass_rate = pass_count / total
        base = self.p2value_alpha * confidence + (1.0 - self.p2value_alpha) * pass_rate
        if fail_count == 1:
            base *= self.near_miss_boost
        return min(1.0, max(0.0, base))

    def store(self, exp_id: str, query: str, answer: str,
              source_files: List[str], confidence: float,
              pass_count: int = 0, fail_count: int = 0,
              negative: bool = False,
              verification: Optional[OutcomeEvidence] = None) -> bool:
        """
        Store an experience if it meets quality criteria.
        Returns True if stored, False if rejected.

        ``negative=True`` records a failure (a task that went wrong, an
        answer the user marked bad).  It skips the quality gate -- that gate
        decides what is good enough to imitate -- and the entry is kept
        apart from the examples: see ``retrieve(include_failures=True)``.
        """
        if verification is not None and not isinstance(verification, OutcomeEvidence):
            raise TypeError("verification must be typed host OutcomeEvidence")
        evidence = verification or OutcomeEvidence()
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return False
        # A near miss can be a useful repair candidate, but a failing test is
        # evidence against presenting that attempt as a successful solution.
        negative = negative or fail_count > 0 or evidence.reward == 0.0
        if negative:
            if not answer.strip():
                return False
        else:
            if confidence < self.min_confidence:
                return False
            if len(answer.strip()) < 50:
                return False
            # Must contain some code-like content
            if not re.search(r"[a-zA-Z_]\w*\(|def |class |import |return ", answer):
                return False

        keywords = self._extract_keywords(query)
        p2value = self.compute_p2value(confidence, pass_count, fail_count)

        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO experiences
                (exp_id, query, answer, source_files_json, confidence,
                 timestamp, use_count, keywords, q_value,
                 pass_count, fail_count, p2value, outcome, verification_json)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, 0.0, ?, ?, ?, ?, ?)
            """, (
                exp_id, query, answer[:2000],
                json.dumps(source_files),
                confidence, time.time(), keywords,
                pass_count, fail_count, p2value,
                FAILURE if negative else SUCCESS,
                json.dumps(evidence.to_dict()),
            ))
            # Prune after the upsert: replacing an existing id must not evict
            # an unrelated row from an already-full store.
            conn.execute("""
                DELETE FROM experiences WHERE exp_id IN (
                    SELECT exp_id FROM experiences
                    ORDER BY p2value ASC, confidence ASC, timestamp ASC
                    LIMIT max(0, (SELECT count(*) FROM experiences) - ?)
                )
            """, (self.MAX_EXPERIENCES,))
            conn.commit()
        return True

    def retrieve(self, query: str, top_k: int = 3,
                 include_failures: bool = False,
                 since: Any = None,
                 now: Optional[float] = None,
                 verified_only: bool = False) -> List[Experience]:
        """
        Find the most relevant past experiences for a query.

        Keyword overlap + quality give the relevance; recency then scales
        it (``self.recency``), so a newer experience wins over an equally
        relevant older one while a clearly more relevant old one still
        comes first.  Several experiences for the same question count as
        one: the newest is returned (``superseded`` says how many older
        ones it replaces).

        Failures are left out unless ``include_failures`` is set -- callers
        use the result as examples to imitate.  ``since`` (epoch seconds or
        ISO time) keeps only experiences stored at or after that time.
        ``verified_only=True`` also requires determinate independent host
        evidence. Legacy rows remain browsable without being retrovalidated.
        """
        if top_k <= 0:
            return []
        query_keywords = set(self._extract_keywords(query).split())
        if not query_keywords:
            return []

        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT {_COLUMNS} "
                "FROM experiences ORDER BY p2value DESC, confidence DESC"
            )
            # No LIMIT: the table is capped at MAX_EXPERIENCES, and cutting
            # to the top rows by p2value before keyword scoring made every
            # lower-ranked experience unreachable, however well it matched.
            rows = cur.fetchall()

        # Score by keyword overlap + p2value, then blend in recency
        best: Dict[Tuple[str, str], Tuple[float, Experience]] = {}
        for row in rows:
            exp_keywords = set((row[7] or "").split())
            if not exp_keywords:
                continue
            overlap = len(query_keywords & exp_keywords)
            if overlap == 0:
                # Quality alone clears the 0.1 threshold below (stored
                # confidence is >= min_confidence), so require a shared
                # keyword or unrelated experiences get injected as examples.
                continue
            exp = self._row_to_experience(row)
            if verified_only and exp.verification.reward is None:
                continue
            if exp.is_failure and not include_failures:
                continue
            if not is_since(exp.timestamp, since):
                continue
            total = len(query_keywords | exp_keywords)
            jaccard = overlap / total if total > 0 else 0.0
            # Combine keyword match with p2value (replaces raw confidence)
            quality = exp.p2value if exp.p2value > 0 else exp.confidence
            relevance = (
                (1.0 - self.q_value_weight) * (0.6 * jaccard + 0.4 * quality)
                + self.q_value_weight * max(0.0, min(1.0, exp.q_value))
            )
            if relevance <= 0.1:  # minimum relevance threshold
                continue
            exp.score = self.recency.blend(relevance, exp.timestamp, now)

            # Same question (and same kind of outcome) stored more than
            # once: the newest answer is the one to show.  Entries that
            # carry test results are different measured solutions, not
            # repeats, and keep competing on their P2Value.
            if exp.pass_count + exp.fail_count > 0:
                key = (exp.exp_id, "measured")
            else:
                # A keyword set is not a question identity: negation is a
                # stopword, and different questions can have the same words.
                key = (" ".join(exp.query.casefold().split()), exp.outcome)
            held = best.get(key)
            if held is None:
                best[key] = (exp.score, exp)
                continue
            held_score, held_exp = held
            newest = exp if exp.timestamp > held_exp.timestamp else held_exp
            newest.superseded = held_exp.superseded + exp.superseded + 1
            best[key] = (newest.score, newest)

        scored = sorted(best.values(), key=lambda x: x[0], reverse=True)
        results = [exp for _, exp in scored[:top_k]]

        # Increment use counts
        if results:
            with self._connect() as conn:
                for exp in results:
                    conn.execute(
                        "UPDATE experiences SET use_count = use_count + 1 "
                        "WHERE exp_id = ?", (exp.exp_id,))
                conn.commit()

        return results

    def recent(self, since: Any = None, limit: int = 10,
               include_failures: bool = True) -> List[Experience]:
        """What was stored lately, newest first: the "what is new" view.

        ``since`` (epoch seconds or ISO time) keeps only what was stored at
        or after that time; without it the newest ``limit`` are returned.
        Unlike ``retrieve`` this lists failures too, so a self-improvement
        cycle sees what newly went wrong as well as what newly worked.
        """
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM experiences").fetchall()
        # Sorted here, on the parsed time: old files may hold ISO text.
        found = [
            exp for exp in map(self._row_to_experience, rows)
            if (include_failures or not exp.is_failure)
            and is_since(exp.timestamp, since)
        ]
        found.sort(key=lambda e: e.timestamp, reverse=True)
        return found[:limit]

    def format_as_examples(self, experiences: List[Experience],
                           max_chars: int = 2000) -> str:
        """Format experiences as few-shot examples for prompt injection."""
        return self.format_as_examples_with_ids(experiences, max_chars)[0]

    def format_as_examples_with_ids(self, experiences: List[Experience],
                                    max_chars: int = 2000) -> Tuple[str, List[str]]:
        """Return the bounded prompt and ids actually included for attribution."""
        if not experiences:
            return "", []
        parts: List[str] = []
        included: List[str] = []

        def take(entries: List[Experience], render, header: str) -> None:
            started = False
            for exp in entries:
                additions = ([header] if not started else []) + [render(exp)]
                if len("\n".join(parts + additions)) > max_chars:
                    continue
                parts.extend(additions)
                included.append(exp.exp_id)
                started = True

        # Failures must never read as something to imitate: own section.
        take(
            [e for e in experiences if not e.is_failure and e.verification.reward == 1.0],
            lambda e: (
                f"Q: {e.query}\n"
                f"A: {e.answer[:500]}\n"
                f"Sources: {', '.join(e.source_files[:3])}\n"
                f"Learned: {describe_time(e.timestamp)}\n"
                f"---\n"
            ),
            "Here are examples of independently verified successful interactions:\n",
        )
        take(
            [e for e in experiences if not e.is_failure and e.verification.reward is None],
            lambda e: (f"Q: {e.query}\nUnverified attempt: {e.answer[:500]}\n"
                       f"Sources: {', '.join(e.source_files[:3])}\n"
                       f"Learned: {describe_time(e.timestamp)}\n---\n"),
            "Unverified past attempts -- reference only; do not assume correctness:\n",
        )
        take(
            [e for e in experiences if e.is_failure],
            lambda e: (
                f"Q: {e.query}\n"
                f"What went wrong: {e.answer[:300]}\n"
                f"Seen: {describe_time(e.timestamp)}\n"
                f"---\n"
            ),
            "These past attempts FAILED -- do not repeat them:\n",
        )
        return "\n".join(parts), included

    def stats(self) -> Dict:
        """Return store statistics."""
        with self._connect() as conn:
            cur = conn.execute("""
                SELECT COUNT(*), AVG(confidence), SUM(use_count),
                       AVG(use_count), AVG(q_value), AVG(p2value),
                       SUM(CASE WHEN fail_count = 1 THEN 1 ELSE 0 END),
                       SUM(CASE WHEN outcome = 'failure' OR fail_count > 0
                           OR (outcome IS NULL AND
                               (answer LIKE '[BAD]%' OR answer LIKE '[FAIL]%'))
                           THEN 1 ELSE 0 END),
                       MAX(timestamp)
                FROM experiences
            """)
            row = cur.fetchone()
        if not row or row[0] == 0:
            return {"total": 0}
        return {
            "total": row[0],
            "avg_confidence": round(row[1] or 0, 3),
            "total_uses": row[2] or 0,
            "avg_uses": round(row[3] or 0, 1),
            "avg_q_value": round(row[4] or 0, 3),
            "avg_p2value": round(row[5] or 0, 3),
            "near_miss_count": row[6] or 0,
            "failures": row[7] or 0,
            "newest": row[8] or 0.0,
        }

    def update_q_value(self, exp_id: str, reward: float) -> None:
        """Update an exponential moving average of observed outcomes.

        This has no next-state value or causal credit assignment; it is not a
        Bellman backup or evidence of an example's isolated contribution.
        """
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be finite in [0, 1]")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT q_value FROM experiences WHERE exp_id = ?",
                (exp_id,),
            ).fetchone()
            if row is None:
                return
            current = float(row[0] or 0.0)
            updated = current + self.q_learning_rate * (float(reward) - current)
            conn.execute(
                "UPDATE experiences SET q_value = ? WHERE exp_id = ?",
                (updated, exp_id),
            )
            conn.commit()

    def replay_blend(
        self,
        new_experiences: List[Experience],
        replay_ratio: float = 0.3,
        max_total: int = 10,
        verified_only: bool = False,
    ) -> List[Experience]:
        """Blend fresh experiences with top stored ones."""
        if max_total <= 0:
            return []

        replay_count = max(0, min(max_total, int(round(max_total * replay_ratio))))
        new_count = max_total - replay_count
        replay = self.retrieve(
            " ".join(exp.query for exp in new_experiences),
            top_k=replay_count,
            verified_only=verified_only,
        )
        # Fall back to top-scoring stored experiences when keyword match is sparse
        if len(replay) < replay_count:
            replay = self._top_experiences(replay_count, verified_only=verified_only)
        combined = list(new_experiences)[:new_count] + replay[:replay_count]
        return combined[:max_total]

    def _top_experiences(self, top_k: int, verified_only: bool = False) -> List[Experience]:
        """Return the best experiences regardless of keyword match.

        "Best" is quality (p2value) blended with recency, so replay does
        not keep serving the same all-time top entries for ever.
        """
        if top_k <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} "
                "FROM experiences ORDER BY p2value DESC, confidence DESC"
            ).fetchall()
        candidates = [
            exp for exp in map(self._row_to_experience, rows)
            if not exp.is_failure and (not verified_only or exp.verification.reward == 1.0)
        ]
        ranked = self.recency.rerank(
            candidates,
            score_of=lambda e: e.p2value if e.p2value > 0 else e.confidence,
            time_of=lambda e: e.timestamp,
        )
        results = []
        for score, exp in ranked[:top_k]:
            exp.score = score
            results.append(exp)
        return results

    @staticmethod
    def _row_to_experience(row) -> Experience:
        """Build an Experience from a ``_COLUMNS`` row."""
        answer = row[2] or ""
        outcome = row[12]
        if (row[10] or 0) > 0:
            outcome = FAILURE  # older partial-test rows are not successes either
        if outcome not in (SUCCESS, FAILURE):
            outcome = (FAILURE if answer.startswith(_LEGACY_FAILURE_PREFIXES)
                       else SUCCESS)
        try:
            evidence = OutcomeEvidence(**json.loads(row[13])) if row[13] else OutcomeEvidence()
        except (TypeError, ValueError, json.JSONDecodeError):
            evidence = OutcomeEvidence(details="Unusable stored verification")
        if evidence.reward == 0.0:
            outcome = FAILURE
        return Experience(
            exp_id=row[0], query=row[1], answer=answer,
            source_files=json.loads(row[3]) if row[3] else [],
            confidence=row[4] or 0.0,
            timestamp=_recency.parse_timestamp(row[5]) or 0.0,
            use_count=row[6] or 0,
            q_value=row[8] or 0.0,
            pass_count=row[9] or 0,
            fail_count=row[10] or 0,
            p2value=row[11] or 0.0,
            outcome=outcome,
            verification=evidence,
        )

    @staticmethod
    def _extract_keywords(text: str) -> str:
        """Extract meaningful keywords from text."""
        stop = {
            "what", "how", "does", "the", "this", "that", "is", "are",
            "was", "were", "do", "can", "could", "would", "should",
            "where", "when", "why", "which", "who", "a", "an", "in",
            "on", "at", "to", "for", "of", "with", "from", "by", "and",
            "or", "not", "it", "its", "my", "your", "me", "i", "we",
        }
        words = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())
        keywords = [w for w in words if w not in stop and len(w) > 2]
        return " ".join(sorted(set(keywords)))
