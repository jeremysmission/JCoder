"""
Lessons Learned Index — RAG-Powered Self-Learning
===================================================
Stores every coding challenge attempt (success AND failure) in a
searchable FTS5 index. Before phi4 attempts a new challenge, it
retrieves similar past attempts — including what went wrong and
how it was fixed.

This is how a 14B model competes with 100B+ models:
    Large model: relies on parametric knowledge (training data)
    Small model + RAG: retrieves EXACTLY the right pattern at query time

The index stores:
    - Challenge description
    - Generated code (what phi4 wrote)
    - Test result (PASS/FAIL + error message)
    - Lesson learned (what the mistake was, how to fix it)
    - Category tags for retrieval matching

When phi4 faces a new challenge, we retrieve:
    1. Similar SUCCESSFUL past solutions (few-shot examples)
    2. Similar FAILED attempts with error patterns (what to avoid)
    3. Expert corrections for common mistakes

This gives phi4 "experience" it never had in training.

Recency (core/recency.py): the keyword match (BM25) is scaled by how
recent the attempt is, so a new lesson surfaces ahead of an equally good
old one; an old lesson that matches clearly better still comes first.
Several attempts at the same challenge count once per result: the newest
PASS and the newest FAIL, each with its time, so it is visible which
came last.  ``recent(since=...)`` lists what was learned since a time.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core import recency as _recency
from core.learning_recency import RecencyPolicy, describe_time, is_since
from core.sqlite_owner import ClosingConnection

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS lessons
USING fts5(
    challenge_description,
    generated_code,
    test_result,
    error_message,
    lesson_learned,
    category,
    difficulty,
    timestamp_str
);
"""

_SELECT = (
    "SELECT rowid, challenge_description, generated_code, test_result, "
    "error_message, lesson_learned, category, timestamp_str"
)


class LessonsIndex:
    """Searchable index of coding challenge attempts and lessons learned.

    Every attempt — success or failure — is stored. Before the next
    challenge, retrieve() finds relevant past experience to inject
    as context for the LLM.
    """

    # Oldest attempts beyond this are dropped when a new one is stored: the
    # table used to grow by one row per attempt for ever.
    MAX_LESSONS = 20_000
    # How many BM25 hits are re-ranked with recency per query.
    CANDIDATE_POOL = 40

    def __init__(
        self,
        db_path: str = "data/indexes/lessons_learned.fts5.db",
        recency_half_life_days: float = _recency.DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = _recency.DEFAULT_STRENGTH,
        recency_floor: float = _recency.DEFAULT_FLOOR,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.recency = RecencyPolicy(
            recency_half_life_days, recency_strength, recency_floor)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), factory=ClosingConnection)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def store_attempt(
        self,
        challenge_description: str,
        generated_code: str,
        passed: bool,
        error_message: str = "",
        lesson_learned: str = "",
        category: str = "",
        difficulty: int = 5,
    ) -> None:
        """Store a challenge attempt (success or failure) for future retrieval."""
        test_result = "PASS" if passed else "FAIL"

        # Auto-generate lesson from error if not provided
        if not lesson_learned and not passed and error_message:
            lesson_learned = self._extract_lesson(error_message, generated_code)

        description = challenge_description[:2000]
        code = generated_code[:5000]
        with self._connect() as conn:
            # The same attempt again (same challenge, same code, same
            # result) replaces the old row and takes the new time, instead
            # of piling up identical rows every time a bank is re-run.
            conn.execute(
                "DELETE FROM lessons WHERE challenge_description = ? "
                "AND generated_code = ? AND test_result = ?",
                (description, code, test_result),
            )
            conn.execute(
                "INSERT INTO lessons "
                "(challenge_description, generated_code, test_result, "
                "error_message, lesson_learned, category, difficulty, timestamp_str) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    description,
                    code,
                    test_result,
                    error_message[:1000],
                    lesson_learned[:1000],
                    category,
                    str(difficulty),
                    f"{time.time():.3f}",
                ),
            )
            conn.execute(
                "DELETE FROM lessons WHERE rowid NOT IN "
                "(SELECT rowid FROM lessons ORDER BY rowid DESC LIMIT ?)",
                (self.MAX_LESSONS,),
            )
            conn.commit()

    def retrieve(
        self,
        query: str,
        category: str = "",
        top_k: int = 3,
        include_failures: bool = True,
        since: Any = None,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant past attempts for a new challenge.

        Returns both successes (few-shot examples) and failures
        (error patterns to avoid).  Each result carries ``timestamp``
        (epoch seconds), ``learned`` (readable date and age), ``relevance``
        (keyword match), ``score`` (relevance scaled by recency) and
        ``superseded`` (older attempts at the same challenge with the same
        result that this one replaces).  ``since`` keeps only attempts
        stored at or after that time.
        """
        # Build FTS5 query
        # Word tokens only, each quoted: a bare AND/OR/NOT, trailing
        # punctuation or a hyphenated category would otherwise be parsed
        # as FTS5 syntax and fail the whole query.
        words = [w for w in re.findall(r"\w+", query) if len(w) > 2]
        if category:
            words.extend(re.findall(r"\w+", category))
        if not words:
            return []

        fts_query = " OR ".join(f'"{w}"' for w in words[:15])
        sql = _SELECT + ", rank FROM lessons WHERE lessons MATCH ? "
        if not include_failures:
            sql += "AND test_result = 'PASS' "
        sql += "ORDER BY rank LIMIT ?"

        with self._connect() as conn:
            try:
                rows = conn.execute(
                    sql, (fts_query, max(self.CANDIDATE_POOL, top_k * 4)),
                ).fetchall()
            except Exception:
                return []

        # Newest attempt per (challenge, result); the group keeps the best
        # score any of its attempts reached.
        groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in rows:
            item = self._row_to_lesson(row, now)
            if not is_since(item["timestamp"], since):
                continue
            # FTS5 rank is negative (lower = better); relevance is positive.
            item["relevance"] = -float(row[8])
            item["score"] = self.recency.blend(
                item["relevance"], item["timestamp"], now)
            key = (" ".join(item["description"].lower().split()), item["result"])
            held = groups.get(key)
            if held is None:
                groups[key] = item
                continue
            newest = item if item["_order"] > held["_order"] else held
            newest["superseded"] = held["superseded"] + item["superseded"] + 1
            newest["score"] = max(held["score"], item["score"])
            groups[key] = newest

        results = sorted(groups.values(), key=lambda r: r["score"], reverse=True)
        for item in results:
            item.pop("_order", None)
        # As before the re-ranking: the choice below is made among the best
        # 2 * top_k matches only, so a weak PASS far down the list cannot
        # displace a strongly matching failure lesson.
        results = results[:top_k * 2 if include_failures else top_k]

        # Prioritize: successes first, then failures with lessons
        successes = [r for r in results if r["result"] == "PASS"]
        failures = [r for r in results if r["result"] == "FAIL" and r["lesson"]]

        # Return mix: up to top_k, preferring successes
        combined = successes[:top_k] + failures[:max(0, top_k - len(successes))]
        return combined[:top_k]

    def recent(self, since: Any = None, limit: int = 10) -> List[Dict[str, Any]]:
        """Attempts stored lately, newest first: the "what is new" view.

        ``since`` (epoch seconds or ISO time) keeps only attempts stored at
        or after that time.  Passes and failures are both listed.
        """
        if limit <= 0:
            return []
        found: List[Dict[str, Any]] = []
        with self._connect() as conn:
            cursor = conn.execute(_SELECT + " FROM lessons ORDER BY rowid DESC")
            for row in cursor:
                item = self._row_to_lesson(row, None)
                if not is_since(item["timestamp"], since):
                    # Rows are in insertion order, so nothing older follows
                    # -- unless the time is missing, which is just skipped.
                    if item["timestamp"]:
                        break
                    continue
                item.pop("_order", None)
                found.append(item)
                if len(found) >= limit:
                    break
        return found

    def build_context_prompt(
        self,
        challenge_description: str,
        category: str = "",
        new_since: Any = None,
    ) -> str:
        """Build a context prompt from past lessons for the LLM.

        This is the key function: it turns past experience into
        few-shot examples and warnings that help phi4 avoid
        repeating mistakes.

        ``new_since`` (the time of the previous cycle) adds, when there is
        one, the newest lesson of the same category learned since then --
        so a cycle sees what the last one found, not only the all-time
        best match.
        """
        # RELEVANCE GATE: only inject top-1 most relevant lesson.
        # Context pollution finding (2026-03-25): too much mixed context
        # CONFUSES phi4. Quality > quantity. If no highly relevant
        # result exists, return empty (no context > bad context).
        lessons = self.retrieve(
            challenge_description, category=category, top_k=1,
        )

        # Additional relevance check: does the lesson description
        # share significant keyword overlap with the challenge?
        # Require at least 1 keyword overlap (was 2 — too strict,
        # gated out valid lessons for topo sort and LRU cache)
        if lessons and not self._shares_keyword(
                challenge_description, lessons[0]["description"]):
            lessons = []  # Not relevant enough — no context > bad context

        newest = self._newest_for_category(category, new_since, lessons)
        if not lessons and not newest:
            return ""

        parts = ["## Relevant Past Experience\n"]

        for i, lesson in enumerate(lessons, 1):
            parts.append(self._format_lesson(lesson, i))

        if newest:
            parts.append("## New Since The Last Cycle\n")
            parts.append(self._format_lesson(newest, len(lessons) + 1))

        parts.append(
            "\nUse these examples to guide your solution. "
            "Avoid the mistakes shown in past failures.\n"
        )

        return "\n".join(parts)

    def _newest_for_category(
        self, category: str, new_since: Any, already: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Newest lesson of ``category`` stored since ``new_since``, if any
        (and if it is not the one already shown)."""
        if not category or _recency.parse_timestamp(new_since) is None:
            return None
        shown = {(l["description"], l["result"]) for l in already}
        for lesson in self.recent(since=new_since, limit=20):
            if lesson["category"] != category:
                continue
            if lesson["result"] == "FAIL" and not lesson["lesson"]:
                continue
            if (lesson["description"], lesson["result"]) in shown:
                return None  # the newest one is already in the prompt
            return lesson
        return None

    @staticmethod
    def _shares_keyword(challenge: str, lesson_description: str) -> bool:
        challenge_words = set(
            w.lower() for w in challenge.split()
            if len(w) > 3 and w.isalnum()
        )
        lesson_words = set(
            w.lower() for w in lesson_description.split()
            if len(w) > 3 and w.isalnum()
        )
        return len(challenge_words & lesson_words) >= 1

    @staticmethod
    def _format_lesson(lesson: Dict[str, Any], number: int) -> str:
        learned = lesson.get("learned", "undated")
        if lesson["result"] == "PASS":
            return (
                f"### Example {number} (SUCCESSFUL, {learned})\n"
                f"Similar problem: {lesson['description'][:200]}\n"
                f"Working solution:\n```python\n{lesson['code'][:1000]}\n```\n"
            )
        return (
            f"### Warning {number} (PAST FAILURE, {learned})\n"
            f"Similar problem: {lesson['description'][:200]}\n"
            f"What went wrong: {lesson['error'][:200]}\n"
            f"Lesson: {lesson['lesson'][:200]}\n"
        )

    @staticmethod
    def _row_to_lesson(row, now: Optional[float]) -> Dict[str, Any]:
        """Dict for one ``_SELECT`` row.  ``_order`` (time, then rowid)
        decides which of two attempts is the newer one."""
        timestamp = _recency.parse_timestamp(row[7]) or 0.0
        return {
            "description": row[1][:500],
            "code": row[2][:2000],
            "result": row[3],
            "error": row[4][:500],
            "lesson": row[5][:500],
            "category": row[6],
            "timestamp": timestamp,
            "learned": describe_time(timestamp or None, now),
            "superseded": 0,
            "_order": (timestamp, row[0]),
        }

    @staticmethod
    def _extract_lesson(error_message: str, code: str) -> str:
        """Auto-extract a lesson from an error message."""
        error_lower = error_message.lower()

        if "assertionerror" in error_lower or "assert" in error_lower:
            return "Output did not match expected result. Check algorithm logic and edge cases."
        elif "typeerror" in error_lower:
            return "Type mismatch. Check function signatures, return types, and argument types."
        elif "indexerror" in error_lower:
            return "Array/list index out of bounds. Check loop boundaries and empty input handling."
        elif "keyerror" in error_lower:
            return "Dictionary key not found. Initialize default values or check key existence."
        elif "timeout" in error_lower:
            return "Solution too slow. Optimize algorithm complexity (avoid O(n^2) or worse)."
        elif "nameerror" in error_lower:
            return "Undefined variable or function. Check spelling and scope."
        elif "recursionerror" in error_lower:
            return "Infinite recursion. Add base case or convert to iterative approach."
        else:
            return f"Runtime error: {error_message[:200]}"

    def stats(self) -> Dict[str, Any]:
        """Return index statistics."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM lessons").fetchone()[0]
            passes = conn.execute(
                "SELECT COUNT(*) FROM lessons WHERE test_result = 'PASS'"
            ).fetchone()[0]
            fails = total - passes
        return {"total": total, "passes": passes, "fails": fails}
