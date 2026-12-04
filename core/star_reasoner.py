"""
STaR Self-Taught Reasoner (Bootstrapped Reasoning)
-----------------------------------------------------
Iteratively improves answer quality by:
1. Generate answer with explicit reasoning chain
2. Verify: is the answer correct?
3. If correct: keep (query, reasoning, answer) as training example
4. If wrong: "rationalize" -- hint the correct answer, generate reasoning
5. Use successful reasoning chains as few-shot examples for future queries

Based on:
- STaR: Bootstrapping Reasoning With Reasoning (Zelikman 2022)
- AdaSTaR (NeurIPS 2025): Adaptive difficulty sampling via MinHeap
- CARE-STaR (ACL 2025): Constraint-aware chain-of-thought
- START (EMNLP 2025): Self-taught reasoner with tools

Key insight: Correct reasoning chains from YOUR codebase are the
highest-quality few-shot examples possible. They capture your
specific coding patterns, naming conventions, and query styles.

Zero weight updates. Pure prompt engineering with memory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.llm_text import strip_reasoning
from core.recency import (
    DEFAULT_FLOOR,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_STRENGTH,
    parse_timestamp,
    rerank_by_recency,
)
from core.reflection import _extract_score
from core.runtime import Runtime
from core.sqlite_owner import ClosingConnection

log = logging.getLogger(__name__)

# A verification score at or above this makes an answer a stored example.
_PASS_SCORE = 0.6

@dataclass
class ReasoningTrace:
    """A single reasoning chain with verification."""
    trace_id: str
    query: str
    reasoning: str  # the chain-of-thought
    answer: str
    correct: bool
    difficulty: float  # 0.0-1.0 estimated
    staleness: int = 0  # how many iterations since last sampled
    iteration: int = 0
    created_at: float = 0.0  # epoch seconds; 0.0 = unknown (older database)


@dataclass
class STaRResult:
    """Result of a STaR self-improvement iteration."""
    iteration: int
    queries_attempted: int
    correct_first_try: int
    rationalized: int
    accuracy: float
    traces_stored: int
    improvement_over_previous: float = 0.0


_REASON_PROMPT = (
    "Answer this code question step by step. Show your reasoning "
    "before giving the final answer.\n\n"
    "{examples}"
    "Question: {question}\n\n"
    "Think step by step:\n"
    "1."
)

_RATIONALIZE_PROMPT = (
    "The correct answer to this question involves: {hint}\n\n"
    "Explain step by step WHY this is the correct answer.\n\n"
    "Question: {question}\n\n"
    "Reasoning:\n"
    "1."
)

_VERIFY_PROMPT = (
    "Does this answer correctly address the question? "
    "Rate 0-10. Output ONLY a number.\n\n"
    "Question: {question}\n"
    "Answer: {answer}\n"
    "Score:"
)

# With a ground truth the judge must see it: asked without it, the model
# grades how plausible its own answer sounds.
_VERIFY_GT_PROMPT = (
    "Does this answer agree with the reference answer? "
    "Rate 0-10. Output ONLY a number.\n\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Answer: {answer}\n"
    "Score:"
)


class STaRReasoner:
    """
    Self-Taught Reasoner for code RAG.

    Builds a library of verified reasoning chains from the codebase.
    Uses them as few-shot examples to improve future answers.
    Implements AdaSTaR-style priority sampling for efficiency.
    """

    def __init__(
        self,
        runtime: Runtime,
        verify_fn: Optional[Callable[[str, str], float]] = None,
        db_path: str = "_star/reasoner.db",
        seed: int = 42,
        recency_half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = DEFAULT_STRENGTH,
        recency_floor: float = DEFAULT_FLOOR,
        max_traces: int = 5000,
    ):
        """
        Args:
            runtime: LLM for generation
            verify_fn: Optional custom verifier. If None, uses LLM self-verify.
                        verify_fn(question, answer) -> score (0.0-1.0)
            db_path: SQLite for trace storage
            recency_half_life_days / recency_strength / recency_floor:
                how much newer traces are preferred as few-shot examples
                (core.recency.blend; strength 0 = quality order only)
            max_traces: oldest traces beyond this many are dropped
        """
        self.runtime = runtime
        self.verify_fn = verify_fn
        self.recency_half_life_days = recency_half_life_days
        self.recency_strength = recency_strength
        self.recency_floor = recency_floor
        self.max_traces = max(1, int(max_traces))
        self.rng = random.Random(seed)
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), factory=ClosingConnection)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    correct INTEGER,
                    difficulty REAL,
                    staleness INTEGER DEFAULT 0,
                    iteration INTEGER,
                    created_at REAL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_correct
                ON traces(correct DESC, difficulty)
            """)
            columns = [r[1] for r in conn.execute("PRAGMA table_info(traces)")]
            if "created_at" not in columns:
                conn.execute("ALTER TABLE traces ADD COLUMN created_at REAL")
            # Measured accuracy per iteration.  The traces table cannot give
            # it: only correct traces are ever stored there.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS iterations (
                    iteration INTEGER PRIMARY KEY,
                    queries INTEGER,
                    correct_first INTEGER,
                    rationalized INTEGER,
                    accuracy REAL,
                    created_at REAL
                )
            """)
            conn.commit()

    def run_iteration(
        self,
        queries: List[str],
        context_fn: Callable[[str], List[str]],
        ground_truth: Optional[List[str]] = None,
        iteration: int = 0,
    ) -> STaRResult:
        """
        Run one STaR iteration on a batch of queries.

        Args:
            queries: Questions to process
            context_fn: Function(query) -> list of context chunks
            ground_truth: Optional ground truth answers for verification
            iteration: Current iteration number
        """
        # Get few-shot examples from previous successful traces
        examples = self._get_best_examples(k=3)
        example_text = self._format_examples(examples)

        correct_first = 0
        rationalized = 0
        stored = 0
        gt = ground_truth or [None] * len(queries)

        # AdaSTaR-style priority sampling.  Positions are prioritized rather
        # than the query texts so each query keeps its own ground truth.
        order = self._prioritize_queries(list(range(len(queries))), iteration)
        prioritized = [
            (queries[i], gt[i] if i < len(gt) else None) for i in order
        ]

        for query, gt_answer in prioritized:
            # Phase 1: Generate with reasoning
            context = context_fn(query)
            reasoning, answer = self._generate_with_reasoning(
                query, context, example_text
            )

            # Phase 2: Verify
            score = self._verify(query, answer, gt_answer)
            correct = score >= _PASS_SCORE

            if correct:
                correct_first += 1
                trace = self._store_trace(
                    query, reasoning, answer, True,
                    score, iteration,
                )
                stored += 1
            else:
                # Phase 3: Rationalization
                if gt_answer:
                    rationalized_reasoning = self._rationalize(
                        query, gt_answer
                    )
                    if rationalized_reasoning:
                        self._store_trace(
                            query, rationalized_reasoning, gt_answer,
                            True, 0.7, iteration,
                        )
                        rationalized += 1
                        stored += 1

            # Update staleness for all traces
            self._increment_staleness()

        n = len(prioritized)
        accuracy = correct_first / n if n > 0 else 0.0

        # Compare to previous iteration (None = it was never measured)
        prev_accuracy = self._previous_accuracy(iteration - 1)
        improvement = accuracy - prev_accuracy if prev_accuracy is not None else 0.0
        if n > 0:
            self._record_iteration(
                iteration, n, correct_first, rationalized, accuracy)

        return STaRResult(
            iteration=iteration,
            queries_attempted=n,
            correct_first_try=correct_first,
            rationalized=rationalized,
            accuracy=accuracy,
            traces_stored=stored,
            improvement_over_previous=improvement,
        )

    def answer_with_reasoning(
        self,
        query: str,
        context_chunks: List[str],
    ) -> Tuple[str, str]:
        """
        Answer a query using the best accumulated reasoning examples.
        Returns (reasoning, answer).
        """
        examples = self._get_best_examples(k=3)
        example_text = self._format_examples(examples)
        return self._generate_with_reasoning(
            query, context_chunks, example_text
        )

    def record_trace(
        self,
        query: str,
        reasoning: str,
        answer: str,
        score: float,
        iteration: int = 0,
    ) -> bool:
        """Keep an answer that was judged outside ``run_iteration``.

        ``answer_with_reasoning`` only reads the trace library; a caller
        that has scored the answer it got (0.0-1.0) hands it back here so it
        can serve as a few-shot example later.  Returns True if it was kept.
        """
        if score < _PASS_SCORE or not (query or "").strip() \
                or not (answer or "").strip():
            return False
        self._store_trace(query, reasoning or answer, answer, True,
                          float(score), iteration)
        return True

    def _generate_with_reasoning(
        self,
        query: str,
        context: List[str],
        examples: str,
    ) -> Tuple[str, str]:
        """Generate answer with explicit reasoning chain."""
        prompt = _REASON_PROMPT.format(
            question=query,
            examples=examples,
        )
        raw = self.runtime.generate(
            question=prompt,
            context_chunks=context,
            system_prompt=(
                "You are a code expert. Show your step-by-step reasoning "
                "before giving a final answer. End with 'ANSWER: <your answer>'."
            ),
            temperature=0.3,
            max_tokens=1024,
        )
        # A <think> block is scratch work, not the chain to keep as an example.
        raw = strip_reasoning(raw or "")

        # Split reasoning from answer
        if "ANSWER:" in raw:
            # The final answer follows the LAST marker; earlier mentions are
            # the model restating the format or echoing few-shot examples.
            parts = raw.rsplit("ANSWER:", 1)
            reasoning = parts[0].strip()
            answer = parts[1].strip()
        else:
            reasoning = raw
            answer = raw

        return reasoning, answer

    def _rationalize(self, query: str, correct_answer: str) -> Optional[str]:
        """Generate reasoning that leads to the correct answer."""
        try:
            prompt = _RATIONALIZE_PROMPT.format(
                question=query,
                hint=correct_answer[:300],
            )
            raw = self.runtime.generate(
                question=prompt,
                context_chunks=[],
                system_prompt="Explain the reasoning step by step.",
                temperature=0.3,
                max_tokens=512,
            )
            return raw.strip() if len(raw.strip()) > 30 else None
        except Exception:
            log.warning("STaR rationalization failed for query", exc_info=True)
            return None

    def _verify(
        self,
        query: str,
        answer: str,
        ground_truth: Optional[str],
    ) -> float:
        """Verify answer correctness."""
        if not (answer or "").strip():
            # Nothing to verify.  Asked anyway, a generous judge turns an
            # empty generation into a stored "good" example.
            return 0.0
        if self.verify_fn:
            return self.verify_fn(query, answer)

        gt_lower = (ground_truth or "").lower().strip()
        if gt_lower:
            # Simple overlap check.  A one- or two-character answer is a
            # substring of nearly any ground truth; that is not a match.
            ans_lower = answer.lower().strip()
            if gt_lower in ans_lower or (
                    len(ans_lower) >= 3 and ans_lower in gt_lower):
                return 0.8
            prompt = _VERIFY_GT_PROMPT.format(
                question=query[:300], reference=ground_truth[:300],
                answer=answer[:300],
            )
        else:
            prompt = _VERIFY_PROMPT.format(
                question=query[:300], answer=answer[:300]
            )

        # LLM verification
        try:
            raw = self.runtime.generate(
                question=prompt, context_chunks=[],
                system_prompt="Rate answer quality. Output only a number.",
                temperature=0.0, max_tokens=8,
            )
            # Shared parser: skips reasoning blocks, reads "0.8" as 0.8
            # (not as the digit 0), and gives 0.5 when there is no number.
            return _extract_score(raw)
        except Exception:
            log.warning("STaR verification LLM call failed", exc_info=True)
            return 0.5

    _TRACE_COLUMNS = (
        "trace_id, query, reasoning, answer, correct, "
        "difficulty, staleness, iteration, created_at"
    )

    @staticmethod
    def _row_to_trace(r: tuple) -> ReasoningTrace:
        return ReasoningTrace(
            trace_id=r[0], query=r[1], reasoning=r[2],
            answer=r[3], correct=bool(r[4]), difficulty=r[5],
            staleness=r[6], iteration=r[7],
            created_at=parse_timestamp(r[8]) or 0.0,
        )

    def _get_best_examples(self, k: int = 3) -> List[ReasoningTrace]:
        """Get top-k correct reasoning traces for few-shot injection.

        Quality (the verification score kept in ``difficulty``) blended with
        recency.  "staleness DESC" alone put the oldest trace of each score
        first, so a newly learned chain never reached the prompt.  When the
        same question has several traces only the newest is a candidate.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT trace_id, query, difficulty, created_at FROM traces "
                "WHERE correct = 1 "
                "ORDER BY difficulty DESC, staleness DESC"
            ).fetchall()
            newest: Dict[str, Tuple[float, str]] = {}
            for tid, query, _score, created in rows:
                key = " ".join(str(query).lower().split())
                ts = parse_timestamp(created) or 0.0
                if key not in newest or ts > newest[key][0]:
                    newest[key] = (ts, tid)
            keep = {tid for _ts, tid in newest.values()}
            ranked = rerank_by_recency(
                [r for r in rows if r[0] in keep],
                score_of=lambda r: r[2] or 0.0,
                time_of=lambda r: r[3],
                half_life_days=self.recency_half_life_days,
                strength=self.recency_strength,
                floor=self.recency_floor,
            )
            traces = []
            for _blended, row in ranked[:max(0, k)]:
                full = conn.execute(
                    f"SELECT {self._TRACE_COLUMNS} FROM traces "
                    "WHERE trace_id = ?", (row[0],),
                ).fetchone()
                if full:
                    traces.append(self._row_to_trace(full))
            return traces

    def recent_traces(
        self, since: Any = None, limit: int = 20,
    ) -> List[ReasoningTrace]:
        """Correct traces newest first; ``since`` keeps those learned after
        that time (epoch seconds/ms, ISO-8601 string or datetime)."""
        cutoff = None
        if since is not None:
            cutoff = parse_timestamp(since)
            if cutoff is None:
                raise ValueError(f"since is not a time: {since!r}")
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self._TRACE_COLUMNS} FROM traces WHERE correct = 1 "
                "AND (? IS NULL OR created_at >= ?) "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (cutoff, cutoff, max(0, int(limit))),
            ).fetchall()
        return [self._row_to_trace(r) for r in rows]

    @staticmethod
    def _format_examples(traces: List[ReasoningTrace]) -> str:
        """Format traces as few-shot examples."""
        if not traces:
            return ""
        parts = ["Here are examples of good reasoning:\n"]
        for t in traces:
            parts.append(
                f"Q: {t.query}\n"
                f"Reasoning: {t.reasoning[:300]}\n"
                f"ANSWER: {t.answer[:200]}\n---\n"
            )
        return "\n".join(parts) + "\n"

    def _store_trace(
        self,
        query: str,
        reasoning: str,
        answer: str,
        correct: bool,
        difficulty: float,
        iteration: int,
    ) -> ReasoningTrace:
        tid = hashlib.sha256(
            f"{query}:{answer}:{iteration}".encode()
        ).hexdigest()[:12]

        now = time.time()
        trace = ReasoningTrace(
            trace_id=tid, query=query, reasoning=reasoning,
            answer=answer, correct=correct, difficulty=difficulty,
            iteration=iteration, created_at=now,
        )

        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO traces
                (trace_id, query, reasoning, answer, correct,
                 difficulty, staleness, iteration, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """, (
                tid, query, reasoning[:2000], answer[:1000],
                1 if correct else 0, difficulty,
                iteration, now,
            ))
            # Bounded: every iteration adds rows and _increment_staleness
            # rewrites the whole table per query.
            conn.execute(
                "DELETE FROM traces WHERE trace_id IN ("
                "SELECT trace_id FROM traces "
                "ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
                (self.max_traces,),
            )
            conn.commit()

        return trace

    def _prioritize_queries(
        self, queries: List[str], iteration: int
    ) -> List[str]:
        """AdaSTaR-style priority: stale + hard queries first."""
        # For now, simple shuffle. With history, we'd prioritize
        # queries that were previously hard or stale.
        shuffled = list(queries)
        self.rng.shuffle(shuffled)
        return shuffled

    def _increment_staleness(self) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE traces SET staleness = staleness + 1")
            conn.commit()

    def _previous_accuracy(self, iteration: int) -> Optional[float]:
        """First-try accuracy measured in ``iteration``; None if never run.

        (This used to be AVG(correct) over that iteration's traces.  Only
        correct traces are stored, so it was always 1.0 and every iteration
        was reported as a drop.)
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT accuracy FROM iterations WHERE iteration = ?",
                (iteration,),
            ).fetchone()
        return row[0] if row and row[0] is not None else None

    def _record_iteration(
        self, iteration: int, queries: int, correct_first: int,
        rationalized: int, accuracy: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO iterations (iteration, queries, "
                "correct_first, rationalized, accuracy, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (iteration, queries, correct_first, rationalized,
                 accuracy, time.time()),
            )
            conn.commit()

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total = (conn.execute(
                "SELECT COUNT(*) FROM traces"
            ).fetchone() or (0,))[0]
            correct = (conn.execute(
                "SELECT COUNT(*) FROM traces WHERE correct = 1"
            ).fetchone() or (0,))[0]
            avg_diff = (conn.execute(
                "SELECT AVG(difficulty) FROM traces WHERE correct = 1"
            ).fetchone() or (0,))[0]
            last = conn.execute(
                "SELECT accuracy FROM iterations "
                "ORDER BY created_at DESC, iteration DESC LIMIT 1"
            ).fetchone()
            newest = (conn.execute(
                "SELECT MAX(created_at) FROM traces"
            ).fetchone() or (None,))[0]
        return {
            "total_traces": total,
            "correct_traces": correct,
            # Share of stored traces that are correct (only correct ones are
            # stored); the measured rate is last_iteration_accuracy.
            "accuracy": round(correct / total, 3) if total > 0 else 0.0,
            "avg_difficulty": round(avg_diff or 0, 3),
            "last_iteration_accuracy": last[0] if last else None,
            "newest_trace_at": parse_timestamp(newest),
        }
