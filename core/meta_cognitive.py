"""
Meta-Cognitive Controller (Learning to Learn)
-----------------------------------------------
The "brain of the brain" -- decides WHICH self-learning strategy to
apply for each query. Learns from telemetry which strategies work
best for which types of queries.

Based on:
- MAML++ / Reptile: Learn good initialization for fast adaptation
- Cascading Bandits: Multi-armed bandit for strategy selection
- Thompson Sampling: Bayesian exploration of strategy effectiveness

This is the key differentiator: most RAG systems use a fixed pipeline.
Meta-cognitive control means the pipeline adapts per-query based on
what has historically worked for similar queries.

Strategies it can select:
1. Standard (fast, direct retrieval + generation)
2. Corrective (CRAG with reformulation)
3. Best-of-N (generate multiple, verify, pick best)
4. Cascade (route to different model tiers by complexity)
5. Reflective (generate + self-assess + regenerate if poor)

Selection uses Thompson Sampling with Beta distributions:
- Each (strategy, query_type) pair has a Beta(alpha, beta) prior
- Alpha incremented on success, Beta on failure
- Thompson sampling explores underexplored strategies automatically

Recency (core/recency.py): beside the lifetime counts every arm keeps a
second pair that fades with time (half as much evidence after one
half-life).  Sampling uses a mix of the two -- ``recency_strength`` of the
recent pair, the rest lifetime -- so what a strategy did lately moves the
choice sooner than years of old outcomes would allow, and the lifetime
record is never thrown away.  Strength 0 is the lifetime-only behaviour.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import sqlite3
import threading
import time

log = logging.getLogger(__name__)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core import recency as _recency
from core.learning_recency import RecencyPolicy, since_epoch
from core.sqlite_owner import ClosingConnection


# ---------------------------------------------------------------------------
# Query type classification
# ---------------------------------------------------------------------------

@dataclass
class QuerySignature:
    """Fingerprint of a query for strategy matching."""
    query_type: str  # "lookup" | "reasoning" | "design" | "debug" | "explain"
    complexity: float  # 0.0-1.0
    length_bucket: str  # "short" | "medium" | "long"
    has_code: bool
    multi_part: bool


def classify_query(query: str) -> QuerySignature:
    """Classify a query into a type signature for strategy matching."""
    q_lower = query.lower()
    words = q_lower.split()
    n_words = len(words)

    # Query type
    if any(w in q_lower for w in ["where is", "find", "show me", "what is", "list"]):
        qtype = "lookup"
    elif any(w in q_lower for w in ["why", "how does", "explain", "what happens"]):
        qtype = "explain"
    elif any(w in q_lower for w in ["fix", "bug", "error", "wrong", "broken", "crash"]):
        qtype = "debug"
    elif any(w in q_lower for w in ["design", "architect", "implement", "create", "build"]):
        qtype = "design"
    elif any(w in q_lower for w in ["compare", "versus", "trade", "should i", "better"]):
        qtype = "reasoning"
    else:
        qtype = "explain"

    # Complexity
    complexity = min(1.0, max(0.0, (n_words - 5) / 40.0))
    complex_words = sum(1 for w in ["refactor", "optimize", "concurrent", "distributed",
                                     "migrate", "security"] if w in q_lower)
    complexity = min(1.0, complexity + complex_words * 0.15)

    # Length bucket
    if n_words <= 8:
        length = "short"
    elif n_words <= 25:
        length = "medium"
    else:
        length = "long"

    # Code detection
    has_code = bool(re.search(r"[a-zA-Z_]\w*\.\w+|def\s+\w+|class\s+\w+|```", query))

    # Multi-part
    multi_part = bool(re.search(r"\band\b|\balso\b|,.*\?", q_lower))

    return QuerySignature(
        query_type=qtype,
        complexity=complexity,
        length_bucket=length,
        has_code=has_code,
        multi_part=multi_part,
    )


# ---------------------------------------------------------------------------
# Strategy arm (Thompson Sampling)
# ---------------------------------------------------------------------------

@dataclass
class StrategyArm:
    """A single strategy option with Beta distribution prior."""
    name: str
    alpha: float = 1.0  # successes + prior
    beta: float = 1.0   # failures + prior
    total_uses: int = 0
    total_reward: float = 0.0
    avg_latency_ms: float = 0.0
    # The same counts, fading with time (None = no recent record yet:
    # an arm loaded from a database written before these existed).
    recent_alpha: Optional[float] = None
    recent_beta: Optional[float] = None
    updated_at: float = 0.0  # epoch seconds of the last outcome, 0 = unknown

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def recent_counts(self, policy: RecencyPolicy,
                      now: Optional[float] = None) -> Tuple[float, float]:
        """(alpha, beta) of the fading record as of ``now``.

        Evidence above the Beta(1, 1) prior halves every half-life since
        the last outcome; an arm with no recent record, or with an unknown
        time, counts its lifetime numbers.
        """
        alpha = self.alpha if self.recent_alpha is None else self.recent_alpha
        beta = self.beta if self.recent_beta is None else self.recent_beta
        stamp = self.updated_at or None
        return (1.0 + policy.decayed(max(0.0, alpha - 1.0), stamp, now),
                1.0 + policy.decayed(max(0.0, beta - 1.0), stamp, now))

    def effective_counts(self, policy: RecencyPolicy,
                         now: Optional[float] = None) -> Tuple[float, float]:
        """(alpha, beta) to sample from: lifetime mixed with recent."""
        if not policy.enabled:
            return self.alpha, self.beta
        strength = min(1.0, max(0.0, policy.strength))
        recent_alpha, recent_beta = self.recent_counts(policy, now)
        return ((1.0 - strength) * self.alpha + strength * recent_alpha,
                (1.0 - strength) * self.beta + strength * recent_beta)

    def sample(self, rng: random.Random) -> float:
        """Thompson sampling: draw from Beta(alpha, beta)."""
        return rng.betavariate(self.alpha, self.beta)

    def update(self, reward: float, policy: Optional[RecencyPolicy] = None,
               now: Optional[float] = None) -> None:
        """Update Beta distribution with observed reward (0.0-1.0)."""
        current = time.time() if now is None else now
        if policy is not None:
            recent_alpha, recent_beta = self.recent_counts(policy, current)
            self.recent_alpha = recent_alpha + reward
            self.recent_beta = recent_beta + (1.0 - reward)
        self.updated_at = current
        self.alpha += reward
        self.beta += (1.0 - reward)
        self.total_uses += 1
        self.total_reward += reward


# ---------------------------------------------------------------------------
# Meta-Cognitive Controller
# ---------------------------------------------------------------------------

STRATEGIES = ["standard", "corrective", "best_of_n", "cascade", "reflective"]


class MetaCognitiveController:
    """
    Learns which strategy to apply per query type using Thompson Sampling.

    The controller maintains Beta distributions for each (strategy, query_type)
    pair. Over time, it learns that e.g. "debug" queries work best with
    "corrective" retrieval, while "lookup" queries are fastest with "standard".
    """

    def __init__(
        self,
        db_path: str = "_meta_cog/controller.db",
        exploration_bonus: float = 0.1,
        seed: int = 42,
        recency_half_life_days: float = _recency.DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = _recency.DEFAULT_STRENGTH,
        recency_floor: float = _recency.DEFAULT_FLOOR,
    ):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self.exploration_bonus = exploration_bonus
        self.recency = RecencyPolicy(
            recency_half_life_days, recency_strength, recency_floor)
        self.rng = random.Random(seed)
        self._arms: Dict[str, Dict[str, StrategyArm]] = {}
        self._arms_lock = threading.Lock()
        self._init_db()
        self._load_arms()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), factory=ClosingConnection)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS strategy_arms (
                    query_type TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    alpha REAL DEFAULT 1.0,
                    beta REAL DEFAULT 1.0,
                    total_uses INTEGER DEFAULT 0,
                    total_reward REAL DEFAULT 0.0,
                    avg_latency_ms REAL DEFAULT 0.0,
                    PRIMARY KEY (query_type, strategy)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decisions (
                    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL,
                    query_text TEXT,
                    query_type TEXT,
                    chosen_strategy TEXT,
                    reward REAL,
                    latency_ms REAL,
                    sampled_scores_json TEXT
                )
            """)
            # Added later; a database from before keeps its rows and gets
            # the columns (NULL = "no recent record", see StrategyArm).
            cols = {row[1] for row in conn.execute(
                "PRAGMA table_info(strategy_arms)").fetchall()}
            for column in ("recent_alpha", "recent_beta", "updated_at"):
                if column not in cols:
                    conn.execute(
                        f"ALTER TABLE strategy_arms ADD COLUMN {column} REAL")
            conn.commit()

    def _load_arms(self) -> None:
        """Load persisted arm stats from SQLite."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT query_type, strategy, alpha, beta, total_uses, "
                "total_reward, avg_latency_ms, recent_alpha, recent_beta, "
                "updated_at FROM strategy_arms")
            with self._arms_lock:
                for row in cur.fetchall():
                    qtype, strategy = row[0], row[1]
                    if qtype not in self._arms:
                        self._arms[qtype] = {}
                    self._arms[qtype][strategy] = StrategyArm(
                        name=strategy,
                        alpha=row[2], beta=row[3],
                        total_uses=row[4], total_reward=row[5],
                        avg_latency_ms=row[6],
                        recent_alpha=row[7], recent_beta=row[8],
                        updated_at=_recency.parse_timestamp(row[9]) or 0.0,
                    )

    def _get_arm(self, query_type: str, strategy: str) -> StrategyArm:
        """Get or create an arm for a (query_type, strategy) pair."""
        with self._arms_lock:
            if query_type not in self._arms:
                self._arms[query_type] = {}
            if strategy not in self._arms[query_type]:
                self._arms[query_type][strategy] = StrategyArm(name=strategy)
            return self._arms[query_type][strategy]

    def select_strategy(self, query: str) -> Tuple[str, QuerySignature]:
        """
        Select the best strategy for a query using Thompson Sampling.

        Returns (strategy_name, query_signature).
        """
        sig = classify_query(query)

        # Thompson sample from each strategy's arm
        samples: Dict[str, float] = {}
        for strategy in STRATEGIES:
            arm = self._get_arm(sig.query_type, strategy)
            # Lifetime evidence mixed with the recent, time-faded record.
            ts_score = self.rng.betavariate(*arm.effective_counts(self.recency))

            # Exploration bonus for underexplored strategies
            if arm.total_uses < 5:
                ts_score += self.exploration_bonus

            samples[strategy] = ts_score

        # Select highest Thompson sample
        best_strategy = max(samples, key=lambda s: samples[s])

        # Log the decision
        self._log_decision(query, sig, best_strategy, samples)

        return best_strategy, sig

    def report_outcome(
        self,
        query: str,
        strategy: str,
        reward: float,
        latency_ms: float = 0.0,
    ) -> None:
        """
        Report the outcome of a strategy execution.

        Args:
            query: The original query
            strategy: Which strategy was used
            reward: 0.0-1.0 quality score (from reflection or feedback)
            latency_ms: How long the strategy took
        """
        sig = classify_query(query)
        arm = self._get_arm(sig.query_type, strategy)
        arm.update(reward, self.recency)

        # Update running average latency
        if arm.total_uses > 0:
            arm.avg_latency_ms = (
                (arm.avg_latency_ms * (arm.total_uses - 1) + latency_ms)
                / arm.total_uses
            )

        self._persist_arm(sig.query_type, arm)
        self._log_outcome(query, sig, strategy, reward, latency_ms)

    def strategy_report(self) -> Dict[str, Any]:
        """Generate a human-readable report of learned strategy preferences."""
        report = {}
        with self._arms_lock:
            for qtype, arms in self._arms.items():
                report[qtype] = {}
                for strategy, arm in arms.items():
                    recent_alpha, recent_beta = arm.recent_counts(self.recency)
                    report[qtype][strategy] = {
                        "mean_reward": round(arm.mean, 3),
                        "total_uses": arm.total_uses,
                        "avg_latency_ms": round(arm.avg_latency_ms, 1),
                        "confidence": round(
                            1.0 - 1.0 / (1.0 + arm.alpha + arm.beta), 3),
                        # What the arm did lately, and when it last ran.
                        "recent_mean_reward": round(
                            recent_alpha / (recent_alpha + recent_beta), 3),
                        "last_outcome_at": arm.updated_at,
                    }
        return report

    def recent_outcomes(self, since: Any = None,
                        limit: int = 20) -> List[Dict[str, Any]]:
        """Outcomes reported lately, newest first: what is new since a time.

        ``since`` is epoch seconds or an ISO time; without it the newest
        ``limit`` outcomes are returned.
        """
        cutoff = since_epoch(since)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT timestamp, query_text, query_type, chosen_strategy, "
                "reward, latency_ms FROM decisions "
                "WHERE reward IS NOT NULL AND timestamp >= ? "
                "ORDER BY timestamp DESC, decision_id DESC LIMIT ?",
                (cutoff if cutoff is not None else 0.0, max(0, limit)),
            ).fetchall()
        return [
            {"timestamp": r[0], "query": r[1], "query_type": r[2],
             "strategy": r[3], "reward": r[4], "latency_ms": r[5] or 0.0}
            for r in rows
        ]

    MAX_DECISIONS = 50_000

    def prune_old(self, keep: int = 0) -> int:
        """Delete the oldest decision-log rows beyond *keep* (defaults to
        MAX_DECISIONS).  The arms themselves are never pruned.

        Returns the number of rows deleted.
        """
        keep = keep or self.MAX_DECISIONS
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM decisions WHERE decision_id NOT IN "
                "(SELECT decision_id FROM decisions "
                "ORDER BY decision_id DESC LIMIT ?)",
                (keep,),
            )
            conn.commit()
            return cur.rowcount

    def best_strategy_per_type(self) -> Dict[str, str]:
        """Return the current best strategy for each known query type."""
        result = {}
        with self._arms_lock:
            for qtype, arms in self._arms.items():
                if arms:
                    best = max(arms.values(), key=self._effective_mean)
                    result[qtype] = best.name
        return result

    def _effective_mean(self, arm: StrategyArm) -> float:
        alpha, beta = arm.effective_counts(self.recency)
        return alpha / (alpha + beta)

    def _log_outcome(self, query: str, sig: QuerySignature, strategy: str,
                     reward: float, latency_ms: float) -> None:
        """Write the outcome into the decision log.

        The ``reward`` and ``latency_ms`` columns existed but were never
        written, so the log could not say how any decision turned out.
        The outcome goes onto the newest open decision for this query and
        strategy; an outcome for an arm that was never sampled (the
        agent's own "agent" arm, user feedback) gets a row of its own.
        """
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT MAX(decision_id) FROM decisions "
                    "WHERE query_text = ? AND chosen_strategy = ? "
                    "AND reward IS NULL",
                    (query[:500], strategy),
                ).fetchone()
                if row and row[0] is not None:
                    conn.execute(
                        "UPDATE decisions SET reward = ?, latency_ms = ? "
                        "WHERE decision_id = ?",
                        (reward, latency_ms, row[0]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO decisions (timestamp, query_text, "
                        "query_type, chosen_strategy, reward, latency_ms, "
                        "sampled_scores_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (time.time(), query[:500], sig.query_type, strategy,
                         reward, latency_ms, "{}"),
                    )
                conn.commit()
        except Exception as exc:
            log.debug("Persist failed: %s", exc)

    def _log_decision(
        self,
        query: str,
        sig: QuerySignature,
        chosen: str,
        samples: Dict[str, float],
    ) -> None:
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO decisions
                    (timestamp, query_text, query_type, chosen_strategy,
                     sampled_scores_json)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    time.time(), query[:500], sig.query_type, chosen,
                    json.dumps({k: round(v, 4) for k, v in samples.items()}),
                ))
                conn.commit()
        except Exception as exc:
            log.debug("Persist failed: %s", exc)

    def _persist_arm(self, query_type: str, arm: StrategyArm) -> None:
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO strategy_arms
                    (query_type, strategy, alpha, beta, total_uses,
                     total_reward, avg_latency_ms,
                     recent_alpha, recent_beta, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    query_type, arm.name, arm.alpha, arm.beta,
                    arm.total_uses, arm.total_reward, arm.avg_latency_ms,
                    arm.recent_alpha, arm.recent_beta, arm.updated_at or None,
                ))
                conn.commit()
        except Exception as exc:
            log.debug("Persist failed: %s", exc)
