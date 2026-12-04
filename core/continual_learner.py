"""
Continual Learning Controller (Anti-Forgetting)
--------------------------------------------------
Tracks protected capability baselines and checks a caller-supplied evaluator.
Returns prior passing configuration snapshots for a host to restore. It does
not apply candidate configurations, roll them back, or train model weights.

Based on:
- EWC (Elastic Weight Consolidation, 2017): Protect important parameters
- Progressive Neural Networks (2016): Add capacity without forgetting
- PackNet (2018): Iterative pruning for multi-task learning
- CLEAR Benchmark (2022): Continual learning evaluation framework

Adapted for RAG systems (no weight updates -- config/prompt evolution):

1. Capability Baselines: Track performance on a fixed test set per capability
   (retrieval accuracy, refusal accuracy, latency, etc.)

2. Regression Detection: After any self-improvement step, re-run baselines.
   If ANY capability drops below threshold, roll back the change.

3. Capability Expansion: When a new capability is added (e.g., new query type),
   verify it doesn't degrade existing capabilities.

4. Memory Consolidation: Periodically merge experience replay entries,
   prune low-quality configs from the QD archive, and compact telemetry.

The gate is only as sound as its protected tests and evaluator. Missing or
unusable measurements do not pass it.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import numbers
import sqlite3
import time

log = logging.getLogger(__name__)
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.recency import (
    DEFAULT_FLOOR,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_STRENGTH,
    age_days,
    blend,
    parse_timestamp,
)
from core.sqlite_owner import ClosingConnection


@dataclass
class CapabilityBaseline:
    """Baseline performance for a single capability."""
    name: str  # e.g., "factual_accuracy", "refusal_rate", "retrieval_precision"
    score: float  # 0.0-1.0 baseline score
    threshold: float  # minimum acceptable score (usually baseline - margin)
    test_queries: List[str]  # fixed queries to evaluate this capability
    measured_at: float = 0.0


@dataclass
class RegressionCheck:
    """Result of checking for regression after a change."""
    passed: bool
    failed_capabilities: List[str]
    scores: Dict[str, float]  # capability -> current score
    baselines: Dict[str, float]  # capability -> baseline score
    checked_at: float = 0.0
    unmeasured_capabilities: List[str] = field(default_factory=list)


@dataclass
class ConsolidationResult:
    """Result of a memory consolidation cycle."""
    experiences_pruned: int = 0
    configs_pruned: int = 0
    telemetry_compacted: int = 0
    duration_ms: float = 0.0


class ContinualLearner:
    """
    Guards against catastrophic forgetting during self-improvement.

    Usage:
        learner = ContinualLearner(eval_fn, db_path)
        learner.set_baseline("factual_accuracy", 0.92, queries)
        learner.set_baseline("refusal_rate", 0.98, queries)

        # Apply a candidate in an isolated/staged environment first. eval_fn
        # measures that environment; passing config does not apply it.
        check = learner.check_regression(staged_config)
        if check.passed:
            promote(staged_config)
        else:
            rollback()
    """

    def __init__(
        self,
        eval_fn: Callable[[str, List[str]], float],
        db_path: str = "_continual/learner.db",
        regression_margin: float = 0.05,
        recency_half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = DEFAULT_STRENGTH,
        recency_floor: float = DEFAULT_FLOOR,
        max_history: int = 500,
    ):
        """
        Args:
            eval_fn: Function(capability_name, test_queries) -> score (0.0-1.0)
                     Evaluates a capability on its test queries under current config.
            db_path: SQLite path for baseline tracking
            regression_margin: How much decline is acceptable (0.05 = 5%)
            recency_half_life_days / recency_strength / recency_floor:
                how much recent checks outweigh old ones in the health
                report's recent_failure_rate (core.recency.blend; strength 0
                = plain rate).  The regression gate itself never decays.
            max_history: regression checks and config snapshots kept
        """
        self.eval_fn = eval_fn
        if (not isinstance(regression_margin, numbers.Real)
                or not math.isfinite(regression_margin) or not 0 <= regression_margin <= 1):
            raise ValueError("regression_margin must be finite in [0, 1]")
        self.margin = regression_margin
        self.recency_half_life_days = recency_half_life_days
        self.recency_strength = recency_strength
        self.recency_floor = recency_floor
        self.max_history = max(1, int(max_history))
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), factory=ClosingConnection)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS baselines (
                    name TEXT PRIMARY KEY,
                    score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    test_queries_json TEXT NOT NULL,
                    measured_at REAL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS regression_checks (
                    check_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    passed INTEGER,
                    failed_capabilities_json TEXT,
                    scores_json TEXT,
                    baselines_json TEXT,
                    checked_at REAL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS config_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    config_json TEXT,
                    reason TEXT,
                    created_at REAL
                )
            """)
            columns = [r[1] for r in conn.execute(
                "PRAGMA table_info(config_snapshots)")]
            if "passed" not in columns:
                # Verdict of the check the snapshot was taken for
                # (NULL = not judged, e.g. rows from before this column).
                conn.execute(
                    "ALTER TABLE config_snapshots ADD COLUMN passed INTEGER")
            check_columns = [r[1] for r in conn.execute("PRAGMA table_info(regression_checks)")]
            if "unmeasured_json" not in check_columns:
                conn.execute("ALTER TABLE regression_checks ADD COLUMN unmeasured_json TEXT DEFAULT '[]'")
            conn.commit()

    def set_baseline(
        self,
        name: str,
        score: float,
        test_queries: List[str],
        threshold: Optional[float] = None,
    ) -> CapabilityBaseline:
        """
        Register or update a capability baseline.

        Args:
            name: Capability name (e.g., "factual_accuracy")
            score: Current baseline score (0.0-1.0)
            test_queries: Fixed queries for evaluating this capability
            threshold: Minimum acceptable score. Defaults to score - margin.
        """
        if (isinstance(score, bool) or not isinstance(score, numbers.Real)
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("baseline score must be finite in [0, 1]")
        if not test_queries or any(not isinstance(q, str) or not q.strip() for q in test_queries):
            raise ValueError("a capability needs nonempty protected test queries")
        if threshold is None:
            threshold = max(0.0, score - self.margin)
        if (isinstance(threshold, bool) or not isinstance(threshold, numbers.Real)
                or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("threshold must be finite in [0, 1]")

        baseline = CapabilityBaseline(
            name=name,
            score=score,
            threshold=threshold,
            test_queries=test_queries,
            measured_at=time.time(),
        )

        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO baselines
                (name, score, threshold, test_queries_json, measured_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                name, score, threshold,
                json.dumps(test_queries), time.time(),
            ))
            conn.commit()

        return baseline

    def get_baselines(self) -> List[CapabilityBaseline]:
        """Return all registered capability baselines."""
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM baselines ORDER BY name")
            return [
                CapabilityBaseline(
                    name=r[0], score=r[1], threshold=r[2],
                    test_queries=json.loads(r[3]),
                    measured_at=r[4] or 0.0,
                )
                for r in cur.fetchall()
            ]

    def check_regression(
        self,
        config: Optional[Dict[str, Any]] = None,
    ) -> RegressionCheck:
        """
        Check all capability baselines for regression.

        eval_fn measures the current staged environment. config only labels
        its snapshot; this method neither applies nor rolls back configuration.
        Returns RegressionCheck with pass/fail and details.
        """
        baselines = self.get_baselines()
        if not baselines:
            check = RegressionCheck(
                passed=False,
                failed_capabilities=[],
                scores={}, baselines={},
                checked_at=time.time(),
                unmeasured_capabilities=["__no_baselines__"],
            )
            self._log_check(check)
            return check

        # Snapshot config for rollback
        snapshot_id = None
        if config is not None:
            snapshot_id = self._snapshot_config(config, "pre_regression_check")

        failed = []
        scores = {}
        baseline_scores = {}
        unmeasured = []

        for bl in baselines:
            measured = self._measure(bl)
            # No usable measurement is a failed check, never a pass.
            current_score = 0.0 if measured is None else measured
            if measured is None:
                unmeasured.append(bl.name)

            scores[bl.name] = round(current_score, 4)
            baseline_scores[bl.name] = bl.score

            if measured is None or current_score < bl.threshold:
                failed.append(bl.name)

        passed = len(failed) == 0
        check = RegressionCheck(
            passed=passed,
            failed_capabilities=failed,
            scores=scores,
            baselines=baseline_scores,
            checked_at=time.time(),
            unmeasured_capabilities=unmeasured,
        )

        # Log check
        self._log_check(check, snapshot_id)
        return check

    def _measure(self, bl: CapabilityBaseline) -> Optional[float]:
        """Current 0.0-1.0 score of a capability, or None if unusable.

        Unusable: eval_fn raised, or returned something that is not a
        finite number in 0-1.  NaN compares False with every threshold (it
        used to pass the check), and one percent-scale reading (85.0) would
        ratchet the baseline to a level nothing can reach again.
        """
        if (any(isinstance(v, bool) or not isinstance(v, numbers.Real)
                or not math.isfinite(v) or not 0 <= v <= 1
                for v in (bl.score, bl.threshold))
                or not bl.test_queries
                or any(not isinstance(q, str) or not q.strip() for q in bl.test_queries)):
            log.warning("Unusable persisted baseline for %s", bl.name)
            return None
        try:
            value = self.eval_fn(bl.name, bl.test_queries)
        except Exception as exc:
            log.warning("Capability eval failed for %s: %s", bl.name, exc)
            return None
        if (isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value)
                or not -1e-9 <= value <= 1.0 + 1e-9):
            log.warning(
                "Capability eval for %s returned %r, not a 0.0-1.0 score",
                bl.name, value)
            return None
        return min(1.0, max(0.0, float(value)))

    def update_baselines(self) -> Dict[str, float]:
        """
        Re-measure all baselines using current system state.
        Only RAISES baselines, never lowers them (ratchet up).
        """
        baselines = self.get_baselines()
        updates = {}

        for bl in baselines:
            current = self._measure(bl)
            if current is None:
                continue

            if current > bl.score:
                # Ratchet up: new baseline is higher
                self.set_baseline(
                    bl.name, current, bl.test_queries,
                    threshold=max(bl.threshold, current - self.margin),
                )
                updates[bl.name] = current

        return updates

    def rollback_to_last(self) -> Optional[Dict[str, Any]]:
        """Return the most recent config snapshot with an explicit passing check.

        check_regression snapshots the config it is about to judge, so the
        newest snapshot after a failed check is the failing config itself;
        rolling back to it restored nothing.
        """
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT config_json FROM config_snapshots "
                "WHERE passed = 1 "
                "ORDER BY created_at DESC, snapshot_id DESC LIMIT 1"
            )
            row = cur.fetchone()
        if row:
            return json.loads(row[0])
        return None

    def recent_checks(
        self, since: Any = None, limit: int = 20,
    ) -> List[RegressionCheck]:
        """Regression checks newest first; ``since`` (epoch, ISO-8601 string
        or datetime) keeps those run after that time."""
        cutoff = None
        if since is not None:
            cutoff = parse_timestamp(since)
            if cutoff is None:
                raise ValueError(f"since is not a time: {since!r}")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT passed, failed_capabilities_json, scores_json, "
                "baselines_json, checked_at, unmeasured_json FROM regression_checks "
                "WHERE (? IS NULL OR checked_at >= ?) "
                "ORDER BY checked_at DESC, check_id DESC LIMIT ?",
                (cutoff, cutoff, max(0, int(limit))),
            ).fetchall()
        return [
            RegressionCheck(
                passed=bool(r[0]),
                failed_capabilities=json.loads(r[1] or "[]"),
                scores=json.loads(r[2] or "{}"),
                baselines=json.loads(r[3] or "{}"),
                checked_at=r[4] or 0.0,
                unmeasured_capabilities=json.loads(r[5] or "[]"),
            )
            for r in rows
        ]

    def consolidate(
        self,
        experience_prune_fn: Optional[Callable[[], int]] = None,
        config_prune_fn: Optional[Callable[[], int]] = None,
        telemetry_compact_fn: Optional[Callable[[], int]] = None,
    ) -> ConsolidationResult:
        """
        Run memory consolidation cycle.

        Each prune/compact function is optional. They should:
        - Remove low-quality entries
        - Merge redundant data
        - Return count of items affected
        """
        t0 = time.time()
        result = ConsolidationResult()

        if experience_prune_fn:
            try:
                result.experiences_pruned = experience_prune_fn()
            except Exception as exc:
                log.debug("Consolidation step failed: %s", exc)

        if config_prune_fn:
            try:
                result.configs_pruned = config_prune_fn()
            except Exception as exc:
                log.debug("Consolidation step failed: %s", exc)

        if telemetry_compact_fn:
            try:
                result.telemetry_compacted = telemetry_compact_fn()
            except Exception as exc:
                log.debug("Consolidation step failed: %s", exc)

        result.duration_ms = (time.time() - t0) * 1000
        return result

    def health_report(self) -> Dict[str, Any]:
        """Generate a health report of the continual learning system."""
        baselines = self.get_baselines()

        with self._connect() as conn:
            total_checks = (conn.execute(
                "SELECT COUNT(*) FROM regression_checks"
            ).fetchone() or (0,))[0]
            failed_checks = (conn.execute(
                "SELECT COUNT(*) FROM regression_checks WHERE passed = 0"
            ).fetchone() or (0,))[0]
            snapshots = (conn.execute(
                "SELECT COUNT(*) FROM config_snapshots"
            ).fetchone() or (0,))[0]
            history = conn.execute(
                "SELECT passed, checked_at FROM regression_checks"
            ).fetchall()

        # Same rate with recent checks counting for more: a regression that
        # was fixed long ago should not look like today's state.
        now = time.time()
        weighted = [
            (passed, blend(1.0, ts, now, self.recency_half_life_days,
                           self.recency_strength, self.recency_floor))
            for passed, ts in history
        ]
        weight_sum = sum(w for _passed, w in weighted)

        return {
            "capabilities_tracked": len(baselines),
            "baselines": {
                bl.name: {
                    "score": bl.score,
                    "threshold": bl.threshold,
                    "test_queries": len(bl.test_queries),
                    "measured_at": bl.measured_at,
                    "age_days": age_days(bl.measured_at, now),
                }
                for bl in baselines
            },
            "total_regression_checks": total_checks,
            "failed_checks": failed_checks,
            "failure_rate": (
                round(failed_checks / total_checks, 3)
                if total_checks > 0 else 0.0
            ),
            "recent_failure_rate": (
                round(sum(w for passed, w in weighted if not passed)
                      / weight_sum, 3)
                if weight_sum > 0 else 0.0
            ),
            "config_snapshots": snapshots,
        }

    def _snapshot_config(self, config: Dict[str, Any], reason: str) -> Optional[int]:
        try:
            with self._connect() as conn:
                cur = conn.execute("""
                    INSERT INTO config_snapshots (config_json, reason, created_at)
                    VALUES (?, ?, ?)
                """, (json.dumps(config, default=str), reason, time.time()))
                conn.commit()
                return cur.lastrowid
        except Exception as exc:
            log.debug("Continual learner: %s", exc)
            return None

    def _log_check(
        self, check: RegressionCheck, snapshot_id: Optional[int] = None,
    ) -> None:
        try:
            with self._connect() as conn:
                if snapshot_id is not None:
                    conn.execute(
                        "UPDATE config_snapshots SET passed = ? "
                        "WHERE snapshot_id = ?",
                        (1 if check.passed else 0, snapshot_id),
                    )
                conn.execute("""
                    INSERT INTO regression_checks
                    (passed, failed_capabilities_json, scores_json,
                     baselines_json, checked_at, unmeasured_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    1 if check.passed else 0,
                    json.dumps(check.failed_capabilities),
                    json.dumps(check.scores),
                    json.dumps(check.baselines),
                    check.checked_at,
                    json.dumps(check.unmeasured_capabilities),
                ))
                # Both tables grew by a row per check, for ever.  The newest
                # passing snapshot is kept whatever its age: it is the
                # rollback target.
                conn.execute(
                    "DELETE FROM regression_checks WHERE check_id NOT IN ("
                    "SELECT check_id FROM regression_checks "
                    "ORDER BY check_id DESC LIMIT ?)", (self.max_history,))
                conn.execute(
                    "DELETE FROM config_snapshots WHERE snapshot_id NOT IN ("
                    "SELECT snapshot_id FROM config_snapshots "
                    "ORDER BY snapshot_id DESC LIMIT ?) "
                    "AND snapshot_id != COALESCE((SELECT MAX(snapshot_id) "
                    "FROM config_snapshots WHERE passed = 1), -1)",
                    (self.max_history,))
                conn.commit()
        except Exception as exc:
            log.debug("Continual learner: %s", exc)
