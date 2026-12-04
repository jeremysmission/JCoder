"""
Quality-Diversity Archive (MAP-Elites Pattern)
-------------------------------------------------
Instead of keeping only the single best config/prompt/answer,
maintains a diverse archive of high-quality solutions across
different behavioral niches.

Based on:
- MAP-Elites (2015): Illuminating search spaces of solutions
- Quality-Diversity Optimization (2020): Diverse high-performing solutions
- CMA-ME (GECCO 2020): Combining CMA-ES with MAP-Elites archives

Key insight: A single "best" configuration doesn't exist. Different
types of queries need different configurations. MAP-Elites discovers
the best configuration for EACH niche.

Behavior space dimensions:
1. Query complexity (simple <-> hard)
2. Answer type (lookup <-> reasoning)
3. Retrieval confidence (low <-> high)

Each cell in the archive stores the best-performing configuration
for that specific niche. This gives the system N specialized
configurations instead of one generalist.
"""

from __future__ import annotations

import copy
import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.recency import (
    DEFAULT_FLOOR,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_STRENGTH,
    blend,
    parse_timestamp,
)
from core.sqlite_owner import ClosingConnection


@dataclass
class ArchiveCell:
    """A single cell in the MAP-Elites archive."""
    niche_key: str  # e.g. "complex_reasoning_highconf"
    config_json: str  # serialized configuration
    fitness: float  # quality score
    behavior: Dict[str, float]  # behavior descriptor values
    visits: int = 0
    last_updated: float = 0.0
    improvement_count: int = 0  # how many times this cell was improved


@dataclass
class QDSolution:
    """A candidate solution with its behavior descriptor."""
    config: Dict[str, Any]
    fitness: float
    behavior: Dict[str, float]  # values for each behavior dimension
    niche_key: str = ""


# ---------------------------------------------------------------------------
# Behavior descriptor computation
# ---------------------------------------------------------------------------

def compute_behavior(
    query_complexity: float,
    answer_type: str,
    retrieval_confidence: float,
) -> Dict[str, float]:
    """
    Compute behavior descriptor from query characteristics.

    Returns a dict with normalized (0-1) values for each dimension.
    """
    # Discretize answer type to numeric
    type_map = {
        "lookup": 0.0,
        "explain": 0.25,
        "debug": 0.5,
        "reasoning": 0.75,
        "design": 1.0,
    }
    answer_val = type_map.get(answer_type, 0.5)

    return {
        "complexity": max(0.0, min(1.0, query_complexity)),
        "answer_type": answer_val,
        "retrieval_conf": max(0.0, min(1.0, retrieval_confidence)),
    }


def niche_key(behavior: Dict[str, float], resolution: int = 4) -> str:
    """
    Map continuous behavior to discrete niche key.

    resolution=4 means each dimension is divided into 4 bins,
    giving 4^3 = 64 total niches.
    """
    parts = []
    for dim in sorted(behavior.keys()):
        val = behavior[dim]
        # Clamp both ends: a negative value used to make a "bucket=-2" key
        # outside the grid that coverage() counts against.
        bucket = max(0, min(resolution - 1, int(val * resolution)))
        parts.append(f"{dim}={bucket}")
    return "|".join(parts)


# ---------------------------------------------------------------------------
# MAP-Elites Archive
# ---------------------------------------------------------------------------

class QualityDiversityArchive:
    """
    MAP-Elites archive: maintains the best solution per behavioral niche.

    Unlike standard optimization (one best solution), this finds the
    best solution for EACH type of problem. Result: a gallery of
    specialized configurations.
    """

    def __init__(
        self,
        db_path: str = "_qd_archive/archive.db",
        resolution: int = 4,
        recency_half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = DEFAULT_STRENGTH,
        recency_floor: float = DEFAULT_FLOOR,
        history_limit: int = 5000,
    ):
        """
        Args:
            db_path: SQLite path for persistent archive
            resolution: Grid resolution per behavior dimension
                        4 = 64 niches (4^3), 5 = 125 niches, etc.
            recency_half_life_days / recency_strength / recency_floor:
                how much an elite's fitness fades while nothing re-confirms
                it (see core.recency.blend).  A stale elite can then be
                replaced by a fresh solution that is nearly as good.
                Strength 0 is classic MAP-Elites: best fitness ever wins.
            history_limit: rows kept in the history table (newest win)
        """
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self.resolution = resolution
        self.recency_half_life_days = recency_half_life_days
        self.recency_strength = recency_strength
        self.recency_floor = recency_floor
        self.history_limit = max(1, int(history_limit))
        self._init_db()

    def _effective(self, fitness: float, last_updated: Any,
                   now: Optional[float] = None) -> float:
        """Fitness as it counts today: the stored value faded by its age."""
        return blend(fitness, last_updated, now, self.recency_half_life_days,
                     self.recency_strength, self.recency_floor)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), factory=ClosingConnection)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS archive (
                    niche_key TEXT PRIMARY KEY,
                    config_json TEXT NOT NULL,
                    fitness REAL NOT NULL,
                    behavior_json TEXT NOT NULL,
                    visits INTEGER DEFAULT 0,
                    last_updated REAL,
                    improvement_count INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    niche_key TEXT,
                    fitness REAL,
                    config_json TEXT,
                    timestamp REAL
                )
            """)
            conn.commit()

    def add(self, solution: QDSolution) -> bool:
        """
        Try to add a solution to the archive.

        Returns True if the solution was accepted (either filled an empty
        niche or improved an existing one).
        """
        key = niche_key(solution.behavior, self.resolution)
        solution.niche_key = key

        with self._connect() as conn:
            # Check existing
            cur = conn.execute(
                "SELECT fitness, visits, last_updated FROM archive "
                "WHERE niche_key = ?",
                (key,),
            )
            row = cur.fetchone()

            if row is None:
                # Empty niche -- always accept
                conn.execute("""
                    INSERT INTO archive
                    (niche_key, config_json, fitness, behavior_json,
                     visits, last_updated, improvement_count)
                    VALUES (?, ?, ?, ?, 1, ?, 0)
                """, (
                    key, json.dumps(solution.config), solution.fitness,
                    json.dumps(solution.behavior), time.time(),
                ))
                self._log_history(conn, key, solution)
                conn.commit()
                return True

            existing_fitness = row[0]
            existing_visits = row[1]

            # The elite defends its cell with its fitness as it counts
            # today, so one that nothing has re-confirmed for a long time
            # gives way to a fresh solution that is nearly as good.
            if solution.fitness > self._effective(existing_fitness, row[2]):
                # Only a real gain in fitness counts as an improvement.
                improved = 1 if solution.fitness > existing_fitness else 0
                conn.execute("""
                    UPDATE archive SET
                        config_json = ?,
                        fitness = ?,
                        behavior_json = ?,
                        visits = ?,
                        last_updated = ?,
                        improvement_count = improvement_count + ?
                    WHERE niche_key = ?
                """, (
                    json.dumps(solution.config), solution.fitness,
                    json.dumps(solution.behavior),
                    existing_visits + 1, time.time(), improved, key,
                ))
                self._log_history(conn, key, solution)
                conn.commit()
                return True

            # Inferior solution -- just increment visits
            conn.execute(
                "UPDATE archive SET visits = visits + 1 WHERE niche_key = ?",
                (key,),
            )
            conn.commit()
            return False

    def lookup(self, behavior: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """
        Find the best config for a given behavior descriptor.
        Returns the config dict or None if the niche is empty.

        ``fitness`` is the stored value; ``effective_fitness`` is the same
        value faded by how long ago it was last confirmed.
        """
        key = niche_key(behavior, self.resolution)

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT config_json, fitness, last_updated FROM archive "
                "WHERE niche_key = ?",
                (key,),
            )
            row = cur.fetchone()

        if row:
            return {
                "config": json.loads(row[0]),
                "fitness": row[1],
                "niche": key,
                "last_updated": row[2],
                "effective_fitness": self._effective(row[1], row[2]),
            }

        # Fallback: find nearest occupied niche
        return self._nearest_niche(behavior)

    def _nearest_niche(self, behavior: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """Find the nearest occupied niche by behavior distance."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT niche_key, config_json, fitness, behavior_json, "
                "last_updated FROM archive"
            )
            rows = cur.fetchall()

        if not rows:
            return None

        now = time.time()
        best_dist = float("inf")
        best_row = None
        best_eff = 0.0

        for row in rows:
            stored_behavior = json.loads(row[3])
            dist = sum(
                (behavior.get(k, 0.0) - stored_behavior.get(k, 0.0)) ** 2
                for k in behavior
            )
            eff = self._effective(row[2], row[4], now)
            # On an exact tie prefer the fitter niche (as it counts today),
            # not the older row.
            if dist < best_dist or (
                    best_row is not None and dist == best_dist
                    and eff > best_eff):
                best_dist = dist
                best_row = row
                best_eff = eff

        if best_row:
            return {
                "config": json.loads(best_row[1]),
                "fitness": best_row[2],
                "niche": best_row[0],
                "distance": round(math.sqrt(best_dist), 4),
                "last_updated": best_row[4],
                "effective_fitness": best_eff,
            }
        return None

    def coverage(self) -> Dict[str, Any]:
        """Report archive coverage statistics."""
        max_niches = self.resolution ** 3  # 3 behavior dimensions
        with self._connect() as conn:
            cur = conn.execute("""
                SELECT COUNT(*), AVG(fitness), MAX(fitness),
                       SUM(visits), SUM(improvement_count)
                FROM archive
            """)
            row = cur.fetchone()

        if not row or row[0] == 0:
            return {
                "filled": 0,
                "max_niches": max_niches,
                "coverage_pct": 0.0,
            }

        return {
            "filled": row[0],
            "max_niches": max_niches,
            "coverage_pct": round(100.0 * row[0] / max_niches, 1),
            "avg_fitness": round(row[1], 3),
            "max_fitness": round(row[2], 3),
            "total_visits": row[3],
            "total_improvements": row[4],
        }

    def top_configs(self, limit: int = 10,
                    since: Any = None) -> List[Dict[str, Any]]:
        """Return top-performing configs across all niches.

        Ranked by fitness faded by age (``effective_fitness``), so a niche
        confirmed recently outranks an equally fit one nobody has touched
        for months.  ``since`` (epoch, ISO string or datetime) keeps only
        niches updated at or after that time.
        """
        cutoff = parse_timestamp(since)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT niche_key, config_json, fitness, behavior_json, "
                "visits, improvement_count, last_updated FROM archive "
                "ORDER BY fitness DESC"
            ).fetchall()
        now = time.time()
        ranked = []
        for r in rows:
            if cutoff is not None and (parse_timestamp(r[6]) or 0.0) < cutoff:
                continue
            ranked.append((self._effective(r[2], r[6], now), r))
        # Stable: equal blended scores keep the fitness order they came in.
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "niche": r[0],
                "config": json.loads(r[1]),
                "fitness": r[2],
                "behavior": json.loads(r[3]),
                "visits": r[4],
                "improvements": r[5],
                "last_updated": r[6],
                "effective_fitness": eff,
            }
            for eff, r in ranked[:max(0, limit)]
        ]

    def recent_changes(self, since: Any = None,
                       limit: int = 50) -> List[Dict[str, Any]]:
        """What the archive learned lately: accepted solutions, newest first.

        ``since`` (epoch, ISO string or datetime) keeps only entries logged
        at or after that time.
        """
        cutoff = parse_timestamp(since)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT niche_key, fitness, config_json, timestamp FROM history "
                "WHERE timestamp >= ? ORDER BY entry_id DESC LIMIT ?",
                (cutoff if cutoff is not None else 0.0, max(0, limit)),
            ).fetchall()
        return [
            {"niche": r[0], "fitness": r[1],
             "config": json.loads(r[2] or "{}"), "timestamp": r[3]}
            for r in rows
        ]

    def underexplored_niches(self, min_visits: int = 3) -> List[str]:
        """Find niches that haven't been explored enough."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT niche_key FROM archive WHERE visits < ? "
                "ORDER BY visits ASC",
                (min_visits,),
            )
            return [r[0] for r in cur.fetchall()]

    def export_gallery(self) -> Dict[str, Any]:
        """Export the full archive as a gallery for visualization."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT niche_key, config_json, fitness, behavior_json, "
                "visits, improvement_count FROM archive ORDER BY niche_key"
            )
            cells = [
                {
                    "niche": r[0],
                    "config": json.loads(r[1]),
                    "fitness": r[2],
                    "behavior": json.loads(r[3]),
                    "visits": r[4],
                    "improvements": r[5],
                }
                for r in cur.fetchall()
            ]

        return {
            "coverage": self.coverage(),
            "cells": cells,
            "exported_at": time.time(),
        }

    def _log_history(self, conn: sqlite3.Connection,
                      key: str, solution: QDSolution) -> None:
        conn.execute("""
            INSERT INTO history (niche_key, fitness, config_json, timestamp)
            VALUES (?, ?, ?, ?)
        """, (key, solution.fitness, json.dumps(solution.config), time.time()))
        # Nothing ever trimmed this table; keep the newest history_limit rows.
        conn.execute(
            "DELETE FROM history WHERE entry_id <= "
            "(SELECT MAX(entry_id) FROM history) - ?",
            (self.history_limit,),
        )
