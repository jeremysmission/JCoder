"""
Feedback Router — Outcome Observations and Verified Rewards
-------------------------------------------
Dispatches observations to registered consumers. Default reward consumers
require typed independent host outcome evidence. A model score, completed tool
call or explicit user preference alone is not such evidence. Uncertainty scores
are diagnostics, not proof of learnability or demonstrated improvement.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from core.outcome_verification import OutcomeEvidence, verified_reward

log = logging.getLogger(__name__)


@dataclass
class Outcome:
    """A structured outcome from any subsystem interaction."""
    query: str
    answer: str = ""
    score: float = 0.0
    source: str = ""  # which subsystem generated this
    category: str = ""
    context_chunks: int = 0
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    verification: OutcomeEvidence = field(default_factory=OutcomeEvidence)
    feedback: Optional[str] = None  # explicit user preference: "good" | "bad"

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("score must be finite in [0, 1]")
        if not isinstance(self.verification, OutcomeEvidence):
            raise TypeError("verification must be typed host OutcomeEvidence")
        if self.feedback not in (None, "good", "bad"):
            raise ValueError("feedback must be good, bad, or None")

    @property
    def reward(self) -> Optional[float]:
        """Verified correctness reward; None is neither success nor failure."""
        return verified_reward(self.verification)

    @property
    def is_success(self) -> bool:
        """Legacy score-based label, not a verified correctness verdict."""
        return self.score >= 0.5

    @property
    def is_near_miss(self) -> bool:
        """Diagnostic score-band flag; not measured repair value."""
        return 0.3 <= self.score <= 0.7

    @property
    def learnability(self) -> float:
        """Legacy uncertainty heuristic, highest at score0.5; not efficacy."""
        return 1.0 - abs(2.0 * self.score - 1.0)


class FeedbackRouter:
    """Routes outcomes to all connected subsystems simultaneously.

    Consumers register via register(). Default reward consumers enforce the
    verification boundary; custom consumers must interpret evidence explicitly.
    """

    def __init__(self, log_dir: str = "logs/feedback_router"):
        self._consumers: Dict[str, Callable[[Outcome], None]] = {}
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._outcome_count = 0
        self._high_learnability_count = 0
        self._verified_passed = 0
        self._verified_failed = 0
        self._unknown = 0
        self._lock = threading.RLock()

    def register(self, name: str, consumer: Callable[[Outcome], None]) -> None:
        """Register a consumer that receives all outcomes."""
        with self._lock:
            self._consumers[name] = consumer
        log.info("FeedbackRouter: registered consumer '%s'", name)

    def route(self, outcome: Outcome) -> Dict[str, bool]:
        """Route an outcome to ALL registered consumers.

        Returns consumer delivery status, not task correctness or proof that a
        learning write occurred. Unknown observations may be delivered but the
        default learning consumers skip them.
        """
        with self._lock:
            self._outcome_count += 1
            if outcome.is_near_miss:
                self._high_learnability_count += 1
            if outcome.reward == 1.0:
                self._verified_passed += 1
            elif outcome.reward == 0.0:
                self._verified_failed += 1
            else:
                self._unknown += 1
            consumers = list(self._consumers.items())

        results = {}
        for name, consumer in consumers:
            try:
                consumer(outcome)
                results[name] = True
            except Exception as exc:
                log.warning(
                    "FeedbackRouter: consumer '%s' failed: %s", name, type(exc).__name__,
                )
                results[name] = False

        # Log high-learnability outcomes for analysis
        if outcome.learnability > 0.6:
            try:
                self._log_high_learnability(outcome)
            except OSError as exc:
                log.warning("Could not log outcome diagnostics: %s", type(exc).__name__)
        if outcome.feedback is not None:
            try:
                self._log_user_feedback(outcome)
            except OSError as exc:
                log.warning("Could not log user feedback: %s", type(exc).__name__)

        return results

    def _log_high_learnability(self, outcome: Outcome) -> None:
        """Record diagnostic uncertainty, without inferring a correctness label."""
        log_file = self._log_dir / "high_learnability.jsonl"
        with self._lock, open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "query": outcome.query[:200],
                "score": outcome.score,
                "learnability": outcome.learnability,
                "source": outcome.source,
                "category": outcome.category,
                "timestamp": outcome.timestamp,
                "verification": outcome.verification.to_dict(),
            }) + "\n")

    def _log_user_feedback(self, outcome: Outcome) -> None:
        """Preserve a user's preference separately from oracle-derived rewards."""
        with self._lock, open(self._log_dir / "user_feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "query": outcome.query, "answer": outcome.answer,
                "feedback": outcome.feedback, "reported_score": outcome.score,
                "source": outcome.source, "timestamp": outcome.timestamp,
                "verification": outcome.verification.to_dict(),
            }) + "\n")

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "consumers": list(self._consumers.keys()),
                "outcomes_routed": self._outcome_count,
                "high_learnability": self._high_learnability_count,
                "verified_passed": self._verified_passed,
                "verified_failed": self._verified_failed,
                "unknown_outcomes": self._unknown,
                "learnability_rate": self._high_learnability_count / max(self._outcome_count, 1),
            }


def create_default_router(
    experience_store: Optional[Any] = None,
    strategy_db: Optional[str] = None,
    log_dir: Optional[str] = None,
) -> FeedbackRouter:
    """Create a FeedbackRouter with standard JCoder consumers wired in.

    Connects:
    - Experience Replay (successes as examples, failures as warnings)
    - Strategy Evolver (record strategy outcomes)

    ``experience_store`` is the store to feed -- the agent passes its own,
    so the router and the agent write to (and read from) the same replay
    database.  Without it, and without ``strategy_db`` / ``log_dir``, the
    old working-directory-relative locations are used.
    """
    router = FeedbackRouter(log_dir) if log_dir else FeedbackRouter()

    # Consumer 1: Experience Replay
    try:
        from core.experience_replay import ExperienceStore
        store = experience_store
        if store is None:
            store = ExperienceStore("_experience/agent_replay.db")

        def _feed_experience(outcome: Outcome) -> None:
            reward = outcome.reward
            if reward is None:
                return
            exp_id = hashlib.sha256(
                f"{outcome.source}:{outcome.query}:{outcome.timestamp}".encode()
            ).hexdigest()[:12]
            source_files = outcome.metadata.get("source_files", [])
            if reward == 1.0:
                store.store(
                    exp_id=exp_id,
                    query=outcome.query,
                    answer=outcome.answer,
                    source_files=source_files,
                    confidence=reward,
                    verification=outcome.verification,
                )
                return
            # A failure with something to learn from (the wrong answer or
            # the error) is recorded as a failure.  It used to be dropped,
            # so the loop only ever saw what had already gone right.
            what_went_wrong = (outcome.error or outcome.answer or "").strip()
            if what_went_wrong:
                store.store(
                    exp_id=exp_id,
                    query=outcome.query,
                    answer=what_went_wrong,
                    source_files=source_files,
                    confidence=reward,
                    negative=True,
                    verification=outcome.verification,
                )

        router.register("experience_replay", _feed_experience)
    except ImportError:
        log.debug("Experience replay not available for router")

    # Consumer 2: Strategy Evolver
    try:
        from core.strategy_evolver import StrategyEvolver
        evolver = StrategyEvolver(strategy_db) if strategy_db else StrategyEvolver()

        def _feed_strategy(outcome: Outcome) -> None:
            reward = outcome.reward
            if reward is None:
                return
            strategy_id = outcome.metadata.get("strategy_id")
            if strategy_id:
                evolver.record_outcome(strategy_id, outcome.query, reward)

        router.register("strategy_evolver", _feed_strategy)
    except ImportError:
        log.debug("Strategy evolver not available for router")

    return router
