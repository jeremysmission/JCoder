"""
Recency policy for the self-learning stores
-------------------------------------------
The decay itself lives in :mod:`core.recency`; this module only carries the
three settings (half-life, strength, floor) from configuration to the stores
that read back what was learned, and offers the two small helpers those
stores share: turning a ``since`` argument into a time, and writing a
stored time so a reader (or a model) can see which of two lessons is newer.

Non-programmer explanation:
Every store that remembers lessons ranks them by "how well does this fit
the question".  The policy nudges that ranking toward what was learned
recently, without ever hiding the old lessons: a clearly better old lesson
still wins over a marginal new one.

Settings (``agent.self_learning`` in config/agent.yaml):
    recency_half_life_days  after this many days a lesson's recency weight
                            has halved (default 30; 0 switches recency off)
    recency_strength        how much of a score recency may take away,
                            0..1 (default 0.3; 0 = the old ordering)
    recency_floor           the lowest recency weight an old or undated
                            lesson can get, 0..1 (default 0.25)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, TypeVar

from core import recency

T = TypeVar("T")


@dataclass(frozen=True)
class RecencyPolicy:
    """Half-life, strength and floor, as one value that stores can share."""

    half_life_days: float = recency.DEFAULT_HALF_LIFE_DAYS
    strength: float = recency.DEFAULT_STRENGTH
    floor: float = recency.DEFAULT_FLOOR

    @classmethod
    def from_config(cls, config: Optional[Mapping[str, Any]]) -> "RecencyPolicy":
        """Build from a settings mapping; missing or unusable values keep
        their defaults (a typo in the YAML must not stop the agent)."""
        config = config or {}

        def number(key: str, default: float) -> float:
            value = config.get(key, default)
            if isinstance(value, bool):
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        return cls(
            half_life_days=number("recency_half_life_days", cls.half_life_days),
            strength=number("recency_strength", cls.strength),
            floor=number("recency_floor", cls.floor),
        )

    @property
    def enabled(self) -> bool:
        return self.strength > 0 and self.half_life_days > 0

    def weight(self, timestamp: Any, now: Optional[float] = None) -> float:
        """Recency weight in ``[floor, 1]`` (1.0 = new)."""
        return recency.recency_weight(
            timestamp, now, self.half_life_days, self.floor)

    def blend(self, score: float, timestamp: Any,
              now: Optional[float] = None) -> float:
        """``score`` scaled by recency; unchanged when the policy is off."""
        return recency.blend(
            score, timestamp, now, self.half_life_days, self.strength, self.floor)

    def rerank(self, items: Sequence[T], score_of: Callable[[T], float],
               time_of: Callable[[T], Any],
               now: Optional[float] = None) -> List[Tuple[float, T]]:
        """``(blended_score, item)`` best first; ties keep their order."""
        return recency.rerank_by_recency(
            items, score_of, time_of, now,
            self.half_life_days, self.strength, self.floor)

    def decayed(self, amount: float, since: Any,
                now: Optional[float] = None) -> float:
        """``amount`` after plain exponential decay from ``since`` to now.

        For running totals (bandit evidence): no floor and no strength,
        just "half as much after one half-life".  An unknown time leaves
        the amount as it is.
        """
        if self.half_life_days <= 0 or recency.parse_timestamp(since) is None:
            return amount
        return amount * recency.recency_weight(
            since, now, self.half_life_days, floor=0.0)


DEFAULT_POLICY = RecencyPolicy()


def since_epoch(since: Any) -> Optional[float]:
    """Epoch seconds for a ``since`` argument, ``None`` for "everything".

    Accepts whatever :func:`core.recency.parse_timestamp` does (epoch
    seconds, milliseconds, ISO string, ``datetime``).
    """
    return recency.parse_timestamp(since)


def is_since(timestamp: Any, since: Any) -> bool:
    """True when ``timestamp`` is at or after ``since`` (no ``since`` = True).

    An undated item is never "new since": it cannot be shown to be.
    """
    cutoff = since_epoch(since)
    if cutoff is None:
        return True
    ts = recency.parse_timestamp(timestamp)
    return ts is not None and ts >= cutoff


def describe_time(timestamp: Any, now: Optional[float] = None) -> str:
    """A stored time as ``2026-11-30 (2 days ago)``, or ``undated``.

    Used wherever lessons are shown or put into a prompt, so it is visible
    which of two lessons is the newer one.
    """
    ts = recency.parse_timestamp(timestamp)
    if ts is None:
        return "undated"
    day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    age = max(0.0, ((time.time() if now is None else now) - ts) / 86400.0)
    if age < 1.0:
        ago = "today"
    elif age < 2.0:
        ago = "1 day ago"
    else:
        ago = f"{int(age)} days ago"
    return f"{day} ({ago})"
