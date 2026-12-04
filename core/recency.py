"""
Recency weighting
-----------------
One place for "newer counts for more", shared by retrieval, memory and the
self-improvement loops.

Non-programmer explanation:
A lesson learned yesterday is more likely to describe how things work now
than one learned a year ago.  These helpers turn "how old is this?" into a
number between ``floor`` and 1.0 and mix it into a relevance score, so new
findings surface first without old ones disappearing.

The decay is exponential: an item one half-life old weighs half as much as
a new one (before the floor).  Recency is always a *bias*, never a filter:
``blend`` scales a score, it does not drop anything.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")

DEFAULT_HALF_LIFE_DAYS = 30.0
DEFAULT_FLOOR = 0.25
DEFAULT_STRENGTH = 0.3

_SECONDS_PER_DAY = 86400.0
# Epoch values above this are milliseconds (year 2001 in ms is 9.8e11;
# year 5000 in seconds is 9.5e10).
_MILLISECOND_THRESHOLD = 1.0e11


def parse_timestamp(value: Any) -> Optional[float]:
    """Turn a stored time into epoch seconds, or ``None`` if it is not one.

    Accepts epoch seconds or milliseconds (int, float or numeric string),
    ``datetime`` objects and ISO-8601 strings (with or without a zone; a
    naive value is read as UTC, which is how every JCoder store writes).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                return None
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
    if not math.isfinite(number) or number <= 0:
        return None
    if number > _MILLISECOND_THRESHOLD:
        number /= 1000.0
    return number


def age_days(timestamp: Any, now: Optional[float] = None) -> Optional[float]:
    """Age in days (never negative), or ``None`` when the time is unknown."""
    ts = parse_timestamp(timestamp)
    if ts is None:
        return None
    current = time.time() if now is None else now
    return max(0.0, (current - ts) / _SECONDS_PER_DAY)


def recency_weight(
    timestamp: Any,
    now: Optional[float] = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    floor: float = DEFAULT_FLOOR,
    unknown: Optional[float] = None,
) -> float:
    """Weight in ``[floor, 1.0]``: 1.0 for something new, halving every half-life.

    An item with no usable timestamp gets ``unknown`` (default: the floor),
    so undated material is treated as old rather than as brand new.
    A ``half_life_days`` of zero or less switches the decay off (weight 1.0).
    """
    floor = min(1.0, max(0.0, floor))
    if half_life_days <= 0:
        return 1.0
    age = age_days(timestamp, now)
    if age is None:
        return floor if unknown is None else min(1.0, max(0.0, unknown))
    return max(floor, 0.5 ** (age / half_life_days))


def blend(
    score: float,
    timestamp: Any,
    now: Optional[float] = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    strength: float = DEFAULT_STRENGTH,
    floor: float = DEFAULT_FLOOR,
) -> float:
    """Scale a relevance score by recency.

    ``strength`` is how much of the score recency may take away: 0 leaves the
    score untouched, 1 multiplies it by the full recency weight.  With the
    defaults a year-old item keeps about 78% of its score, so a clearly more
    relevant old item still beats a marginal new one.
    """
    strength = min(1.0, max(0.0, strength))
    if strength == 0.0:
        return score
    weight = recency_weight(timestamp, now, half_life_days, floor)
    return score * ((1.0 - strength) + strength * weight)


def rerank_by_recency(
    items: Sequence[T],
    score_of: Callable[[T], float],
    time_of: Callable[[T], Any],
    now: Optional[float] = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    strength: float = DEFAULT_STRENGTH,
    floor: float = DEFAULT_FLOOR,
) -> List[Tuple[float, T]]:
    """Return ``(blended_score, item)`` sorted best first.

    The sort is stable, so items the blend cannot separate keep the order
    they came in.
    """
    current = time.time() if now is None else now
    scored = [
        (blend(score_of(item), time_of(item), current, half_life_days,
               strength, floor), item)
        for item in items
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


def newest_first(items: Iterable[T], time_of: Callable[[T], Any]) -> List[T]:
    """Sort by time, newest first; undated items go last in their own order."""
    dated: List[Tuple[float, int, T]] = []
    undated: List[T] = []
    for position, item in enumerate(items):
        ts = parse_timestamp(time_of(item))
        if ts is None:
            undated.append(item)
        else:
            dated.append((ts, -position, item))
    dated.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [item for _ts, _pos, item in dated] + undated
