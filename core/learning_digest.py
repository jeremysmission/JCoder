"""
What is new since the last cycle
--------------------------------
A self-improvement cycle that only ever looks at the all-time best lessons
never notices what the previous cycle found.  This module gathers the
newest entries from the learning stores -- what newly worked, what newly
failed, new lessons, new weak answers, new study candidates -- into one
short, dated list that a cycle can read, log, or put into a prompt.

Non-programmer explanation:
Think of it as the "since you were last here" page of a lab notebook.
``CycleMarker`` remembers when the last cycle ran; ``collect_whats_new``
asks every store for what it wrote after that; ``format_whats_new`` turns
the answers into a few lines of text, newest first.

Nothing here talks to a model, and a store that is missing or fails is
skipped: the digest is an aid, it must never stop a cycle.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from core.learning_recency import describe_time, since_epoch
from core.recency import parse_timestamp
from core.outcome_verification import load_stored_evidence, verified_reward

log = logging.getLogger(__name__)

# Order in which kinds are explained to a reader; all are shown newest first.
KINDS = ("failed", "worked", "unverified", "lesson", "procedure", "memory", "weak_answer",
         "study_candidate", "strategy", "research")


@dataclass
class Finding:
    """One new thing a store learned."""
    kind: str      # one of KINDS
    when: float    # epoch seconds
    text: str      # one line
    source: str    # which store it came from
    subject: str = ""  # the question / task it is about, when there is one


def _one_line(text: Any, limit: int = 160) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[:limit - 3].rstrip() + "..."


def _gather(name: str, source: Any, fetch: Callable[[], Iterable[Finding]],
            out: List[Finding]) -> None:
    """Add what ``fetch`` yields; a missing or failing store adds nothing."""
    if source is None:
        return
    try:
        out.extend(fetch())
    except Exception as exc:
        log.debug("What-is-new: %s skipped: %s", name, exc)


def collect_whats_new(
    since: Any = None,
    *,
    experience: Any = None,
    lessons: Any = None,
    memory: Any = None,
    procedural: Any = None,
    telemetry: Any = None,
    active: Any = None,
    meta: Any = None,
    digests: Any = None,
    per_source: int = 5,
    weak_confidence: float = 0.3,
    verified_only: bool = False,
) -> List[Finding]:
    """Newest findings from the given stores, newest first.

    ``since`` (epoch seconds or ISO time) is normally the time of the last
    cycle; without it each store gives its newest ``per_source`` entries.
    Every store is optional.  Expected, all duck-typed:

        experience  ExperienceStore        .recent(since, limit)
        lessons     LessonsIndex           .recent(since, limit)
        memory      AgentMemory            .recent(since, limit)
        procedural  ProceduralMemory       .recent(since, limit)
        telemetry   TelemetryStore         .low_confidence_queries(threshold, limit)
        active      ActiveLearner          .top_learning_opportunities(limit, since)
        meta        MetaCognitiveController.recent_outcomes(since, limit)
        digests     RapidDigester          .top_actionable(limit, since)

    Legacy experience/procedure outcomes are explicitly ``unverified`` in
    browsing output; ``verified_only`` excludes them from production prompts.
    """
    cutoff = since_epoch(since)
    found: List[Finding] = []

    def is_new(stamp: Any) -> bool:
        ts = parse_timestamp(stamp)
        return ts is not None and (cutoff is None or ts >= cutoff)

    def from_experience():
        for exp in experience.recent(since=since, limit=per_source):
            reward = verified_reward(getattr(exp, "verification", None))
            if verified_only and reward is None:
                continue
            kind = ("unverified" if reward is None else
                    "failed" if reward == 0.0 or getattr(exp, "is_failure", False) else "worked")
            yield Finding(kind, exp.timestamp,
                          f"{_one_line(exp.query, 90)} -> {_one_line(exp.answer, 110)}",
                          "experience", subject=exp.query)

    def from_lessons():
        for item in lessons.recent(since=since, limit=per_source):
            if item["result"] == "PASS":
                text = f"solved: {_one_line(item['description'], 150)}"
            else:
                text = (f"failed: {_one_line(item['description'], 90)} -- "
                        f"{_one_line(item['lesson'] or item['error'], 100)}")
            yield Finding("lesson", item["timestamp"], text, "lessons",
                          subject=item["description"])

    def from_memory():
        for item in memory.recent(since=since, limit=per_source):
            evidence = load_stored_evidence(item.get("verification"))
            if verified_only and evidence.reward is None:
                continue
            caption = ("unverified reference" if evidence.reward is None else
                       f"host-checked {evidence.verdict} ({evidence.verifier_id})")
            yield Finding("unverified" if evidence.reward is None else "memory",
                          parse_timestamp(item.get("timestamp")) or 0.0,
                          f"{caption}: {_one_line(item.get('content', ''), 200)}", "memory")

    def from_procedural():
        for exp in procedural.recent(since=since, limit=per_source):
            reward = verified_reward(getattr(exp, "verification", None))
            if verified_only and reward is None:
                continue
            verdict = "unverified outcome" if reward is None else "worked" if reward == 1.0 else "did not work"
            yield Finding("unverified" if reward is None else "procedure", exp.timestamp,
                          f"{_one_line(exp.action, 100)} {verdict}: "
                          f"{_one_line(exp.outcome, 90)}", "procedural")

    def from_telemetry():
        events = telemetry.low_confidence_queries(
            threshold=weak_confidence, limit=max(per_source * 4, 20))
        shown = 0
        for event in events:  # newest first
            if not is_new(event.timestamp):
                continue
            yield Finding("weak_answer", event.timestamp,
                          f"confidence {event.confidence:.2f}: "
                          f"{_one_line(event.query_text, 150)}", "telemetry",
                          subject=event.query_text)
            shown += 1
            if shown >= per_source:
                break

    def from_active():
        for item in active.top_learning_opportunities(limit=per_source, since=since):
            yield Finding("study_candidate",
                          parse_timestamp(item.get("scored_at")) or 0.0,
                          f"learning value {item.get('learning_value', 0):.2f}: "
                          f"{_one_line(item.get('query', ''), 150)}", "active_learner",
                          subject=item.get("query", ""))

    def from_meta():
        for item in meta.recent_outcomes(since=since, limit=per_source):
            yield Finding("strategy", item["timestamp"],
                          f"{item['strategy']} on a {item['query_type']} query "
                          f"scored {item['reward']:.2f}", "meta_cognitive")

    def from_digests():
        for item in digests.top_actionable(limit=per_source, since=since):
            yield Finding("research", parse_timestamp(item.get("digested_at")) or 0.0,
                          f"{_one_line(item.get('title', ''), 100)}: "
                          f"{_one_line(item.get('summary', ''), 100)}", "digests")

    _gather("experience", experience, from_experience, found)
    _gather("lessons", lessons, from_lessons, found)
    _gather("memory", memory, from_memory, found)
    _gather("procedural", procedural, from_procedural, found)
    _gather("telemetry", telemetry, from_telemetry, found)
    _gather("active", active, from_active, found)
    _gather("meta", meta, from_meta, found)
    _gather("digests", digests, from_digests, found)

    # With a cutoff, undated entries cannot be shown to be new: left out.
    if cutoff is not None:
        found = [f for f in found if f.when and f.when >= cutoff]
    found.sort(key=lambda f: f.when, reverse=True)
    return found


def format_whats_new(
    findings: List[Finding],
    since: Any = None,
    max_chars: int = 1500,
    now: Optional[float] = None,
) -> str:
    """The findings as a short dated list, newest first ("" when none)."""
    if not findings:
        return ""
    cutoff = since_epoch(since)
    if cutoff is None:
        header = "## Newest findings"
    else:
        header = f"## New since the last cycle ({describe_time(cutoff, now)})"
    lines = [header]
    used = len(header)
    left_out = 0
    for finding in findings:
        line = f"- [{finding.kind}, {describe_time(finding.when or None, now)}] {finding.text}"
        if used + len(line) + 1 > max_chars:
            left_out += 1
            continue
        lines.append(line)
        used += len(line) + 1
    if len(lines) == 1:
        return ""
    if left_out:
        lines.append(f"- (+{left_out} more, not shown)")
    return "\n".join(lines)


def study_candidates(findings: List[Finding], limit: int = 10) -> List[Dict[str, Any]]:
    """Questions worth studying next, taken from what newly went wrong.

    New failures, weak answers and study candidates each name a question
    the system just struggled with; those are returned (newest first, each
    question once) in the shape scripts/learning_cycle.py studies:
    ``{"id", "question", "category", "baseline_score", "source"}``.
    """
    picked: List[Dict[str, Any]] = []
    seen = set()
    for finding in findings:
        if finding.kind not in ("failed", "weak_answer", "study_candidate"):
            continue
        question = " ".join((finding.subject or "").split())
        # Tool-loop bookkeeping ("study:topic", "[rag_tool] ...") is not a
        # question anyone asked.
        if not question or question.startswith("[") or len(question) < 8:
            continue
        key = question.lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append({
            "id": f"recent:{len(picked) + 1}",
            "question": question[:500],
            "category": "recent",
            "baseline_score": 0.0,
            "source": f"recent {finding.kind} ({finding.source}, "
                      f"{describe_time(finding.when or None)})",
        })
        if len(picked) >= limit:
            break
    return picked


def open_default_stores(resolve: Optional[Callable[[str], str]] = None) -> Dict[str, Any]:
    """The agent's learning stores that exist on disk, keyed by the
    ``collect_whats_new`` argument they go to.

    Nothing is created: a store whose file does not exist yet is left out.
    ``resolve`` maps a configured relative path to a real one (default:
    core.paths.resolve_data_path).  Close the returned stores that have a
    ``close`` method when done.
    """
    if resolve is None:
        from core.paths import resolve_data_path as resolve

    def experience(path):
        from core.experience_replay import ExperienceStore
        return ExperienceStore(path)

    def procedural(path):
        from core.procedural_memory import ProceduralMemory
        return ProceduralMemory(path)

    def telemetry(path):
        from core.telemetry import TelemetryStore
        return TelemetryStore(path)

    def meta(path):
        from core.meta_cognitive import MetaCognitiveController
        return MetaCognitiveController(db_path=path)

    def lessons(path):
        from core.lessons_index import LessonsIndex
        return LessonsIndex(path)

    def active(path):
        from core.active_learner import ActiveLearner
        return ActiveLearner(generate_fn=lambda query, temperature: "", db_path=path)

    stores: Dict[str, Any] = {}
    for name, relative, build in (
        ("experience", "_experience/agent_replay.db", experience),
        ("procedural", "_procedural_memory/memory.db", procedural),
        ("telemetry", "_telemetry/agent_events.db", telemetry),
        ("meta", "_meta_cog/agent_controller.db", meta),
        ("lessons", "data/indexes/lessons_learned.fts5.db", lessons),
        ("active", "_active_learn/agent_learner.db", active),
    ):
        try:
            path = Path(resolve(relative))
            if path.exists():
                stores[name] = build(str(path))
        except Exception as exc:
            log.warning("What-is-new: cannot open %s: %s", name, exc)
    return stores


def close_stores(stores: Dict[str, Any]) -> None:
    """Close the stores of ``open_default_stores`` that hold a connection."""
    for store in stores.values():
        close = getattr(store, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                log.debug("What-is-new: close failed: %s", exc)


class CycleMarker:
    """Remembers when the last self-improvement cycle ran.

    A small JSON file: ``{"last_cycle_at": <epoch>, "cycles": <count>}``.
    ``last()`` is what to pass as ``since``; ``mark()`` is called when a
    cycle has finished, so the next one sees what this one found.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def _read(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def last(self) -> Optional[float]:
        """Epoch seconds of the last finished cycle, None before the first."""
        return parse_timestamp(self._read().get("last_cycle_at"))

    @property
    def cycles(self) -> int:
        try:
            return int(self._read().get("cycles", 0))
        except (TypeError, ValueError):
            return 0

    def mark(self, now: Optional[float] = None, **info: Any) -> float:
        """Record that a cycle finished (at ``now``); returns that time.

        Written beside the file and swapped in, so a crash mid-write cannot
        leave a truncated marker that reads as "never ran".
        """
        stamp = time.time() if now is None else now
        data = self._read()
        data.update(info)
        data["last_cycle_at"] = stamp
        data["cycles"] = self.cycles + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)
        return stamp
