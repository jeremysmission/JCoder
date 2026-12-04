"""
Playbook: short lessons the agent learned, each with its evidence
------------------------------------------------------------------
After a task, the agent writes down what it learned as one or two short
rules ("Run the tests before calling a fix done").  This module keeps those
rules, curates them and hands the relevant ones to the next task.

Why rules and not old transcripts (research, 2026):
  * Replaying whole earlier runs misleads an agent on new tasks; condensed
    lessons transfer much better (arXiv 2604.27003, 2604.14004, 2609.35808).
  * A playbook edited a little at a time, never rewritten as a whole, keeps
    the detail that matters (ACE, ICLR 2026, arXiv 2510.04618).
  * Every lesson keeps the evidence it came from -- the task, the steps,
    the result -- and the agent can open it before relying on the rule
    (WikiTrace, arXiv 2611.14320: fewer tasks broken by memory).
  * A new lesson is used only after a check shows it does not make things
    worse (SkillOpt arXiv 2605.23904, VALVE arXiv 2609.32990).  Here: it
    starts on *probation* and becomes *active* after passing the gate
    (core/playbook_gate.py) or when the owner promotes it.
  * The bank stays small: a new lesson that says what an existing one says
    is merged into it, each scope has a size cap, and lessons are kept per
    project, per language and globally so they do not interfere (CODESKILL
    arXiv 2605.25430, RIZZ arXiv 2606.20638).

Statuses: probation -> active -> retired.  Only active lessons reach the
prompt.  A lesson that keeps going with failed runs is sent back to
probation to be checked again.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from core.learning_recency import RecencyPolicy, describe_time
from core.playbook_provenance import origin_keys

PROBATION, ACTIVE, RETIRED = "probation", "active", "retired"
STATUSES = (PROBATION, ACTIVE, RETIRED)
GLOBAL_SCOPE = "global"

MERGE_SIMILARITY = 0.65        # word overlap at which two rules say the same thing
                               # (0.6 merged 'check the alpha config' with '... beta ...')
MIN_OVERLAP = 0.34             # share of a lesson's words a task must contain
MAX_ACTIVE_PER_SCOPE = 40
MAX_LESSONS = 1000
MAX_EVIDENCE_PER_LESSON = 5
REVIEW_AFTER_USES = 5          # a lesson used this often ...
REVIEW_SUCCESS_RATE = 0.3      # ... with fewer successes goes back on probation
RULE_MIN_CHARS, RULE_MAX_CHARS = 15, 240
PROMPT_HEADER = ("Playbook: candidate rules from earlier runs, activated by a gate or "
                 "owner review. Apply only when relevant; exposure is not proof of benefit. "
                 "Call lesson_evidence with an id (e.g. L3) to inspect its evidence.\n")

_STOP = frozenset(
    "a an and are as at be before by can do does for from has have if in into "
    "is it its make of on or so than that the their then there these this to "
    "use using was were when where which while will with you your always never "
    "should must instead first".split())


def _stem(word: str) -> str:
    """Crude suffix folding, so "edits", "editing" and "edited" match."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def rule_words(text: str) -> set:
    """Content words of a rule, for "do these two say the same thing"."""
    return {_stem(w) for w in re.findall(r"[a-z0-9_]+", (text or "").lower())
            if len(w) > 2 and w not in _STOP}


def similarity(a: str, b: str) -> float:
    """Word overlap (Jaccard) of two rules, 0..1."""
    wa, wb = rule_words(a), rule_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _negative(text: str) -> tuple:
    # Jaccard overlap alone merges "run tests" and "do not run tests".
    return tuple(word for word in re.findall(r"[a-z]+", text.lower()) if word in
                 {"not", "no", "never", "without", "avoid", "disable", "skip"})


@dataclass
class Lesson:
    """One rule, where it applies, and what it was learned from."""

    rule: str
    when: str = ""
    kind: str = "do"                    # "do" or "avoid"
    scope: str = GLOBAL_SCOPE           # "global", "project:<name>", "lang:<name>"
    status: str = PROBATION
    lesson_id: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    support: int = 1                    # runs that taught this lesson
    uses: int = 0                       # runs it was shown to
    successes: int = 0                  # of those, runs that succeeded
    gate_note: str = ""                 # last gate verdict, in words
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    verified_uses: int = 0
    verified_successes: int = 0
    origins_complete: bool = False

    @property
    def label(self) -> str:
        return f"L{self.lesson_id}"

    def line(self) -> str:
        """The lesson as one prompt line."""
        prefix = "AVOID: " if self.kind == "avoid" else ""
        when = f" (when {self.when})" if self.when else ""
        runs = f"{self.support} run{'s' if self.support != 1 else ''}"
        return (f"- [{self.label}] {prefix}{self.rule}{when} "
                f"-- learned {describe_time(self.updated_at or None)}, from {runs}")


class PlaybookStore:
    """SQLite-backed playbook.  Thread-safe; every method opens its own
    short transaction, so a crash leaves the file consistent."""

    def __init__(self, db_path: str, max_active_per_scope: int = MAX_ACTIVE_PER_SCOPE,
                 max_lessons: int = MAX_LESSONS,
                 recency: Optional[RecencyPolicy] = None):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.max_active_per_scope = max(1, int(max_active_per_scope))
        self.max_lessons = max(10, int(max_lessons))
        self.recency = recency or RecencyPolicy()
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS lessons (
                    lesson_id   INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule        TEXT NOT NULL,
                    when_text   TEXT NOT NULL DEFAULT '',
                    kind        TEXT NOT NULL DEFAULT 'do',
                    scope       TEXT NOT NULL DEFAULT 'global',
                    status      TEXT NOT NULL DEFAULT 'probation',
                    created_at  REAL NOT NULL,
                    updated_at  REAL NOT NULL,
                    support     INTEGER NOT NULL DEFAULT 1,
                    uses        INTEGER NOT NULL DEFAULT 0,
                    successes   INTEGER NOT NULL DEFAULT 0,
                    gate_note   TEXT NOT NULL DEFAULT '',
                    evidence    TEXT NOT NULL DEFAULT '[]'
                )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_lessons_status "
                         "ON lessons(status, scope)")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(lessons)")}
            for name in ("verified_uses", "verified_successes"):
                if name not in columns:
                    conn.execute(f"ALTER TABLE lessons ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
            if "origins_complete" not in columns:
                conn.execute("ALTER TABLE lessons ADD COLUMN origins_complete INTEGER NOT NULL DEFAULT 0")
            conn.execute("CREATE TABLE IF NOT EXISTS lesson_origins ("
                         "lesson_id INTEGER NOT NULL REFERENCES lessons(lesson_id) ON DELETE CASCADE, "
                         "task_fingerprint TEXT NOT NULL, PRIMARY KEY(lesson_id, task_fingerprint))")
            for row in conn.execute("SELECT lesson_id, evidence FROM lessons"):
                try:
                    evidence = json.loads(row["evidence"] or "[]")
                except (ValueError, TypeError):
                    evidence = []
                if isinstance(evidence, list):
                    self._save_origins(conn, row["lesson_id"], evidence)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @staticmethod
    def _save_origins(conn, lesson_id, evidence):
        conn.executemany("INSERT OR IGNORE INTO lesson_origins VALUES (?, ?)",
                         [(lesson_id, key) for key in origin_keys(evidence)])

    def origins(self, lesson_id: int) -> set[str]:
        with self._connect() as conn:
            return {row[0] for row in conn.execute(
                "SELECT task_fingerprint FROM lesson_origins WHERE lesson_id=?", (lesson_id,))}

    @staticmethod
    def _from_row(row: sqlite3.Row) -> Lesson:
        try:
            evidence = json.loads(row["evidence"] or "[]")
        except (TypeError, ValueError):
            evidence = []
        evidence = [item for item in evidence if isinstance(item, dict)] if isinstance(evidence, list) else []
        return Lesson(rule=row["rule"], when=row["when_text"], kind=row["kind"],
                      scope=row["scope"], status=row["status"],
                      lesson_id=row["lesson_id"], created_at=row["created_at"],
                      updated_at=row["updated_at"], support=row["support"],
                      uses=row["uses"], successes=row["successes"],
                      gate_note=row["gate_note"], evidence=evidence,
                      verified_uses=row["verified_uses"],
                      verified_successes=row["verified_successes"],
                      origins_complete=bool(row["origins_complete"]))

    # -- adding: curate on the way in --------------------------------------

    def add(self, lesson: Lesson, now: Optional[float] = None) -> Optional[Lesson]:
        """Add a candidate, or merge it into a lesson that says the same.

        Returns the stored lesson (new or merged), or ``None`` when the
        candidate was dropped (too short, too long, empty).  A merge keeps
        the existing wording -- the playbook is edited a little at a time,
        never rewritten -- and adds the new evidence and one more "run that
        taught this".
        """
        rule = " ".join((lesson.rule or "").split())
        if not (RULE_MIN_CHARS <= len(rule) <= RULE_MAX_CHARS) or not rule_words(rule):
            return None
        kind = "avoid" if str(lesson.kind).lower().startswith("avoid") else "do"
        when = " ".join((lesson.when or "").split())[:160]
        scope = (lesson.scope or GLOBAL_SCOPE).strip() or GLOBAL_SCOPE
        now = time.time() if now is None else now
        all_evidence = [ev for ev in (lesson.evidence or []) if isinstance(ev, dict)]
        evidence = all_evidence[-MAX_EVIDENCE_PER_LESSON:]
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lessons WHERE scope = ? AND kind = ? AND status != ?",
                (scope, kind, RETIRED)).fetchall()
            best, best_sim = None, 0.0
            for row in rows:
                if _negative(rule) != _negative(row["rule"]):
                    continue
                if re.findall(r"\d+(?:\.\d+)?", rule) != re.findall(r"\d+(?:\.\d+)?", row["rule"]):
                    continue
                # A different trigger must not silently inherit old wording/status.
                if rule_words(when) != rule_words(row["when_text"]):
                    continue
                sim = similarity(rule + " " + when, row["rule"] + " " + row["when_text"])
                if sim > best_sim:
                    best, best_sim = row, sim
            if best is not None and best_sim >= MERGE_SIMILARITY:
                merged = self._from_row(best)
                self._save_origins(conn, merged.lesson_id, all_evidence)
                merged.evidence = (merged.evidence + evidence)[-MAX_EVIDENCE_PER_LESSON:]
                conn.execute(
                    "UPDATE lessons SET support = support + 1, updated_at = ?, "
                    "evidence = ? WHERE lesson_id = ?",
                    (now, json.dumps(merged.evidence), merged.lesson_id))
                merged.support += 1
                merged.updated_at = now
                return merged
            cur = conn.execute(
                "INSERT INTO lessons (rule, when_text, kind, scope, status, created_at, "
                "updated_at, evidence, origins_complete) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (rule, when, kind, scope, PROBATION, now, now, json.dumps(evidence)))
            new_id = cur.lastrowid
            self._save_origins(conn, new_id, all_evidence)
        self._trim()
        return self.get(new_id)

    def _trim(self) -> None:
        """Keep the store under ``max_lessons``: retired first, then the
        oldest probation lessons that only one run taught."""
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM lessons").fetchone()[0]
            excess = total - self.max_lessons
            for where in (f"status = '{RETIRED}'",
                          f"status = '{PROBATION}' AND support <= 1",
                          f"status = '{PROBATION}'"):
                if excess <= 0:
                    break
                ids = [r[0] for r in conn.execute(
                    f"SELECT lesson_id FROM lessons WHERE {where} "
                    "ORDER BY updated_at ASC LIMIT ?", (excess,))]
                conn.executemany("DELETE FROM lessons WHERE lesson_id = ?",
                                 [(i,) for i in ids])
                excess -= len(ids)

    # -- reading ------------------------------------------------------------

    def get(self, lesson_id: int) -> Optional[Lesson]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM lessons WHERE lesson_id = ?",
                               (int(lesson_id),)).fetchone()
        return self._from_row(row) if row else None

    def list(self, status: Optional[str] = None, scope: Optional[str] = None,
             limit: int = 200) -> List[Lesson]:
        """Lessons newest first, optionally of one status and scope."""
        sql, args = "SELECT * FROM lessons WHERE 1=1", []
        if status:
            sql += " AND status = ?"
            args.append(status)
        if scope:
            sql += " AND scope = ?"
            args.append(scope)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        args.append(int(limit))
        with self._connect() as conn:
            return [self._from_row(r) for r in conn.execute(sql, args)]

    def counts(self) -> Dict[str, int]:
        with self._connect() as conn:
            found = dict(conn.execute(
                "SELECT status, COUNT(*) FROM lessons GROUP BY status").fetchall())
        return {s: int(found.get(s, 0)) for s in STATUSES}

    def select(self, task: str, scopes: Sequence[str], k: int = 8,
               max_chars: int = 1400, now: Optional[float] = None) -> List[Lesson]:
        """Active lessons for ``task`` in the given scopes, best first.

        Every active lesson in those scopes qualifies; the scope is the first
        filter (a Go lesson never reaches a Python task).  Lessons that share
        words with the task come first, then by how often runs that used the
        lesson succeeded, then recency; at most ``k`` lessons and
        ``max_chars`` of text go in.
        """
        wanted = list(dict.fromkeys([GLOBAL_SCOPE, *scopes]))
        marks = ",".join("?" * len(wanted))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM lessons WHERE status = ? AND scope IN ({marks})",
                (ACTIVE, *wanted)).fetchall()
        task_words = rule_words(task)
        scored = []
        for row in rows:
            lesson = self._from_row(row)
            words = rule_words(lesson.rule + " " + lesson.when)
            shared = len(words & task_words)
            overlap = shared / len(words) if words else 0.0
            # One shared generic word ("file") is not relevance: two words,
            # or a third of the lesson's words, count as on topic.  Off-topic
            # lessons stay eligible -- a working rule such as "check a new
            # function before finishing" shares no words with any task, and
            # research playbooks load whole (ACE) -- but rank below every
            # on-topic one, and the k / max_chars cap trims them first.
            on_topic = 1.0 if (shared >= 2 or overlap >= MIN_OVERLAP) else 0.0
            track = (lesson.verified_successes + 1) / (lesson.verified_uses + 2)
            score = self.recency.blend(
                on_topic + 0.5 * overlap + 0.3 * track + 0.1, lesson.updated_at, now)
            scored.append((score, lesson))
        scored.sort(key=lambda pair: -pair[0])
        chosen, used = [], len(PROMPT_HEADER)
        for _score, lesson in scored:
            size = len(lesson.line()) + 1
            if len(chosen) >= k:
                break
            if used + size > max_chars:
                continue
            chosen.append(lesson)
            used += size
        return chosen

    def render(self, lessons: Iterable[Lesson]) -> str:
        """The prompt block for the chosen lessons ("" for none)."""
        lines = [lesson.line() for lesson in lessons]
        if not lines:
            return ""
        return PROMPT_HEADER + "\n".join(lines)

    def evidence_text(self, lesson_id: Any) -> str:
        """A lesson with the runs it was learned from, for the agent to read."""
        number = str(lesson_id).strip().upper().lstrip("L")
        if not number.isdigit():
            return f"No lesson '{lesson_id}'. Ids look like L3."
        lesson = self.get(int(number))
        if lesson is None:
            return f"No lesson L{number}."
        out = [f"{lesson.label} ({lesson.status}, scope {lesson.scope}): "
               f"{'AVOID: ' if lesson.kind == 'avoid' else ''}{lesson.rule}"]
        if lesson.when:
            out.append(f"Applies when: {lesson.when}")
        out.append(f"Taught by {lesson.support} run(s); shown in {lesson.uses}, "
                   f"legacy/known pass total {lesson.successes}. Independently checked: "
                   f"{lesson.verified_successes}/{lesson.verified_uses}. "
                   "Legacy totals may include reported completion; exposure is not causal credit.")
        if lesson.gate_note:
            out.append(f"Check: {lesson.gate_note}")
        if not lesson.origins_complete:
            out.append("Origin history incomplete: only surviving legacy evidence was backfilled.")
        for i, ev in enumerate(reversed(lesson.evidence), 1):
            verdict = ("succeeded" if ev.get("success") is True else
                       "FAILED" if ev.get("success") is False else "unverified")
            out.append(f"\nEvidence {i} ({describe_time(ev.get('time'))}, run {verdict}):")
            out.append(f"  Task: {str(ev.get('task', ''))[:300]}")
            if ev.get("steps"):
                out.append(f"  Steps: {str(ev['steps'])[:400]}")
            if ev.get("why"):
                out.append(f"  Why this lesson: {str(ev['why'])[:300]}")
            if ev.get("outcome"):
                out.append(f"  Outcome: {str(ev['outcome'])[:400]}")
        return "\n".join(out)

    # -- changing status ----------------------------------------------------

    def set_status(self, lesson_id: int, status: str, note: str = "",
                   now: Optional[float] = None) -> bool:
        """Promote, retire or send back to probation.  Activating respects
        the scope's cap: the active lesson with the weakest record in that
        scope is retired to make room."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        now = time.time() if now is None else now
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT scope FROM lessons WHERE lesson_id = ?",
                               (int(lesson_id),)).fetchone()
            if row is None:
                return False
            conn.execute(
                "UPDATE lessons SET status = ?, gate_note = CASE WHEN ? != '' THEN ? "
                "ELSE gate_note END, updated_at = ? WHERE lesson_id = ?",
                (status, note, note, now, int(lesson_id)))
            if status == ACTIVE:
                active = conn.execute(
                    "SELECT lesson_id FROM lessons WHERE status = ? AND scope = ? "
                    "AND lesson_id != ? ORDER BY (verified_successes + 1.0) / "
                    "(verified_uses + 2.0) ASC, updated_at ASC",
                    (ACTIVE, row["scope"], int(lesson_id))).fetchall()
                for extra in active[:max(0, len(active) + 1 - self.max_active_per_scope)]:
                    if extra[0] != int(lesson_id):
                        conn.execute(
                            "UPDATE lessons SET status = ?, gate_note = ? WHERE lesson_id = ?",
                            (RETIRED, "retired to keep the scope within its size cap",
                             extra[0]))
        return True

    def record_use(self, lesson_ids: Iterable[int], success: Optional[bool]) -> None:
        """A run that was shown these lessons finished.  A lesson that keeps
        going with failed runs goes back on probation to be checked again
        (the gate, not this tally, decides whether it is kept)."""
        if success is not None and type(success) is not bool:
            raise TypeError("success must be a verified bool, or None for unknown")
        ids = list(dict.fromkeys(int(i) for i in lesson_ids))
        if not ids:
            return
        with self._lock, self._connect() as conn:
            conn.executemany(
                "UPDATE lessons SET uses = uses + 1, successes = successes + ? "
                ", verified_uses = verified_uses + ?, "
                "verified_successes = verified_successes + ? WHERE lesson_id = ?",
                [(int(success is True), int(success is not None), int(success is True), i)
                 for i in ids])
            conn.execute(
                "UPDATE lessons SET status = ?, gate_note = ? WHERE status = ? "
                "AND verified_uses >= ? AND (verified_successes * 1.0 / verified_uses) < ?",
                (PROBATION, "back on probation: most independently checked uses failed",
                 ACTIVE, REVIEW_AFTER_USES, REVIEW_SUCCESS_RATE))
