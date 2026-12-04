"""
Recency bias in the self-learning stores.

What these tests pin, store by store:
  * recency is a bias blended with relevance, never a filter: a clearly
    more relevant old item still beats a marginal new one, and with
    strength 0 the old ordering comes back;
  * when two stored lessons are about the same thing, the newer one wins
    and its time is visible;
  * each store can say "what is new since <time>";
  * a database written before the change still opens (missing columns are
    added, nothing is dropped).

No model is involved anywhere in this file.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest

from core.learning_recency import (
    RecencyPolicy,
    describe_time,
    is_since,
    since_epoch,
)

DAY = 86400.0
CODE = "def parse_config(path):\n    return load(path)  # reads the yaml file\n"


def _age(db_path, table: str, column: str, where: str, days: float) -> None:
    """Move one row's stored time ``days`` into the past."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            f"UPDATE {table} SET {column} = ? WHERE {where}",
            (time.time() - days * DAY,),
        )
        conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# The policy object
# ---------------------------------------------------------------------------

class TestRecencyPolicy:

    def test_defaults_come_from_core_recency(self):
        from core import recency
        policy = RecencyPolicy()
        assert policy.half_life_days == recency.DEFAULT_HALF_LIFE_DAYS
        assert policy.strength == recency.DEFAULT_STRENGTH
        assert policy.floor == recency.DEFAULT_FLOOR

    def test_from_config_reads_the_three_keys(self):
        policy = RecencyPolicy.from_config({
            "recency_half_life_days": 7, "recency_strength": "0.5",
            "recency_floor": 0.1, "unrelated": True,
        })
        assert (policy.half_life_days, policy.strength, policy.floor) == (7.0, 0.5, 0.1)

    def test_from_config_keeps_defaults_for_bad_values(self):
        policy = RecencyPolicy.from_config({
            "recency_half_life_days": "soon", "recency_strength": None,
            "recency_floor": True,
        })
        assert policy == RecencyPolicy()
        assert RecencyPolicy.from_config(None) == RecencyPolicy()

    def test_blend_matches_the_shared_helper(self):
        from core import recency
        now = time.time()
        policy = RecencyPolicy(half_life_days=10, strength=0.4, floor=0.2)
        stamp = now - 25 * DAY
        assert policy.blend(2.0, stamp, now) == pytest.approx(
            recency.blend(2.0, stamp, now, 10, 0.4, 0.2))
        assert policy.weight(stamp, now) == pytest.approx(
            recency.recency_weight(stamp, now, 10, 0.2))

    def test_strength_zero_or_no_half_life_switches_it_off(self):
        now = time.time()
        old = now - 900 * DAY
        assert RecencyPolicy(strength=0.0).blend(1.0, old, now) == 1.0
        assert RecencyPolicy(half_life_days=0).blend(1.0, old, now) == 1.0
        assert not RecencyPolicy(strength=0.0).enabled

    def test_old_item_keeps_most_of_its_score(self):
        """Default policy: a very old item keeps 77.5% -- a bias, not a filter."""
        now = time.time()
        assert RecencyPolicy().blend(1.0, now - 3650 * DAY, now) == pytest.approx(0.775)
        assert RecencyPolicy().blend(1.0, None, now) == pytest.approx(0.775)

    def test_decayed_halves_per_half_life_without_a_floor(self):
        now = time.time()
        policy = RecencyPolicy(half_life_days=10)
        assert policy.decayed(8.0, now - 10 * DAY, now) == pytest.approx(4.0)
        assert policy.decayed(8.0, now - 100 * DAY, now) == pytest.approx(8.0 / 1024)
        assert policy.decayed(8.0, None, now) == 8.0  # unknown time: unchanged

    def test_since_helpers_accept_epoch_and_iso(self):
        now = time.time()
        iso = datetime.fromtimestamp(now - DAY, tz=timezone.utc).isoformat()
        assert since_epoch(iso) == pytest.approx(now - DAY, abs=1e-3)
        assert since_epoch(None) is None
        assert is_since(now, iso) and not is_since(now - 2 * DAY, iso)
        assert is_since(now - 999 * DAY, None)      # no cutoff: everything
        assert not is_since(None, iso)              # undated is never "new"

    def test_describe_time_shows_date_and_age(self):
        now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc).timestamp()
        assert describe_time(now - 3 * DAY, now) == "2026-11-29 (3 days ago)"
        assert describe_time((datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)
                              ).isoformat(), now) == "2026-12-02 (today)"
        assert describe_time("", now) == "undated"


# ---------------------------------------------------------------------------
# Experience replay
# ---------------------------------------------------------------------------

def _exp_store(tmp_path, **kwargs):
    from core.experience_replay import ExperienceStore
    return ExperienceStore(str(tmp_path / "replay.db"), **kwargs)


class TestExperienceReplayRecency:

    def test_newer_wins_between_equally_relevant(self, tmp_path):
        store = _exp_store(tmp_path)
        store.store("old", "explain retry decorator alpha", "OLD " + CODE, [], 0.9)
        store.store("new", "explain retry decorator beta", "NEW " + CODE, [], 0.9)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'old'", 200)
        got = store.retrieve("explain retry decorator", top_k=2)
        assert [e.exp_id for e in got] == ["new", "old"]
        assert got[0].score > got[1].score

    def test_clearly_more_relevant_old_beats_marginal_new(self, tmp_path):
        store = _exp_store(tmp_path)
        # exact keyword match, a year old ...
        store.store("old", "explain the retry decorator", "OLD " + CODE, [], 0.9)
        # ... against a fresh one that shares one word out of many
        store.store("new", "retry policy for the upload queue worker pool",
                    "NEW " + CODE, [], 0.9)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'old'", 365)
        got = store.retrieve("explain the retry decorator", top_k=2)
        assert [e.exp_id for e in got] == ["old", "new"]

    def test_strength_zero_restores_the_old_order(self, tmp_path):
        store = _exp_store(tmp_path, recency_strength=0.0)
        store.store("old", "explain retry decorator", "OLD " + CODE, [], 0.95)
        store.store("new", "explain retry decorator usage", "NEW " + CODE, [], 0.9)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'old'", 500)
        assert [e.exp_id for e in store.retrieve("explain retry decorator", top_k=2)] \
            == ["old", "new"]

    def test_same_question_twice_newest_answer_is_shown(self, tmp_path):
        store = _exp_store(tmp_path)
        store.store("first", "how do I parse the config file", "OLD " + CODE, [], 0.95)
        store.store("second", "how do I parse the config file", "NEW " + CODE, [], 0.7)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'first'", 3)
        got = store.retrieve("parse config file", top_k=2)
        assert len(got) == 1                     # one slot, not two copies
        assert got[0].exp_id == "second"         # the newer answer wins ...
        assert got[0].superseded == 1            # ... and says it replaced one
        text = store.format_as_examples(got)
        assert "NEW def parse_config" in text and "OLD" not in text
        assert "Learned: " + describe_time(got[0].timestamp) in text

    def test_recent_lists_what_is_new_since_a_time(self, tmp_path):
        store = _exp_store(tmp_path)
        for name, topic in (("a", "yaml"), ("b", "json"), ("c", "toml")):
            store.store(name, f"question about {topic} parsers", name + CODE, [], 0.9)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'a'", 10)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'b'", 2)
        cutoff = time.time() - 5 * DAY
        assert [e.exp_id for e in store.recent(since=cutoff)] == ["c", "b"]
        iso = datetime.now(timezone.utc) - timedelta(days=1)
        assert [e.exp_id for e in store.recent(since=iso.isoformat())] == ["c"]
        assert [e.exp_id for e in store.recent(limit=2)] == ["c", "b"]
        assert sorted(e.exp_id for e in store.retrieve(
            "question parsers", top_k=5, since=cutoff)) == ["b", "c"]

    def test_replay_fallback_prefers_recent_among_equal_quality(self, tmp_path):
        store = _exp_store(tmp_path)
        store.store("old", "alpha topic one", "A " + CODE, [], 0.9)
        store.store("new", "beta topic two", "B " + CODE, [], 0.9)
        _age(store.db_path, "experiences", "timestamp", "exp_id = 'old'", 300)
        assert [e.exp_id for e in store._top_experiences(2)] == ["new", "old"]

    def test_database_from_before_the_change_still_opens(self, tmp_path):
        """A file with the original nine columns gets the new ones added and
        keeps its rows; ISO text in the time column is read as a time."""
        db = tmp_path / "replay.db"
        with sqlite3.connect(str(db)) as conn:
            conn.execute("""
                CREATE TABLE experiences (
                    exp_id TEXT PRIMARY KEY, query TEXT NOT NULL,
                    answer TEXT NOT NULL, source_files_json TEXT,
                    confidence REAL, timestamp REAL,
                    use_count INTEGER DEFAULT 0, keywords TEXT)
            """)
            conn.execute(
                "INSERT INTO experiences VALUES (?,?,?,?,?,?,?,?)",
                ("legacy", "parse config file", "OLD " + CODE, "[]", 0.9,
                 "2026-01-05T10:00:00+00:00", 4, "config file parse"))
            conn.execute(
                "INSERT INTO experiences VALUES (?,?,?,?,?,?,?,?)",
                ("legacy_bad", "parse config file broken", "[BAD] nope " + CODE,
                 "[]", 0.0, time.time(), 0, "broken config file parse"))
            conn.commit()
        conn.close()
        from core.experience_replay import ExperienceStore
        store = ExperienceStore(str(db))
        got = store.retrieve("parse config file", top_k=5)
        assert [e.exp_id for e in got] == ["legacy"]   # old "[BAD]" row is a failure
        assert got[0].timestamp == pytest.approx(
            datetime(2026, 1, 5, 10, tzinfo=timezone.utc).timestamp())
        assert store.stats()["total"] == 2


# ---------------------------------------------------------------------------
# Lessons index (what a challenge run reads back)
# ---------------------------------------------------------------------------

def _age_lesson(index, description: str, days: float) -> None:
    with sqlite3.connect(str(index.db_path)) as conn:
        conn.execute(
            "UPDATE lessons SET timestamp_str = ? WHERE challenge_description = ?",
            (f"{time.time() - days * DAY:.3f}", description),
        )
        conn.commit()
    conn.close()


class TestLessonsRecency:

    def _index(self, tmp_path, **kwargs):
        from core.lessons_index import LessonsIndex
        return LessonsIndex(str(tmp_path / "lessons.db"), **kwargs)

    def test_newer_lesson_wins_among_equally_relevant(self, tmp_path):
        index = self._index(tmp_path)
        index.store_attempt("merge sorted integer lists alpha", "def a(): pass", True,
                            category="arrays")
        index.store_attempt("merge sorted integer lists bravo", "def b(): pass", True,
                            category="arrays")
        _age_lesson(index, "merge sorted integer lists alpha", 2)
        _age_lesson(index, "merge sorted integer lists bravo", 300)
        found = index.retrieve("merge sorted integer lists", top_k=2)
        assert [f["description"][-5:] for f in found] == ["alpha", "bravo"]
        assert found[0]["score"] > found[1]["score"]
        # The time each was learned is part of the result.
        assert "days ago" in found[0]["learned"] and "days ago" in found[1]["learned"]

    def test_clearly_more_relevant_old_lesson_beats_marginal_new_one(self, tmp_path):
        index = self._index(tmp_path)
        index.store_attempt("dijkstra shortest path weighted graph heap", "def old(): pass",
                            True, category="graph")
        index.store_attempt("count vowels in a path string", "def new(): pass",
                            True, category="string")
        _age_lesson(index, "dijkstra shortest path weighted graph heap", 400)
        found = index.retrieve("dijkstra shortest path weighted graph", top_k=2)
        assert found[0]["description"].startswith("dijkstra")

    def test_strength_zero_is_plain_relevance(self, tmp_path):
        index = self._index(tmp_path, recency_strength=0.0)
        index.store_attempt("merge sorted integer lists alpha", "def a(): pass", True)
        _age_lesson(index, "merge sorted integer lists alpha", 500)
        found = index.retrieve("merge sorted integer lists", top_k=1)
        assert found[0]["score"] == pytest.approx(found[0]["relevance"])

    def test_same_challenge_solved_twice_newest_solution_shown(self, tmp_path):
        index = self._index(tmp_path)
        task = "reverse the words of a sentence"
        index.store_attempt(task, "def reverse_words(s): return OLD", True)
        _age_lesson(index, task, 90)
        index.store_attempt(task, "def reverse_words(s): return NEW", True)
        found = index.retrieve(task, top_k=3)
        assert len(found) == 1
        assert "NEW" in found[0]["code"]
        assert found[0]["superseded"] == 1
        prompt = index.build_context_prompt(task)
        assert "NEW" in prompt and "OLD" not in prompt
        assert "today" in prompt  # when it was learned is shown

    def test_identical_attempt_is_not_stored_twice(self, tmp_path):
        index = self._index(tmp_path)
        for _ in range(4):
            index.store_attempt("two sum of a list", "def two_sum(): pass", True)
        assert index.stats()["total"] == 1

    def test_lessons_are_capped_oldest_first(self, tmp_path):
        index = self._index(tmp_path)
        index.MAX_LESSONS = 3
        for i in range(6):
            index.store_attempt(f"challenge number {i}", f"def f{i}(): pass", True)
        kept = [item["description"] for item in index.recent(limit=10)]
        assert kept == ["challenge number 5", "challenge number 4", "challenge number 3"]

    def test_recent_since_epoch_and_iso(self, tmp_path):
        index = self._index(tmp_path)
        index.store_attempt("old challenge about queues", "def q(): pass", True)
        _age_lesson(index, "old challenge about queues", 10)
        index.store_attempt("new challenge about stacks", "def s(): pass", False,
                            error_message="IndexError: pop from empty list")
        cutoff = time.time() - 2 * DAY
        iso = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
        for since in (cutoff, iso):
            new = index.recent(since=since)
            assert [n["description"] for n in new] == ["new challenge about stacks"]
        assert len(index.recent()) == 2

    def test_prompt_shows_what_is_new_since_the_last_cycle(self, tmp_path):
        index = self._index(tmp_path)
        index.store_attempt("binary search over a sorted array", "def bs(): pass", True,
                            category="arrays")
        _age_lesson(index, "binary search over a sorted array", 30)
        last_cycle = time.time() - DAY
        index.store_attempt("rotate a matrix in place", "def rot(): pass", False,
                            error_message="IndexError: list index out of range",
                            category="arrays")
        without = index.build_context_prompt(
            "binary search for a value in a sorted array", category="arrays")
        assert "New Since The Last Cycle" not in without
        prompt = index.build_context_prompt(
            "binary search for a value in a sorted array", category="arrays",
            new_since=last_cycle)
        assert "New Since The Last Cycle" in prompt
        assert "rotate a matrix" in prompt and "binary search over" in prompt

    def test_old_row_with_iso_time_is_still_read(self, tmp_path):
        index = self._index(tmp_path)
        with sqlite3.connect(str(index.db_path)) as conn:
            conn.execute(
                "INSERT INTO lessons (challenge_description, generated_code, "
                "test_result, error_message, lesson_learned, category, "
                "difficulty, timestamp_str) VALUES (?,?,?,?,?,?,?,?)",
                ("legacy topological sort lesson", "def topo(): pass", "PASS",
                 "", "", "graph", "5", "2026-03-25T10:00:00"))
            conn.commit()
        conn.close()
        found = index.retrieve("topological sort", top_k=1)
        assert found and found[0]["learned"].startswith("2026-03-25")


# ---------------------------------------------------------------------------
# Procedural memory
# ---------------------------------------------------------------------------

class TestProceduralRecency:

    def _memory(self, tmp_path, **kwargs):
        from core.procedural_memory import ProceduralMemory
        return ProceduralMemory(str(tmp_path / "proc.db"), **kwargs)

    def _store(self, memory, key, action, success, outcome="done"):
        from core.procedural_memory import ProceduralExperience
        memory.store(ProceduralExperience(
            state_hash=key, action=action, outcome=outcome, success=success))

    def test_state_key_ignores_case_and_spacing(self, tmp_path):
        from core.procedural_memory import ProceduralMemory
        assert (ProceduralMemory.state_key("Fix  the Login bug\n")
                == ProceduralMemory.state_key("fix the login bug"))
        assert (ProceduralMemory.state_key("fix the login bug")
                != ProceduralMemory.state_key("fix the logout bug"))

    def test_recall_is_newest_first_with_times(self, tmp_path):
        memory = self._memory(tmp_path)
        key = memory.state_key("deploy the service")
        self._store(memory, key, "old way", True)
        _age(memory._path, "experiences", "timestamp", "action = 'old way'", 50)
        self._store(memory, key, "new way", True)
        found = memory.recall(key)
        assert [e.action for e in found] == ["new way", "old way"]
        assert found[0].timestamp > found[1].timestamp > 0

    def test_ranked_recent_success_first_but_old_success_beats_new_failure(self, tmp_path):
        memory = self._memory(tmp_path)
        key = memory.state_key("migrate the database")
        self._store(memory, key, "old success", True)
        _age(memory._path, "experiences", "timestamp", "action = 'old success'", 400)
        self._store(memory, key, "recent success", True)
        _age(memory._path, "experiences", "timestamp", "action = 'recent success'", 3)
        self._store(memory, key, "fresh failure", False)
        ranked = [e.action for e in memory.recall_ranked(key)]
        assert ranked == ["recent success", "old success", "fresh failure"]

    def test_recent_since(self, tmp_path):
        memory = self._memory(tmp_path)
        self._store(memory, "k1", "long ago", True)
        _age(memory._path, "experiences", "timestamp", "action = 'long ago'", 20)
        self._store(memory, "k2", "just now", False)
        assert [e.action for e in memory.recent(since=time.time() - DAY)] == ["just now"]
        assert len(memory.recent()) == 2
        assert memory.recall("k1", since=time.time() - DAY) == []

    def test_row_without_a_time_is_still_recalled(self, tmp_path):
        memory = self._memory(tmp_path)
        self._store(memory, "k", "undated", True)
        with sqlite3.connect(str(memory._path)) as conn:
            conn.execute("UPDATE experiences SET timestamp = NULL")
            conn.commit()
        conn.close()
        assert [e.action for e in memory.recall("k")] == ["undated"]
        assert [e.action for e in memory.recall_ranked("k")] == ["undated"]
        # ... but it cannot be shown to be new.
        assert memory.recent(since=time.time() - DAY) == []


# ---------------------------------------------------------------------------
# Persistent (cross-session) memory
# ---------------------------------------------------------------------------

class TestPersistentMemoryRecency:

    def _memory(self, tmp_path, **kwargs):
        from core.persistent_memory import PersistentMemory
        return PersistentMemory(db_path=str(tmp_path / "persist.db"), **kwargs)

    def test_newer_answer_to_the_same_question_comes_first(self, tmp_path):
        memory = self._memory(tmp_path)
        try:
            memory.record_interaction("s1", "which port does the gateway use",
                                      "the gateway listens on port 7000")
            _age(tmp_path / "persist.db", "memories", "created_at",
                 "response LIKE '%7000%'", 200)
            memory.record_interaction("s2", "which port does the gateway use",
                                      "the gateway listens on port 9000")
            found = memory.recall("gateway port")
            assert "9000" in found[0].entry.response
            assert "7000" in found[1].entry.response
            assert found[0].entry.created_at > found[1].entry.created_at
            # since: only what was learned after the cutoff
            new = memory.recall("gateway port", since=time.time() - DAY)
            assert len(new) == 1 and "9000" in new[0].entry.response
            assert len(memory.recent(since=time.time() - DAY)) == 1
        finally:
            memory.close()

    def test_clearly_more_relevant_old_entry_still_wins(self, tmp_path):
        memory = self._memory(tmp_path)
        try:
            memory.record_interaction(
                "s1", "retry policy exponential backoff jitter for the uploader",
                "uploader retry policy uses exponential backoff with jitter")
            _age(tmp_path / "persist.db", "memories", "created_at",
                 "query LIKE '%uploader%'", 400)
            memory.record_interaction(
                "s2", "what does the policy document say about lunch",
                "nothing about retries")
            found = memory.recall("retry policy exponential backoff jitter uploader")
            assert "uploader" in found[0].entry.query
        finally:
            memory.close()


# ---------------------------------------------------------------------------
# Agent memory (keyword-only mode: no embedder, no server)
# ---------------------------------------------------------------------------

def _agent_memory(tmp_path, **kwargs):
    from agent.memory import AgentMemory
    return AgentMemory(
        embedding_engine=None,
        index_dir=str(tmp_path / "idx"),
        knowledge_dir=str(tmp_path / "knowledge"),
        **kwargs,
    )


def _age_memory(memory, content_part: str, days: float) -> None:
    stamp = datetime.fromtimestamp(
        time.time() - days * DAY, tz=timezone.utc).isoformat()
    for meta in memory._index.metadata:
        if content_part in meta.get("content", ""):
            meta["timestamp"] = stamp
            meta.pop("last_confirmed", None)


class TestAgentMemoryRecency:

    def test_newer_fact_about_the_same_task_is_first_and_marked(self, tmp_path):
        memory = _agent_memory(tmp_path)
        try:
            memory.ingest("The staging database host is db-old.internal",
                          source_task="find the staging database host")
            _age_memory(memory, "db-old", 120)
            memory.ingest("The staging database host is db-new.internal",
                          source_task="find the staging database host")
            found = memory.search("staging database host", top_k=2)
            assert "db-new" in found[0]["content"]
            assert found[0]["superseded"] is False
            assert "db-old" in found[1]["content"]
            assert found[1]["superseded"] is True
            assert "today" in found[0]["learned"]
            assert "days ago" in found[1]["learned"]
        finally:
            memory.close()

    def test_clearly_more_relevant_old_fact_beats_marginal_new_one(self, tmp_path):
        memory = _agent_memory(tmp_path)
        try:
            memory.ingest(
                "Rotate the signing certificate with the rotate-cert script "
                "and restart the signing proxy", source_task="certificate rotation")
            _age_memory(memory, "signing certificate", 400)
            memory.ingest("The proxy logs are in the var directory",
                          source_task="where are the logs")
            found = memory.search("rotate signing certificate proxy script", top_k=2)
            assert "rotate-cert" in found[0]["content"]
        finally:
            memory.close()

    def test_strength_zero_keeps_the_match_score(self, tmp_path):
        memory = _agent_memory(tmp_path, recency_strength=0.0)
        try:
            memory.ingest("Queue workers are restarted with the supervisor tool",
                          source_task="restart workers")
            _age_memory(memory, "Queue workers", 300)
            found = memory.search("restart queue workers", top_k=1)
            assert found[0]["score"] == pytest.approx(found[0]["relevance"])
        finally:
            memory.close()

    def test_recent_since(self, tmp_path):
        memory = _agent_memory(tmp_path)
        try:
            memory.ingest("An old note about the build cache", source_task="t1")
            _age_memory(memory, "build cache", 30)
            memory.ingest("A new note about the test runner", source_task="t2")
            new = memory.recent(since=time.time() - DAY)
            assert [n["content"] for n in new] == ["A new note about the test runner"]
            assert [n["content"] for n in memory.recent()][0].startswith("A new note")
        finally:
            memory.close()

    def test_learning_the_same_thing_again_confirms_it_instead_of_duplicating(self, tmp_path):
        memory = _agent_memory(tmp_path)
        try:
            memory.ingest("The linter config lives in setup.cfg", source_task="t1")
            _age_memory(memory, "linter config", 200)
            before = memory.stats()["total_entries"]
            memory.ingest("The linter config lives in setup.cfg", source_task="t9")
            assert memory.stats()["total_entries"] == before
            # Confirmed today, so it no longer counts as a 200-day-old fact.
            assert "today" in memory.search("linter config", top_k=1)[0]["learned"]
        finally:
            memory.close()


# ---------------------------------------------------------------------------
# Strategy statistics (meta-cognitive controller, strategy evolver)
# ---------------------------------------------------------------------------

class TestMetaCognitiveRecency:

    def _controller(self, tmp_path, **kwargs):
        from core.meta_cognitive import MetaCognitiveController
        return MetaCognitiveController(db_path=str(tmp_path / "meta.db"), **kwargs)

    def test_recent_evidence_fades_lifetime_evidence_does_not(self):
        from core.meta_cognitive import StrategyArm
        policy = RecencyPolicy()
        now = time.time()
        arm = StrategyArm(name="standard")
        for _ in range(10):  # ten successes, a year ago
            arm.update(1.0, policy, now=now - 365 * DAY)
        for _ in range(3):   # three failures, now
            arm.update(0.0, policy, now=now)
        assert arm.mean > 0.7                       # lifetime: still mostly good
        recent_alpha, recent_beta = arm.recent_counts(policy, now)
        assert recent_alpha / (recent_alpha + recent_beta) < 0.3   # lately: bad
        alpha, beta = arm.effective_counts(policy, now)
        assert alpha / (alpha + beta) < arm.mean    # selection leans to "lately"
        # strength 0: selection uses the lifetime counts unchanged
        off = RecencyPolicy(strength=0.0)
        assert arm.effective_counts(off, now) == (arm.alpha, arm.beta)

    def test_report_and_recent_outcomes_show_what_is_new(self, tmp_path):
        controller = self._controller(tmp_path)
        controller.report_outcome("why does the parser crash on empty input",
                                  "corrective", 0.9, latency_ms=120)
        _age(tmp_path / "meta.db", "decisions", "timestamp", "1=1", 10)
        cutoff = time.time() - DAY
        controller.report_outcome("why does the lexer crash on tabs",
                                  "standard", 0.2, latency_ms=80)
        new = controller.recent_outcomes(since=cutoff)
        assert len(new) == 1
        assert new[0]["strategy"] == "standard" and new[0]["reward"] == 0.2
        assert len(controller.recent_outcomes()) == 2
        report = controller.strategy_report()
        entry = next(v["standard"] for v in report.values() if "standard" in v
                     and v["standard"]["total_uses"])
        assert entry["last_outcome_at"] >= cutoff
        assert "recent_mean_reward" in entry

    def test_database_from_before_the_change_still_opens(self, tmp_path):
        db = tmp_path / "meta.db"
        with sqlite3.connect(str(db)) as conn:
            conn.execute("""
                CREATE TABLE strategy_arms (
                    query_type TEXT NOT NULL, strategy TEXT NOT NULL,
                    alpha REAL DEFAULT 1.0, beta REAL DEFAULT 1.0,
                    total_uses INTEGER DEFAULT 0, total_reward REAL DEFAULT 0.0,
                    avg_latency_ms REAL DEFAULT 0.0,
                    PRIMARY KEY (query_type, strategy))""")
            conn.execute("INSERT INTO strategy_arms VALUES "
                         "('debug', 'corrective', 9.0, 2.0, 9, 8.0, 50.0)")
            conn.commit()
        conn.close()
        controller = self._controller(tmp_path)
        arm = controller._get_arm("debug", "corrective")
        assert (arm.alpha, arm.beta, arm.total_uses) == (9.0, 2.0, 9)
        # No dated evidence yet: selection falls back to the lifetime counts.
        alpha, beta = arm.effective_counts(controller.recency)
        assert alpha / (alpha + beta) == pytest.approx(arm.mean, abs=0.05)
        controller.report_outcome("debug the crash in the parser", "corrective", 1.0)
        reopened = self._controller(tmp_path)
        assert reopened._get_arm("debug", "corrective").total_uses >= 9


class TestStrategyEvolverRecency:

    def _evolver(self, tmp_path, **kwargs):
        from core.strategy_evolver import StrategyEvolver
        return StrategyEvolver(db_path=str(tmp_path / "strategies.db"), **kwargs)

    def _two_strategies(self, evolver, query):
        from core.strategy_evolver import classify_query
        qtype = classify_query(query)
        with evolver._connect() as conn:
            ids = [r[0] for r in conn.execute(
                "SELECT strategy_id FROM strategies WHERE query_type = ? "
                "ORDER BY strategy_id LIMIT 2", (qtype,))]
            conn.execute("DELETE FROM strategies WHERE query_type = ? "
                         "AND strategy_id NOT IN (?, ?)", (qtype, ids[0], ids[1]))
        return qtype, ids[0], ids[1]

    def test_what_a_strategy_did_lately_counts(self, tmp_path, monkeypatch):
        query = "how does the tokenizer work"
        evolver = self._evolver(tmp_path)
        qtype, was_good, is_good = self._two_strategies(evolver, query)
        # was_good: four good outcomes long ago, then two bad ones now.
        for i in range(4):
            evolver.record_outcome(was_good, f"{query} old {i}", 0.9)
        _age(tmp_path / "strategies.db", "outcomes", "timestamp", "1=1", 300)
        for i in range(2):
            evolver.record_outcome(was_good, f"{query} new {i}", 0.1)
        # is_good: steady, slightly lower lifetime mean.
        for i in range(6):
            evolver.record_outcome(is_good, f"{query} steady {i}", 0.62)
        recent = evolver._recent_scores(qtype)
        assert recent[was_good] < 0.5 < recent[is_good]
        # every candidate takes part, so the pick is deterministic
        monkeypatch.setattr("core.strategy_evolver.random.sample",
                            lambda population, k: list(population))
        assert evolver.select_strategy(query).strategy_id == is_good
        # strength 0: lifetime mean only (0.633 > 0.62)
        plain = self._evolver(tmp_path, recency_strength=0.0)
        assert plain.select_strategy(query).strategy_id == was_good

    def test_recent_outcomes_since_and_pruning(self, tmp_path):
        evolver = self._evolver(tmp_path)
        _qtype, first, _second = self._two_strategies(evolver, "how does it work")
        evolver.record_outcome(first, "how does it work one", 0.4)
        _age(tmp_path / "strategies.db", "outcomes", "timestamp", "1=1", 5)
        evolver.record_outcome(first, "how does it work two", 0.8)
        new = evolver.recent_outcomes(since=time.time() - DAY)
        assert [o["score"] for o in new] == [0.8]
        assert evolver.prune_old(keep=1) == 1
        assert [o["score"] for o in evolver.recent_outcomes()] == [0.8]


# ---------------------------------------------------------------------------
# Lists that end up in a prompt or pick what to study next
# ---------------------------------------------------------------------------

class TestRankedListsRecency:

    def test_prompt_champions_recent_evaluation_first(self, tmp_path):
        from unittest.mock import MagicMock
        from core.prompt_evolver import PromptEvolver
        evolver = PromptEvolver(runtime=MagicMock(), eval_fn=lambda p, q: 0.5,
                                db_path=str(tmp_path / "lineage.db"))
        now = time.time()
        rows = [
            ("old_equal", "old prompt", 0.60, now - 300 * DAY),
            ("new_equal", "new prompt", 0.60, now - DAY),
            ("old_best", "clearly best prompt", 0.99, now - 300 * DAY),
            ("new_weak", "weak prompt", 0.20, now),
        ]
        with sqlite3.connect(str(tmp_path / "lineage.db")) as conn:
            for pid, text, score, stamp in rows:
                conn.execute(
                    "INSERT INTO prompt_lineage VALUES (?,?,?,?,?,?,?,?)",
                    (pid, text, 1, "[]", "seed", score, 3, stamp))
            conn.commit()
        conn.close()
        order = [c["prompt_id"] for c in evolver.champion_history()]
        assert order.index("new_equal") < order.index("old_equal")
        assert order[0] == "old_best"            # clearly better: age does not hide it
        assert order[-1] == "new_weak"           # new is not enough
        assert "days ago" in evolver.champion_history()[0]["evaluated"]
        new = evolver.champion_history(since=now - 2 * DAY)
        assert {c["prompt_id"] for c in new} == {"new_equal", "new_weak"}

    def test_study_candidates_recent_struggles_first(self, tmp_path):
        from core.active_learner import ActiveLearner
        learner = ActiveLearner(generate_fn=lambda query, temperature: "",
                                db_path=str(tmp_path / "active.db"))
        now = time.time()
        rows = [
            ("h1", "old equal question", 0.6, now - 200 * DAY),
            ("h2", "new equal question", 0.6, now - DAY),
            ("h3", "old but far more valuable", 0.95, now - 200 * DAY),
        ]
        with sqlite3.connect(str(tmp_path / "active.db")) as conn:
            for qhash, query, value, stamp in rows:
                conn.execute(
                    "INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?)",
                    (qhash, query, 0.5, 0.5, 0.5, value, "[]", 0, stamp))
            conn.commit()
        conn.close()
        order = [c["query"] for c in learner.top_learning_opportunities()]
        assert order == ["old but far more valuable", "new equal question",
                         "old equal question"]
        new = learner.top_learning_opportunities(since=now - 2 * DAY)
        assert [c["query"] for c in new] == ["new equal question"]
        assert "scored" in new[0] and new[0]["scored_at"] == pytest.approx(now - DAY)

    def test_actionable_digests_new_findings_first(self, tmp_path):
        from unittest.mock import MagicMock
        from core.rapid_digest import RapidDigester
        digester = RapidDigester(runtime=MagicMock(), db_path=str(tmp_path / "digest.db"))
        now = time.time()
        with sqlite3.connect(str(tmp_path / "digest.db")) as conn:
            columns = [r[1] for r in conn.execute("PRAGMA table_info(digests)")]
            for did, title, relevance, stamp in (
                ("d1", "old equal paper", 0.7, now - 300 * DAY),
                ("d2", "new equal paper", 0.7, now - DAY),
                ("d3", "old landmark paper", 0.98, now - 300 * DAY),
            ):
                row = {c: None for c in columns}
                row.update(digest_id=did, title=title, category="implement",
                           relevance=relevance, triage_summary="summary",
                           novel_method="method", actionable_ideas_json="[]",
                           digested_at=stamp)
                conn.execute(
                    f"INSERT INTO digests ({','.join(columns)}) "
                    f"VALUES ({','.join('?' for _ in columns)})",
                    [row[c] for c in columns])
            conn.commit()
        conn.close()
        order = [d["title"] for d in digester.top_actionable()]
        assert order == ["old landmark paper", "new equal paper", "old equal paper"]
        new = digester.top_actionable(since=now - 2 * DAY)
        assert [d["title"] for d in new] == ["new equal paper"]
        assert "day" in new[0]["digested"]

    def test_telemetry_since(self, tmp_path):
        from core.telemetry import QueryEvent, TelemetryStore
        store = TelemetryStore(str(tmp_path / "events.db"))
        try:
            now = time.time()
            store.log(QueryEvent(query_id="old", query_text="old weak answer",
                                 timestamp=now - 9 * DAY, confidence=0.1))
            store.log(QueryEvent(query_id="new", query_text="new weak answer",
                                 timestamp=now, confidence=0.1))
            cutoff = now - DAY
            assert [e.query_id for e in store.low_confidence_queries(since=cutoff)] == ["new"]
            assert [e.query_id for e in store.recent(since=cutoff)] == ["new"]
            assert [e.query_id for e in store.recent()] == ["new", "old"]
        finally:
            store.close()


# ---------------------------------------------------------------------------
# "What is new since the last cycle"
# ---------------------------------------------------------------------------

class TestWhatsNewDigest:

    def _stores(self, tmp_path):
        from core.outcome_verification import OutcomeEvidence
        from core.experience_replay import ExperienceStore
        from core.lessons_index import LessonsIndex
        from core.procedural_memory import ProceduralExperience, ProceduralMemory
        from core.telemetry import QueryEvent, TelemetryStore

        experience = ExperienceStore(str(tmp_path / "exp.db"))
        experience.store("old", "How is the config file parsed at startup",
                         CODE + "# old explanation of config parsing", [], 0.9,
                         verification=OutcomeEvidence("passed", "fixture:checked-answer", True))
        _age(tmp_path / "exp.db", "experiences", "timestamp", "exp_id = 'old'", 12)
        experience.store("bad", "How are websocket frames decoded",
                         "[FAIL] gave up after 30 steps", [], 0.0, negative=True,
                         verification=OutcomeEvidence("failed", "fixture:checked-answer", True))
        lessons = LessonsIndex(str(tmp_path / "lessons.db"))
        lessons.store_attempt("flatten a nested list", "def flatten(): pass", False,
                              error_message="RecursionError: maximum recursion depth")
        procedural = ProceduralMemory(str(tmp_path / "proc.db"))
        procedural.store(ProceduralExperience(
            state_hash="k", action="read_file > edit_file", outcome="patched",
            success=True, metadata={"verification":
                OutcomeEvidence("passed", "fixture:checked-answer", True).to_dict()}))
        telemetry = TelemetryStore(str(tmp_path / "events.db"))
        telemetry.log(QueryEvent(query_id="q1",
                                 query_text="Where is the retry budget configured",
                                 timestamp=time.time(), confidence=0.12))
        return dict(experience=experience, lessons=lessons,
                    procedural=procedural, telemetry=telemetry)

    def test_only_what_is_new_newest_first_and_dated(self, tmp_path):
        from core.learning_digest import collect_whats_new, format_whats_new
        stores = self._stores(tmp_path)
        try:
            cutoff = time.time() - DAY
            findings = collect_whats_new(cutoff, **stores)
            kinds = {f.kind for f in findings}
            assert kinds == {"failed", "lesson", "procedure", "weak_answer"}
            assert all(f.when >= cutoff for f in findings)
            assert [f.when for f in findings] == sorted(
                (f.when for f in findings), reverse=True)
            text = format_whats_new(findings, cutoff)
            assert text.startswith("## New since the last cycle (")
            assert "websocket frames" in text and "config file" not in text
            assert text.count("today") >= 4      # every line carries its date
            # Without a cutoff the old success is listed as well.
            everything = collect_whats_new(None, **stores)
            assert "worked" in {f.kind for f in everything}
            assert format_whats_new(everything).startswith("## Newest findings")
        finally:
            stores["telemetry"].close()

    def test_nothing_new_gives_empty_text_and_a_broken_store_is_skipped(self, tmp_path):
        from core.learning_digest import collect_whats_new, format_whats_new

        class Broken:
            def recent(self, since=None, limit=10):
                raise RuntimeError("database is locked")

        findings = collect_whats_new(time.time(), experience=Broken(), lessons=Broken())
        assert findings == []
        assert format_whats_new(findings, time.time()) == ""

    def test_new_struggles_become_study_candidates(self, tmp_path):
        from core.learning_digest import collect_whats_new, study_candidates
        stores = self._stores(tmp_path)
        try:
            findings = collect_whats_new(time.time() - DAY, **stores)
            picked = study_candidates(findings)
            questions = [p["question"] for p in picked]
            assert "How are websocket frames decoded" in questions
            assert "Where is the retry budget configured" in questions
            # A lesson or a procedure is not a question to study.
            assert not any("flatten" in q for q in questions)
            assert all(p["category"] == "recent" and p["id"].startswith("recent:")
                       for p in picked)
            assert "today" in picked[0]["source"]
        finally:
            stores["telemetry"].close()

    def test_cycle_marker_remembers_the_last_cycle(self, tmp_path):
        from core.learning_digest import CycleMarker
        marker = CycleMarker(tmp_path / "state" / "cycle.json")
        assert marker.last() is None and marker.cycles == 0
        stamp = marker.mark(now=1_800_000_000.0, note="first")
        assert stamp == 1_800_000_000.0
        again = CycleMarker(tmp_path / "state" / "cycle.json")
        assert again.last() == 1_800_000_000.0 and again.cycles == 1
        again.mark(now=1_800_000_500.0)
        assert marker.last() == 1_800_000_500.0 and marker.cycles == 2
        # A damaged file reads as "never ran" instead of raising.
        (tmp_path / "state" / "cycle.json").write_text("{not json", encoding="utf-8")
        assert marker.last() is None
