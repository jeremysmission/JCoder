"""
Learning audit: reasoning / meta family.

Covers the bugs fixed and the recency bias added in
core/star_reasoner.py, core/adversarial_self_play.py,
scripts/adversarial_training.py, core/recursive_meta_learner.py,
core/continual_learner.py, core/best_of_n.py, core/reflection.py and
core/synthesis_matrix.py.

No model is contacted: every runtime here is a plain fake.
"""

from __future__ import annotations

import random
import sqlite3
import time
from datetime import datetime, timezone

import pytest

from core.adversarial_self_play import AdversarialSelfPlay, Challenge
from core.best_of_n import BestOfNGenerator
from core.continual_learner import ContinualLearner
from core.recency import (
    DEFAULT_FLOOR,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_STRENGTH,
)
from core.recursive_meta_learner import RecursiveMetaLearner
from core.reflection import ReflectionEngine
from core.star_reasoner import STaRReasoner
from core.synthesis_matrix import SynthesisMatrix

DAY = 86400.0


class FakeRuntime:
    """Runtime stand-in: ``reply`` is a string or f(question, system_prompt)."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate(self, question, context_chunks=None, system_prompt=None,
                 temperature=None, max_tokens=None):
        self.calls.append({"question": question, "system_prompt": system_prompt})
        if callable(self.reply):
            return self.reply(question, system_prompt)
        return self.reply

    def prompts(self, system_prompt):
        return [c["question"] for c in self.calls
                if c["system_prompt"] == system_prompt]


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


# ===========================================================================
# core/star_reasoner.py
# ===========================================================================

STAR_JUDGE = "Rate answer quality. Output only a number."
STAR_ANSWER = "Step 1: read the function.\nStep 2: follow the return.\nANSWER: it returns 42"


def _star(tmp_path, runtime=None, **kwargs):
    return STaRReasoner(
        runtime=runtime or FakeRuntime(STAR_ANSWER),
        db_path=str(tmp_path / "star" / "reasoner.db"), **kwargs)


def _age_trace(reasoner, query, days):
    with sqlite3.connect(str(reasoner._db_path)) as conn:
        conn.execute("UPDATE traces SET created_at = ? WHERE query = ?",
                     (time.time() - days * DAY, query))
        conn.commit()


def test_star_improvement_is_measured_against_the_previous_iteration(tmp_path):
    """Only correct traces are stored, so AVG(correct) of the last iteration
    was always 1.0 and every iteration reported a drop."""
    passing = {0: {"q0"}, 1: {"q0", "q1", "q2"}}
    state = {"iteration": 0}
    r = _star(tmp_path,
              verify_fn=lambda q, a: 0.9 if q in passing[state["iteration"]] else 0.1)
    queries = ["q0", "q1", "q2", "q3"]

    first = r.run_iteration(queries, lambda q: [], iteration=0)
    state["iteration"] = 1
    second = r.run_iteration(queries, lambda q: [], iteration=1)

    assert first.accuracy == pytest.approx(0.25)
    assert first.improvement_over_previous == 0.0      # nothing to compare with
    assert second.accuracy == pytest.approx(0.75)
    assert second.improvement_over_previous == pytest.approx(0.5)
    assert r.stats()["last_iteration_accuracy"] == pytest.approx(0.75)

    # the measured accuracy survives a restart
    again = _star(tmp_path, verify_fn=lambda q, a: 0.9)
    third = again.run_iteration(queries, lambda q: [], iteration=2)
    assert third.improvement_over_previous == pytest.approx(0.25)


def test_star_empty_answer_is_never_judged_correct(tmp_path):
    """An empty generation went to the self-judge; a generous judge turned
    it into a stored 'good reasoning' example."""
    rt = FakeRuntime(lambda q, s: "9" if s == STAR_JUDGE else "")
    r = _star(tmp_path, rt)

    result = r.run_iteration(["what does foo return"], lambda q: [])

    assert result.correct_first_try == 0
    assert result.traces_stored == 0
    assert rt.prompts(STAR_JUDGE) == []          # nothing to judge
    assert r.stats()["total_traces"] == 0
    assert r._verify("q", "   ", None) == 0.0
    # a runtime that returns None must not crash the split either
    assert _star(tmp_path / "n", FakeRuntime(None)).answer_with_reasoning("q", []) == ("", "")


def test_star_judge_is_shown_the_ground_truth(tmp_path):
    """With a ground truth that is not a substring match, the judge was asked
    without the reference and graded plausibility: wrong answers passed."""
    truth = "It returns the items sorted by length, shortest first."

    def reply(question, system_prompt):
        if system_prompt == STAR_JUDGE:
            return "1" if truth in question else "9"   # blind judge is generous
        if system_prompt == "Explain the reasoning step by step.":
            return "Step 1: sorted() is called with key=len, so short items come first."
        return "Step 1: guess.\nANSWER: it deletes the list"

    rt = FakeRuntime(reply)
    r = _star(tmp_path, rt)
    result = r.run_iteration(["what does sort_by_length do"], lambda q: [],
                             ground_truth=[truth])

    assert truth in rt.prompts(STAR_JUDGE)[0]
    assert result.correct_first_try == 0
    assert result.rationalized == 1
    with sqlite3.connect(str(r._db_path)) as conn:
        assert conn.execute("SELECT answer FROM traces").fetchall() == [(truth,)]


def test_star_judge_fraction_is_not_read_as_zero(tmp_path):
    r = _star(tmp_path, FakeRuntime("0.9"))
    assert r._verify("q", "some answer", None) == pytest.approx(0.9)


def test_star_trivial_answer_is_not_a_ground_truth_match(tmp_path):
    """'a' is a substring of nearly every ground truth and scored 0.8."""
    r = _star(tmp_path, FakeRuntime("1"))
    assert r._verify("q", "a", "use a pathlib path") < 0.6
    assert r._verify("q", "pathlib", "use a pathlib path") == 0.8
    assert r._verify("q", "42", "42") == 0.8


def test_star_reasoning_block_is_not_stored_as_the_chain(tmp_path):
    raw = "<think>scratch: maybe 7? no.</think>Step 1: add.\nANSWER: 42"
    r = _star(tmp_path, FakeRuntime(raw))
    reasoning, answer = r.answer_with_reasoning("what is 40 + 2", [])
    assert answer == "42"
    assert "scratch" not in reasoning and "Step 1" in reasoning


def test_star_record_trace_feeds_later_answers(tmp_path):
    """The live pipeline only ever calls answer_with_reasoning; record_trace
    is how an answer it judged good becomes a few-shot example."""
    rt = FakeRuntime(STAR_ANSWER)
    r = _star(tmp_path, rt)

    assert r.record_trace("how is the cache evicted", "Step 1: LRU order.",
                          "least recently used entry goes first", 0.9) is True
    assert r.record_trace("low quality", "r", "some answer", 0.3) is False
    assert r.record_trace("empty", "r", "   ", 0.9) is False

    r.answer_with_reasoning("another question", [])
    prompt = rt.calls[-1]["question"]
    assert "how is the cache evicted" in prompt
    assert "low quality" not in prompt


def test_star_recency_defaults_and_bias(tmp_path):
    r = _star(tmp_path)
    assert r.recency_half_life_days == DEFAULT_HALF_LIFE_DAYS
    assert r.recency_strength == DEFAULT_STRENGTH
    assert r.recency_floor == DEFAULT_FLOOR

    for q in ("old one", "old two", "old three"):
        r.record_trace(q, "reasoning", "answer for " + q, 0.8)
        _age_trace(r, q, 300)
    r.record_trace("fresh finding", "reasoning", "the new answer", 0.8)

    # same quality: the new trace used to be shut out by "staleness DESC"
    assert r._get_best_examples(k=3)[0].query == "fresh finding"

    # a bias, not a filter: a clearly better old trace still leads
    r.record_trace("old but excellent", "reasoning", "great answer", 1.0)
    _age_trace(r, "old but excellent", 300)
    r.record_trace("fresh but marginal", "reasoning", "meh answer", 0.6)
    ranked = [t.query for t in r._get_best_examples(k=10)]
    assert ranked[:2] == ["fresh finding", "old but excellent"]
    # ...and a marginal new one does not jump over better old ones
    assert ranked[-1] == "fresh but marginal"
    assert ranked.index("old one") < ranked.index("fresh but marginal")


def test_star_recency_strength_zero_keeps_the_old_order(tmp_path):
    r = _star(tmp_path, recency_strength=0.0)
    r.record_trace("first", "reasoning", "answer one", 0.8)
    r._increment_staleness()
    r.record_trace("second", "reasoning", "answer two", 0.8)
    r._increment_staleness()
    r.record_trace("third", "reasoning", "answer three", 0.9)
    _age_trace(r, "third", 500)

    with sqlite3.connect(str(r._db_path)) as conn:
        old_order = [row[0] for row in conn.execute(
            "SELECT query FROM traces WHERE correct = 1 "
            "ORDER BY difficulty DESC, staleness DESC")]
    assert [t.query for t in r._get_best_examples(k=3)] == old_order
    assert old_order == ["third", "first", "second"]


def test_star_newer_trace_for_the_same_question_wins(tmp_path):
    rt = FakeRuntime(STAR_ANSWER)
    r = _star(tmp_path, rt)
    r.record_trace("where is the config read", "old reasoning",
                   "in load_settings()", 0.95, iteration=0)
    _age_trace(r, "where is the config read", 90)
    r.record_trace("Where is the config read", "new reasoning",
                   "in load_config()", 0.7, iteration=1)

    examples = r._get_best_examples(k=3)
    assert [t.answer for t in examples] == ["in load_config()"]
    assert examples[0].created_at > time.time() - 60       # timestamp is exposed

    r.answer_with_reasoning("anything", [])
    assert "load_settings" not in rt.calls[-1]["question"]


def test_star_recent_traces_since(tmp_path):
    r = _star(tmp_path)
    r.record_trace("old lesson", "reasoning", "old answer", 0.9)
    _age_trace(r, "old lesson", 10)
    r.record_trace("new lesson", "reasoning", "new answer", 0.7)
    cutoff = time.time() - 2 * DAY

    assert [t.query for t in r.recent_traces()] == ["new lesson", "old lesson"]
    for since in (cutoff, str(cutoff), _iso(cutoff), cutoff * 1000):
        assert [t.query for t in r.recent_traces(since=since)] == ["new lesson"]
    with pytest.raises(ValueError):
        r.recent_traces(since="not a time")


def test_star_trace_table_is_bounded(tmp_path):
    r = _star(tmp_path, max_traces=5)
    for i in range(12):
        r.record_trace(f"question {i}", "reasoning", f"answer {i}", 0.8)
    assert r.stats()["total_traces"] == 5
    assert {t.query for t in r.recent_traces(limit=50)} == {
        f"question {i}" for i in range(7, 12)}


def test_star_reads_a_database_written_before_the_audit(tmp_path):
    db = tmp_path / "legacy" / "reasoner.db"
    db.parent.mkdir()
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE traces (trace_id TEXT PRIMARY KEY, query TEXT NOT NULL, "
            "reasoning TEXT NOT NULL, answer TEXT NOT NULL, correct INTEGER, "
            "difficulty REAL, staleness INTEGER DEFAULT 0, iteration INTEGER)")
        conn.execute("INSERT INTO traces VALUES ('t1', 'legacy q', 'r', 'legacy a', 1, 0.8, 3, 0)")
        conn.commit()
    r = STaRReasoner(runtime=FakeRuntime(STAR_ANSWER), db_path=str(db))
    assert [t.query for t in r._get_best_examples()] == ["legacy q"]
    assert r.recent_traces(since=time.time() - DAY) == []    # undated: not "new"
    result = r.run_iteration(["q"], lambda q: [], iteration=1)
    assert result.improvement_over_previous == 0.0


# ===========================================================================
# core/adversarial_self_play.py
# ===========================================================================

SP_JUDGE = "You are an answer evaluator."
SP_CHUNKS = [
    {"content": f"def helper_{i}(value):\n    return value + {i}\n" + "# pad\n" * 12,
     "source_path": f"src/mod_{i}.py"}
    for i in range(10)
]
TRICK_RAW = "Q: What does baz_method do?\nTRAP: baz_method does not exist"
HARD_RAW = "Q: What does helper return?\nA: the value plus a constant"


def _self_play(tmp_path, runtime, answer="it returns the value plus a constant", **kwargs):
    answer_fn = answer if callable(answer) else (lambda q: answer)
    return AdversarialSelfPlay(runtime=runtime, answer_fn=answer_fn,
                               db_path=str(tmp_path / "play" / "games.db"), **kwargs)


def _only(asp, game):
    for name in ("hardness", "trick", "ambiguity"):
        if name != game:
            setattr(asp, f"_gen_{name}_challenge", lambda chunk, difficulty: None)


def _add_failure(asp, cid, game, mode, days_ago, context="ctx", question="q?"):
    ts = time.time() - days_ago * DAY
    with sqlite3.connect(str(asp._db_path)) as conn:
        conn.execute("INSERT INTO challenges VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (cid, game, question, "expected", 0.5, context, ts))
        conn.execute("INSERT INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (cid, "wrong", 0, 0.2, mode, 1.0, ts))
        conn.commit()


def test_self_play_answer_error_is_not_a_correct_refusal(tmp_path):
    """answer_fn raising became the answer 'ERROR: ... not found', which the
    trick judge read as a correct refusal."""
    def broken(question):
        raise RuntimeError("model not found")

    asp = _self_play(tmp_path, FakeRuntime(TRICK_RAW), answer=broken)
    _only(asp, "trick")
    result = asp.play_session(SP_CHUNKS, rounds_per_game=2)

    assert result.correct == 0
    assert result.total_challenges == 0
    assert result.failed_rounds == 2
    assert asp.weakness_analysis()["weaknesses"] == []     # nothing persisted


def test_self_play_judge_fraction_is_not_read_as_zero(tmp_path):
    rt = FakeRuntime(lambda q, s: "0.9" if s == SP_JUDGE else HARD_RAW)
    asp = _self_play(tmp_path, rt)
    _only(asp, "hardness")
    result = asp.play_session(SP_CHUNKS, rounds_per_game=1)
    assert result.total_challenges == 1 and result.correct == 1
    assert AdversarialSelfPlay._parse_score("0.25") == pytest.approx(0.25)
    assert AdversarialSelfPlay._parse_score("7") == 0.7


def test_self_play_empty_answer_is_wrong_without_asking_the_judge(tmp_path):
    rt = FakeRuntime(lambda q, s: "9" if s == SP_JUDGE else HARD_RAW)
    asp = _self_play(tmp_path, rt, answer="   ")
    _only(asp, "hardness")
    result = asp.play_session(SP_CHUNKS, rounds_per_game=1)
    assert result.correct == 0
    assert result.weakness_report == {"wrong_answer": 1}
    assert rt.prompts(SP_JUDGE) == []


def test_self_play_trick_judge_overrides_the_keyword_guess(tmp_path):
    """The refusal prompt existed but was never sent: 'not in the' anywhere
    in a confident wrong answer counted as a refusal, and a refusal phrased
    without one of the stock phrases counted as falling for the trick."""
    challenge = Challenge("t1", "trick", "What does baz_method do?",
                          "REFUSE: baz_method does not exist", 0.5, "code")
    fell_for_it = "baz_method returns -1 when the key is not in the cache."
    refused = "There is no baz_method anywhere in this code."

    strict = _self_play(tmp_path / "a", FakeRuntime(
        lambda q, s: "1" if fell_for_it in q else "9"))
    assert strict._judge_trick(challenge, fell_for_it)[:2] == (False, "missed_refusal")
    assert strict._judge_trick(challenge, refused)[:2] == (True, "none")
    assert "baz_method does not exist" in strict.runtime.calls[0]["question"]

    # no usable verdict: the keyword check still decides
    mute = _self_play(tmp_path / "b", FakeRuntime(""))
    assert mute._judge_trick(challenge, "I don't know.")[:2] == (True, "none")
    assert mute._judge_trick(challenge, refused)[:2] == (False, "missed_refusal")


def test_self_play_weakness_analysis_prefers_recent_failures(tmp_path):
    asp = _self_play(tmp_path, FakeRuntime(""))
    assert asp.recency_half_life_days == DEFAULT_HALF_LIFE_DAYS
    assert asp.recency_strength == DEFAULT_STRENGTH
    assert asp.recency_floor == DEFAULT_FLOOR
    for i in range(3):
        _add_failure(asp, f"old{i}", "ambiguity", "hallucination", 400)
    for i in range(3):
        _add_failure(asp, f"new{i}", "trick", "missed_refusal", 1)

    weaknesses = asp.weakness_analysis()["weaknesses"]
    assert [w["game"] for w in weaknesses] == ["trick", "ambiguity"]
    assert weaknesses[0]["count"] == 3
    assert weaknesses[0]["last_seen"] > weaknesses[1]["last_seen"]

    # a bias, not a filter: many old failures still outrank a few new ones
    for i in range(7):
        _add_failure(asp, f"older{i}", "ambiguity", "hallucination", 400)
    assert asp.weakness_analysis()["weaknesses"][0]["game"] == "ambiguity"

    # what is new since last week
    since = asp.weakness_analysis(since=_iso(time.time() - 7 * DAY))["weaknesses"]
    assert [(w["game"], w["count"]) for w in since] == [("trick", 3)]


def test_self_play_weakness_analysis_strength_zero_is_count_order(tmp_path):
    asp = _self_play(tmp_path, FakeRuntime(""), recency_strength=0.0)
    for i in range(3):
        _add_failure(asp, f"old{i}", "ambiguity", "hallucination", 400)
    for i in range(2):
        _add_failure(asp, f"new{i}", "trick", "missed_refusal", 1)
    with sqlite3.connect(str(asp._db_path)) as conn:
        old_sql = conn.execute(
            "SELECT c.game, o.failure_mode, COUNT(*) as cnt FROM outcomes o "
            "JOIN challenges c ON o.challenge_id = c.challenge_id "
            "WHERE o.correct_behavior = 0 GROUP BY c.game, o.failure_mode "
            "ORDER BY cnt DESC LIMIT 50").fetchall()
    got = [(w["game"], w["failure_mode"], w["count"])
           for w in asp.weakness_analysis()["weaknesses"]]
    assert got == [tuple(r) for r in old_sql]


def test_self_play_recent_failures_since(tmp_path):
    asp = _self_play(tmp_path, FakeRuntime(""))
    _add_failure(asp, "a", "trick", "missed_refusal", 30, question="old question?")
    _add_failure(asp, "b", "hardness", "wrong_answer", 1, question="new question?")

    recent = asp.recent_failures()
    assert [f["question"] for f in recent] == ["new question?", "old question?"]
    assert recent[0]["evaluated_at"] > recent[1]["evaluated_at"]
    assert [f["challenge_id"] for f in asp.recent_failures(since=time.time() - 7 * DAY)] == ["b"]
    with pytest.raises(ValueError):
        asp.recent_failures(since="yesterday-ish")


def _picked_chunks(asp, rounds):
    picks = []

    def record(chunk, difficulty):
        picks.append(chunk["source_path"])
        return None

    asp._gen_hardness_challenge = record
    _only(asp, "hardness")
    asp.play_session(SP_CHUNKS, rounds_per_game=rounds)
    return picks


def test_self_play_session_targets_chunks_that_failed_before(tmp_path):
    """Game history was written and never read: every session picked chunks
    uniformly, whatever had failed before."""
    weak = SP_CHUNKS[7]
    old_rng = random.Random(42)
    uniform = [old_rng.choice(SP_CHUNKS)["source_path"] for _ in range(300)]

    # no history: exactly the old draw
    fresh = _self_play(tmp_path / "fresh", FakeRuntime(""))
    assert _picked_chunks(fresh, 300) == uniform

    targeted = _self_play(tmp_path / "t", FakeRuntime(""))
    for i in range(3):
        _add_failure(targeted, f"f{i}", "hardness", "wrong_answer", 1,
                     context=weak["content"][:500])
    picks = _picked_chunks(targeted, 300)
    assert picks.count(weak["source_path"]) > 2 * uniform.count(weak["source_path"])
    assert len(set(picks)) == len(SP_CHUNKS)        # the others are still visited

    # switched off: the old draw again, history or not
    off = _self_play(tmp_path / "off", FakeRuntime(""), target_weaknesses=False)
    _add_failure(off, "f0", "hardness", "wrong_answer", 1, context=weak["content"][:500])
    assert _picked_chunks(off, 300) == uniform


# ===========================================================================
# scripts/adversarial_training.py
# ===========================================================================

def test_training_script_answers_from_the_chunk_the_question_is_about():
    """The stand-in verifier was always given the first five chunks, so a
    question about any other chunk was answered without its code."""
    from scripts import adversarial_training as mod

    chunks = [{"content": f"def routine_{i}(x):\n    return x * {i}\n",
               "source_path": f"pkg/file_{i}.py"} for i in range(60)]
    picked = mod._pick_context("What does routine_41 return for x=2?", chunks)
    assert len(picked) == 5
    assert "routine_41" in picked[0]
    # no overlap at all: still five chunks, in index order
    assert mod._pick_context("???", chunks) == [c["content"][:500] for c in chunks[:5]]
    assert mod._pick_context("anything", []) == []


def test_training_script_does_not_replay_the_same_draw_every_run(tmp_path):
    from scripts import adversarial_training as mod

    def draws(seed):
        asp = _self_play(tmp_path / f"s{seed}", FakeRuntime(""))
        used = mod._seed_session(asp, seed)
        return used, [asp.rng.random() for _ in range(5)]

    seed_a, a = draws(7)
    seed_b, b = draws(7)
    assert seed_a == seed_b == 7 and a == b
    default = [random.Random(42).random() for _ in range(5)]
    auto_seed, auto = draws(None)
    assert auto_seed != 42 and auto != default
    assert mod._seed_session(object(), 3) == 3           # a stand-in without rng


# ===========================================================================
# core/recursive_meta_learner.py
# ===========================================================================

@pytest.fixture
def meta(tmp_path):
    learner = RecursiveMetaLearner(db_dir=tmp_path / "meta")
    yield learner
    learner.close()


def _record(meta, source, strategy, accepted, rejected):
    for _ in range(accepted):
        meta.record_evolution([source], strategy, "accepted", 0.1)
    for _ in range(rejected):
        meta.record_evolution([source], strategy, "rejected")


def _set_last_used(meta, table, key_col, key, days_ago):
    tracker = meta._sources if table == "source_values" else meta._strategies
    conn = tracker._conn
    conn.execute(f"UPDATE {table} SET last_used = ? WHERE {key_col} = ?",
                 (time.time() - days_ago * DAY, key))
    conn.commit()


def test_meta_boost_is_withdrawn_when_the_rate_falls_back(meta):
    """A source amplified once kept its priority for ever: nothing touched
    it while its acceptance rate sat between the two thresholds."""
    meta.register_source("s1", "docs", "docs")
    meta.register_strategy("st1", "mutate")
    _record(meta, "s1", "st1", accepted=4, rejected=0)
    meta.optimize()
    assert meta._sources.get_sources()[0].priority == pytest.approx(2.0)
    assert meta._strategies.get_strategies()[0].weight == pytest.approx(3.0)

    _record(meta, "s1", "st1", accepted=0, rejected=8)      # rate 4/12 = 0.33
    meta.optimize()
    assert meta._sources.get_sources()[0].priority == pytest.approx(1.0)
    assert meta._strategies.get_strategies()[0].weight == pytest.approx(1.0)


def test_meta_cycle_records_the_acceptance_rate(meta, tmp_path):
    """acceptance_rate_before/after were declared, persisted and never set."""
    meta.register_source("s1", "docs", "docs")
    meta.register_strategy("st1", "mutate")
    _record(meta, "s1", "st1", accepted=1, rejected=3)
    first = meta.optimize()
    assert first.acceptance_rate_before == pytest.approx(0.25)

    _record(meta, "s1", "st1", accepted=4, rejected=0)      # now 5/8
    second = meta.optimize()
    assert second.acceptance_rate_before == pytest.approx(0.625)
    assert first.acceptance_rate_after == pytest.approx(0.625)

    reloaded = RecursiveMetaLearner(db_dir=tmp_path / "meta")
    try:
        by_id = {c.cycle_id: c for c in reloaded._cycles}
        assert by_id[first.cycle_id].acceptance_rate_after == pytest.approx(0.625)
    finally:
        reloaded.close()


def test_meta_same_week_snapshot_replaces_the_earlier_one(meta):
    meta.snapshot_week(1, total=10, accepted=2)
    meta.snapshot_week(2, total=10, accepted=3)
    meta.snapshot_week(2, total=10, accepted=9)
    trend = meta.trend()
    assert trend["weeks"] == 2
    assert [s["rate"] for s in trend["snapshots"]] == [0.2, 0.9]


def test_meta_outcome_for_an_unregistered_id_is_not_dropped(meta):
    """The UPDATE matched no row, so the outcome vanished without a word."""
    meta.record_evolution(["never_registered"], "new_strategy", "accepted", 0.2)
    sources = {s.source_id: s for s in meta._sources.get_sources()}
    strategies = {s.strategy_id: s for s in meta._strategies.get_strategies()}
    assert sources["never_registered"].accepted_uses == 1
    assert strategies["new_strategy"].accepted == 1
    assert strategies["new_strategy"].avg_improvement == pytest.approx(0.2)


def test_meta_rankings_lean_to_recently_used(tmp_path):
    meta = RecursiveMetaLearner(db_dir=tmp_path / "m")
    try:
        assert meta.recency_half_life_days == DEFAULT_HALF_LIFE_DAYS
        assert meta.recency_strength == DEFAULT_STRENGTH
        assert meta.recency_floor == DEFAULT_FLOOR
        for name in ("stale", "fresh", "stale_star"):
            meta.register_source(name, "docs", name)
            meta.register_strategy("st_" + name, name)
        _record(meta, "stale", "st_stale", accepted=3, rejected=1)
        _record(meta, "fresh", "st_fresh", accepted=3, rejected=1)
        _record(meta, "stale_star", "st_stale_star", accepted=4, rejected=0)
        meta.optimize()
        for name in ("stale", "stale_star"):
            _set_last_used(meta, "source_values", "source_id", name, 200)
            _set_last_used(meta, "strategy_records", "strategy_id", "st_" + name, 200)

        sources = [s.source_id for s in meta.get_source_rankings()]
        # equal rate: the recently used one first; the clearly better old
        # one still leads (bias, not a filter)
        assert sources == ["stale_star", "fresh", "stale"]
        # weights 3.0 (unused for 200 days) / 2.5 / 2.5: the small lead of the
        # old one does not outweigh a recently confirmed strategy
        strategies = [s.strategy_id for s in meta.get_strategy_rankings()]
        assert strategies == ["st_fresh", "st_stale_star", "st_stale"]
        assert meta.get_source_rankings()[0].last_used < time.time() - 100 * DAY
    finally:
        meta.close()


def test_meta_rankings_strength_zero_is_the_tracker_order(tmp_path):
    meta = RecursiveMetaLearner(db_dir=tmp_path / "m", recency_strength=0.0)
    try:
        for name in ("a", "b", "c"):
            meta.register_source(name, "docs", name)
            meta.register_strategy("st_" + name, name)
        _record(meta, "a", "st_a", accepted=3, rejected=1)
        _record(meta, "b", "st_b", accepted=3, rejected=1)
        _record(meta, "c", "st_c", accepted=2, rejected=2)
        meta.optimize()
        _set_last_used(meta, "source_values", "source_id", "a", 300)
        _set_last_used(meta, "strategy_records", "strategy_id", "st_a", 300)
        assert ([s.source_id for s in meta.get_source_rankings()]
                == [s.source_id for s in meta._sources.get_top_sources()])
        assert ([s.strategy_id for s in meta.get_strategy_rankings()]
                == [s.strategy_id for s in meta._strategies.get_strategies()])
    finally:
        meta.close()


def test_meta_recent_cycles_since(meta):
    meta.register_source("s1", "docs", "docs")
    meta.register_strategy("st1", "mutate")
    _record(meta, "s1", "st1", accepted=4, rejected=0)
    old = meta.optimize()
    old.timestamp = time.time() - 30 * DAY
    meta._persist_cycle(old)
    new = meta.optimize()

    assert [c.cycle_id for c in meta.recent_cycles()] == [new.cycle_id, old.cycle_id]
    recent = meta.recent_cycles(since=_iso(time.time() - 7 * DAY))
    assert [c.cycle_id for c in recent] == [new.cycle_id]
    assert recent[0].sources_amplified == ["s1"]
    assert meta.stats()["latest_cycle_at"] == pytest.approx(new.timestamp)


# ===========================================================================
# core/continual_learner.py
# ===========================================================================

def _learner(tmp_path, eval_fn, **kwargs):
    return ContinualLearner(eval_fn=eval_fn,
                            db_path=str(tmp_path / "cl" / "learner.db"), **kwargs)


def test_continual_rollback_skips_the_config_that_just_failed(tmp_path):
    """check_regression snapshots the candidate before judging it, and
    rollback_to_last returned the newest snapshot: the failing candidate."""
    score = {"value": 0.95}
    cl = _learner(tmp_path, lambda name, queries: score["value"])
    cl.set_baseline("accuracy", 0.90, ["q1"])

    assert cl.check_regression(config={"prompt": "v1"}).passed is True
    score["value"] = 0.40
    assert cl.check_regression(config={"prompt": "v2-broken"}).passed is False

    assert cl.rollback_to_last() == {"prompt": "v1"}


def test_continual_rollback_preserves_but_does_not_trust_unjudged_legacy_snapshots(tmp_path):
    db = tmp_path / "legacy" / "learner.db"
    db.parent.mkdir()
    with sqlite3.connect(str(db)) as conn:
        conn.execute("CREATE TABLE config_snapshots (snapshot_id INTEGER PRIMARY KEY "
                     "AUTOINCREMENT, config_json TEXT, reason TEXT, created_at REAL)")
        conn.execute("INSERT INTO config_snapshots (config_json, reason, created_at) "
                     "VALUES ('{\"v\": 1}', 'pre_regression_check', 100.0)")
        conn.execute("INSERT INTO config_snapshots (config_json, reason, created_at) "
                     "VALUES ('{\"v\": 2}', 'pre_regression_check', 100.0)")
        conn.commit()
    cl = ContinualLearner(eval_fn=lambda n, q: 1.0, db_path=str(db))
    assert cl.rollback_to_last() is None
    with sqlite3.connect(str(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM config_snapshots").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM config_snapshots WHERE passed IS NULL").fetchone()[0] == 2
    # Only a fresh actual evaluation establishes a rollback candidate.
    cl.set_baseline("accuracy", 0.9, ["protected fixture query"])
    assert cl.check_regression(config={"v": 3}).passed is True
    assert cl.rollback_to_last() == {"v": 3}


def test_continual_unusable_measurement_fails_the_check(tmp_path):
    """NaN compares False with everything, so 'nan < threshold' passed."""
    for bad in (float("nan"), float("inf"), None, "0.99"):
        cl = _learner(tmp_path / repr(bad).strip("'"), lambda n, q, _bad=bad: _bad)
        cl.set_baseline("accuracy", 0.90, ["q1"])
        check = cl.check_regression()
        assert check.passed is False, bad
        assert check.failed_capabilities == ["accuracy"]
        assert check.scores["accuracy"] == 0.0


def test_continual_out_of_scale_score_does_not_poison_the_ratchet(tmp_path):
    """A percent-scale reading (85.0) raised the 0-1 baseline to 85, after
    which every honest measurement failed for ever."""
    reading = {"value": 85.0}
    cl = _learner(tmp_path, lambda n, q: reading["value"])
    cl.set_baseline("accuracy", 0.80, ["q1"])

    assert cl.update_baselines() == {}
    assert cl.get_baselines()[0].score == pytest.approx(0.80)
    assert cl.check_regression().passed is False           # not a pass either

    reading["value"] = 0.9
    assert cl.update_baselines() == {"accuracy": 0.9}
    assert cl.check_regression().passed is True


def test_continual_history_tables_are_bounded(tmp_path):
    cl = _learner(tmp_path, lambda n, q: 1.0, max_history=5)
    cl.set_baseline("accuracy", 0.90, ["q1"])
    for i in range(12):
        cl.check_regression(config={"v": i})
    with sqlite3.connect(str(cl._db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM config_snapshots").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM regression_checks").fetchone()[0] == 5
    assert cl.rollback_to_last() == {"v": 11}


def test_continual_health_report_shows_age_and_recent_failures(tmp_path):
    score = {"value": 0.2}
    cl = _learner(tmp_path, lambda n, q: score["value"])
    assert cl.recency_half_life_days == DEFAULT_HALF_LIFE_DAYS
    assert cl.recency_strength == DEFAULT_STRENGTH
    assert cl.recency_floor == DEFAULT_FLOOR
    cl.set_baseline("accuracy", 0.90, ["q1"])
    for _ in range(3):
        cl.check_regression()                               # three failures...
    with sqlite3.connect(str(cl._db_path)) as conn:         # ...a year ago
        conn.execute("UPDATE regression_checks SET checked_at = ?",
                     (time.time() - 365 * DAY,))
        conn.execute("UPDATE baselines SET measured_at = ?", (time.time() - 40 * DAY,))
        conn.commit()
    score["value"] = 0.95
    for _ in range(3):
        cl.check_regression()                               # three passes today

    report = cl.health_report()
    assert report["failure_rate"] == 0.5                    # all-time, unchanged
    assert report["recent_failure_rate"] < 0.5              # old failures fade
    assert report["recent_failure_rate"] > 0.0              # but are not dropped
    baseline = report["baselines"]["accuracy"]
    assert baseline["measured_at"] == pytest.approx(time.time() - 40 * DAY, abs=5)
    assert baseline["age_days"] == pytest.approx(40, abs=0.1)

    flat = _learner(tmp_path / "flat", lambda n, q: 0.2, recency_strength=0.0)
    flat.set_baseline("accuracy", 0.90, ["q1"])
    flat.check_regression()
    with sqlite3.connect(str(flat._db_path)) as conn:
        conn.execute("UPDATE regression_checks SET checked_at = 1000.0")
        conn.commit()
    flat.eval_fn = lambda n, q: 0.95
    flat.check_regression()
    report = flat.health_report()
    assert report["recent_failure_rate"] == report["failure_rate"] == 0.5


def test_continual_recent_checks_since(tmp_path):
    score = {"value": 0.2}
    cl = _learner(tmp_path, lambda n, q: score["value"])
    cl.set_baseline("accuracy", 0.90, ["q1"])
    cl.check_regression()
    with sqlite3.connect(str(cl._db_path)) as conn:
        conn.execute("UPDATE regression_checks SET checked_at = ?",
                     (time.time() - 30 * DAY,))
        conn.commit()
    score["value"] = 0.95
    cl.check_regression()

    checks = cl.recent_checks()
    assert [c.passed for c in checks] == [True, False]      # newest first
    assert checks[0].checked_at > checks[1].checked_at
    assert checks[1].failed_capabilities == ["accuracy"]
    assert [c.passed for c in cl.recent_checks(since=_iso(time.time() - DAY))] == [True]
    with pytest.raises(ValueError):
        cl.recent_checks(since="soon")


# ===========================================================================
# core/best_of_n.py
# ===========================================================================

PROSE = "The function returns the items sorted by length, shortest first."


class _SequenceRuntime:
    def __init__(self, replies):
        self.replies = list(replies)

    def generate(self, question, context_chunks=None, system_prompt=None,
                 temperature=None, max_tokens=None):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_best_of_n_empty_candidate_cannot_win():
    """'' parses as valid Python and has no bad imports: it scored 0.5 and
    beat a real prose answer (0.35)."""
    gen = BestOfNGenerator(runtime=_SequenceRuntime(["", PROSE, "   \n"]), n=3)
    result = gen.generate("what does sort_by_length do", ["def sort_by_length(items): ..."])
    assert result.answer == PROSE
    assert result.selected_index == 1
    assert sorted(result.all_scores)[:2] == [0.0, 0.0]

    none_first = BestOfNGenerator(runtime=_SequenceRuntime([None, PROSE]), n=2,
                                  temperature_spread=(0.1, 0.3))
    assert none_first.generate("q", []).answer == PROSE


def test_best_of_n_one_failed_generation_does_not_lose_the_others():
    gen = BestOfNGenerator(
        runtime=_SequenceRuntime([ConnectionError("blip"), PROSE, PROSE + " Stable."]), n=3)
    result = gen.generate("q", [])
    assert result.candidates_generated == 2
    assert result.answer.startswith("The function returns")

    all_down = BestOfNGenerator(
        runtime=_SequenceRuntime([ConnectionError("down")] * 3), n=3)
    with pytest.raises(ConnectionError):
        all_down.generate("q", [])


def test_best_of_n_zero_candidates_still_answers():
    gen = BestOfNGenerator(runtime=_SequenceRuntime([PROSE]), n=0)
    assert gen.generate("q", []).answer == PROSE


# ===========================================================================
# core/reflection.py
# ===========================================================================

def test_reflection_empty_answer_scores_zero_without_a_model_call():
    """An empty answer was sent to the judge; whatever it said became the
    support/usefulness score (and 0.5 if it said nothing)."""
    rt = FakeRuntime("9")
    engine = ReflectionEngine(rt)
    chunks = [{"content": "def foo(): return 42", "source_path": "a.py"}]

    assert engine.score_support("  ", chunks) == 0.0
    assert engine.score_usefulness("what does foo return", "") == 0.0
    assert engine.score_usefulness("what does foo return", None) == 0.0
    assert rt.calls == []

    result = engine.full_reflection("what does foo return", chunks, "")
    assert result["supported"] == 0.0 and result["useful"] == 0.0
    assert result["confidence"] == pytest.approx(0.27)      # relevance only
    assert len(rt.calls) == 1


def test_reflection_no_chunks_is_not_relevant_or_supported():
    rt = FakeRuntime("9")
    engine = ReflectionEngine(rt)
    assert engine.score_relevance("what does foo return", []) == 0.0
    assert engine.score_support("it returns 42", []) == 0.0
    assert rt.calls == []
    # chunks with no text are no evidence either
    assert engine.score_relevance("q", [{"content": None, "source_path": "a.py"}]) == 0.0


# ===========================================================================
# core/synthesis_matrix.py
# ===========================================================================

def _papers():
    return [
        {"title": "Old Survey", "key_claims": ["retrieval improves accuracy"],
         "published": "2021-03-01"},
        {"title": "New Study", "key_claims": ["retrieval hurts accuracy on long inputs"],
         "published": _iso(time.time() - 5 * DAY)},
        {"title": "Undated Note", "key_claims": ["caching is unrelated"]},
        {"title": "Year Only", "key_claims": ["latency matters"], "year": 2023},
    ]


def _classify_runtime(entries_json, themes="retrieval accuracy\nlatency"):
    return FakeRuntime(lambda q, s: entries_json if "classify" in q else themes)


def test_synthesis_gap_counts_sources_the_model_left_out():
    """Only explicit 'silent' cells were counted: a theme that one of four
    sources speaks to was not a gap when the model omitted the other three."""
    entries = ('[{"source": "Old Survey", "theme": "retrieval accuracy", '
               '"sentiment": "supports", "position": "helps", "strength": 0.9},'
               '{"source": "Old Survey", "theme": "latency", "sentiment": "supports", '
               '"position": "p", "strength": 0.5},'
               '{"source": "New Study", "theme": "latency", "sentiment": "neutral", '
               '"position": "p", "strength": 0.5},'
               '{"source": "Year Only", "theme": "latency", "sentiment": "supports", '
               '"position": "p", "strength": 0.5}]')
    report = SynthesisMatrix(_classify_runtime(entries)).build(_papers(), "rag")
    assert report.total_sources == 4
    assert report.gaps == 1                        # "retrieval accuracy": 1 of 4


def test_synthesis_recovers_entries_from_a_cut_off_reply():
    """A reply that hit the token limit mid-array parsed as nothing and the
    whole matrix fell back to keyword matching (which finds no contradiction)."""
    cut_off = ('[{"source": "Old Survey", "theme": "retrieval accuracy", '
               '"sentiment": "supports", "position": "helps", "strength": 0.9},\n'
               ' {"source": "New Study", "theme": "retrieval accuracy", '
               '"sentiment": "contradicts", "position": "hurts", "strength": 0.8},\n'
               ' {"source": "Year Only", "theme": "retr')
    entries = SynthesisMatrix._parse_classify_json(cut_off)
    assert [e["source"] for e in entries] == ["Old Survey", "New Study"]

    report = SynthesisMatrix(_classify_runtime(cut_off)).build(_papers(), "rag")
    assert report.contradictions == 1


def test_synthesis_non_text_fields_do_not_break_the_table():
    entries = ('[{"source": 7, "theme": "latency", "sentiment": "supports", '
               '"position": ["a", "b"], "strength": 0.5},'
               '{"source": null, "theme": "latency", "sentiment": "neutral", '
               '"position": null, "strength": 0.5}]')
    matrix = SynthesisMatrix(_classify_runtime(entries))
    table = matrix.to_markdown_table(matrix.build(_papers(), "rag"))
    assert "| latency |" in table


CONFLICT = ('[{"source": "Old Survey", "theme": "retrieval accuracy", '
            '"sentiment": "supports", "position": "helps", "strength": 0.8},'
            '{"source": "New Study", "theme": "retrieval accuracy", '
            '"sentiment": "contradicts", "position": "hurts on long inputs", "strength": 0.8},'
            '{"source": "Undated Note", "theme": "retrieval accuracy", '
            '"sentiment": "neutral", "position": "n/a", "strength": 0.3}]')


def test_synthesis_newer_source_leads_a_contradicted_theme():
    matrix = SynthesisMatrix(_classify_runtime(CONFLICT))
    assert matrix.recency_half_life_days == DEFAULT_HALF_LIFE_DAYS
    assert matrix.recency_strength == DEFAULT_STRENGTH
    assert matrix.recency_floor == DEFAULT_FLOOR

    report = matrix.build(_papers(), "rag")
    row = report.themes[0]
    assert row.contradiction_flag is True
    assert [c.source_title for c in row.cells][:2] == ["New Study", "Old Survey"]
    assert row.cells[0].source_time > row.cells[1].source_time      # exposed
    assert row.cells[2].source_time is None                          # undated last
    assert row.leading_position.startswith("New Study (")
    assert "contradicts" in row.leading_position

    table = matrix.to_markdown_table(report)
    today = datetime.fromtimestamp(time.time() - 5 * DAY, tz=timezone.utc).strftime("%Y-%m-%d")
    assert f"New Study ({today})" in table and "Old Survey (2021-03-01)" in table
    assert table.index("New Study") < table.index("Old Survey")
    assert "Leading on 'retrieval accuracy': New Study" in table
    assert matrix.to_dict(report)["themes"][0]["cells"][0]["source_time"] is not None


def test_synthesis_stronger_old_evidence_still_leads():
    entries = CONFLICT.replace('"hurts on long inputs", "strength": 0.8',
                               '"hurts on long inputs", "strength": 0.2')
    report = SynthesisMatrix(_classify_runtime(entries)).build(_papers(), "rag")
    row = report.themes[0]
    assert [c.source_title for c in row.cells] == ["Old Survey", "Undated Note", "New Study"]
    assert row.leading_position.startswith("Old Survey (2021-03-01): supports")


def test_synthesis_strength_zero_keeps_the_old_layout():
    report = SynthesisMatrix(_classify_runtime(CONFLICT),
                             recency_strength=0.0).build(_papers(), "rag")
    assert [c.source_title for c in report.themes[0].cells] == [
        "Old Survey", "New Study", "Undated Note"]
    table = SynthesisMatrix(recency_strength=0.0).to_markdown_table(report)
    assert table.splitlines()[0] == "| Theme | Old Survey | New Study | Undated Note |"
    assert "Leading on" not in table


def test_synthesis_year_is_read_as_a_date_not_an_epoch():
    report = SynthesisMatrix().build(_papers(), "rag")       # heuristic path
    times = {c.source_title: c.source_time for c in report.themes[0].cells}
    assert times["Undated Note"] is None
    assert datetime.fromtimestamp(times["Year Only"], tz=timezone.utc).year == 2023
    assert datetime.fromtimestamp(times["Old Survey"], tz=timezone.utc).year == 2021
