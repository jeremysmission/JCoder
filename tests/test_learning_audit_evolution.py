"""Learning audit of the evolution family: loops that could not learn, and
the recency bias on everything those loops read back.

No model, no GPU, no network: every evaluator is a plain Python function and
every file or database lives under tmp_path.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core import recency
from core.concentration_rotation import (
    AttentionDecayPredictor,
    QualitySignal,
    RoleRotator,
)
from core.config import JCoderConfig
from core.evaluation_runner import EvalResult
from core.evolution_runner import (
    EvolutionCycle,
    EvolutionDecision,
    EvolutionLedger,
    EvolutionRunner,
)
from core.evolver import Evolver
from core.island_model import IslandLedger, IslandModelResult, IslandModelRunner
from core.ledger import ExperimentLedger
from core.quality_diversity import QDSolution, QualityDiversityArchive, niche_key
from core.surrogate_scorer import SurrogateEvalStore, SurrogateModel
from core.tournament_runner import (
    TournamentLedger,
    TournamentResult,
    TournamentRunner,
)

DAY = 86400.0
NICHE_A = {"complexity": 0.1, "answer_type": 0.0, "retrieval_conf": 0.5}
NICHE_B = {"complexity": 0.9, "answer_type": 1.0, "retrieval_conf": 0.5}
NICHE_C = {"complexity": 0.5, "answer_type": 0.5, "retrieval_conf": 0.5}


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _sql(db, statement, params=()):
    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute(statement, params).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# core/quality_diversity.py
# ---------------------------------------------------------------------------

def _archive(tmp_path, name="qd.db", **kwargs):
    return QualityDiversityArchive(db_path=str(tmp_path / name), **kwargs)


def _age_niche(archive, behavior, days):
    _sql(archive._db_path,
         "UPDATE archive SET last_updated = ? WHERE niche_key = ?",
         (time.time() - days * DAY, niche_key(behavior, archive.resolution)))


def test_qd_recency_defaults_come_from_the_shared_helper(tmp_path):
    archive = _archive(tmp_path)
    assert archive.recency_half_life_days == recency.DEFAULT_HALF_LIFE_DAYS
    assert archive.recency_strength == recency.DEFAULT_STRENGTH
    assert archive.recency_floor == recency.DEFAULT_FLOOR


def test_qd_stale_elite_yields_to_a_fresh_good_solution(tmp_path):
    archive = _archive(tmp_path)
    assert archive.add(QDSolution({"tag": "old"}, 1.0, dict(NICHE_A)))
    _age_niche(archive, NICHE_A, 400)

    # 1.0 last confirmed 400 days ago is worth 0.775 today; 0.85 now beats it.
    assert archive.add(QDSolution({"tag": "new"}, 0.85, dict(NICHE_A))) is True
    hit = archive.lookup(dict(NICHE_A))
    assert hit["config"] == {"tag": "new"}
    assert hit["fitness"] == 0.85
    # Taking over a stale cell is not an improvement of its best fitness.
    assert archive.top_configs(1)[0]["improvements"] == 0


def test_qd_clearly_better_old_elite_beats_a_marginal_new_one(tmp_path):
    archive = _archive(tmp_path)
    archive.add(QDSolution({"tag": "old"}, 1.0, dict(NICHE_A)))
    _age_niche(archive, NICHE_A, 4000)

    assert archive.add(QDSolution({"tag": "meh"}, 0.5, dict(NICHE_A))) is False
    assert archive.add(QDSolution({"tag": "fail"}, 0.0, dict(NICHE_A))) is False
    assert archive.lookup(dict(NICHE_A))["config"] == {"tag": "old"}


def test_qd_strength_zero_keeps_the_classic_map_elites_rule(tmp_path):
    archive = _archive(tmp_path, recency_strength=0.0)
    archive.add(QDSolution({"tag": "old"}, 1.0, dict(NICHE_A)))
    _age_niche(archive, NICHE_A, 4000)

    assert archive.add(QDSolution({"tag": "near"}, 0.999, dict(NICHE_A))) is False
    assert archive.add(QDSolution({"tag": "same"}, 1.0, dict(NICHE_A))) is False
    hit = archive.lookup(dict(NICHE_A))
    assert hit["config"] == {"tag": "old"}
    assert hit["effective_fitness"] == hit["fitness"] == 1.0
    assert archive.add(QDSolution({"tag": "best"}, 1.5, dict(NICHE_A))) is True
    assert archive.top_configs(1)[0]["improvements"] == 1


def test_qd_lookup_reports_age_and_effective_fitness(tmp_path):
    archive = _archive(tmp_path)
    archive.add(QDSolution({"tag": "a"}, 0.8, dict(NICHE_A)))
    fresh = archive.lookup(dict(NICHE_A))
    assert fresh["fitness"] == 0.8
    assert fresh["effective_fitness"] == pytest.approx(0.8, abs=1e-6)
    assert fresh["last_updated"] == pytest.approx(time.time(), abs=60)

    _age_niche(archive, NICHE_A, 400)
    stale = archive.lookup(dict(NICHE_A))
    assert stale["fitness"] == 0.8                      # raw value untouched
    assert stale["effective_fitness"] == pytest.approx(0.8 * 0.775)

    # A row written before timestamps mattered (NULL) is treated as old.
    _sql(archive._db_path, "UPDATE archive SET last_updated = NULL")
    undated = archive.lookup(dict(NICHE_A))
    assert undated["effective_fitness"] == pytest.approx(0.8 * 0.775)


def test_qd_top_configs_blend_recency_with_fitness(tmp_path):
    archive = _archive(tmp_path)
    archive.add(QDSolution({"tag": "old_good"}, 0.9, dict(NICHE_A)))
    archive.add(QDSolution({"tag": "new_close"}, 0.8, dict(NICHE_B)))
    archive.add(QDSolution({"tag": "new_weak"}, 0.5, dict(NICHE_C)))
    _age_niche(archive, NICHE_A, 400)

    tags = [c["config"]["tag"] for c in archive.top_configs(10)]
    # 0.9 * 0.775 = 0.70: behind the fresh 0.8, still ahead of the fresh 0.5.
    assert tags == ["new_close", "old_good", "new_weak"]
    assert archive.top_configs(1)[0]["config"]["tag"] == "new_close"

    plain = _archive(tmp_path, recency_strength=0.0)
    assert [c["config"]["tag"] for c in plain.top_configs(10)] == \
        ["old_good", "new_close", "new_weak"]


def test_qd_top_configs_since_shows_only_what_is_new(tmp_path):
    archive = _archive(tmp_path)
    archive.add(QDSolution({"tag": "old"}, 0.9, dict(NICHE_A)))
    archive.add(QDSolution({"tag": "new"}, 0.4, dict(NICHE_B)))
    _age_niche(archive, NICHE_A, 10)
    cutoff = time.time() - DAY

    for since in (cutoff, _iso(cutoff), datetime.fromtimestamp(cutoff)
                  .astimezone(timezone.utc)):
        assert [c["config"]["tag"] for c in archive.top_configs(since=since)] \
            == ["new"]
    assert len(archive.top_configs()) == 2


def test_qd_recent_changes_reads_the_history_table_and_caps_it(tmp_path):
    archive = _archive(tmp_path, history_limit=5)
    for step in range(12):
        archive.add(QDSolution({"step": step}, 0.1 * (step + 1), dict(NICHE_A)))
    assert _sql(archive._db_path, "SELECT COUNT(*) FROM history")[0][0] == 5

    changes = archive.recent_changes()
    assert [c["config"]["step"] for c in changes] == [11, 10, 9, 8, 7]
    assert changes[0]["fitness"] == pytest.approx(1.2)

    _sql(archive._db_path,
         "UPDATE history SET timestamp = ? WHERE entry_id < "
         "(SELECT MAX(entry_id) FROM history)", (time.time() - 30 * DAY,))
    newest = archive.recent_changes(since=_iso(time.time() - DAY))
    assert [c["config"]["step"] for c in newest] == [11]
    assert archive.recent_changes(since=time.time() + DAY) == []


def test_qd_niche_key_keeps_out_of_range_values_inside_the_grid():
    assert niche_key({"complexity": -0.6}) == "complexity=0"
    assert niche_key({"complexity": 1.7}) == "complexity=3"
    assert niche_key({"complexity": 0.5}) == "complexity=2"


def test_qd_archive_written_by_the_old_code_still_opens(tmp_path):
    db = tmp_path / "legacy.db"
    _sql(db, """CREATE TABLE archive (niche_key TEXT PRIMARY KEY,
        config_json TEXT NOT NULL, fitness REAL NOT NULL,
        behavior_json TEXT NOT NULL, visits INTEGER DEFAULT 0,
        last_updated REAL, improvement_count INTEGER DEFAULT 0)""")
    _sql(db, "INSERT INTO archive VALUES (?, ?, ?, ?, 3, NULL, 0)",
         (niche_key(NICHE_A), '{"tag": "legacy"}', 0.7,
          '{"complexity": 0.1, "answer_type": 0.0, "retrieval_conf": 0.5}'))

    archive = QualityDiversityArchive(db_path=str(db))
    assert archive.lookup(dict(NICHE_A))["config"] == {"tag": "legacy"}
    assert archive.top_configs()[0]["fitness"] == 0.7
    assert archive.recent_changes() == []
    assert archive.add(QDSolution({"tag": "now"}, 0.9, dict(NICHE_A))) is True
    assert _sql(db, "SELECT COUNT(*) FROM archive")[0][0] == 1


def test_populate_qd_archive_script_seeds_an_archive(tmp_path):
    """scripts/populate_qd_archive.py end to end on a synthetic results file."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "populate_qd_archive.py"
    spec = importlib.util.spec_from_file_location("populate_qd_audit", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    results = [
        {"question_id": f"q{i}", "category": cat, "score": score,
         "elapsed_s": 3.0 * i, "tokens_used": 200 * i}
        for i, (cat, score) in enumerate([
            ("python", 0.9), ("python", 0.4), ("debugging", 0.7),
            ("shell", 1.0), ("systems", 0.2), ("algorithms", 0.55)])
    ]
    results_path = tmp_path / "eval_results.json"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    db = tmp_path / "qd" / "seed.db"

    preview = script.populate_from_eval(str(results_path), str(db), dry_run=True)
    assert preview["results_loaded"] == 6 and not db.exists()

    summary = script.populate_from_eval(str(results_path), str(db))
    assert summary["solutions_accepted"] + summary["solutions_rejected"] == 6
    assert summary["niches_filled"] == preview["niches_filled"] > 0
    archive = QualityDiversityArchive(db_path=str(db))
    assert archive.top_configs(1)[0]["fitness"] == 1.0
    assert len(archive.recent_changes()) == summary["solutions_accepted"]
    assert script.populate_from_eval(str(tmp_path / "missing.json"),
                                     str(db))["results_loaded"] == 0


# ---------------------------------------------------------------------------
# core/surrogate_scorer.py
# ---------------------------------------------------------------------------

def _store(tmp_path, name="s.db", **kwargs):
    kwargs.setdefault("refit_interval", 5)
    kwargs.setdefault("min_samples", 3)
    return SurrogateEvalStore(db_path=tmp_path / name, **kwargs)


def test_surrogate_predicts_on_the_scale_it_was_trained_on(tmp_path):
    """Scores in percent used to be clamped to 1.0, so the pre-filter either
    rejected everything (threshold in percent) or nothing (threshold 0.3)."""
    store = _store(tmp_path, explore_every=0)
    try:
        for i in range(20):
            store.record({"k": float(i)}, 40.0 + 2.0 * i)
        low, high = store.predict({"k": 0.0}), store.predict({"k": 19.0})
        assert 38.0 < low < 46.0
        assert 72.0 < high < 80.0
        assert store.should_evaluate({"k": 19.0}, threshold=60.0) is True
        assert store.should_evaluate({"k": 0.0}, threshold=60.0) is False
    finally:
        store.close()


def test_surrogate_unit_scale_predictions_stay_inside_zero_one():
    model = SurrogateModel()
    model.fit([{"x": float(i)} for i in range(10)], [0.1 * i for i in range(10)])
    assert model.predict({"x": 1000.0}) == 1.0
    assert model.predict({"x": -1000.0}) == 0.0
    # Weights saved before the score range was stored load with the old clamp.
    old = SurrogateModel()
    data = model.to_dict()
    data.pop("score_min"), data.pop("score_max")
    old.from_dict(data)
    assert old.predict({"x": 1000.0}) == 1.0


def test_surrogate_filter_cannot_starve_itself_of_new_data(tmp_path):
    """A fitted model that predicts below the threshold used to reject every
    candidate for ever: nothing was evaluated, so it never saw new data."""
    store = _store(tmp_path, explore_every=4)
    try:
        for i in range(10):
            store.record({"k": float(i % 3)}, 0.10 + 0.01 * (i % 3))
        assert store.model.is_fitted
        verdicts = [store.should_evaluate({"k": 1.0}, threshold=0.5)
                    for _ in range(12)]
        assert verdicts == [False, False, False, True] * 3
        # A candidate that passes on merit does not use up the exploration slot.
        assert store.should_evaluate({"k": 1.0}, threshold=0.0) is True
    finally:
        store.close()

    strict = _store(tmp_path, name="strict.db", explore_every=0)
    try:
        for i in range(10):
            strict.record({"k": float(i % 3)}, 0.10 + 0.01 * (i % 3))
        assert not any(strict.should_evaluate({"k": 1.0}, threshold=0.5)
                       for _ in range(12))
    finally:
        strict.close()


def _two_regimes(tmp_path, name, **kwargs):
    """Ten old rows where score rises with k, ten new rows where it falls."""
    store = _store(tmp_path, name=name, refit_interval=1000, **kwargs)
    for i in range(10):
        store.record({"k": float(i)}, 0.1 * i)
    _sql(store._db_path, "UPDATE eval_history SET timestamp = ?",
         (time.time() - 400 * DAY,))
    for i in range(10):
        store.record({"k": float(i)}, 0.9 - 0.1 * i)
    store.refit()
    return store


def test_surrogate_refit_favours_recent_evaluations(tmp_path):
    default = _two_regimes(tmp_path, "default.db")
    strong = _two_regimes(tmp_path, "strong.db", recency_strength=1.0,
                          recency_floor=0.0)
    flat = _two_regimes(tmp_path, "flat.db", recency_strength=0.0)
    try:
        assert default.recency_half_life_days == recency.DEFAULT_HALF_LIFE_DAYS
        assert default.recency_strength == recency.DEFAULT_STRENGTH
        assert default.recency_floor == recency.DEFAULT_FLOOR
        # The new regime (score falls as k rises) outweighs the old one ...
        assert default.predict({"k": 0.0}) > default.predict({"k": 9.0})
        assert strong.predict({"k": 0.0}) - strong.predict({"k": 9.0}) > 0.5
        # ... but the old rows are a bias, not dropped: the default fit is
        # far flatter than the one that all but ignores them.
        assert (default.predict({"k": 0.0}) - default.predict({"k": 9.0})
                < 0.5 * (strong.predict({"k": 0.0}) - strong.predict({"k": 9.0})))

        # Strength 0 is the plain unweighted fit over the same rows.
        rows = _sql(flat._db_path,
                    "SELECT features_json, true_score FROM eval_history "
                    "ORDER BY timestamp DESC LIMIT 1000")
        plain = SurrogateModel()
        plain.fit([json.loads(r[0]) for r in rows], [r[1] for r in rows])
        assert flat.model.to_dict()["weights"] == plain.to_dict()["weights"]
        assert flat.model.to_dict()["bias"] == plain.to_dict()["bias"]
        assert flat.predict({"k": 0.0}) == pytest.approx(flat.predict({"k": 9.0}))
    finally:
        default.close(), strong.close(), flat.close()


# ---------------------------------------------------------------------------
# core/evolution_runner.py
# ---------------------------------------------------------------------------

def test_runner_surrogate_bookkeeping_failure_does_not_void_the_cycle(tmp_path):
    class BrokenSurrogate:
        def should_evaluate(self, config, threshold):
            return True

        def record(self, config, score):
            raise sqlite3.OperationalError("database is locked")

    runner = EvolutionRunner(ledger_path=tmp_path / "evo.db", repo_root=tmp_path,
                             surrogate_store=BrokenSurrogate())
    try:
        cycle = runner.run_cycle(
            baseline_config={"k": 1}, baseline_score=70.0,
            eval_fn=lambda cfg: 80.0, mutate_fn=lambda cfg: {"k": 2},
        )
    finally:
        runner.close()
    assert cycle.decision == EvolutionDecision.ACCEPTED
    assert cycle.candidate_score == 80.0


def test_runner_and_real_surrogate_filter_on_a_percent_scale(tmp_path):
    store = _store(tmp_path, explore_every=0)
    for i in range(20):
        store.record({"k": float(i)}, 40.0 + 2.0 * i)
    runner = EvolutionRunner(ledger_path=tmp_path / "evo.db", repo_root=tmp_path,
                             surrogate_store=store, surrogate_threshold=60.0)
    evaluated = []

    def eval_fn(cfg):
        evaluated.append(cfg["k"])
        return 40.0 + 2.0 * cfg["k"]

    try:
        bad = runner.run_cycle({"k": 10.0}, 60.0, eval_fn, lambda cfg: {"k": 1.0})
        good = runner.run_cycle({"k": 10.0}, 60.0, eval_fn, lambda cfg: {"k": 18.0})
    finally:
        runner.close()
        store.close()
    assert "Surrogate pre-filter" in bad.reason
    assert good.decision == EvolutionDecision.ACCEPTED
    assert evaluated == [18.0]


def test_runner_in_place_mutation_does_not_corrupt_the_baseline(tmp_path):
    """mutate_fn was handed the caller's own dict: one that edits in place
    rewrote the baseline, and the cycle logged baseline == candidate."""
    def bump_in_place(cfg):
        cfg["top_k"] += 1
        return cfg

    baseline = {"top_k": 5}
    runner = EvolutionRunner(ledger_path=tmp_path / "evo.db", repo_root=tmp_path)
    try:
        cycle = runner.run_cycle(baseline, 70.0, lambda cfg: 80.0, bump_in_place)
    finally:
        runner.close()
    assert baseline == {"top_k": 5}
    assert cycle.baseline_config == {"top_k": 5}
    assert cycle.candidate_config == {"top_k": 6}

    tournament = TournamentRunner(ledger_dir=tmp_path / "t", repo_root=tmp_path,
                                  max_workers=1)
    try:
        result = tournament.run_tournament(
            4, baseline, 70.0, lambda cfg: 70.0 + cfg["top_k"], bump_in_place)
    finally:
        tournament.close()
    # Every clone mutates the same baseline, not the previous clone's output.
    assert [cr.cycle.candidate_config for cr in result.clone_results] ==         [{"top_k": 6}] * 4
    assert baseline == {"top_k": 5}


def test_evolution_ledger_history_since(tmp_path):
    ledger = EvolutionLedger(tmp_path / "evo.db")
    now = time.time()
    try:
        ledger.record_cycle(EvolutionCycle("old", started_at=now - 10 * DAY))
        ledger.record_cycle(EvolutionCycle("new", started_at=now - 60))
        assert [h["cycle_id"] for h in ledger.get_history()] == ["new", "old"]
        assert [h["cycle_id"] for h in ledger.get_history(since=now - DAY)] == ["new"]
        assert [h["cycle_id"] for h in
                ledger.get_history(since=_iso(now - DAY))] == ["new"]
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# core/tournament_runner.py
# ---------------------------------------------------------------------------

def test_tournament_clone_records_use_the_tournament_threshold(tmp_path):
    """The champion was accepted by the tournament while its own cycle record
    said 'rejected' (clones were judged against the default 0.5)."""
    runner = TournamentRunner(ledger_dir=tmp_path / "t", repo_root=tmp_path)
    try:
        result = runner.run_tournament(
            num_clones=3, baseline_config={"v": 1}, baseline_score=50.0,
            eval_fn=lambda cfg: 50.2, mutate_fn=lambda cfg: dict(cfg),
            min_improvement=0.1,
        )
        rows = runner.get_clone_results(result.tournament_id)
    finally:
        runner.close()
    assert result.decision == EvolutionDecision.ACCEPTED
    champion = next(cr for cr in result.clone_results
                    if cr.clone_id == result.champion_id)
    assert champion.cycle.decision == EvolutionDecision.ACCEPTED
    assert {row["decision"] for row in rows} == {EvolutionDecision.ACCEPTED}


def test_tournament_ledger_history_since(tmp_path):
    ledger = TournamentLedger(tmp_path / "t.db")
    now = time.time()
    try:
        ledger.record_tournament(TournamentResult("old", started_at=now - 9 * DAY))
        ledger.record_tournament(TournamentResult("new", started_at=now - 5))
        assert [h["tournament_id"] for h in ledger.get_history()] == ["new", "old"]
        assert [h["tournament_id"] for h in
                ledger.get_history(since=_iso(now - DAY))] == ["new"]
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# core/island_model.py
# ---------------------------------------------------------------------------

def _bump(cfg):
    out = dict(cfg)
    out["v"] = out["v"] + 0.1
    return out


def test_island_crashed_evaluation_never_becomes_the_champion(tmp_path):
    """On a scale where real scores are negative, a crash scored 0.0 won."""
    calls = {"n": 0}

    def flaky_eval(cfg):
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise RuntimeError("boom")
        return -5.0 + cfg["v"]

    runner = IslandModelRunner(num_islands=2, population_per_island=4,
                               ledger_dir=str(tmp_path))
    try:
        result = runner.run(2, {"v": 0.0}, -5.0, flaky_eval, _bump,
                            min_improvement=0.5)
    finally:
        runner.close()
    assert result.champion_score < 0.0
    assert result.champion_score == pytest.approx(-5.0 + result.champion_config["v"])
    assert result.decision == "rejected"          # best real gain is +0.3
    assert result.eval_failures > 0
    assert all(score < 0.0 for score in result.island_best_scores.values())


def test_island_run_where_every_evaluation_fails_is_not_accepted(tmp_path):
    def always_crash(cfg):
        raise RuntimeError("eval crash")

    runner = IslandModelRunner(num_islands=2, population_per_island=2,
                               ledger_dir=str(tmp_path))
    try:
        result = runner.run(1, {"v": 0.0}, -5.0, always_crash, _bump,
                            min_improvement=0.5)
        row = runner.history()[0]
    finally:
        runner.close()
    assert result.decision == "rejected"
    assert "no evaluation succeeded" in result.reason.lower()
    assert result.champion_score == 0.0
    assert result.champion_config == {}
    assert result.eval_failures == 4 + 2          # seed, then one child each
    assert row["decision"] == "rejected"


def test_island_non_finite_score_counts_as_a_failed_evaluation(tmp_path):
    calls = {"n": 0}

    def nan_then_real(cfg):
        calls["n"] += 1
        return float("nan") if calls["n"] % 2 else 1.0 + cfg["v"]

    runner = IslandModelRunner(num_islands=2, population_per_island=2,
                               ledger_dir=str(tmp_path))
    try:
        result = runner.run(2, {"v": 0.0}, 1.0, nan_then_real, _bump,
                            min_improvement=0.05)
    finally:
        runner.close()
    assert result.champion_score == result.champion_score      # not NaN
    assert result.champion_score > 1.0
    assert result.eval_failures > 0


def test_island_ledger_history_since_and_champion_config(tmp_path):
    ledger = IslandLedger(tmp_path / "isl.db")
    try:
        ledger.record(IslandModelResult(
            "old", 2, 1, champion_config={"v": 1}, elapsed_ms=10.0))
        _sql(tmp_path / "isl.db",
             "UPDATE island_runs SET completed_at = ?", (time.time() - 9 * DAY,))
        ledger.record(IslandModelResult(
            "new", 2, 1, champion_config={"v": 2}, elapsed_ms=10.0))
        assert [h["run_id"] for h in ledger.history()] == ["new", "old"]
        recent = ledger.history(since=_iso(time.time() - DAY))
        assert [h["run_id"] for h in recent] == ["new"]
        assert recent[0]["champion_config"] == {"v": 2}
        assert recent[0]["completed_at"] == pytest.approx(time.time(), abs=60)
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# core/concentration_rotation.py
# ---------------------------------------------------------------------------

def test_rotator_does_not_send_an_agent_straight_back_to_its_first_role():
    rotator = RoleRotator()
    rotator.assign("a", "researcher")
    visited = [rotator.rotate("a").new_role for _ in range(6)]
    # A full cycle before any role repeats, even when rotations share a tick.
    assert visited == ["implementer", "reviewer", "tester",
                       "researcher", "implementer", "reviewer"]


def _predictor(scores, step=60.0, threshold=0.6):
    predictor = AttentionDecayPredictor(threshold=threshold)
    for i, score in enumerate(scores):
        predictor.record_signal(QualitySignal(1000.0 + step * i, "a", "r", score))
    return predictor.predict("a")


def test_decay_predictor_does_not_rotate_an_agent_that_is_improving():
    """A measured rising trend was replaced by the default decay rate, which
    then predicted the threshold would be crossed within the minute."""
    rising = _predictor([0.62 + 0.001 * i for i in range(10)])
    assert rising.current_quality > 0.6
    assert rising.should_rotate is False
    assert rising.time_to_threshold == float("inf")
    assert rising.predicted_quality == pytest.approx(rising.current_quality)

    falling = _predictor([0.9, 0.85, 0.8, 0.75, 0.7, 0.67, 0.64, 0.62])
    assert falling.predicted_quality < falling.current_quality


def test_decay_predictor_counts_zero_scores_in_the_trend():
    """Total failures (score 0) were dropped from the trend estimate, so
    three flat signals followed by two failures looked like no trend."""
    crashed = _predictor([0.95, 0.95, 0.95, 0.0, 0.0])
    assert crashed.current_quality == pytest.approx(0.4275)
    # Default rate (0.001/s) would predict 0.4275 * exp(-0.3) = 0.317.
    assert crashed.predicted_quality < 0.05
    assert crashed.should_rotate is True


# ---------------------------------------------------------------------------
# core/evolver.py and cli/evolve_cmd.py
# ---------------------------------------------------------------------------

def _fake_run_eval(config, build_pipeline_fn, benchmark_path, index_name,
                   mock=False):
    """Peak at top_k=40 (retrieval) and rerank_top_n=10 (answer)."""
    retrieval = max(0.0, 100.0 - abs(config.retrieval.top_k - 40))
    answer = max(0.0, 100.0 - 3 * abs(config.retrieval.rerank_top_n - 10))
    return EvalResult(retrieval, answer, 10, 0.0, {})


@pytest.fixture
def evolver_env(tmp_path, monkeypatch):
    monkeypatch.setattr("core.evolver.run_eval", _fake_run_eval)
    monkeypatch.setattr("core.evolver._git_commit_hash", lambda: "")
    ledger = ExperimentLedger(str(tmp_path / "runs" / "ledger.sqlite"))
    return ledger, str(tmp_path / "runs")


def _run(ledger, out_dir, **kwargs):
    kwargs.setdefault("max_iters", 6)
    kwargs.setdefault("candidates_per_iter", 4)
    return Evolver(ledger, out_dir, seed=1337).run(
        JCoderConfig(), None, "bench/benchmark_set.json", "idx", **kwargs)


def test_evolver_pareto_front_holds_no_dominated_point(evolver_env):
    summary = _run(*evolver_env)
    front = summary["pareto_front"]
    for point in front:
        assert not any(
            other is not point
            and other["retrieval"] >= point["retrieval"]
            and other["answer"] >= point["answer"]
            for other in front), front
    best = summary["best"]
    assert any(p["retrieval"] >= best["retrieval_score_pct"]
               and p["answer"] >= best["answer_score_pct"] for p in front)


def test_evolver_never_pays_twice_for_the_same_config(tmp_path, monkeypatch):
    """A candidate whose knobs all stayed put (or that repeats an earlier
    one) used to cost another full benchmark run."""
    evaluated = []

    def counting_eval(config, *args, **kwargs):
        evaluated.append((config.retrieval.top_k, config.retrieval.rerank_top_n,
                          config.retrieval.rrf_k, config.chunking.max_chars))
        return _fake_run_eval(config, *args, **kwargs)

    monkeypatch.setattr("core.evolver.run_eval", counting_eval)
    monkeypatch.setattr("core.evolver._git_commit_hash", lambda: "")
    ledger = ExperimentLedger(str(tmp_path / "runs" / "ledger.sqlite"))
    summary = _run(ledger, str(tmp_path / "runs"), max_iters=12,
                   candidates_per_iter=6)
    assert len(evaluated) == len(set(evaluated))
    assert len(evaluated) < 1 + 12 * 6           # duplicates were skipped
    assert summary["iterations_completed"] == 12
    assert summary["best_config"] == {"top_k": 40, "rerank_top_n": 10,
                                      "rrf_k": summary["best_config"]["rrf_k"],
                                      "max_chars": summary["best_config"]["max_chars"]}


def test_evolver_two_runs_in_one_second_are_both_recorded(evolver_env, monkeypatch):
    ledger, out_dir = evolver_env
    monkeypatch.setattr("core.evolver.time",
                        types.SimpleNamespace(time=lambda: 1_800_000_000.0))
    first = _run(ledger, out_dir, max_iters=1)
    second = _run(ledger, out_dir, max_iters=1)
    assert first["run_id"] != second["run_id"]
    assert {r.run_id for r in ledger.list_runs()} == \
        {first["run_id"], second["run_id"]}


def test_evolver_zero_candidates_does_not_crash(evolver_env):
    summary = _run(*evolver_env, max_iters=2, candidates_per_iter=0)
    assert summary["iterations_completed"] == 2


def test_evolver_resume_starts_from_what_earlier_runs_learned(evolver_env):
    ledger, out_dir = evolver_env
    first = _run(ledger, out_dir)
    first_score = (first["best"]["retrieval_score_pct"]
                   + first["best"]["answer_score_pct"])
    assert first["resumed_from"] is None
    assert first_score > 190.0                       # the loop does learn

    # Without resume a rerun starts from the config file again and, with the
    # fixed seed, rediscovers exactly the same thing.
    rerun = _run(ledger, out_dir)
    assert rerun["best_config"] == first["best_config"]
    assert rerun["resumed_from"] is None

    resumed = _run(ledger, out_dir, resume=True, max_iters=1)
    resumed_score = (resumed["best"]["retrieval_score_pct"]
                     + resumed["best"]["answer_score_pct"])
    assert resumed["resumed_from"] in {first["run_id"], rerun["run_id"]}
    assert resumed_score >= first_score              # one iteration is enough
    # The baseline is still the config the caller passed in.
    assert resumed["baseline"]["retrieval_score_pct"] == 90.0


def _past_run(ledger, run_id, score, age_days, knobs, benchmark="b.json",
              index_name="idx"):
    ledger.write_run(
        run_id=run_id, label="evolver", config_fingerprint="x",
        metrics={"best": {"retrieval_score_pct": score / 2,
                          "answer_score_pct": score / 2},
                 "best_config": knobs, "benchmark": benchmark,
                 "index_name": index_name},
        created_ts=time.time() - age_days * DAY)


def test_evolver_best_known_blends_score_with_recency(evolver_env):
    ledger, out_dir = evolver_env
    _past_run(ledger, "old_best", 190.0, 400, {"top_k": 20})
    _past_run(ledger, "new_close", 180.0, 1, {"top_k": 30})
    _past_run(ledger, "new_weak", 120.0, 0, {"top_k": 60})
    _past_run(ledger, "other_index", 199.0, 0, {"top_k": 99}, index_name="zzz")
    _past_run(ledger, "other_bench", 199.0, 0, {"top_k": 98}, benchmark="c.json")
    ledger.write_run("no_config", "evolver", "x", {"best": {}})   # legacy row

    evolver = Evolver(ledger, out_dir)
    assert evolver.recency_half_life_days == recency.DEFAULT_HALF_LIFE_DAYS
    assert evolver.recency_strength == recency.DEFAULT_STRENGTH
    assert evolver.recency_floor == recency.DEFAULT_FLOOR
    # 190 * 0.775 = 147: the recent 180 wins, the recent 120 does not.
    known = evolver.best_known("dir/b.json", "idx")
    assert known["run_id"] == "new_close"
    assert known["best_config"] == {"top_k": 30}
    assert known["score"] == 180.0

    plain = Evolver(ledger, out_dir, recency_strength=0.0)
    assert plain.best_known("dir/b.json", "idx")["run_id"] == "old_best"

    only_old_and_weak = Evolver(ledger, out_dir)
    _sql(ledger.db_path, "DELETE FROM runs WHERE run_id = 'new_close'")
    assert only_old_and_weak.best_known("b.json", "idx")["run_id"] == "old_best"

    since = _iso(time.time() - 2 * DAY)
    assert evolver.best_known("b.json", "idx", since=since)["run_id"] == "new_weak"
    assert evolver.best_known("b.json", "nope") is None
    assert evolver.best_known()["score"] == 199.0     # no filter: any run


def test_evolve_command_passes_resume_through(tmp_path, monkeypatch):
    from click.testing import CliRunner

    import cli.evolve_cmd as evolve_module

    seen = {}

    class FakeEvolver:
        def __init__(self, ledger, out_dir, seed=1337):
            seen["out_dir"] = out_dir

        def run(self, **kwargs):
            seen.update(kwargs)
            zero = {"retrieval_score_pct": 0.0, "answer_score_pct": 0.0}
            return {"run_id": "r1", "iterations_completed": 0, "baseline": zero,
                    "best": zero, "best_config": {}, "resumed_from": "r0"}

    monkeypatch.setattr(evolve_module, "Evolver", FakeEvolver)
    out_dir = str(tmp_path / "runs")
    obj = {"config": JCoderConfig(), "mock": True}

    result = CliRunner().invoke(
        evolve_module.evolve_cmd, ["--out-dir", out_dir, "--resume"], obj=obj)
    assert result.exit_code == 0, result.output
    assert seen["resume"] is True
    assert "r0" in result.output

    result = CliRunner().invoke(
        evolve_module.evolve_cmd, ["--out-dir", out_dir], obj=obj)
    assert result.exit_code == 0, result.output
    assert seen["resume"] is False
