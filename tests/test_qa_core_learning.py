"""Regression tests for defects found in the QA review of the core
self-learning modules.

Three sections, one per module family:
  A -- answer pipeline (reflection, corrective retrieval, smart orchestrator,
       self-learning pipeline, active learner, STaR, best-of-N, speculative
       coder, stigmergy, quality-diversity)
  B -- evolution (strategy evolver, tournaments, self-play, prompt evolution,
       surrogate, flywheel, meta-learner, burst pipeline)
  C -- research (rapid digest, synthesis matrix, devil's advocate, PRISMA,
       research sprint, adaptive research, research sources)

No model, no GPU, no network: every LLM is a scripted fake with a generate()
method and every file or database lives under tmp_path.  Helper names carry a
section suffix (_A/_B/_C) so the sections cannot shadow each other.
"""


# ===========================================================================
# Section A
# ===========================================================================

"""Regression tests for defects found in the core self-learning review.

Part A: retrieval/answer pipeline modules (reflection, corrective retrieval,
smart orchestrator, self-learning pipeline, active learner, STaR reasoner,
best-of-N, speculative coder, stigmergy, quality-diversity archive).

No model, no GPU, no network: every LLM is a scripted fake and every
database lives under tmp_path.
"""

import sqlite3
from unittest.mock import MagicMock

import pytest

from core.active_learner import ActiveLearner
from core.best_of_n import _check_syntax as _bon_check_syntax_A
from core.best_of_n import _score_imports as _bon_score_imports_A
from core.corrective_retrieval import CorrectiveRetriever
from core.quality_diversity import QDSolution, QualityDiversityArchive
from core.reflection import ReflectionEngine, _extract_score
from core.self_learning_pipeline import SelfLearningPipeline
from core.smart_orchestrator import SmartOrchestrator
from core.speculative_coder import _check_imports as _spec_check_imports_A
from core.speculative_coder import _check_syntax as _spec_check_syntax_A
from core.star_reasoner import STaRReasoner
from core.stigmergy import StigmergicBooster


class FakeRuntime_A:
    """Scripted stand-in for core.runtime.Runtime."""

    def __init__(self, responses=None, default=""):
        self._responses = list(responses or [])
        self._default = default
        self.calls = []

    def generate(self, question, context_chunks, system_prompt=None,
                 temperature=None, max_tokens=None):
        self.calls.append({
            "question": question,
            "context_chunks": context_chunks,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
        if self._responses:
            return self._responses.pop(0)
        return self._default


class FakeRetriever_A:
    """Returns scripted chunk lists, one per retrieve() call."""

    def __init__(self, results, default=None):
        self._results = list(results)
        self._default = default if default is not None else []
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        if self._results:
            return self._results.pop(0)
        return list(self._default)


class FakeReflection_A:
    """Relevance scorer that records the chunk sets it was asked about."""

    def __init__(self, scores):
        self._scores = list(scores)
        self.seen = []

    def score_relevance(self, question, chunks):
        self.seen.append([c.get("id") for c in chunks])
        return self._scores.pop(0) if len(self._scores) > 1 else self._scores[0]


def _chunk_A(cid, content=None, score=None):
    c = {"content": content or f"def {cid}(): pass", "source_path": f"{cid}.py"}
    if cid is not None:
        c["id"] = cid
    if score is not None:
        c["score"] = score
    return c


# ---------------------------------------------------------------------------
# core/reflection.py
# ---------------------------------------------------------------------------

def test_reflection_extract_score_ignores_reasoning_digits():
    # The first digit inside the scratch work ("3") used to become the score.
    raw = "<think>We have 3 chunks. 1 is relevant.</think>\n9"
    assert _extract_score(raw) == 0.9


def test_reflection_extract_score_reads_fraction_not_leading_zero():
    # "0.8" used to be read as the integer 0 -> 0.0.
    assert _extract_score("0.8") == pytest.approx(0.8)
    assert _extract_score("Score: 0.25") == pytest.approx(0.25)
    # Integer answers keep their meaning.
    assert _extract_score("8.") == 0.8
    assert _extract_score("8/10") == 0.8


def test_reflection_extract_score_tolerates_none_and_truncated_reasoning():
    assert _extract_score(None) == 0.5
    # Budget ran out mid-thought: nothing was answered, so no score.
    assert _extract_score("<think>The 3 chunks look") == 0.5


def test_reflection_engine_scores_through_reasoning():
    rt = FakeRuntime_A(default="<think>chunk 1 of 4 matters</think>7")
    engine = ReflectionEngine(rt)
    assert engine.score_relevance("q", [_chunk_A("a")]) == 0.7


# ---------------------------------------------------------------------------
# core/corrective_retrieval.py
# ---------------------------------------------------------------------------

def test_corrective_retrieval_keeps_chunks_without_ids():
    found = [{"content": "def baz(): return 1", "source_path": "baz.py"},
             {"content": "def qux(): return 2", "source_path": "qux.py"}]
    retriever = FakeRetriever_A([[], list(found), list(found)])
    cr = CorrectiveRetriever(retriever)
    chunks, meta = cr.retrieve("where is baz defined")
    # Chunks with no "id" used to be dropped, leaving nothing.
    assert [c["content"] for c in chunks] == [c["content"] for c in found]
    assert meta["strategy"] == "corrective_merged"


def test_corrective_retrieval_new_chunks_rank_ahead_of_weak_initial_set():
    initial = [_chunk_A(f"weak{i}") for i in range(10)]
    fresh = [_chunk_A("fresh")]
    retriever = FakeRetriever_A([list(initial), list(fresh)])
    reflection = FakeReflection_A([0.2, 0.8])
    cr = CorrectiveRetriever(retriever, reflection, max_reformulations=1)
    chunks, meta = cr.retrieve("explain fresh helper")
    # The corrective result must be inside the window that is re-scored and
    # sent to the model; it used to sit at position 11 of 11.
    assert chunks[0]["id"] == "fresh"
    assert "fresh" in reflection.seen[-1]
    assert meta["confidence"] == 0.8
    assert len(chunks) == 11


def test_corrective_retrieval_reformulation_budget_is_per_query():
    retriever = FakeRetriever_A([], default=[])
    cr = CorrectiveRetriever(retriever, max_reformulations=1)
    _, meta = cr.retrieve(
        "how does the tokenizer work and where is the parser defined "
        "and which module owns the lexer state")
    # 1 original + at most max_reformulations retries (used to be 1 + 1 + 3).
    assert len(retriever.queries) <= 2
    assert meta["attempts"] <= 2
    assert len(meta["reformulations"]) <= 1


def test_corrective_retrieval_does_not_rescore_an_unchanged_set():
    initial = [_chunk_A("a"), _chunk_A("b")]
    retriever = FakeRetriever_A([], default=list(initial))
    reflection = FakeReflection_A([0.2])
    cr = CorrectiveRetriever(retriever, reflection)
    chunks, meta = cr.retrieve("find a and b")
    assert meta["strategy"] == "corrective_no_improvement"
    assert len(chunks) == 2
    # Nothing new arrived, so the second (identical) LLM scoring call is waste.
    assert len(reflection.seen) == 1
    assert meta["confidence"] == 0.2


# ---------------------------------------------------------------------------
# core/smart_orchestrator.py
# ---------------------------------------------------------------------------

def test_smart_orchestrator_open_knowledge_gate_uses_measured_relevance():
    # Reciprocal-rank-fusion scores are ~0.016; they are not similarities and
    # must not be compared with the 0.15 "low score" threshold when the
    # corrective retriever has actually measured relevance.
    rrf_chunks = [
        {"id": "c1", "content": "def foo(): return 42",
         "source_path": "foo.py", "score": 0.0164},
        {"id": "c2", "content": "def bar(): return 7",
         "source_path": "bar.py", "score": 0.0161},
    ]
    retriever = FakeRetriever_A([list(rrf_chunks)])
    corrective = CorrectiveRetriever(retriever, FakeReflection_A([0.9]))
    runtime = FakeRuntime_A(default="foo returns 42")
    orch = SmartOrchestrator(
        retriever=retriever, runtime=runtime, corrective=corrective,
        open_knowledge_fallback=True)
    result = orch.answer("what does foo return")
    assert result.retrieval_strategy != "open_knowledge_fallback"
    assert result.chunk_count == 2
    # Chunks reach the model numbered and labelled with their source.
    assert runtime.calls[0]["context_chunks"] == [
        "[1] foo.py\ndef foo(): return 42", "[2] bar.py\ndef bar(): return 7"]


def test_smart_orchestrator_open_knowledge_still_fires_on_measured_irrelevance():
    chunks = [{"id": "c1", "content": "unrelated", "source_path": "x.py",
               "score": 0.9}]
    retriever = FakeRetriever_A([], default=list(chunks))
    corrective = CorrectiveRetriever(retriever, FakeReflection_A([0.0]))
    orch = SmartOrchestrator(
        retriever=retriever, runtime=FakeRuntime_A(default="general answer"),
        corrective=corrective, open_knowledge_fallback=True)
    result = orch.answer("what colour is the sky")
    assert result.retrieval_strategy == "open_knowledge_fallback"


def test_smart_orchestrator_open_knowledge_overrides_context_only_prompt():
    runtime = FakeRuntime_A(default="A border collie.")
    orch = SmartOrchestrator(
        retriever=FakeRetriever_A([], default=[]), runtime=runtime,
        open_knowledge_fallback=True)
    result = orch.answer("smartest dog breed?")
    assert result.retrieval_strategy == "open_knowledge_fallback"
    prompt = runtime.calls[0]["system_prompt"]
    # Without an explicit prompt the Runtime default applies, which tells the
    # model to answer ONLY from the (empty) context.
    assert prompt
    assert "ONLY" not in prompt
    assert "general knowledge" in prompt.lower()


def test_smart_orchestrator_failed_reflection_is_not_routed_as_success():
    reflection = MagicMock()
    reflection.full_reflection.side_effect = RuntimeError("judge timed out")
    router = MagicMock()
    orch = SmartOrchestrator(
        retriever=FakeRetriever_A([[_chunk_A("a")]]),
        runtime=FakeRuntime_A(default="def solve():\n    return 42\n"),
        reflection=reflection, feedback_router=router)
    result = orch.answer("how to solve")
    assert "def solve" in result.answer
    # Unmeasured confidence defaults to 1.0; it must not be fed back as a
    # perfect-score outcome when the measurement itself failed.
    router.route.assert_not_called()


# ---------------------------------------------------------------------------
# core/self_learning_pipeline.py
# ---------------------------------------------------------------------------

def _pipeline_A(**overrides):
    chunks = [
        {"id": "c1", "content": "def foo(): return 42",
         "source_path": "src/foo.py", "score": 0.9},
    ]
    kwargs = {
        "retriever": FakeRetriever_A([], default=chunks),
        "runtime": FakeRuntime_A(default="The answer is 42."),
    }
    kwargs.update(overrides)
    return SelfLearningPipeline(**kwargs)


@pytest.mark.parametrize("selected", ["cascade", "best_of_n", "reflective",
                                      "corrective"])
def test_self_learning_pipeline_credits_the_strategy_that_ran(selected):
    from core.outcome_verification import OutcomeEvidence
    meta = MagicMock()
    sig = MagicMock()
    sig.query_type = "explain"
    meta.select_strategy.return_value = (selected, sig)
    # No cascade/best_of_n/star/corrective module is wired, so the standard
    # path runs; the bandit must not learn that as an outcome of `selected`.
    p = _pipeline_A(meta_controller=meta, outcome_verifier=lambda *_: OutcomeEvidence("passed", "protected-fixture", True))
    result = p.answer("What does foo return?")
    assert result.answer == "The answer is 42."
    meta.report_outcome.assert_called_once()
    assert meta.report_outcome.call_args[0][1] == "standard"


def test_self_learning_pipeline_credits_selected_strategy_when_it_ran():
    from core.outcome_verification import OutcomeEvidence
    meta = MagicMock()
    sig = MagicMock()
    sig.query_type = "reasoning"
    meta.select_strategy.return_value = ("best_of_n", sig)
    bon = MagicMock()
    bon.generate.return_value = MagicMock(answer="Best candidate")
    p = _pipeline_A(meta_controller=meta, best_of_n=bon,
                    outcome_verifier=lambda *_: OutcomeEvidence("passed", "protected-fixture", True))
    p.answer("hard question")
    assert meta.report_outcome.call_args[0][1] == "best_of_n"


def test_self_learning_pipeline_failed_reflection_is_not_learned_as_success():
    reflection = MagicMock()
    reflection.full_reflection.side_effect = RuntimeError("judge timed out")
    experience = MagicMock()
    experience.retrieve.return_value = []
    experience.format_as_examples.return_value = ""
    stigmergy = MagicMock()
    stigmergy.boost_scores.return_value = [("c1", 0.9)]
    meta = MagicMock()
    sig = MagicMock()
    sig.query_type = "explain"
    meta.select_strategy.return_value = ("standard", sig)

    p = _pipeline_A(reflection=reflection, experience=experience,
                    stigmergy=stigmergy, meta_controller=meta)
    result = p.answer("What does foo return?")

    assert result.answer == "The answer is 42."
    # Confidence was never measured (it is still the 1.0 default), so nothing
    # may be stored, reinforced or rewarded on the strength of it.
    experience.store.assert_not_called()
    stigmergy.deposit.assert_not_called()
    meta.report_outcome.assert_not_called()


# ---------------------------------------------------------------------------
# core/active_learner.py
# ---------------------------------------------------------------------------

def test_active_learner_entropy_is_normalised_by_sample_count():
    # Four of five samples agree: that is low uncertainty.  Normalising by
    # log2(number of distinct answers) reported 0.72.
    value = ActiveLearner._shannon_entropy(["a", "a", "a", "a", "b"])
    assert value == pytest.approx(0.311, abs=0.005)
    assert ActiveLearner._shannon_entropy(["a", "b", "c"]) == pytest.approx(1.0)


def test_active_learner_failed_generations_are_not_certainty(tmp_path):
    def broken(query, temperature):
        raise ConnectionError("backend down")

    al = ActiveLearner(generate_fn=broken,
                       db_path=str(tmp_path / "al" / "learner.db"), n_samples=5)
    cand = al.score_queries(["q1"])[0]
    # Five failures used to look like five identical answers (entropy 0.0).
    assert cand.uncertainty == 0.5
    assert len(cand.answers) == 5


def test_active_learner_failed_committee_is_not_agreement(tmp_path):
    def broken(query):
        raise ConnectionError("backend down")

    al = ActiveLearner(generate_fn=lambda q, t: "x",
                       db_path=str(tmp_path / "al" / "learner.db"), n_samples=2)
    al.register_strategy(broken)
    al.register_strategy(broken)
    cand = al.score_queries(["q1"])[0]
    assert cand.disagreement == 0.5


# ---------------------------------------------------------------------------
# core/star_reasoner.py
# ---------------------------------------------------------------------------

def _star_A(tmp_path, runtime, **kwargs):
    return STaRReasoner(runtime=runtime,
                        db_path=str(tmp_path / "star" / "reasoner.db"), **kwargs)


def test_star_reasoner_ground_truth_stays_paired_after_shuffle(tmp_path):
    queries = [f"question {i}" for i in range(6)]
    truths = [f"ground truth number {i}" for i in range(6)]
    rationale = "Step 1: read the code. Step 2: follow the call chain to the end."
    rt = FakeRuntime_A(default=rationale)
    # Every first attempt is judged wrong, so each query is rationalised
    # against the ground truth it was paired with.
    r = _star_A(tmp_path, rt, verify_fn=lambda q, a: 0.0)
    result = r.run_iteration(queries, lambda q: [], ground_truth=truths)
    assert result.queries_attempted == 6
    assert result.rationalized == 6

    with sqlite3.connect(str(tmp_path / "star" / "reasoner.db")) as conn:
        rows = conn.execute("SELECT query, answer FROM traces").fetchall()
    assert len(rows) == 6
    expected = dict(zip(queries, truths))
    assert {q: a for q, a in rows} == expected


def test_star_reasoner_answer_is_text_after_last_marker(tmp_path):
    raw = ("The instructions say to end with ANSWER: <your answer>.\n"
           "Step 1: add the numbers.\n"
           "ANSWER: 42")
    r = _star_A(tmp_path, FakeRuntime_A(default=raw))
    reasoning, answer = r.answer_with_reasoning("what is 40 + 2", [])
    assert answer == "42"
    assert "Step 1" in reasoning


def test_star_reasoner_empty_answer_is_not_a_ground_truth_match(tmp_path):
    # "" is a substring of every ground truth; it used to score 0.8.
    r = _star_A(tmp_path, FakeRuntime_A(default="0"))
    assert r._verify("q", "", "the ground truth") < 0.6
    assert r._verify("q", "   ", "the ground truth") < 0.6
    # Real containment in either direction still counts.
    assert r._verify("q", "pathlib", "use pathlib for paths") == 0.8


def test_star_reasoner_verify_ignores_reasoning_digits(tmp_path):
    r = _star_A(tmp_path, FakeRuntime_A(default="<think>I see 2 issues</think>\n9"))
    assert r._verify("q", "some answer", None) == 0.9


# ---------------------------------------------------------------------------
# core/stigmergy.py
# ---------------------------------------------------------------------------

def test_stigmergy_deposit_applies_decay_accrued_since_last_update(tmp_path):
    db = tmp_path / "stig" / "pheromones.db"
    sb = StigmergicBooster(db_path=str(db))
    for _ in range(5):
        sb.deposit(["touched", "idle"], "lookup", success=True)

    # 100 hours pass.
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE pheromones SET last_updated = last_updated - 360000")
        conn.commit()

    sb.deposit(["touched"], "lookup", success=True)
    strengths = sb._get_pheromones(["touched", "idle"], "lookup")
    # 5.0 decays to ~0.03 over 100h at 5%/h; one new deposit adds 1.0.  The
    # deposit used to restamp the row and keep the full 5.0 (-> 6.0).
    assert strengths["idle"] == pytest.approx(5.0 * 0.95 ** 100, abs=0.01)
    assert strengths["touched"] == pytest.approx(1.0 + 5.0 * 0.95 ** 100, abs=0.01)


def test_stigmergy_repeated_deposits_still_accumulate(tmp_path):
    sb = StigmergicBooster(db_path=str(tmp_path / "stig" / "p.db"))
    for _ in range(3):
        sb.deposit(["c"], "lookup", success=True)
    assert sb._get_pheromones(["c"], "lookup")["c"] == pytest.approx(3.0, abs=0.01)


# ---------------------------------------------------------------------------
# core/best_of_n.py
# ---------------------------------------------------------------------------

def test_best_of_n_check_syntax_reads_py_fence():
    assert _bon_check_syntax_A("Here you go:\n```py\ndef f():\n    return 1\n```\nDone.") is True
    assert _bon_check_syntax_A("```py\ndef f(:\n    return 1\n```") is False


def test_best_of_n_check_syntax_ignores_non_python_fences():
    answer = (
        "Install it first:\n"
        "```bash\npip install requests\n```\n"
        "Then call it like this, which works on every platform:\n"
        "```python\nimport requests\n\nprint(requests.__name__)\n```\n"
    )
    # The prose between the two blocks used to be parsed as Python.
    assert _bon_check_syntax_A(answer) is True
    assert _bon_check_syntax_A("```bash\nls -la | grep x\n```") is True


def test_best_of_n_score_imports_counts_real_import_statements_only():
    # "from os import path" is one import of `os`, not also one of `path`.
    assert _bon_score_imports_A("from os import path\n") == 1.0
    # Prose is not an import statement.
    assert _bon_score_imports_A("We read it from the cache and return it.") == 1.0
    # Installed third-party / other stdlib modules resolve.
    assert _bon_score_imports_A("import pytest\nimport asyncio\n") == 1.0
    # Unknown modules still count against the candidate.
    assert _bon_score_imports_A("import os\nimport nonexistent_pkg_qa\n") == 0.5


# ---------------------------------------------------------------------------
# core/speculative_coder.py
# ---------------------------------------------------------------------------

def test_speculative_coder_check_syntax_strips_reasoning_and_reads_py_fence():
    ok, issues = _spec_check_syntax_A("<think>plan the function</think>\ndef f():\n    return 1\n")
    assert ok and issues == []
    ok, issues = _spec_check_syntax_A("Sure:\n```py\ndef f():\n    return 1\n```")
    assert ok and issues == []
    ok, issues = _spec_check_syntax_A(
        "```bash\npip install x\n```\nThen run this one:\n```python\nx = 1\n```")
    assert ok and issues == []
    ok, issues = _spec_check_syntax_A("```python\ndef f(:\n    pass\n```")
    assert not ok and len(issues) == 1


def test_speculative_coder_check_imports_flags_only_unresolvable_modules():
    code = ("from os import path\n"
            "import threading\n"
            "import asyncio\n"
            "import pytest\n"
            "from core.reflection import ReflectionEngine\n")
    assert _spec_check_imports_A(code) == []
    assert _spec_check_imports_A("We read it from the cache and return it.") == []
    assert _spec_check_imports_A("import obscurelib_qa\n") == [
        "Unresolved import: obscurelib_qa"]


# ---------------------------------------------------------------------------
# core/quality_diversity.py
# ---------------------------------------------------------------------------

def test_quality_diversity_nearest_niche_prefers_fitter_on_equal_distance(tmp_path):
    archive = QualityDiversityArchive(db_path=str(tmp_path / "qd" / "archive.db"))
    low = {"complexity": 0.5, "confidence": 0.0}
    high = {"complexity": 0.5, "confidence": 1.0}
    archive.add(QDSolution(config={"tag": "failed"}, fitness=0.0, behavior=low))
    archive.add(QDSolution(config={"tag": "worked"}, fitness=1.0, behavior=high))
    # Exactly halfway between the two occupied niches.
    hit = archive.lookup({"complexity": 0.5, "confidence": 0.5})
    assert hit is not None
    assert hit["config"] == {"tag": "worked"}
    assert hit["fitness"] == 1.0


# ===========================================================================
# Section B
# ===========================================================================

"""Regression tests for defects found in the QA review of the evolution
modules (strategy evolver, tournaments, self-play, prompt evolution,
surrogate, flywheel, meta-learner, burst pipeline).

No model, no GPU, no network: every LLM is a tiny fake with a generate()
method, and every file or database lives under tmp_path.
"""

import random
import sqlite3

import pytest

from core.adversarial_self_play import AdversarialSelfPlay
from core.burst_pipeline import (
    BurstConfig,
    BurstOrchestrator,
    BurstStatus,
    CloudProvider,
)
from core.evolution_runner import EvolutionDecision
from core.improvement_flywheel import ImprovementFlywheel
from core.prompt_evolver import PromptCandidate, PromptEvolver
from core.recursive_meta_learner import RecursiveMetaLearner, StrategyTracker
from core.strategy_evolver import StrategyEvolver
from core.surrogate_scorer import SurrogateEvalStore
from core.tournament_runner import TournamentRunner


class FakeRuntime_B:
    """Stands in for core.runtime.Runtime: reply is computed by a callable."""

    def __init__(self, reply_fn):
        self._reply_fn = reply_fn
        self.calls = []

    def generate(self, question, context_chunks, system_prompt=None,
                 temperature=None, max_tokens=None):
        self.calls.append({"question": question, "system_prompt": system_prompt,
                           "max_tokens": max_tokens})
        return self._reply_fn(question, system_prompt)


CHUNKS_B = [{"content": "def foo():\n    return 42\n", "source_path": "src/foo.py"}]


# ---------------------------------------------------------------------------
# strategy_evolver
# ---------------------------------------------------------------------------

def _strategy_ids_B(db_path, query_type):
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT strategy_id FROM strategies WHERE query_type = ? "
            "ORDER BY strategy_id", (query_type,)).fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def test_strategy_evolver_select_uses_recorded_scores(tmp_path):
    """record_outcome() must change what select_strategy() picks."""
    db = tmp_path / "strategies.db"
    evolver = StrategyEvolver(db_path=str(db))
    query = "implement a function that parses the config"   # type "code"
    ids = _strategy_ids_B(db, "code")
    assert len(ids) == 4
    good, losers = ids[0], ids[1:]
    for i in range(5):
        evolver.record_outcome(good, f"{query} variant {i}", 1.0)
        for loser in losers:
            evolver.record_outcome(loser, f"{query} variant {i}", 0.0)

    random.seed(1234)
    picks = [evolver.select_strategy(query) for _ in range(200)]
    good_picks = [p for p in picks if p.strategy_id == good]

    # The winner is in 3 of every 4 size-3 tournaments and wins each of them.
    assert len(good_picks) > 120
    # The returned object carries the live stats, not the insert-time zeros.
    assert good_picks[0].avg_score == pytest.approx(1.0)
    assert good_picks[0].use_count == 5


def test_strategy_evolver_evolve_culls_tried_losers_and_stays_bounded(tmp_path):
    db = tmp_path / "strategies.db"
    evolver = StrategyEvolver(db_path=str(db))
    query = "implement a function that parses the config"   # type "code"
    ids = _strategy_ids_B(db, "code")
    worst = ids[0]
    for i in range(4):
        evolver.record_outcome(worst, f"{query} v{i}", 0.0)
        for other in ids[1:]:
            evolver.record_outcome(other, f"{query} v{i}", 0.9)

    untried_before = set(_strategy_ids_B(db, "debug"))
    evolver.evolve()

    # "Kill bottom 25%": the tried loser is gone ...
    assert worst not in _strategy_ids_B(db, "code")
    # ... but a pool nobody has scored yet loses nothing.
    assert untried_before <= set(_strategy_ids_B(db, "debug"))

    for _ in range(10):
        evolver.evolve()
    for qtype in ("code", "concept", "debug", "system", "general"):
        assert len(_strategy_ids_B(db, qtype)) <= StrategyEvolver.POOL_SIZE + 2


# ---------------------------------------------------------------------------
# tournament_runner
# ---------------------------------------------------------------------------

def test_tournament_runner_regression_rejected_clones_cannot_win(tmp_path):
    runner = TournamentRunner(ledger_dir=tmp_path / "evo", repo_root=tmp_path)
    try:
        result = runner.run_tournament(
            num_clones=4,
            baseline_config={"top_k": 5},
            baseline_score=50.0,
            eval_fn=lambda cfg: 60.0,                 # beats the baseline ...
            mutate_fn=lambda cfg: dict(cfg),
            regression_fn=lambda base, cand: False,   # ... but regresses
            min_improvement=0.5,
        )
    finally:
        runner.close()

    assert [cr.cycle.decision for cr in result.clone_results] == \
        [EvolutionDecision.REJECTED] * 4
    assert result.decision == EvolutionDecision.REJECTED
    assert "regression" in result.reason.lower()
    assert result.rounds == []


def test_tournament_runner_error_clone_ids_do_not_collide(tmp_path, monkeypatch):
    """A crashed clone's row must not be overwritten by the next tournament."""
    class CrashingRunner_B:
        def __init__(self, *args, **kwargs):
            pass

        def run_cycle(self, **kwargs):
            raise RuntimeError("clone crashed")

    monkeypatch.setattr("core.tournament_runner.EvolutionRunner", CrashingRunner_B)
    runner = TournamentRunner(ledger_dir=tmp_path / "evo", repo_root=tmp_path)
    try:
        results = [
            runner.run_tournament(
                num_clones=2, baseline_config={}, baseline_score=1.0,
                eval_fn=lambda cfg: 1.0, mutate_fn=lambda cfg: cfg,
            )
            for _ in range(2)
        ]
        first_rows = runner.get_clone_results(results[0].tournament_id)
    finally:
        runner.close()

    assert results[0].decision == EvolutionDecision.ERROR
    assert len(first_rows) == 2


# ---------------------------------------------------------------------------
# adversarial_self_play
# ---------------------------------------------------------------------------

def _self_play_B(tmp_path, runtime, answer="foo returns 42"):
    return AdversarialSelfPlay(
        runtime=runtime, answer_fn=lambda q: answer,
        db_path=str(tmp_path / "games.db"),
    )


def test_adversarial_self_play_unparseable_judge_is_not_correct(tmp_path):
    """A judge reply with no score (empty after a cut-off think block) must
    not be counted as a correct answer."""
    def reply(question, system_prompt):
        if system_prompt == "You are an answer evaluator.":
            return ""
        return "Q: What does foo return?\nA: 42"

    asp = _self_play_B(tmp_path, FakeRuntime_B(reply), answer="it returns None")
    asp._gen_trick_challenge = lambda chunk, difficulty: None
    asp._gen_ambiguity_challenge = lambda chunk, difficulty: None

    result = asp.play_session(CHUNKS_B, rounds_per_game=1)

    assert result.correct == 0
    assert result.total_challenges == 0
    assert result.failed_rounds == 1


def test_adversarial_self_play_hardness_needs_an_expected_answer(tmp_path):
    """No 'A:' line means there is nothing to judge against; such a
    challenge used to be generated and then scored as answered correctly."""
    asp = _self_play_B(
        tmp_path, FakeRuntime_B(lambda q, s: "Q: What does foo return?"))
    assert asp._gen_hardness_challenge(CHUNKS_B[0], 0.5) is None


def test_adversarial_self_play_generators_ignore_reasoning_block(tmp_path):
    raw = ("<think>I must write Q: and then A: lines. Q: must be hard.</think>\n"
           "Q: What does foo return?\nA: 42")
    asp = _self_play_B(tmp_path, FakeRuntime_B(lambda q, s: raw))

    challenge = asp._gen_hardness_challenge(CHUNKS_B[0], 0.5)

    assert challenge is not None
    assert challenge.question == "What does foo return?"
    assert challenge.expected_behavior == "42"


def test_adversarial_self_play_hardest_failures_keep_the_question(tmp_path):
    raw = "Q: What does baz_method do?\nTRAP: baz_method does not exist"
    asp = _self_play_B(
        tmp_path, FakeRuntime_B(lambda q, s: raw),
        answer="baz_method sorts the list and returns it.",   # fell for it
    )
    asp._gen_hardness_challenge = lambda chunk, difficulty: None
    asp._gen_ambiguity_challenge = lambda chunk, difficulty: None

    result = asp.play_session(CHUNKS_B, rounds_per_game=1)

    assert result.total_challenges == 1 and result.correct == 0
    failure = result.hardest_failures[0]
    assert failure["question"] == "What does baz_method do?"
    assert failure["expected_behavior"].startswith("REFUSE")
    assert failure["game"] == "trick"
    # the keys that were already there stay
    assert failure["failure_mode"] == "missed_refusal"
    assert failure["answer_snippet"].startswith("baz_method sorts")


# ---------------------------------------------------------------------------
# surrogate_scorer
# ---------------------------------------------------------------------------

def test_surrogate_scorer_store_refits_from_persisted_history(tmp_path):
    db = tmp_path / "surrogate.db"
    first = SurrogateEvalStore(db_path=db, refit_interval=100, min_samples=3)
    for i in range(8):
        first.record({"val": float(i)}, 0.1 * i)
    assert not first.model.is_fitted          # never reached refit_interval
    first.close()

    second = SurrogateEvalStore(db_path=db, refit_interval=100, min_samples=3)
    try:
        assert second.model.is_fitted
        assert second.predict({"val": 7.0}) > second.predict({"val": 0.0})
    finally:
        second.close()


# ---------------------------------------------------------------------------
# improvement_flywheel
# ---------------------------------------------------------------------------

def _flywheel_B(tmp_path, diagnosis, reeval):
    fw = ImprovementFlywheel(
        eval_set_path=str(tmp_path / "eval.json"),
        index_dir=str(tmp_path / "idx"),
        log_dir=str(tmp_path / "flywheel"),
    )
    fw._diagnose = lambda rev_dir: diagnosis
    fw._structural_analysis = lambda diag, rev_dir: {}
    fw._evolve_strategies = lambda diag, rev_dir: {}
    fw._study_weak_areas = lambda diag, rev_dir: {"queries_studied": 0}
    fw._reevaluate = lambda rev_dir: reeval
    return fw


def test_improvement_flywheel_delta_compares_the_same_metric(tmp_path):
    """Every question scores 0.6 before and after: nothing changed."""
    fw = _flywheel_B(
        tmp_path,
        diagnosis={"success_rate": 1.0, "overall_score": 0.6,
                   "weak_categories": {}, "hypothesis": []},
        reeval={"overall_score": 0.6},
    )
    report = fw.revolve()
    assert report["delta"] == pytest.approx(0.0)
    assert report["baseline_score"] == pytest.approx(0.6)


def test_improvement_flywheel_no_delta_without_a_baseline(tmp_path):
    """A failed diagnosis has no score; the whole re-eval score must not be
    reported as improvement."""
    fw = _flywheel_B(
        tmp_path,
        diagnosis={"success_rate": 0, "weak_categories": {}, "hypothesis": []},
        reeval={"overall_score": 0.6},
    )
    assert fw.revolve()["delta"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# prompt_evolver
# ---------------------------------------------------------------------------

GOOD_PROMPT_B = "You are a precise code assistant. Always cite the source file."


def _prompt_evolver_B(tmp_path, runtime):
    return PromptEvolver(
        runtime=runtime, eval_fn=lambda prompt, query: 0.5,
        db_path=str(tmp_path / "lineage.db"), population_size=2, seed=1,
    )


def _candidate_B(text):
    return PromptCandidate(prompt_id=text[:8], text=text, generation=0)


def test_prompt_evolver_mutation_keeps_only_the_proposed_prompt(tmp_path):
    raw = ("<think>The user wants a rephrase. Let me think.</think>\n"
           "```\n" + GOOD_PROMPT_B + "\n```")
    pe = _prompt_evolver_B(tmp_path, FakeRuntime_B(lambda q, s: raw))
    parent = _candidate_B("You are a code assistant. Answer from context.")

    child = pe._mutate(parent, "rephrase", 1, [])
    crossed = pe._crossover(parent, parent, 1)

    assert child is not None and child.text == GOOD_PROMPT_B
    assert crossed is not None and crossed.text == GOOD_PROMPT_B


def _duel_runtime_B(champion, challenger, verdict_for):
    """Judge whose verdict is computed from where the challenger's answer
    was placed (A or B)."""
    def reply(question, system_prompt):
        if system_prompt == champion.text:
            return "CHAMPION ANSWER"
        if system_prompt == challenger.text:
            return "CHALLENGER ANSWER"
        a_part = question.split("Response A:")[1].split("Response B:")[0]
        challenger_letter = "A" if "CHALLENGER ANSWER" in a_part else "B"
        return verdict_for(challenger_letter)
    return FakeRuntime_B(reply)


def test_prompt_evolver_duel_majority_is_of_rounds_played(tmp_path):
    """One query, n_rounds=3, judge always prefers the challenger."""
    champion = _candidate_B("champion prompt text, long enough")
    challenger = _candidate_B("challenger prompt text, long enough")
    pe = _prompt_evolver_B(
        tmp_path, _duel_runtime_B(champion, challenger, lambda letter: letter))
    assert pe.duel(champion, challenger, ["only one query"], n_rounds=3) is True


def test_prompt_evolver_duel_reads_the_verdict_letter_not_the_first_char(tmp_path):
    """'Answer: B' names B.  With the challenger shown as A it used to count
    as a challenger win because the reply starts with the letter A."""
    champion = _candidate_B("champion prompt text, long enough")
    challenger = _candidate_B("challenger prompt text, long enough")
    champion_letter = {"A": "B", "B": "A"}
    pe = _prompt_evolver_B(tmp_path, _duel_runtime_B(
        champion, challenger,
        lambda letter: "Answer: " + champion_letter[letter]))

    class AlwaysSwap_B:
        def random(self):
            return 0.9          # challenger is always shown as Response A

    pe.rng = AlwaysSwap_B()
    assert pe.duel(champion, challenger, ["q1", "q2", "q3"], n_rounds=3) is False


def test_prompt_evolver_duel_verdict_ignores_the_article_a(tmp_path):
    """'B is a better answer' is a vote for B, not an A/B tie; a bare
    lowercase letter still counts."""
    from core.prompt_evolver import _duel_verdict

    assert _duel_verdict("B is a better answer") == "B"
    assert _duel_verdict("A") == "A"
    assert _duel_verdict("b") == "B"
    assert _duel_verdict("<think>A or B? a hard call</think>B") == "B"
    assert _duel_verdict("Both A and B are fine") == ""
    assert _duel_verdict("") == ""


# ---------------------------------------------------------------------------
# recursive_meta_learner
# ---------------------------------------------------------------------------

def test_recursive_meta_learner_history_survives_restart(tmp_path):
    db_dir = tmp_path / "meta"
    first = RecursiveMetaLearner(db_dir=db_dir)
    first.snapshot_week(1, total=10, accepted=2)
    first.snapshot_week(2, total=10, accepted=7)
    first.optimize()
    first.close()

    second = RecursiveMetaLearner(db_dir=db_dir)
    try:
        trend = second.trend()
        assert trend["weeks"] == 2
        assert trend["improving"] is True
        assert [s["week"] for s in trend["snapshots"]] == [1, 2]
        assert second.stats()["optimization_cycles"] == 1
    finally:
        second.close()


def test_recursive_meta_learner_avg_improvement_is_over_accepted(tmp_path):
    tracker = StrategyTracker(tmp_path / "strategies.db")
    try:
        tracker.register_strategy("s1", "mutate-top-k")
        tracker.record_outcome("s1", "accepted", 2.0)
        tracker.record_outcome("s1", "rejected")
        tracker.record_outcome("s1", "accepted", 8.0)
        record = tracker.get_strategies()[0]
    finally:
        tracker.close()
    assert record.avg_improvement == pytest.approx(5.0)   # (2 + 8) / 2


# ---------------------------------------------------------------------------
# burst_pipeline
# ---------------------------------------------------------------------------

class TrackingProvider_B(CloudProvider):
    def __init__(self, fail_on_provision=None, fail_deploy=False,
                 hourly_cost=0.0):
        super().__init__("fake")
        self.provisioned = []
        self.torn_down = []
        self._fail_on_provision = fail_on_provision
        self._fail_deploy = fail_deploy
        self._hourly_cost = hourly_cost

    def provision(self, spec):
        if self._fail_on_provision == len(self.provisioned) + 1:
            raise RuntimeError("quota exceeded")
        spec = super().provision(spec)
        spec.hourly_cost = self._hourly_cost
        self.provisioned.append(spec.instance_id)
        return spec

    def deploy(self, instance, payload):
        return not self._fail_deploy

    def teardown(self, instance):
        self.torn_down.append(instance.instance_id)
        return super().teardown(instance)


def _run_burst_B(tmp_path, provider, max_instances):
    orch = BurstOrchestrator(provider=provider, ledger_path=tmp_path / "burst.db")
    try:
        return orch.run_burst(
            BurstConfig(num_clones=4, max_instances=max_instances),
            {"top_k": 5}, 70.0,
        )
    finally:
        orch.close()


def test_burst_pipeline_cost_is_not_negative(tmp_path):
    provider = TrackingProvider_B(hourly_cost=1.10)
    result = _run_burst_B(tmp_path, provider, max_instances=2)
    assert result.status == BurstStatus.COMPLETED
    # two instances for a fraction of a second
    assert 0.0 <= result.total_cost_usd < 0.01


def test_burst_pipeline_releases_instances_when_provisioning_fails(tmp_path):
    provider = TrackingProvider_B(fail_on_provision=3)
    result = _run_burst_B(tmp_path, provider, max_instances=4)
    assert result.status == BurstStatus.FAILED
    assert len(provider.provisioned) == 2
    assert provider.torn_down == provider.provisioned
    assert result.instances_used == 2


def test_burst_pipeline_releases_instances_when_deploy_fails(tmp_path):
    provider = TrackingProvider_B(fail_deploy=True)
    result = _run_burst_B(tmp_path, provider, max_instances=2)
    assert result.status == BurstStatus.FAILED
    assert len(provider.provisioned) == 2
    assert provider.torn_down == provider.provisioned


# ===========================================================================
# Section C
# ===========================================================================

"""QA regression tests, part C: research modules.

rapid_digest, synthesis_matrix, devils_advocate, prisma_tracker,
research_sprint, adaptive_research(+components), research_sources.

No model, no network: every LLM is a scripted fake, every file is in tmp_path.
"""

import json
import logging
import sqlite3
import time
from types import SimpleNamespace

import pytest

from core.adaptive_research import AdaptiveResearchEngine
from core.adaptive_research_components import CrossSynthesizer, QueryEvolver
from core.devils_advocate import DevilsAdvocate
from core.prisma_tracker import PrismaTracker
from core.rapid_digest import RapidDigester
from core.research_sources import ParsedPaper, ResearchStore, novelty_score
from core.research_sprint import ResearchSprinter, SprintConfig
from core.synthesis_matrix import SynthesisMatrix


class FakeRuntime_C:
    """Scripted stand-in for Runtime: pops one canned reply per call."""

    def __init__(self, responses=None, default=""):
        self.responses = list(responses or [])
        self.default = default
        self.calls = []

    def generate(self, question, context_chunks, system_prompt=None,
                 temperature=None, max_tokens=None):
        self.calls.append(question)
        if self.responses:
            reply = self.responses.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return self.default


def _count_rows_C(db_path, sql):
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(sql).fetchone()[0]
    finally:
        conn.close()


def _papers_C(n, prefix="paper"):
    return [
        {
            "title": f"{prefix} {i} retrieval augmented generation study",
            "abstract": f"Abstract {i} about retrieval and code generation.",
            "year": 2025,
            "citation_count": 10 + i,
            "source": "arxiv_cs_ir",
        }
        for i in range(n)
    ]


def _sprinter_C(tmp_path, **cfg):
    config = SprintConfig(
        focus_topics=["retrieval augmented generation"],
        output_dir=str(tmp_path / "sprints"),
        satellite_cutoff=0.0,
        drone_cutoff=0.0,
        generate_prototypes=False,
        **cfg,
    )
    # runtime=None: triage, scoring and synthesis use their heuristic paths.
    return ResearchSprinter(runtime=None, config=config)


# ---------------------------------------------------------------------------
# rapid_digest
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "**CATEGORY:** breakthrough\n**RELEVANCE:** 0.8\n**SUMMARY:** Good paper.",
    "CATEGORY: breakthrough.\nRELEVANCE: 0.8 (highly relevant)\nSUMMARY: Good paper.",
    "CATEGORY: Breakthrough\nRELEVANCE: 0.8/1.0\nSUMMARY: Good paper.",
    "- CATEGORY: breakthrough\n- RELEVANCE: 0.8\n- SUMMARY: Good paper.",
    "Category: breakthrough\nRelevance: 8/10\nSummary: Good paper.",
])
def test_rapid_digest_parse_triage_tolerates_markup(raw):
    category, relevance, summary = RapidDigester._parse_triage(raw)
    assert category == "breakthrough"
    assert relevance == pytest.approx(0.8)
    assert summary == "Good paper."


def test_rapid_digest_parse_triage_clamps_relevance():
    _, relevance, _ = RapidDigester._parse_triage(
        "CATEGORY: incremental\nRELEVANCE: 8\nSUMMARY: x")
    assert 0.0 <= relevance <= 1.0


def test_rapid_digest_parse_triage_ignores_unfinished_reasoning():
    # Generation cut off while still thinking: nothing here is an answer.
    raw = "<think>\nMaybe:\nCATEGORY: breakthrough\nRELEVANCE: 0.9\n"
    category, relevance, _ = RapidDigester._parse_triage(raw)
    assert (category, relevance) == ("skip", 0.0)


def test_rapid_digest_parse_extraction_markdown_headers_and_bullets():
    raw = (
        "<think>CLAIMS:\n- scratch claim</think>\n"
        "**CLAIMS:**\n1. First claim\n* Second claim\n"
        "**METHOD:** Graph retrieval.\n"
        "**RESULTS:** +20% on X\n"
        "**LIMITS:**\n2) English only\n"
        "CODE: no\n"
    )
    result = RapidDigester._parse_extraction(raw)
    assert result["claims"] == ["First claim", "Second claim"]
    assert result["method"] == "Graph retrieval."
    assert result["results"] == "+20% on X"
    assert result["limits"] == ["English only"]


def test_rapid_digest_parse_synthesis_markdown_headers_and_bullets():
    raw = (
        "**IDEAS:**\n1. Idea one\n* Idea two\n"
        "**SKETCH:** x = 1\n"
        "**CONNECTS:** HippoRAG, GraphRAG\n"
    )
    result = RapidDigester._parse_synthesis(raw)
    assert result["ideas"] == ["Idea one", "Idea two"]
    assert "x = 1" in result["sketch"]
    assert result["connects"] == ["HippoRAG", "GraphRAG"]


def test_rapid_digest_markdown_reply_is_digested_and_persisted(tmp_path):
    db = tmp_path / "digest.db"
    runtime = FakeRuntime_C([
        "**CATEGORY:** breakthrough\n**RELEVANCE:** 0.9\n**SUMMARY:** Great.",
        "**CLAIMS:**\n1. Claim A\n2. Claim B\n**METHOD:** Do X.\n"
        "**RESULTS:** r\n**LIMITS:**\n- l\nCODE: no",
        "**IDEAS:**\n1. Use it\nSKETCH: pass\nCONNECTS: a",
    ])
    digester = RapidDigester(runtime=runtime, db_path=str(db))
    digest = digester.digest("Title", "Abstract text", generate_prototype=False)
    assert digest.category == "breakthrough"
    assert digest.key_claims == ["Claim A", "Claim B"]
    assert digest.actionable_ideas == ["Use it"]
    assert _count_rows_C(db, "SELECT COUNT(*) FROM digests") == 1


def test_rapid_digest_prototype_uses_fenced_code_not_prose(tmp_path):
    raw = (
        "Here is the class Foo you asked for:\n"
        "```python\n"
        "class RealThing:\n"
        "    def run(self):\n"
        "        return 1\n"
        "```\n"
        "Hope this helps.\n"
    )
    digester = RapidDigester(runtime=FakeRuntime_C([raw]),
                             db_path=str(tmp_path / "d.db"))
    stub = digester.generate_prototype("T", "a method", "a sketch")
    assert stub.class_name == "RealThing"
    assert "```" not in stub.code
    assert "Hope this helps" not in stub.code
    compile(stub.code, "<prototype>", "exec")  # must be valid Python


# ---------------------------------------------------------------------------
# synthesis_matrix
# ---------------------------------------------------------------------------

_ENTRY_C = ('{"source": "A", "theme": "retrieval", "sentiment": "supports", '
            '"position": "p", "strength": 0.9}')


@pytest.mark.parametrize("raw", [
    "Here is the JSON you asked for:\n[" + _ENTRY_C + "]\nDone.",
    "<think>I should output [1, 2] maybe</think>\n[" + _ENTRY_C + "]",
    '{"results": [' + _ENTRY_C + "]}",
    "```JSON\n[" + _ENTRY_C + "]\n```",
])
def test_synthesis_matrix_parse_classify_json_tolerates_wrappers(raw):
    entries = SynthesisMatrix._parse_classify_json(raw)
    assert len(entries) == 1
    assert entries[0]["theme"] == "retrieval"


def test_synthesis_matrix_unparseable_classification_uses_heuristic():
    papers = [
        {"title": "A", "abstract": "dense retrieval beats sparse retrieval"},
        {"title": "B", "abstract": "generation quality of large models"},
    ]
    runtime = FakeRuntime_C([
        "retrieval\ngeneration",                 # themes
        "Sorry, I cannot produce JSON for that.",  # classification
    ])
    report = SynthesisMatrix(runtime=runtime).build(papers, "rag")
    assert [row.theme for row in report.themes] == ["retrieval", "generation"]
    # Heuristic fallback gives every paper a cell; the bug left rows empty.
    assert all(len(row.cells) == len(papers) for row in report.themes)
    assert report.strong_agreements >= 1


def test_synthesis_matrix_theme_lines_cleaned():
    raw = (
        "<think>\nThe papers discuss retrieval.\n</think>\n"
        "1. **Retrieval quality**\n"
        "- 3D reconstruction\n"
        "* `Code generation`\n"
    )
    matrix = SynthesisMatrix(runtime=FakeRuntime_C([raw]))
    themes = matrix._extract_themes_llm([{"title": "A"}], "q", 8)
    assert themes == ["Retrieval quality", "3D reconstruction", "Code generation"]


def test_synthesis_matrix_entries_match_theme_ignoring_case_and_markup():
    entries = [{"source": "A", "theme": "**retrieval quality**.",
                "sentiment": "supports", "position": "p", "strength": 0.9}]
    rows = SynthesisMatrix._entries_to_rows(entries, ["Retrieval Quality"])
    assert rows[0].theme == "Retrieval Quality"
    assert len(rows[0].cells) == 1


# ---------------------------------------------------------------------------
# devils_advocate
# ---------------------------------------------------------------------------

def test_devils_advocate_counter_queries_drop_reasoning_and_numbering():
    raw = (
        "<think>\nThe user wants counter queries for the claim.\n</think>\n"
        '1. "RAG fails on long documents"\n'
        "- RAG hallucination evidence\n"
    )
    advocate = DevilsAdvocate(runtime=FakeRuntime_C([raw]))
    queries = advocate._generate_counter_queries("RAG helps", max_n=3)
    assert queries == ["RAG fails on long documents", "RAG hallucination evidence"]


def test_devils_advocate_empty_llm_reply_uses_heuristic_queries():
    advocate = DevilsAdvocate(runtime=FakeRuntime_C([""]))
    queries = advocate._generate_counter_queries("RAG helps", max_n=3)
    assert queries == DevilsAdvocate._counter_queries_heuristic("RAG helps", 3)
    assert queries


def test_devils_advocate_blind_spots_drop_reasoning():
    raw = "<think>\nWhich angles are missing?\n</think>\n- Cost analysis\n2. Latency\n"
    advocate = DevilsAdvocate(runtime=FakeRuntime_C([raw]))
    assert advocate._identify_blind_spots("RAG helps", []) == [
        "Cost analysis", "Latency"]


# ---------------------------------------------------------------------------
# prisma_tracker
# ---------------------------------------------------------------------------

def test_prisma_tracker_rows_reach_disk_before_close(tmp_path):
    db = tmp_path / "prisma.db"
    tracker = PrismaTracker(db_path=str(db))
    try:
        for i in range(1000):
            tracker.identify(f"paper {i}", "src", f"h{i}")
        # No report, no close: a crash here used to lose every row.
        on_disk = _count_rows_C(db, "SELECT COUNT(*) FROM prisma_log")
        assert on_disk >= 500
        assert tracker.flow_counts()["identified"] == 1000
    finally:
        tracker.close()


def test_prisma_tracker_context_manager_flushes_and_closes(tmp_path):
    db = tmp_path / "prisma.db"
    with PrismaTracker(db_path=str(db)) as tracker:
        tracker.identify("p", "src", "h1")
    assert _count_rows_C(db, "SELECT COUNT(*) FROM prisma_log") == 1
    with pytest.raises(RuntimeError):
        tracker.identify("q", "src", "h2")


def test_prisma_tracker_recreated_db_gets_schema(tmp_path):
    db = tmp_path / "prisma.db"
    first = PrismaTracker(db_path=str(db))
    first.identify("p", "src", "h1")
    first.close()
    for leftover in tmp_path.glob("prisma.db*"):
        leftover.unlink()

    second = PrismaTracker(db_path=str(db))
    try:
        second.identify("q", "src", "h2")
        assert second.flow_counts()["identified"] == 1
    finally:
        second.close()


def test_prisma_tracker_reporting_after_close_raises_runtime_error(tmp_path):
    tracker = PrismaTracker(db_path=str(tmp_path / "prisma.db"))
    tracker.identify("p", "src", "h1")
    tracker.close()
    with pytest.raises(RuntimeError):
        tracker.flow_counts()
    with pytest.raises(RuntimeError):
        tracker.exclusion_reasons("screened")
    with pytest.raises(RuntimeError):
        tracker.flow_diagram_text()
    with pytest.raises(RuntimeError):
        tracker.screen("unknown-hash", True, "r")


# ---------------------------------------------------------------------------
# research_sprint
# ---------------------------------------------------------------------------

def test_research_sprint_second_run_gets_its_own_prisma_tracker(tmp_path):
    sprinter = _sprinter_C(tmp_path, max_deep_dive=2)
    first = sprinter.run_sprint(papers=_papers_C(3, "first"))
    time.sleep(1.1)  # sprint ids are second-resolution timestamps
    second = sprinter.run_sprint(papers=_papers_C(4, "second"))

    assert first.prisma_flow["identified"] == 3
    assert second.prisma_flow["identified"] == 4
    assert first.sprint_id != second.sprint_id
    second_db = tmp_path / "sprints" / second.sprint_id / "prisma.db"
    assert _count_rows_C(
        second_db, "SELECT COUNT(*) FROM prisma_log WHERE stage='identified'") == 4


def test_research_sprint_prisma_rows_survive_midrun_failure(tmp_path):
    sprinter = _sprinter_C(tmp_path)

    def boom(papers, topics, prisma):
        raise RuntimeError("triage backend died")

    sprinter._screen = boom
    with pytest.raises(RuntimeError, match="triage backend died"):
        sprinter.run_sprint(papers=_papers_C(5))

    dbs = list((tmp_path / "sprints").glob("sprint_*/prisma.db"))
    assert len(dbs) == 1
    assert _count_rows_C(
        dbs[0], "SELECT COUNT(*) FROM prisma_log WHERE stage='identified'") == 5


def test_research_sprint_only_eligible_papers_are_digested(tmp_path):
    sprinter = _sprinter_C(tmp_path, max_deep_dive=5, max_papers_to_digest=5)
    papers = _papers_C(2, "weak") + _papers_C(1, "strong")
    sprinter._score_credibility = lambda scored, query: [
        SimpleNamespace(composite=0.9 if p["title"].startswith("strong") else 0.1)
        for p in scored
    ]
    result = sprinter.run_sprint(papers=papers)

    assert result.prisma_flow["eligible"] == 1
    assert result.prisma_flow["included"] == 1
    assert result.papers_digested == 1
    digests = json.loads(
        (tmp_path / "sprints" / result.sprint_id / "digests.json")
        .read_text(encoding="utf-8"))
    assert [d["title"] for d in digests] == [papers[2]["title"]]


def test_research_sprint_triage_rank_order_is_kept(tmp_path):
    from core.layered_triage import _content_hash

    sprinter = _sprinter_C(tmp_path)
    papers = _papers_C(12)
    # Scores deliberately not in input order.
    scores = [0.31, 0.92, 0.15, 0.77, 0.58, 0.99, 0.04, 0.66, 0.43, 0.85, 0.22, 0.71]
    triage_results = [
        SimpleNamespace(content_hash=_content_hash(p), deep_dive=True,
                        drone_score=s, title=p["title"])
        for p, s in zip(papers, scores)
    ]
    ordered = sprinter._triage_to_paper_list(triage_results, papers)
    expected = [p["title"] for _, p in
                sorted(zip(scores, papers), key=lambda sp: sp[0], reverse=True)]
    assert [p["title"] for p in ordered] == expected


def test_research_sprint_none_abstract_is_still_digested(tmp_path):
    config = SprintConfig(output_dir=str(tmp_path / "sprints"))
    runtime = FakeRuntime_C(default="CATEGORY: skip\nRELEVANCE: 0.0\nSUMMARY: n/a")
    sprinter = ResearchSprinter(runtime=runtime, config=config)
    sprint_dir = tmp_path / "sprints" / "manual"
    sprint_dir.mkdir(parents=True)
    digested = sprinter._digest_top(
        [{"title": "No abstract paper", "abstract": None}], sprint_dir, None)
    assert [d["title"] for d in digested] == ["No abstract paper"]


def test_research_sprint_devils_advocate_failure_does_not_kill_sprint(tmp_path):
    # DevilsAdvocate.challenge() propagates fetch_fn errors (pinned by
    # test_iter10_hardening); the sprint must survive that optional step.
    def bad_fetch(query):
        raise ConnectionError("search backend down")

    config = SprintConfig(output_dir=str(tmp_path / "sprints"),
                          devils_advocate=True)
    sprinter = ResearchSprinter(runtime=None, fetch_fn=bad_fetch, config=config)
    digested = [{"title": "T", "key_claims": ["RAG helps"]}]
    assert sprinter._verify(digested, [], config) == (0, -1.0)


def test_research_sprint_discover_tolerates_null_title(tmp_path):
    sprinter = _sprinter_C(tmp_path)
    sprinter.discover_fn = lambda topic: [
        {"title": None, "abstract": "untitled"},
        {"title": "Real paper", "abstract": "text"},
    ]
    # A null title used to raise inside the loop and drop the rest of the topic.
    assert [p["title"] for p in sprinter._discover(["topic"])] == ["Real paper"]


def test_research_sprint_missing_discover_fn_is_logged(tmp_path, caplog):
    sprinter = _sprinter_C(tmp_path)
    with caplog.at_level(logging.WARNING, logger="core.research_sprint"):
        assert sprinter._discover(["topic"]) == []
    assert any("discover_fn" in rec.getMessage() for rec in caplog.records)


# ---------------------------------------------------------------------------
# adaptive_research
# ---------------------------------------------------------------------------

def test_adaptive_research_none_fields_do_not_abort_session(tmp_path):
    def fetch(source, query):
        return [{"title": "A", "abstract": None},
                {"title": None, "abstract": "text"}]

    engine = AdaptiveResearchEngine(
        runtime=FakeRuntime_C(), fetch_fn=fetch,
        state_path=str(tmp_path / "state.json"))
    result = engine.research("rag", sources=["s1"], max_queries_per_source=1,
                             synthesize=False)
    assert result["total_papers_fetched"] == 2
    assert (tmp_path / "state.json").exists()  # learning was saved


def test_adaptive_research_seen_hash_cap_keeps_newest(tmp_path):
    state = tmp_path / "state.json"
    batch = [{"title": f"paper {i}", "abstract": f"abstract {i}"}
             for i in range(6000)]
    current = {"papers": batch}

    def fetch(source, query):
        return current["papers"]

    first = AdaptiveResearchEngine(runtime=FakeRuntime_C(), fetch_fn=fetch,
                                   state_path=str(state))
    first.research("rag", sources=["s1"], max_queries_per_source=1,
                   synthesize=False)

    # A restarted engine must still recognise the 5000 most recent papers.
    second = AdaptiveResearchEngine(runtime=FakeRuntime_C(), fetch_fn=fetch,
                                    state_path=str(state))
    current["papers"] = [dict(p) for p in batch[1000:]]
    result = second.research("rag", sources=["s1"], max_queries_per_source=1,
                             synthesize=False)
    assert result["novel_papers_found"] == 0


def test_adaptive_research_session_returns_and_synthesizes_novel_papers(tmp_path):
    def fetch(source, query):
        return [{"title": f"paper {i}", "abstract": f"method {i}"}
                for i in range(3)]

    runtime = FakeRuntime_C(default=(
        "COMBINATION: Combine both methods\n"
        "IMPLEMENTATION: Do it\n"
        "CONFIDENCE: 0.9\n"))
    engine = AdaptiveResearchEngine(runtime=runtime, fetch_fn=fetch,
                                    state_path=str(tmp_path / "state.json"))
    result = engine.research("rag", sources=["s1"], max_queries_per_source=1)
    assert result["novel_papers_found"] == 3
    assert len(result["top_papers"]) == 3
    assert len(result["syntheses"]) >= 1

    # A second session sees nothing new, so it must not re-report old papers.
    again = engine.research("rag", sources=["s1"], max_queries_per_source=1)
    assert again["novel_papers_found"] == 0
    assert again["top_papers"] == []


# ---------------------------------------------------------------------------
# adaptive_research_components
# ---------------------------------------------------------------------------

def test_adaptive_research_components_base_terms_retire_after_three_uses():
    evolver = QueryEvolver(FakeRuntime_C())
    base = evolver._base_terms[0]
    query = f"agents {base}"
    assert query in evolver.generate_queries("agents", n=50)

    for _ in range(3):
        evolver.report_result(query, novel_papers=0, avg_novelty=0.0)
    assert query not in evolver.generate_queries("agents", n=50)

    # The usage count survives a save/load, and old state files still load.
    restored = QueryEvolver.from_dict(evolver.to_dict(), FakeRuntime_C())
    assert query not in restored.generate_queries("agents", n=50)
    legacy = QueryEvolver.from_dict(
        {"terms": {}, "base_terms": [base]}, FakeRuntime_C())
    assert query in legacy.generate_queries("agents", n=50)


def test_adaptive_research_components_llm_reformulate_drops_reasoning():
    raw = (
        "<think>\nLet me think about what the user wants here\n</think>\n"
        "1. dense retrieval for code search\n"
        '- "agentic RAG evaluation"\n'
        "```\n"
    )
    evolver = QueryEvolver(FakeRuntime_C([raw]))
    assert evolver._llm_reformulate("rag") == [
        "dense retrieval for code search",
        "agentic RAG evaluation",
    ]


def test_adaptive_research_components_synthesis_parse_and_none_abstract():
    reply = (
        "<think>COMBINATION: scratch idea</think>\n"
        "**COMBINATION:** Merge A with B\n"
        "IMPLEMENTATION: step one\n"
        "step two\n"
        "step three\n"
        "CONFIDENCE: 0.8.\n"
    )
    synth = CrossSynthesizer(FakeRuntime_C([reply]))
    result = synth.synthesize_pair(
        {"title": "A", "abstract": None}, {"title": "B", "abstract": "b"})
    assert result is not None
    assert result.novel_combination == "Merge A with B"
    assert result.confidence == pytest.approx(0.8)
    assert "step three" in result.implementation_idea


# ---------------------------------------------------------------------------
# research_sources
# ---------------------------------------------------------------------------

def test_research_sources_mark_processed_matches_stored_paper(tmp_path):
    store = ResearchStore(db_path=str(tmp_path / "research.db"))
    paper = ParsedPaper(source="arxiv", title="A Paper", abstract="Some text",
                        url="u", novelty=0.7)
    assert store.store(paper) is True
    assert store.stats()["unprocessed"] == 1
    store.mark_processed("A Paper")
    assert store.stats()["unprocessed"] == 0
    assert store.top_novel() == []


def test_research_sources_none_abstract_is_tolerated(tmp_path):
    assert 0.0 <= novelty_score("Title", None, 2025, 0, set()) <= 1.0
    store = ResearchStore(db_path=str(tmp_path / "research.db"))
    assert store.store(ParsedPaper(source="s", title="T", abstract=None, url="u"))


def test_research_sources_recency_follows_the_calendar(monkeypatch):
    import core.research_sources as rs

    class FutureClock_C:
        @staticmethod
        def now(tz=None):
            return SimpleNamespace(year=2030)

    monkeypatch.setattr(rs, "datetime", FutureClock_C, raising=False)
    fresh = rs.novelty_score("Plain title", "plain text", 2030, 0, set())
    older = rs.novelty_score("Other title", "plain text", 2029, 0, set())
    assert fresh > older
    # A four-year-old paper is no longer in the "recent citations" window.
    old_plain = rs.novelty_score("Third title", "plain text", 2026, 0, set())
    old_cited = rs.novelty_score("Fourth title", "plain text", 2026, 60, set())
    assert old_cited - old_plain == pytest.approx(0.1)
    assert rs.ParsedPaper(source="s", title="t", abstract="a", url="u").year == 2030


# ---------------------------------------------------------------------------
# Self-learning audit follow-ups (2026-12)
# ---------------------------------------------------------------------------

def _reflective_pipeline(judge_replies, star=None, outcome_verifier=None):
    """A pipeline whose strategy is always 'reflective', with a real
    ReflectionEngine reading ``judge_replies`` from a fake runtime."""
    from unittest.mock import MagicMock
    from core.reflection import ReflectionEngine
    from core.self_learning_pipeline import SelfLearningPipeline

    retriever = MagicMock()
    retriever.retrieve.return_value = [
        {"id": "c1", "content": "def foo(): return 42", "source_path": "foo.py"}]
    runtime = MagicMock()
    judge = MagicMock()
    judge.generate.side_effect = list(judge_replies)
    meta = MagicMock()
    meta.select_strategy.return_value = ("reflective", MagicMock())
    if star is None:
        star = MagicMock()
        star.answer_with_reasoning.return_value = ("foo is a constant function", "42")
    stigmergy = MagicMock()
    pipeline = SelfLearningPipeline(
        retriever=retriever, runtime=runtime, reflection=ReflectionEngine(judge),
        meta_controller=meta, star=star, stigmergy=stigmergy,
        outcome_verifier=outcome_verifier)
    return pipeline, star, meta, stigmergy


def test_reflection_reports_how_many_judge_replies_were_unreadable():
    from unittest.mock import MagicMock
    from core.reflection import ReflectionEngine

    chunks = [{"content": "def foo(): return 42"}]
    judge = MagicMock()
    judge.generate.side_effect = ["8", "no idea", "9"]
    result = ReflectionEngine(judge).full_reflection("q", chunks, "a")
    assert result["unparsed"] == 1 and result["supported"] == 0.5
    judge.generate.side_effect = ["7", "7", "7"]
    assert ReflectionEngine(judge).full_reflection("q", chunks, "a")["unparsed"] == 0


def test_pipeline_does_not_learn_from_a_verdict_nobody_could_read():
    pipeline, star, meta, stigmergy = _reflective_pipeline(["??", "n/a", "unsure"])
    pipeline.answer("what does foo return?")
    # confidence is the 0.5 placeholder: no success deposit, no outcome, no trace
    stigmergy.deposit.assert_not_called()
    meta.report_outcome.assert_not_called()
    star.record_trace.assert_not_called()


def test_pipeline_hands_a_good_reflective_answer_back_to_star():
    import pytest
    from core.outcome_verification import OutcomeEvidence

    pipeline, star, meta, _stigmergy = _reflective_pipeline(["9", "9", "8"],
        outcome_verifier=lambda q, a, _c: OutcomeEvidence("passed" if a == "42" else "failed", "expected-return-fixture", True))
    pipeline.answer("what does foo return?")
    star.record_trace.assert_called_once()
    question, reasoning, response, confidence = star.record_trace.call_args[0]
    assert question == "what does foo return?" and reasoning == "foo is a constant function"
    assert response == "42" and confidence == 1.0  # verified outcome, not judge aggregate
    meta.report_outcome.assert_called_once()


def test_star_learns_from_the_pipeline_end_to_end(tmp_path):
    from unittest.mock import MagicMock
    from core.star_reasoner import STaRReasoner
    from core.outcome_verification import OutcomeEvidence

    def protected_answer_check(question, answer, _chunks):
        expected = {"what does foo return?": "42", "what does bar return?": "7"}
        return OutcomeEvidence("passed" if answer == expected[question] else "failed", "held-out-return-fixture", True)

    model = MagicMock()
    model.generate.return_value = "Reasoning: foo has one return.\nANSWER: 42"
    star = STaRReasoner(model, db_path=str(tmp_path / "star.db"))
    assert star.recent_traces() == []
    good, _s, _m, _g = _reflective_pipeline(["9", "9", "9"], star=star,
                                           outcome_verifier=protected_answer_check)
    good.answer("what does foo return?")
    kept = star.recent_traces()
    assert len(kept) == 1 and kept[0].query == "what does foo return?"
    # A failed protected expectation is not kept even if the self-judge likes it.
    poor, _s, _m, _g = _reflective_pipeline(["9", "9", "9"], star=star,
                                           outcome_verifier=protected_answer_check)
    poor.answer("what does bar return?")
    assert len(star.recent_traces()) == 1


def test_research_sprint_passes_dates_and_theme_limit_to_synthesis(tmp_path):
    """Digests keep the paper's date (synthesis recency needs it) and the
    configured theme limit reaches the synthesis step."""
    from dataclasses import dataclass, field
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from core.research_sprint import ResearchSprinter

    @dataclass
    class FakeDigest:
        title: str
        category: str = "method"
        key_claims: list = field(default_factory=list)

    sprinter = ResearchSprinter.__new__(ResearchSprinter)
    sprinter.config = SimpleNamespace(max_papers_to_digest=5)
    digester = MagicMock()
    digester.digest.side_effect = lambda title, **_kw: FakeDigest(title=title)
    sprinter._get_digester = lambda: digester
    papers = [{"title": "Old result", "summary": "s", "published": "2019-03-01"},
              {"title": "New result", "summary": "s", "year": 2026},
              {"title": "Undated", "summary": "s"}]
    digested = sprinter._digest_top(papers, tmp_path, None)
    assert digested[0]["published"] == "2019-03-01" and digested[1]["year"] == 2026
    assert "published" not in digested[2] and "year" not in digested[2]

    synthesizer = MagicMock()
    synthesizer.to_markdown_table.return_value = "| table |"
    sprinter._get_synthesizer = lambda: synthesizer
    sprinter._synthesize(digested, "q", tmp_path, SimpleNamespace(synthesis_max_themes=3))
    assert synthesizer.build.call_args.kwargs["max_themes"] == 3


def test_memory_search_tool_shows_age_and_which_memory_is_older():
    """The model must be able to tell the newer of two conflicting memories."""
    from unittest.mock import MagicMock
    from agent.tools_knowledge_ops import KnowledgeOpsMixin

    class _Tools(KnowledgeOpsMixin):
        pass

    tools = _Tools()
    tools._memory = MagicMock()
    tools._memory.search.return_value = [
        {"content": "use the v2 endpoint", "score": 1.0, "confidence": 0.9,
         "learned": "2026-12-01 (1 day ago)", "superseded": False, "source_task": "call the api"},
        {"content": "use the v1 endpoint", "score": 0.8, "confidence": 0.9,
         "learned": "2026-06-01 (184 days ago)", "superseded": True, "source_task": "call the api"},
        {"content": "an entry from before dates were kept", "score": 0.5, "confidence": 0.5},
    ]
    out = tools._memory_search("api endpoint").output.splitlines()
    newest = next(line for line in out if "v2 endpoint" in line)
    oldest = next(line for line in out if "v1 endpoint" in line)
    undated = next(line for line in out if "before dates" in line)
    assert "learned 2026-12-01 (1 day ago)" in newest and "OLDER" not in newest
    assert "learned 2026-06-01" in oldest and "[OLDER:" in oldest
    assert "learned" not in undated and "OLDER" not in undated
