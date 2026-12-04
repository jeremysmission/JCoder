"""
Audit of the self-learning loops: each test pins a defect that was found
by running the loop end to end with a simulated model.

The pattern behind most of them: something was *recorded* but could never
be *read back* (a score never written, a key that cannot be rebuilt, a
store nobody opens again), or was read back as the opposite of what it
meant (a rejected answer replayed as a good example).

No model server is contacted anywhere in this file: models are plain
fakes, model-written code runs in the scripts' own sandboxed interpreter.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent.bridge import AgentBridge
from agent.bridge_learning import query_coverage, tool_sequence
from agent.core import AgentResult, AgentStep
from core.outcome_verification import OutcomeEvidence

DAY = 86400.0
GOOD_ANSWER = (
    "Open the config with load_config(path) and read the retry section; "
    "the value is cached by get_settings() after the first call."
)


def _age(db_path, table: str, column: str, where: str, days: float) -> None:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(f"UPDATE {table} SET {column} = ? WHERE {where}",
                     (time.time() - days * DAY,))
        conn.commit()
    conn.close()


def _result(success=True, summary=GOOD_ANSWER, tools=("read_file", "edit_file"),
            iterations=3) -> AgentResult:
    steps = [
        AgentStep(iteration=i + 1, tool_name=name, tool_args={"path": "src/app.py"},
                  tool_result="ok", tool_success=True, elapsed_s=0.01)
        for i, name in enumerate(tools)
    ]
    return AgentResult(success=success, summary=summary, steps=steps,
                       total_input_tokens=100, total_output_tokens=50,
                       total_elapsed_s=1.0, iterations=iterations,
                       verification=OutcomeEvidence("passed" if success else "failed", "unit-test-oracle", True))


class _Agent:
    """The one attribute of the agent the bridge touches."""

    def __init__(self):
        self._system_prompt = "You are a coding agent."


def _stores(tmp_path):
    from core.experience_replay import ExperienceStore
    from core.meta_cognitive import MetaCognitiveController
    from core.procedural_memory import ProceduralMemory
    from core.telemetry import TelemetryStore
    return {
        "experience_store": ExperienceStore(str(tmp_path / "exp.db")),
        "procedural_memory": ProceduralMemory(str(tmp_path / "proc.db")),
        "telemetry": TelemetryStore(str(tmp_path / "events.db")),
        "meta_cognitive": MetaCognitiveController(db_path=str(tmp_path / "meta.db")),
    }


@pytest.fixture()
def bridge_stores(tmp_path):
    stores = _stores(tmp_path)
    yield stores
    stores["telemetry"].close()


# ---------------------------------------------------------------------------
# Experience replay: failures are failures
# ---------------------------------------------------------------------------

class TestFailuresAreNotExamples:

    def test_rejected_answer_is_never_served_as_a_successful_example(self, tmp_path):
        """`agent feedback --bad` stored the rejected answer with confidence 0
        in a store opened with min_confidence=0; retrieve() then returned it
        under "Here are examples of successful past interactions"."""
        from core.experience_replay import ExperienceStore
        store = ExperienceStore(str(tmp_path / "exp.db"), min_confidence=0.0)
        question = "How do I parse the retry settings from the config file"
        assert store.store("bad_1", question,
                           "[BAD] wrong file: use parse_ini(path) on settings.ini",
                           [], 0.0, negative=True)
        assert store.retrieve(question) == []
        failures = store.retrieve(question, include_failures=True)
        assert len(failures) == 1 and failures[0].is_failure
        text = store.format_as_examples(failures)
        assert "FAILED" in text and "do not repeat" in text
        assert "successful past interactions" not in text

    def test_failed_agent_task_is_kept_and_kept_apart(self, bridge_stores):
        """The bridge stored failures with confidence 0, which the store's
        quality gate rejects: no failed task was ever recorded."""
        bridge = AgentBridge(agent=_Agent(), **bridge_stores)
        task = "Add retry with backoff to the upload client"
        bridge.on_task_complete(task, _result(
            success=False, summary="Gave up: the tests for upload_client() still fail"))
        store = bridge_stores["experience_store"]
        assert store.stats()["failures"] == 1
        assert store.retrieve(task) == []                      # not an example
        seen = store.retrieve(task, include_failures=True)
        assert seen and seen[0].is_failure and seen[0].answer.startswith("[FAIL]")

    def test_cli_bad_feedback_is_recorded_as_a_failure_and_found_again(
            self, tmp_path, monkeypatch):
        from click.testing import CliRunner
        import cli.agent_cmd as agent_cmd
        from core.experience_replay import ExperienceStore
        from core.telemetry import QueryEvent, TelemetryStore

        monkeypatch.setattr(agent_cmd, "_db", lambda rel: str(tmp_path / rel))
        telemetry = TelemetryStore(str(tmp_path / "_telemetry" / "agent_events.db"))
        question = "How do I rotate the signing certificate on the proxy"
        telemetry.log(QueryEvent(
            query_id="q42", query_text=question, timestamp=time.time(),
            answer_snippet="Call rotate_cert(host) and restart nothing.",
            confidence=1.0))
        telemetry.close()

        result = CliRunner().invoke(
            agent_cmd.agent_cmd,
            ["feedback", "q42", "--bad", "--note", "the proxy must be restarted"])
        assert result.exit_code == 0, result.output

        store = ExperienceStore(str(tmp_path / "_experience" / "agent_replay.db"))
        assert store.retrieve(question) == []
        failures = store.retrieve(question, include_failures=True)
        assert len(failures) == 1 and failures[0].is_failure
        assert "the proxy must be restarted" in failures[0].answer
        # Feedback given with a note is "bad: <note>"; it was matched with
        # feedback='bad' and so never counted or listed.
        telemetry = TelemetryStore(str(tmp_path / "_telemetry" / "agent_events.db"))
        try:
            assert [e.query_id for e in telemetry.failed_queries()] == ["q42"]
            assert telemetry.stats()["feedback_bad"] == 1
        finally:
            telemetry.close()


# ---------------------------------------------------------------------------
# Scores that were never written
# ---------------------------------------------------------------------------

class _Reflection:
    def __init__(self, confidence):
        self.confidence = confidence

    def full_reflection(self, question, chunks, response):
        return {"relevant": self.confidence, "supported": self.confidence,
                "useful": self.confidence, "confidence": self.confidence}


def _pipeline(experience, reflection, outcome_verifier=None):
    from core.self_learning_pipeline import SelfLearningPipeline
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        {"id": "c1", "content": "def load_config(path): ...",
         "source_path": "core/config.py", "score": 0.9}]
    runtime = MagicMock()
    runtime.generate.return_value = GOOD_ANSWER
    return SelfLearningPipeline(retriever=retriever, runtime=runtime,
                                experience=experience, reflection=reflection,
                                outcome_verifier=outcome_verifier)


def _q_value(db_path, exp_id) -> float:
    with sqlite3.connect(str(db_path)) as conn:
        value = conn.execute("SELECT q_value FROM experiences WHERE exp_id = ?",
                             (exp_id,)).fetchone()[0]
    conn.close()
    return value


class TestScoresAreWritten:

    def test_an_example_that_was_shown_is_credited_with_the_outcome(self, tmp_path):
        """q_value is 30% of the replay ranking and was 0 for every row:
        update_q_value had no caller."""
        from core.experience_replay import ExperienceStore
        from core.outcome_verification import OutcomeEvidence
        store = ExperienceStore(str(tmp_path / "exp.db"))
        question = "How are the retry settings read from the config file"
        evidence = OutcomeEvidence("passed", "protected-config-fixture", True)
        assert store.store("seed", question, GOOD_ANSWER, ["core/config.py"], 0.9,
                           verification=evidence)
        assert _q_value(tmp_path / "exp.db", "seed") == 0.0

        pipeline = _pipeline(store, _Reflection(0.9), outcome_verifier=lambda *_: evidence)
        pipeline.answer(question)
        # the example went into the prompt ...
        system_prompt = pipeline.runtime.generate.call_args.kwargs["system_prompt"]
        assert "load_config(path)" in system_prompt
        # ... and is credited with how the answer turned out
        assert _q_value(tmp_path / "exp.db", "seed") == pytest.approx(0.2 * 1.0)

    def test_no_measured_outcome_no_credit(self, tmp_path):
        from core.experience_replay import ExperienceStore
        store = ExperienceStore(str(tmp_path / "exp.db"))
        question = "How are the retry settings read from the config file"
        store.store("seed", question, GOOD_ANSWER, [], 0.9)
        _pipeline(store, None).answer(question)   # no reflection: nothing measured
        assert _q_value(tmp_path / "exp.db", "seed") == 0.0

    def test_strategy_outcome_reaches_the_decision_log(self, tmp_path):
        """decisions.reward / latency_ms were declared and never written."""
        from core.meta_cognitive import MetaCognitiveController
        controller = MetaCognitiveController(db_path=str(tmp_path / "meta.db"))
        controller.report_outcome("why does the parser crash", "corrective", 0.8,
                                  latency_ms=150.0)
        with sqlite3.connect(str(tmp_path / "meta.db")) as conn:
            rows = conn.execute(
                "SELECT chosen_strategy, reward, latency_ms FROM decisions "
                "WHERE reward IS NOT NULL").fetchall()
        conn.close()
        assert rows == [("corrective", 0.8, 150.0)]


# ---------------------------------------------------------------------------
# Procedural memory: a key that can be rebuilt
# ---------------------------------------------------------------------------

class TestProceduralMemoryIsRecallable:

    def test_tool_sequence_names_the_procedure(self):
        result = _result(tools=("read_file", "read_file", "edit_file", "run_command"))
        assert tool_sequence(result) == "read_file > edit_file > run_command"
        assert tool_sequence(_result(tools=())) == "(no tools)"

    def test_what_was_tried_for_a_task_is_found_before_the_next_run(self, bridge_stores):
        """The key was sha256(task + result summary): it could only be built
        after the run it was meant to inform, and nothing looked it up."""
        bridge = AgentBridge(agent=_Agent(), **bridge_stores)
        task = "Fix the flaky login test"
        assert bridge.recall_procedures(task) == []
        bridge.on_task_complete(task, _result(
            success=False, summary="Still failing after patching the fixture",
            tools=("read_file", "edit_file")))
        _age(bridge_stores["procedural_memory"]._path, "experiences", "timestamp",
             "1=1", 3)
        bridge.on_task_complete("fix the  flaky LOGIN test", _result(
            success=True, summary="Passed after mocking the clock",
            tools=("read_file", "run_command", "edit_file")))

        # A new process: same files, new objects.
        again = AgentBridge(agent=_Agent(), **bridge_stores)
        found = again.recall_procedures(task)
        assert [(e.action, e.success) for e in found] == [
            ("read_file > run_command > edit_file", True),
            ("read_file > edit_file", False),
        ]
        assert found[0].timestamp > found[1].timestamp


# ---------------------------------------------------------------------------
# "Is this already known?" was compared on the wrong scale
# ---------------------------------------------------------------------------

class TestStudySuggestionScale:

    def _active(self, query):
        active = MagicMock()
        active.top_learning_opportunities.return_value = [
            {"query": query, "learning_value": 0.8, "uncertainty": 0.7}]
        return active

    def test_coverage_is_scale_free(self):
        assert query_coverage("rotate the signing certificate",
                              "how to rotate a signing certificate") == 1.0
        assert query_coverage("rotate the signing certificate",
                              "the build cache lives on disk") == 0.0

    def test_unrelated_hit_with_a_large_search_score_does_not_hide_a_topic(self):
        """suggest_next_study skipped a topic when the best memory hit scored
        over 0.85 -- but that score is BM25 (any positive size), so one
        unrelated keyword hit hid the topic."""
        memory = MagicMock()
        memory.search.return_value = [
            {"score": 7.3, "content": "notes about the build cache"}]
        bridge = AgentBridge(agent=_Agent(), memory=memory,
                             active_learner=self._active(
                                 "How to rotate the signing certificate"))
        assert "signing certificate" in (bridge.suggest_next_study() or "")

    def test_topic_the_memory_really_covers_is_skipped(self, tmp_path):
        from agent.memory import AgentMemory
        memory = AgentMemory(embedding_engine=None,
                             index_dir=str(tmp_path / "idx"),
                             knowledge_dir=str(tmp_path / "knowledge"))
        try:
            memory.ingest("To rotate the signing certificate run rotate-cert",
                          source_task="rotate signing certificate")
            bridge = AgentBridge(agent=_Agent(), memory=memory,
                                 active_learner=self._active(
                                     "rotate the signing certificate"))
            assert bridge.suggest_next_study() is None
        finally:
            memory.close()


# ---------------------------------------------------------------------------
# Reading back: what earlier runs learned, shown to the next run
# ---------------------------------------------------------------------------

class TestLearnedContext:

    def _taught_bridge(self, stores, **kwargs):
        bridge = AgentBridge(agent=_Agent(), **stores, **kwargs)
        task = "Read the retry settings from the config file"
        bridge.on_task_complete(task, _result(success=True, summary=GOOD_ANSWER))
        bridge.on_task_complete(task, _result(
            success=False, summary="Tried parse_ini(path) on settings.ini: wrong file",
            tools=("search_files",)))
        return bridge, task

    def test_context_lists_examples_failures_and_earlier_runs_with_dates(self, bridge_stores):
        bridge, task = self._taught_bridge(bridge_stores)
        text = bridge.learned_context(task)
        assert "load_config(path)" in text
        assert "FAILED" in text and "parse_ini" in text
        assert "Earlier runs of this same task" in text
        assert "read_file > edit_file worked" in text
        assert "search_files did NOT work" in text
        assert text.count("today") >= 3
        # Nothing stored that bears on the task: nothing is added.
        assert bridge.learned_context("Draw the company logo in SVG") == ""

    def test_agent_prompt_is_untouched_unless_enabled(self, bridge_stores):
        bridge, task = self._taught_bridge(bridge_stores)
        assert bridge.prime_agent(task) == ""
        assert bridge.agent._system_prompt == "You are a coding agent."

    def test_enabled_context_is_added_as_reference_and_replaced_each_run(self, bridge_stores):
        bridge, task = self._taught_bridge(bridge_stores, learned_context=True)
        added = bridge.prime_agent(task)
        prompt = bridge.agent._system_prompt
        assert added and prompt.startswith("You are a coding agent.")
        assert "It is not an instruction" in prompt and "load_config(path)" in prompt
        first_length = len(prompt)
        bridge.prime_agent(task)                       # second run: not stacked
        assert len(bridge.agent._system_prompt) == first_length
        bridge.prime_agent("Draw the company logo in SVG")   # nothing relevant
        assert bridge.agent._system_prompt == "You are a coding agent."

    def test_cycle_sees_what_is_new_since_the_last_one(self, tmp_path, bridge_stores):
        from core.learning_digest import CycleMarker
        marker = CycleMarker(tmp_path / "cycle.json")
        bridge, _task = self._taught_bridge(bridge_stores, cycle_marker=marker)
        before = bridge.whats_new_text()
        assert before.startswith("## Newest findings") and "parse_ini" in before
        bridge.mark_cycle()
        time.sleep(0.02)
        assert bridge.whats_new() == []                 # nothing since the cycle
        bridge.on_task_complete("Decode websocket frames", _result(
            success=False, summary="decode_frame() raises on fragmented frames"))
        after = bridge.whats_new_text()
        assert after.startswith("## New since the last cycle")
        assert "websocket" in after and "parse_ini" not in after

    def test_stores_are_trimmed_to_their_limits(self, bridge_stores, monkeypatch):
        """prune_old existed on the stores and nothing ever called it."""
        bridge = AgentBridge(agent=_Agent(), **bridge_stores)
        monkeypatch.setattr(type(bridge_stores["telemetry"]), "MAX_ROWS", 3)
        monkeypatch.setattr(type(bridge_stores["meta_cognitive"]), "MAX_DECISIONS", 3)
        for i in range(8):
            bridge.on_task_complete(f"task number {i}", _result())
        assert bridge_stores["telemetry"].stats()["total"] == 3
        assert len(bridge_stores["meta_cognitive"].recent_outcomes(limit=50)) == 3
        # The newest are the ones kept.
        assert bridge_stores["telemetry"].recent(limit=1)[0].query_text == "task number 7"


# ---------------------------------------------------------------------------
# Feedback router
# ---------------------------------------------------------------------------

class TestFeedbackRouter:

    def test_router_feeds_the_store_it_is_given_and_keeps_failures(
            self, tmp_path, monkeypatch):
        """With no arguments the router opened working-directory relative
        databases of its own (never read by the agent), and dropped every
        failure."""
        from core.experience_replay import ExperienceStore
        from core.feedback_router import Outcome, create_default_router

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        store = ExperienceStore(str(tmp_path / "data" / "agent_replay.db"))
        router = create_default_router(
            experience_store=store,
            strategy_db=str(tmp_path / "data" / "strategy.db"),
            log_dir=str(tmp_path / "data" / "router_logs"))

        question = "How is the upload retry budget computed"
        router.route(Outcome(query=question, answer=GOOD_ANSWER, score=0.9,
                             source="smart_orchestrator",
                             verification=OutcomeEvidence("passed", "protected-fixture", True)))
        router.route(Outcome(query="Why does decode_frame fail on fragments",
                             answer="", score=0.1, source="smart_orchestrator",
                             error="ValueError: incomplete frame in decode_frame()",
                             verification=OutcomeEvidence("failed", "protected-frame-fixture", True)))
        router.route(Outcome(query="An outcome with nothing to learn from",
                             answer="", score=0.0, source="smart_orchestrator"))

        assert [e.query for e in store.retrieve(question)] == [question]
        failed = store.retrieve("decode_frame fragments fail", include_failures=True)
        assert failed and failed[0].is_failure and "incomplete frame" in failed[0].answer
        assert store.stats()["total"] == 2
        assert list(cwd.iterdir()) == []      # nothing written beside the caller

    def test_strategy_outcomes_land_in_the_given_database(self, tmp_path):
        from core.feedback_router import Outcome, create_default_router
        from core.strategy_evolver import StrategyEvolver
        db = str(tmp_path / "strategy.db")
        router = create_default_router(
            experience_store=MagicMock(), strategy_db=db,
            log_dir=str(tmp_path / "logs"))
        evolver = StrategyEvolver(db_path=db)
        with evolver._connect() as conn:
            strategy_id = conn.execute(
                "SELECT strategy_id FROM strategies LIMIT 1").fetchone()[0]
        router.route(Outcome(query="how does the tokenizer work", answer="x",
                             score=0.7, metadata={"strategy_id": strategy_id},
                             verification=OutcomeEvidence("passed", "protected-tokenizer-fixture", True)))
        assert [o["strategy_id"] for o in evolver.recent_outcomes()] == [strategy_id]


# ---------------------------------------------------------------------------
# Configuration reaches the stores
# ---------------------------------------------------------------------------

class TestRecencyConfiguration:

    def test_agent_yaml_carries_the_recency_settings(self):
        import agent.bridge_factory as factory
        config = factory._get_self_learning_config()
        assert config["recency_half_life_days"] == 30
        assert config["recency_strength"] == 0.3
        assert config["recency_floor"] == 0.25
        assert config["learned_context"] is False

    def test_learning_switches_follow_the_config_folder(self, tmp_path, monkeypatch):
        """$JCODER_CONFIG_DIR moves every setting; the learning switches used
        to be read from the checkout's config/ regardless."""
        import agent.bridge_factory as factory
        (tmp_path / "agent.yaml").write_text(
            "agent:\n  self_learning:\n    learned_context: true\n"
            "    recency_half_life_days: 9\n", encoding="utf-8")
        monkeypatch.setenv("JCODER_CONFIG_DIR", str(tmp_path))
        config = factory._get_self_learning_config()
        assert config["learned_context"] is True
        assert config["recency_half_life_days"] == 9

    def test_settings_become_store_arguments(self, tmp_path):
        import agent.bridge_factory as factory
        from core.experience_replay import ExperienceStore
        kwargs = factory._recency_kwargs(
            {"recency_half_life_days": 7, "recency_strength": 0.6,
             "recency_floor": 0.1})
        assert kwargs == {"recency_half_life_days": 7.0, "recency_strength": 0.6,
                          "recency_floor": 0.1}
        store = factory._try_init(ExperienceStore, str(tmp_path / "exp.db"), **kwargs)
        assert (store.recency.half_life_days, store.recency.strength) == (7.0, 0.6)
        # A bad value keeps the default instead of breaking start-up.
        assert factory._recency_kwargs({"recency_strength": "lots"})[
            "recency_strength"] == 0.3

    def test_every_store_the_factory_configures_takes_the_settings(self):
        """The factory passes the three settings as keyword arguments; a
        store that did not accept them would fail to start (and be skipped
        with a warning)."""
        import inspect
        from core.active_learner import ActiveLearner
        from core.adversarial_self_play import AdversarialSelfPlay
        from core.continual_learner import ContinualLearner
        from core.experience_replay import ExperienceStore
        from core.meta_cognitive import MetaCognitiveController
        from core.procedural_memory import ProceduralMemory
        from core.prompt_evolver import PromptEvolver
        from core.quality_diversity import QualityDiversityArchive
        from core.rapid_digest import RapidDigester
        from core.star_reasoner import STaRReasoner
        wanted = {"recency_half_life_days", "recency_strength", "recency_floor"}
        for cls in (ActiveLearner, AdversarialSelfPlay, ContinualLearner,
                    ExperienceStore, MetaCognitiveController, ProceduralMemory,
                    PromptEvolver, QualityDiversityArchive, RapidDigester,
                    STaRReasoner):
            assert wanted <= set(inspect.signature(cls.__init__).parameters), cls


# ---------------------------------------------------------------------------
# Offline cycles
# ---------------------------------------------------------------------------

def _eval_set(tmp_path, scores):
    questions = [{"id": f"q{i}", "question": f"question number {i}", "category": "weak"}
                 for i in range(len(scores))]
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(questions), encoding="utf-8")
    baseline = {
        "category_scores": {"weak": 0.2},
        "results": [{"question_id": f"q{i}", "score": s} for i, s in enumerate(scores)],
    }
    return str(path), baseline


class TestLearningCycle:

    def test_the_weakest_questions_are_the_ones_studied(self, tmp_path):
        """Both selection sorts ran highest-score-first, so with more
        candidates than study slots the cycle studied what it already
        answered best and dropped what it failed."""
        from scripts.learning_cycle import generate_study_queries
        path, baseline = _eval_set(tmp_path, [0.0, 0.1, 0.2, 0.3, 0.4])
        study = generate_study_queries(baseline, path, n_queries=2)
        assert {q["id"] for q in study} == {"q0", "q1"}
        # studied as a curriculum: the easier of the two first
        assert [q["id"] for q in study] == ["q1", "q0"]

    def test_new_struggles_are_studied_first_within_their_share(self, tmp_path):
        from scripts.learning_cycle import generate_study_queries
        path, baseline = _eval_set(tmp_path, [0.0, 0.1, 0.2, 0.3, 0.4])
        recent = [
            {"id": f"recent:{i}", "question": f"new struggle {i}", "category": "recent",
             "baseline_score": 0.0, "source": "recent failed"}
            for i in range(1, 6)
        ]
        study = generate_study_queries(baseline, path, n_queries=4,
                                       recent_queries=recent, recent_share=0.5)
        assert [q["id"] for q in study[:2]] == ["recent:1", "recent:2"]
        assert {q["id"] for q in study[2:]} == {"q0", "q1"}
        none = generate_study_queries(baseline, path, n_queries=4,
                                      recent_queries=recent, recent_share=0.0)
        assert all(q["category"] != "recent" for q in none)

    def test_cycle_digest_reads_the_stores(self, tmp_path):
        from core.experience_replay import ExperienceStore
        from core.outcome_verification import OutcomeEvidence
        from scripts.learning_cycle import whats_new_for_cycle
        store = ExperienceStore(str(tmp_path / "exp.db"))
        store.store("f1", "How are websocket frames decoded",
                    "[FAIL] decode_frame() raised", [], 0.0, negative=True,
                    verification=OutcomeEvidence("failed", "fixture:decode-check", True))
        text, queries = whats_new_for_cycle(time.time() - DAY,
                                            stores={"experience": store})
        assert "websocket frames" in text
        assert [q["question"] for q in queries] == ["How are websocket frames decoded"]
        # A digest that cannot be built never stops the cycle.
        assert whats_new_for_cycle(None, stores={"experience": object()}) == ("", [])

    def test_flywheel_remembers_when_it_last_ran(self, tmp_path):
        from core.improvement_flywheel import ImprovementFlywheel
        flywheel = ImprovementFlywheel(log_dir=str(tmp_path / "fly"))
        assert flywheel.last_revolution_at() is None
        before = time.time()
        flywheel._save_revolution_count()
        assert before <= flywheel.last_revolution_at() <= time.time()


class _FakeChat:
    """Stands in for scripts.provider_cli.ChatTarget; answers from a script."""
    native = False
    model = "fake-model"

    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def complete(self, prompt, temperature=0.0, max_tokens=0):
        self.prompts.append(prompt)
        return self.answer(prompt) if callable(self.answer) else self.answer

    def describe(self):
        return "fake chat target"

    def headers(self):
        return {}


class TestFlywheelExperimentLearns:

    def test_bank_b_is_answered_with_what_bank_a_taught(self, tmp_path, monkeypatch, capsys):
        """The "learn" phase routed outcomes with an empty answer (rejected
        by the store) and Bank B read nothing back, so the reported delta
        measured nothing."""
        import scripts.flywheel_experiment as fx
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        chat = _FakeChat("def wrong_name():\n    return None\n")
        out = tmp_path / "experiment"
        report = fx.run_experiment(str(out), chat=chat)

        n_a, n_b = len(fx.BANK_A), len(fx.BANK_B)
        assert len(chat.prompts) == n_a + n_b
        # Bank A is the unaided baseline.
        assert not any("Past Experience" in p or "New Since" in p
                       for p in chat.prompts[:n_a])
        assert report["lessons_stored"] == n_a
        # Bank B sees what was learned (at least the newest lesson of its
        # category), with the failure's cause.
        aided = [p for p in chat.prompts[n_a:] if "New Since The Last Cycle" in p
                 or "Relevant Past Experience" in p]
        assert len(aided) == report["bank_b_with_lessons"] >= 3
        assert any("NameError" in p or "not defined" in p for p in aided)
        # Learned into the experiment's own stores, nothing beside the caller.
        assert (out / "lessons.fts5.db").exists() and (out / "experience.db").exists()
        assert list(cwd.iterdir()) == []
        from core.experience_replay import ExperienceStore
        assert ExperienceStore(str(out / "experience.db")).stats()["failures"] == n_a
        saved = json.loads((out / "experiment_report.json").read_text(encoding="utf-8"))
        assert saved["bank_a_results"][0]["code"].startswith("def wrong_name")

    def test_procedural_challenge_prompt_carries_the_newest_lesson(self, tmp_path):
        import scripts.procedural_challenges as pc
        from core.lessons_index import LessonsIndex
        lessons = LessonsIndex(str(tmp_path / "lessons.db"))
        last_run = time.time() - DAY
        lessons.store_attempt(
            "Count contiguous subarrays summing to a target", "def count(): pass",
            False, error_message="TypeError: count() takes 0 positional arguments",
            category="array")
        challenge = pc.generate_array_challenge(seed=7, difficulty=3)
        chat = _FakeChat("def nothing():\n    return 0\n")
        result = pc.evaluate_challenge(challenge, chat=chat, lessons=lessons,
                                       new_since=last_run)
        assert result["had_lessons"] is True
        assert "TypeError" in chat.prompts[0]
        # The attempt itself became a lesson for the next run.
        assert lessons.stats()["total"] == 2


# ---------------------------------------------------------------------------
# Growth without limit
# ---------------------------------------------------------------------------

class TestBoundedGrowth:

    def test_stigmergy_trail_log_is_trimmed_and_strengths_survive(self, tmp_path):
        from core.stigmergy import StigmergicBooster
        booster = StigmergicBooster(db_path=str(tmp_path / "pheromones.db"))
        for _ in range(10):
            booster.deposit(["chunk_a", "chunk_b"], "lookup", True)
        assert booster.stats()["total_deposits"] == 20
        strength_before = booster._get_pheromones(["chunk_a"], "lookup")["chunk_a"]
        assert booster.prune_old(keep=5) == 15
        assert booster.stats()["total_deposits"] == 5
        assert booster._get_pheromones(["chunk_a"], "lookup")["chunk_a"] == pytest.approx(
            strength_before, rel=0.01)

    def test_agent_memory_keyword_mode_does_not_pile_up_duplicates(self, tmp_path):
        """Deduplication needed an embedder; without one (the default with
        no embedding server) every repeat of a task added another copy."""
        from agent.memory import AgentMemory
        memory = AgentMemory(embedding_engine=None,
                             index_dir=str(tmp_path / "idx"),
                             knowledge_dir=str(tmp_path / "knowledge"))
        try:
            for _ in range(5):
                memory.ingest("The linter config lives in setup.cfg",
                              source_task="find the linter config")
            assert memory.stats()["total_entries"] == 1
        finally:
            memory.close()


# ---------------------------------------------------------------------------
# `jcoder agent whats-new`
# ---------------------------------------------------------------------------

class TestWhatsNewCommand:

    def _run(self, monkeypatch, tmp_path, args):
        from click.testing import CliRunner
        import cli.whats_new_cmd as cmd
        monkeypatch.setattr(cmd, "_db", lambda rel: str(tmp_path / rel))
        return CliRunner().invoke(cmd.whats_new_cmd, args)

    def test_no_data_yet(self, monkeypatch, tmp_path):
        result = self._run(monkeypatch, tmp_path, [])
        assert result.exit_code == 0 and "No self-learning data yet" in result.output
        assert list(tmp_path.iterdir()) == []       # looking creates nothing

    def test_lists_what_is_new_since_a_time(self, monkeypatch, tmp_path):
        from core.experience_replay import ExperienceStore
        store = ExperienceStore(str(tmp_path / "_experience" / "agent_replay.db"))
        store.store("old", "How is the config parsed", GOOD_ANSWER, [], 0.9)
        _age(tmp_path / "_experience" / "agent_replay.db", "experiences",
             "timestamp", "exp_id = 'old'", 30)
        store.store("new", "How are websocket frames decoded",
                    "[FAIL] decode_frame() raised", [], 0.0, negative=True)
        meta = tmp_path / "data" / "indexes" / "agent_memory.meta.json"
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps([{
            "id": "m1", "content": "The proxy must be restarted after rotation",
            "source_task": "rotate cert", "tags": [], "confidence": 1.0,
            "timestamp": time.time(),
        }]), encoding="utf-8")

        result = self._run(monkeypatch, tmp_path, ["--since", "7d"])
        assert result.exit_code == 0, result.output
        assert "New since the last cycle" in result.output
        assert "websocket frames" in result.output
        # Rich may wrap this reference after its explicit provenance caption.
        assert "proxy must be restarted" in " ".join(result.output.split())
        assert "unverified reference" in result.output
        assert "config parsed" not in result.output

        everything = self._run(monkeypatch, tmp_path, ["--since", "60d"])
        assert "config parsed" in everything.output

    def test_unreadable_since_is_a_usage_error(self, monkeypatch, tmp_path):
        result = self._run(monkeypatch, tmp_path, ["--since", "last tuesday"])
        assert result.exit_code == 2
        assert "is not a time" in result.output

    def test_command_is_registered_under_agent(self):
        import cli.agent_cmd as agent_cmd
        assert "whats-new" in agent_cmd.agent_cmd.commands


# ---------------------------------------------------------------------------
# `jcoder agent autopilot`: self-study feeds the learning stores
# ---------------------------------------------------------------------------

class TestAutopilotLearns:

    def test_every_goal_the_agent_ran_is_fed_back_and_counted(self, monkeypatch, tmp_path):
        from click.testing import CliRunner
        import cli.agent_cmd as cmd
        from agent.goals import GoalQueue

        goals_file = tmp_path / "goals.json"
        queue = GoalQueue(persist_path=str(goals_file))
        parent = queue.add(title="Learn about decorators", description="Study decorators",
                           priority=3)
        for text in ("Search for decorator examples", "Summarise decorators"):
            child = queue.add(title=text, description=text, priority=3, parent_id=parent.id)
            parent.subtasks.append(child.id)
        queue._persist()

        ran, learned, marked = [], [], []

        class _Agent:
            def run(self, task):
                ran.append(task)
                return AgentResult(success=True, summary=f"did: {task}")

        class _Bridge:
            def prime_agent(self, task, include_whats_new=False):
                return ""

            def on_task_complete(self, task, result):
                learned.append((task, result.summary))

            def mark_cycle(self):
                marked.append(True)

        monkeypatch.setattr(cmd, "_goals_path", lambda: str(goals_file))
        monkeypatch.setattr(cmd, "_build_stack", lambda *a, **k: {
            "agent": _Agent(), "backend": None, "bridge": _Bridge(), "config": None})

        result = CliRunner().invoke(cmd.agent_cmd, ["autopilot", "--max-goals", "5"])
        assert result.exit_code == 0, result.output
        # The parent runs too (it has its subtasks already), then each subtask.
        assert ran == ["Study decorators", "Search for decorator examples",
                       "Summarise decorators"]
        # Filed under the goal that produced each result, not "autopilot:5".
        assert learned == [(t, f"did: {t}") for t in ran]
        assert marked == [True]
        # Statuses are "completed", which the summary used to count as "done".
        assert "Completed: 3" in result.output and "Remaining: 0" in result.output
