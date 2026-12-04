"""Tests for core.feedback_router."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from core.feedback_router import Outcome, create_default_router
from core.outcome_verification import OutcomeEvidence


class TestCreateDefaultRouter:

    def test_successful_outcome_feeds_experience_store(self, tmp_path):
        exp_store = MagicMock()
        strategy_evolver = MagicMock()

        with patch(
            "core.experience_replay.ExperienceStore", return_value=exp_store
        ), patch(
            "core.strategy_evolver.StrategyEvolver", return_value=strategy_evolver
        ):
            router = create_default_router(log_dir=str(tmp_path / "logs"))

        outcome = Outcome(
            query="Implement fibonacci in Python",
            answer="def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n",
            score=0.9,
            source="smart_orchestrator",
            metadata={"source_files": ["core/math.py"]},
            verification=OutcomeEvidence("passed", "protected-fibonacci-suite", True),
        )
        results = router.route(outcome)

        assert results["experience_replay"] is True
        exp_store.store.assert_called_once()
        call_kwargs = exp_store.store.call_args.kwargs
        assert call_kwargs["query"] == outcome.query
        assert call_kwargs["confidence"] == 1.0
        assert call_kwargs["verification"] == outcome.verification
        assert call_kwargs["source_files"] == ["core/math.py"]
        strategy_evolver.record_outcome.assert_not_called()

    def test_strategy_id_routes_to_strategy_evolver(self, tmp_path):
        exp_store = MagicMock()
        strategy_evolver = MagicMock()

        with patch(
            "core.experience_replay.ExperienceStore", return_value=exp_store
        ), patch(
            "core.strategy_evolver.StrategyEvolver", return_value=strategy_evolver
        ):
            router = create_default_router(log_dir=str(tmp_path / "logs"))

        outcome = Outcome(
            query="Why is retrieval missing symbols?",
            answer="Investigate the retrieval pipeline and re-run indexing.",
            score=0.8,
            source="smart_orchestrator",
            metadata={"strategy_id": "debug_sparse_heavy"},
            verification=OutcomeEvidence("passed", "held-out-retrieval-suite", True),
        )
        results = router.route(outcome)

        assert results["strategy_evolver"] is True
        strategy_evolver.record_outcome.assert_called_once_with(
            "debug_sparse_heavy",
            "Why is retrieval missing symbols?",
            1.0,
        )


class TestVerificationBoundary:
    def _router(self, tmp_path):
        experience, evolver = MagicMock(), MagicMock()
        with patch("core.strategy_evolver.StrategyEvolver", return_value=evolver):
            router = create_default_router(experience_store=experience,
                strategy_db=str(tmp_path / "strategy.db"), log_dir=str(tmp_path / "logs"))
        return router, experience, evolver

    def test_unknown_high_score_and_operational_error_do_not_train_either_consumer(self, tmp_path):
        router, experience, evolver = self._router(tmp_path)
        for score in (0.0, 1.0):
            result = router.route(Outcome("parser", "def parse(): return 1", score,
                metadata={"strategy_id": "strategy", "verification": {"verdict": "passed"}},
                error="tool completed"))
            assert all(result.values())  # delivery only; not correctness
        experience.store.assert_not_called()
        evolver.record_outcome.assert_not_called()
        assert router.stats["unknown_outcomes"] == 2
        assert router.stats["verified_passed"] == router.stats["verified_failed"] == 0

    def test_verified_failure_overrules_high_self_score(self, tmp_path):
        router, experience, evolver = self._router(tmp_path)
        evidence = OutcomeEvidence("failed", "protected-parser-suite", True, "wrong expected output")
        router.route(Outcome("parser", "def parse(): return 1", 0.99,
            metadata={"strategy_id": "strategy"}, verification=evidence))
        assert experience.store.call_args.kwargs["negative"] is True
        assert experience.store.call_args.kwargs["confidence"] == 0.0
        assert experience.store.call_args.kwargs["verification"] == evidence
        evolver.record_outcome.assert_called_once_with("strategy", "parser", 0.0)

    def test_model_attestation_without_independence_does_not_supply_reward(self, tmp_path):
        router, experience, evolver = self._router(tmp_path)
        router.route(Outcome("parser", "candidate", 1.0,
            metadata={"strategy_id": "strategy"},
            verification=OutcomeEvidence("passed", "self-judge", False)))
        experience.store.assert_not_called()
        evolver.record_outcome.assert_not_called()

    def test_verified_pass_overrules_low_model_score(self, tmp_path):
        router, experience, evolver = self._router(tmp_path)
        router.route(Outcome("parser", "def parse(): return 1", 0.0,
            metadata={"strategy_id": "strategy"},
            verification=OutcomeEvidence("passed", "protected-parser-suite", True)))
        assert experience.store.call_args.kwargs["confidence"] == 1.0
        evolver.record_outcome.assert_called_once_with("strategy", "parser", 1.0)

    def test_user_feedback_is_retained_without_becoming_independent_truth(self, tmp_path):
        import json
        router, experience, evolver = self._router(tmp_path)
        router.route(Outcome("parser", "candidate answer", 1.0,
            metadata={"strategy_id": "strategy"}, feedback="good"))
        recorded = json.loads((tmp_path / "logs/user_feedback.jsonl").read_text())
        assert recorded["feedback"] == "good" and recorded["verification"]["verdict"] == "unknown"
        experience.store.assert_not_called()
        evolver.record_outcome.assert_not_called()

    def test_diagnostic_logging_error_does_not_abort_delivery(self, tmp_path, monkeypatch):
        router, experience, evolver = self._router(tmp_path)
        monkeypatch.setattr(router, "_log_high_learnability", MagicMock(side_effect=OSError("disk full")))
        assert all(router.route(Outcome("parser", score=0.5)).values())
        assert router.stats["unknown_outcomes"] == 1

    def test_consumer_registration_during_dispatch_is_used_next_time(self, tmp_path):
        from core.feedback_router import FeedbackRouter
        router = FeedbackRouter(str(tmp_path / "logs"))
        added = MagicMock()
        router.register("first", lambda _: router.register("added", added))
        assert list(router.route(Outcome("parser", score=1.0))) == ["first"]
        assert list(router.route(Outcome("parser", score=1.0))) == ["first", "added"]
        added.assert_called_once()
