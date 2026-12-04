"""Tests for core.feedback_router."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from core.feedback_router import Outcome, create_default_router


class TestCreateDefaultRouter:

    def test_successful_outcome_feeds_experience_store(self):
        exp_store = MagicMock()
        strategy_evolver = MagicMock()

        with patch(
            "core.experience_replay.ExperienceStore", return_value=exp_store
        ), patch(
            "core.strategy_evolver.StrategyEvolver", return_value=strategy_evolver
        ):
            router = create_default_router()

        outcome = Outcome(
            query="Implement fibonacci in Python",
            answer="def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n",
            score=0.9,
            source="smart_orchestrator",
            metadata={"source_files": ["core/math.py"]},
        )
        results = router.route(outcome)

        assert results["experience_replay"] is True
        exp_store.store.assert_called_once()
        call_kwargs = exp_store.store.call_args.kwargs
        assert call_kwargs["query"] == outcome.query
        assert call_kwargs["confidence"] == 0.9
        assert call_kwargs["source_files"] == ["core/math.py"]
        strategy_evolver.record_outcome.assert_not_called()

    def test_strategy_id_routes_to_strategy_evolver(self):
        exp_store = MagicMock()
        strategy_evolver = MagicMock()

        with patch(
            "core.experience_replay.ExperienceStore", return_value=exp_store
        ), patch(
            "core.strategy_evolver.StrategyEvolver", return_value=strategy_evolver
        ):
            router = create_default_router()

        outcome = Outcome(
            query="Why is retrieval missing symbols?",
            answer="Investigate the retrieval pipeline and re-run indexing.",
            score=0.8,
            source="smart_orchestrator",
            metadata={"strategy_id": "debug_sparse_heavy"},
        )
        results = router.route(outcome)

        assert results["strategy_evolver"] is True
        strategy_evolver.record_outcome.assert_called_once_with(
            "debug_sparse_heavy",
            "Why is retrieval missing symbols?",
            0.8,
        )
