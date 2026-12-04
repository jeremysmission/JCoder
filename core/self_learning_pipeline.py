"""
Modular Answer and Outcome-Feedback Pipeline
-------------------------------------------
Coordinates optional query-time modules:

1. Meta-Cognitive Controller -- decides which strategy per query
2. Smart Orchestrator -- retrieval + generation + reflection
3. STaR Reasoner -- bootstrapped reasoning chains
4. Best-of-N Generator -- multi-candidate verification
5. Stigmergic Booster -- retrieval ranking feedback
6. Experience Replay -- bounded prompt examples, with failures kept separate
7. Telemetry -- query diagnostics
8. Active Learner -- query uncertainty heuristic
9. Continual Learner -- health reporting only in this class

The loop:
    QUERY -> Meta-Cognitive Strategy Selection
          -> Strategy Execution (Standard / Corrective / Best-of-N / Cascade)
          -> Reflection + Confidence Scoring
          -> Stigmergy Deposit (pheromone feedback)
          -> Experience Storage (only determinate independent outcome evidence)
          -> Telemetry Logging
          -> Active Learning Scoring

This class does not run background evolution, prompt search, cascade routing,
or automatic regression/rollback. Those require separate host wiring. Reflection
is model self-assessment, not verified correctness. Learning rewards require an
explicit host outcome verifier; without one, answers and telemetry still work.

Each module can be independently disabled by passing None.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time

log = logging.getLogger(__name__)
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# Core modules
from core.runtime import Runtime
from core.retrieval_engine import RetrievalEngine
from core.outcome_verification import OutcomeEvidence, OutcomeVerifier, evaluate_outcome

# Self-learning modules (all optional)
try:
    from core.meta_cognitive import MetaCognitiveController, classify_query
except ImportError:
    MetaCognitiveController = None
    classify_query = None

try:
    from core.reflection import ReflectionEngine
except ImportError:
    ReflectionEngine = None

try:
    from core.corrective_retrieval import CorrectiveRetriever
except ImportError:
    CorrectiveRetriever = None

try:
    from core.best_of_n import BestOfNGenerator
except ImportError:
    BestOfNGenerator = None

try:
    from core.experience_replay import ExperienceStore
except ImportError:
    ExperienceStore = None

try:
    from core.stigmergy import StigmergicBooster
except ImportError:
    StigmergicBooster = None

try:
    from core.telemetry import TelemetryStore, QueryEvent
except ImportError:
    TelemetryStore = None
    QueryEvent = None

try:
    from core.star_reasoner import STaRReasoner
except ImportError:
    STaRReasoner = None

try:
    from core.active_learner import ActiveLearner
except ImportError:
    ActiveLearner = None

try:
    from core.continual_learner import ContinualLearner
except ImportError:
    ContinualLearner = None


@dataclass
class PipelineAnswer:
    """Full answer from the self-learning pipeline."""
    answer: str
    sources: List[str] = field(default_factory=list)
    chunk_count: int = 0
    confidence: float = 0.0
    strategy_used: str = "standard"
    reasoning: str = ""
    reflection: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    query_id: str = ""
    learning_value: float = 0.0  # how valuable this query is for learning
    selected_strategy: str = "standard"
    verification: OutcomeEvidence = field(default_factory=OutcomeEvidence)
    outcome_verified: bool = False
    module_errors: Dict[str, str] = field(default_factory=dict)
    confidence_source: str = "unmeasured"


class SelfLearningPipeline:
    """
    The master self-learning pipeline.

    Every query flows through this pipeline:
    1. Strategy selection (meta-cognitive)
    2. Retrieval (with optional stigmergy boost)
    3. Generation (strategy-dependent)
    4. Reflection + confidence scoring
    5. Feedback (pheromone deposit, experience storage, telemetry)

    Background learning is not scheduled by this class.
    """

    def __init__(
        self,
        retriever: RetrievalEngine,
        runtime: Runtime,
        # Optional self-learning modules
        meta_controller: Optional[Any] = None,
        reflection: Optional[Any] = None,
        corrective: Optional[Any] = None,
        best_of_n: Optional[Any] = None,
        experience: Optional[Any] = None,
        stigmergy: Optional[Any] = None,
        telemetry: Optional[Any] = None,
        star: Optional[Any] = None,
        active_learner: Optional[Any] = None,
        continual: Optional[Any] = None,
        # Config
        confidence_gate: float = 0.2,
        outcome_verifier: Optional[OutcomeVerifier] = None,
    ):
        if not math.isfinite(confidence_gate) or not 0 <= confidence_gate <= 1:
            raise ValueError("confidence_gate must be finite in [0, 1]")
        self.retriever = retriever
        self.runtime = runtime
        self.meta = meta_controller
        self.reflection = reflection
        self.corrective = corrective
        self.best_of_n = best_of_n
        self.experience = experience
        self.stigmergy = stigmergy
        self.telemetry = telemetry
        self.star = star
        self.active = active_learner
        self.continual = continual
        self.confidence_gate = confidence_gate
        self.outcome_verifier = outcome_verifier
        self._query_count = 0
        self._query_lock = threading.Lock()

    def answer(self, question: str) -> PipelineAnswer:
        """
        Full self-learning answer pipeline.

        The meta-cognitive controller selects the strategy.
        The strategy executes retrieval + generation.
        Reflection scores confidence.
        Feedback loops update all learning systems.
        """
        t0 = time.time()
        query_id = hashlib.sha256(
            f"{question}:{t0}".encode()
        ).hexdigest()[:12]
        with self._query_lock:
            self._query_count += 1

        # --- Step 1: Strategy Selection ---
        strategy = "standard"
        query_type = "explain"
        module_errors = {}
        if self.meta and classify_query:
            try:
                strategy, sig = self.meta.select_strategy(question)
                query_type = sig.query_type
            except Exception as exc:
                module_errors["meta_selection"] = type(exc).__name__

        # --- Step 2: Retrieval ---
        t_ret = time.time()
        corrective_ran = strategy == "corrective" and self.corrective is not None
        try:
            chunks, retrieval_meta = self._retrieve(question, strategy)
        except Exception as exc:
            if not corrective_ran:
                raise
            module_errors["corrective"] = type(exc).__name__
            corrective_ran = False
            chunks, retrieval_meta = self._retrieve(question, "standard")
        retrieval_ms = (time.time() - t_ret) * 1000

        if not chunks:
            return PipelineAnswer(
                answer="No relevant code found in the index.",
                query_id=query_id,
                strategy_used="corrective" if corrective_ran else "standard",
                selected_strategy=strategy,
                module_errors=module_errors,
                latency_ms=(time.time() - t0) * 1000,
            )

        # --- Step 3: Apply Stigmergy Boost ---
        if self.stigmergy:
            chunk_scores = [
                (c.get("id", ""), c.get("score", 0.0)) for c in chunks
            ]
            try:
                boosted = self.stigmergy.boost_scores(chunk_scores, query_type)
                id_to_rank = {cid: i for i, (cid, _) in enumerate(boosted)}
                chunks = sorted(chunks, key=lambda c: id_to_rank.get(c.get("id", ""), 999))
            except Exception as exc:
                module_errors["stigmergy_boost"] = type(exc).__name__

        # --- Step 4: Generation (strategy-dependent) ---
        t_gen = time.time()
        chunk_texts = [c.get("content", "") for c in chunks]
        sources = sorted({c.get("source_path", "unknown") for c in chunks})

        # Inject experience replay examples
        experience_prefix = ""
        exps = []
        shown_experiences = []  # the ones that really went into a prompt
        included_ids = []
        if self.experience:
            try:
                exps = self.experience.retrieve(question, top_k=2, verified_only=True)
                # Legacy formatters can still provide examples, but without
                # membership evidence we cannot attribute a later reward.
                if callable(getattr(type(self.experience), "format_as_examples_with_ids", None)):
                    experience_prefix, included_ids = self.experience.format_as_examples_with_ids(exps, max_chars=1000)
                else:
                    experience_prefix = self.experience.format_as_examples(exps, max_chars=1000)
            except Exception as exc:
                module_errors["experience_retrieval"] = type(exc).__name__
                experience_prefix = ""

        # The strategy that actually runs.  A selected strategy with no
        # module behind it ("cascade", or one whose module is not wired)
        # falls through to the standard path and must be credited as such.
        executed_strategy = "standard"
        if corrective_ran:
            executed_strategy = "corrective"

        def standard_generate():
            system_prompt = None
            if experience_prefix:
                system_prompt = experience_prefix + "\n\n" + (
                    "You are a code assistant. Answer using ONLY the "
                    "provided context."
                )
            return self.runtime.generate(question, chunk_texts, system_prompt=system_prompt)

        try:
            if strategy == "best_of_n" and self.best_of_n:
                executed_strategy = "best_of_n"
                result = self.best_of_n.generate(question, chunk_texts)
                response, reasoning = result.answer, ""
            elif strategy == "reflective" and self.star:
                executed_strategy = "reflective"
                reasoning, response = self.star.answer_with_reasoning(question, chunk_texts)
            else:
                response, reasoning = standard_generate(), ""
        except Exception as exc:
            if executed_strategy not in ("best_of_n", "reflective"):
                raise  # the required runtime itself failed
            module_errors[executed_strategy] = type(exc).__name__
            executed_strategy = "standard"
            response = standard_generate()
            reasoning = ""
        if experience_prefix and executed_strategy in ("standard", "corrective"):
            shown_experiences = [e for e in exps if e.exp_id in included_ids]

        gen_ms = (time.time() - t_gen) * 1000

        # --- Step 5: Reflection ---
        reflection_scores = {}
        confidence = retrieval_meta.get("confidence", 0.5)
        confidence_source = "retrieval_assessment" if corrective_ran else "unmeasured"

        if self.reflection:
            try:
                reflection_scores = self.reflection.full_reflection(
                    question, chunks, response
                )
                confidence = reflection_scores.get("confidence", confidence)
                confidence_source = "model_self_assessment"
                if reflection_scores.get("unparsed", 0):
                    confidence_source = "partial_model_self_assessment"
                    module_errors["reflection"] = "UnparsedScores"
            except Exception as exc:
                # Confidence stays at its unmeasured default (1.0 for plain
                # retrieval); the feedback loops below must not learn from it.
                module_errors["reflection"] = type(exc).__name__
                log.debug("Pipeline step failed: %s", exc)

        # A self-judge score is useful diagnostics, never independent outcome
        # evidence. Verify the exact raw candidate before adding display text.
        raw_response = response
        verification = evaluate_outcome(self.outcome_verifier, question, raw_response, chunks)
        reward = verification.reward
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence)
                or not 0 <= confidence <= 1):
            confidence = 0.0
            confidence_source = "unmeasured"
            module_errors["confidence"] = "InvalidScore"

        # --- Step 6: Confidence Gating ---
        if confidence < self.confidence_gate:
            response = (
                f"I found some code but I'm not confident "
                f"(confidence: {confidence:.0%}). "
                f"Here's my best attempt:\n\n{response}"
            )

        # --- Step 7: Feedback Loops ---
        success = reward == 1.0
        chunk_ids = [c.get("id", "") for c in chunks]

        # Stigmergy deposit
        if self.stigmergy and reward is not None:
            try:
                self.stigmergy.deposit(chunk_ids, query_type, success)
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        # Unknown outcomes are neither successes nor failures. Retain verified
        # failures separately for repair; never offer them as positive examples.
        if self.experience and reward is not None:
            try:
                self.experience.store(
                    exp_id=query_id,
                    query=question,
                    answer=raw_response,
                    source_files=sources,
                    confidence=reward,
                    negative=not success,
                    verification=verification,
                )
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        # Experience value: an example that was shown is credited with how
        # the answer it helped produce turned out.  Without this the
        # q_value part of the replay ranking stayed 0 for every experience.
        # Only a determinate host-verified reward counts; same-model reflection
        # and the unmeasured retrieval default cannot supply that reward.
        if shown_experiences and reward is not None:
            for exp in shown_experiences:
                try:
                    self.experience.update_q_value(exp.exp_id, reward)
                except Exception as exc:
                    log.debug("Pipeline step failed: %s", exc)

        # STaR: a reflective answer with a verified pass becomes an example
        # for later questions.  Only answer_with_reasoning runs here, and it
        # only reads the trace library, so without this nothing was ever
        # added to it.  record_trace applies the pass mark itself.
        if executed_strategy == "reflective" and reward is not None:
            try:
                self.star.record_trace(question, reasoning, raw_response, reward)
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        # Meta-cognitive outcome
        if self.meta and reward is not None:
            try:
                self.meta.report_outcome(
                    question, executed_strategy, reward,
                    latency_ms=(time.time() - t0) * 1000,
                )
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        # Telemetry
        learning_value = 0.0
        if self.telemetry and QueryEvent:
            try:
                event = QueryEvent(
                    query_id=query_id,
                    query_text=question,
                    timestamp=time.time(),
                    retrieval_latency_ms=retrieval_ms,
                    generation_latency_ms=gen_ms,
                    chunk_ids=chunk_ids,
                    source_files=sources,
                    answer_snippet=response[:500],
                    confidence=confidence if confidence_source != "unmeasured" else None,
                    reflection_relevant=reflection_scores.get("relevant", 0),
                    reflection_supported=reflection_scores.get("supported", 0),
                    reflection_useful=reflection_scores.get("useful", 0),
                    feedback="good" if reward == 1.0 else "bad" if reward == 0.0 else None,
                    outcome_verdict=verification.verdict,
                    verifier_id=verification.verifier_id,
                    outcome_independent=verification.independent,
                )
                self.telemetry.log(event)
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        # Active learning scoring
        if self.active:
            learning_value = 4.0 * confidence * (1.0 - confidence)

        total_ms = (time.time() - t0) * 1000

        return PipelineAnswer(
            answer=response,
            sources=sources,
            chunk_count=len(chunks),
            confidence=confidence,
            strategy_used=executed_strategy,
            selected_strategy=strategy,
            reasoning=reasoning,
            reflection=reflection_scores,
            latency_ms=total_ms,
            query_id=query_id,
            learning_value=learning_value,
            verification=verification,
            outcome_verified=reward is not None,
            module_errors=module_errors,
            confidence_source=confidence_source,
        )

    def _retrieve(
        self, question: str, strategy: str
    ) -> Tuple[List[Dict], Dict]:
        """Retrieval with strategy-dependent approach."""
        meta = {"confidence": 1.0, "strategy": strategy, "attempts": 1}

        if strategy == "corrective" and self.corrective:
            chunks, meta = self.corrective.retrieve(question)
        else:
            chunks = self.retriever.retrieve(question)

        return chunks, meta

    def system_health(self) -> Dict[str, Any]:
        """Generate a comprehensive health report of all subsystems."""
        report = {
            "queries_processed": self._query_count,
            "modules_active": [],
            "modules_inactive": [],
        }

        modules = {
            "meta_cognitive": self.meta,
            "reflection": self.reflection,
            "corrective": self.corrective,
            "best_of_n": self.best_of_n,
            "experience": self.experience,
            "stigmergy": self.stigmergy,
            "telemetry": self.telemetry,
            "star_reasoner": self.star,
            "active_learner": self.active,
            "continual_learner": self.continual,
        }

        for name, module in modules.items():
            if module is not None:
                report["modules_active"].append(name)
                # Get stats from modules that support it
                if hasattr(module, "stats"):
                    try:
                        report[f"{name}_stats"] = module.stats()
                    except Exception:
                        log.debug("Failed to get stats for module %s", name, exc_info=True)
            else:
                report["modules_inactive"].append(name)

        # Meta-cognitive strategy preferences
        if self.meta and hasattr(self.meta, "best_strategy_per_type"):
            try:
                report["strategy_preferences"] = (
                    self.meta.best_strategy_per_type()
                )
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        # Continual learning health
        if self.continual and hasattr(self.continual, "health_report"):
            try:
                report["continual_health"] = self.continual.health_report()
            except Exception as exc:
                log.debug("Pipeline step failed: %s", exc)

        return report
