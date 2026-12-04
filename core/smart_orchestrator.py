"""
Smart Orchestrator (Self-Learning Pipeline)
--------------------------------------------
Drop-in replacement for Orchestrator that adds:

1. Corrective retrieval (CRAG) -- confidence-gated re-query
2. Self-RAG reflection -- ISREL/ISSUP/ISUSE scoring
3. Telemetry logging -- every query feeds the feedback loop
4. Confidence-based answer gating -- low confidence = honest "I don't know"

The standard Orchestrator is still available for production use.
SmartOrchestrator wraps it with self-learning capabilities that
can be enabled/disabled independently.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.context_builder import sources_list
from core.orchestrator import AnswerResult, Orchestrator, grounded_generate
from core.corrective_retrieval import CorrectiveRetriever
from core.reflection import ReflectionEngine
from core.retrieval_engine import RetrievalEngine
from core.runtime import Runtime
from core.telemetry import QueryEvent, TelemetryStore

logger = logging.getLogger(__name__)


@dataclass
class SmartAnswerResult(AnswerResult):
    """Extended answer result with self-assessment metadata."""
    confidence: float = 0.0
    reflection: Dict[str, float] = field(default_factory=dict)
    retrieval_strategy: str = "standard"
    retrieval_attempts: int = 1


class SmartOrchestrator:
    """
    Self-learning orchestrator. Wraps retrieval + generation with:
    - Corrective retrieval (CRAG pattern)
    - Self-RAG reflection scoring
    - Telemetry logging for feedback loops
    - Confidence gating

    Each feature can be independently disabled by passing None.
    """

    def __init__(
        self,
        retriever: RetrievalEngine,
        runtime: Runtime,
        timeout: float = 300.0,
        telemetry: Optional[TelemetryStore] = None,
        reflection: Optional[ReflectionEngine] = None,
        corrective: Optional[CorrectiveRetriever] = None,
        confidence_gate: float = 0.2,
        open_knowledge_fallback: bool = False,
        low_score_threshold: float = 0.15,
        feedback_router: Optional[Any] = None,
    ):
        self.retriever = retriever
        self.runtime = runtime
        self._timeout = timeout
        self.telemetry = telemetry
        self.reflection = reflection
        self.corrective = corrective
        self.confidence_gate = confidence_gate
        self.open_knowledge_fallback = open_knowledge_fallback
        self.low_score_threshold = low_score_threshold
        self.feedback_router = feedback_router

        # Fallback standard orchestrator for timeout wrapping
        self._base = Orchestrator(retriever, runtime, timeout)

    def answer(self, question: str) -> SmartAnswerResult:
        """
        Full self-learning answer pipeline:
        1. Corrective retrieval (if enabled)
        2. Generation
        3. Self-RAG reflection (if enabled)
        4. Confidence gating
        5. Telemetry logging
        """
        t0 = time.time()
        query_id = hashlib.sha256(
            f"{question}:{t0}".encode()).hexdigest()[:12]

        # --- Step 1: Retrieval (corrective or standard) ---
        t_ret = time.time()
        retrieval_meta = {}

        if self.corrective:
            chunks, retrieval_meta = self.corrective.retrieve(question)
        else:
            chunks = self.retriever.retrieve(question)
            retrieval_meta = {"strategy": "standard", "confidence": 1.0,
                              "attempts": 1}

        retrieval_ms = (time.time() - t_ret) * 1000

        if not chunks:
            if self.open_knowledge_fallback:
                return self._open_knowledge_answer(
                    query_id, question, retrieval_meta, retrieval_ms)
            result = SmartAnswerResult(
                answer="No relevant code found in the index.",
                sources=[], chunk_count=0,
                confidence=0.0,
                retrieval_strategy=retrieval_meta.get("strategy", "none"),
            )
            self._log_event(query_id, question, result, retrieval_ms, 0)
            self._route_feedback(question, result, retrieval_meta)
            return result

        # Open knowledge fallback: if all retrieved chunks score very low
        if self.open_knowledge_fallback and chunks:
            measured = retrieval_meta.get("confidence")
            if (self.corrective is not None
                    and getattr(self.corrective, "reflection", None) is not None
                    and isinstance(measured, (int, float))
                    and not isinstance(measured, bool)):
                # Corrective retrieval judged relevance with the reflection
                # engine: use that 0-1 score.  Raw retrieval scores are not
                # comparable with the threshold (rank-fusion scores never
                # exceed a few hundredths however good the match is).
                max_score = measured
            elif any(c.get("score_kind") == "rank_fusion" for c in chunks):
                # Federated search returned these.  Its scores are rank
                # positions (at most about 1/60), so comparing them with the
                # threshold sent every federated answer to open knowledge and
                # threw the retrieved context away.  Without a measured
                # relevance there is nothing to judge by: keep the chunks.
                max_score = None
            else:
                max_score = max(
                    (c.get("federated_score", c.get("score", 0.5)) for c in chunks),
                    default=0.0,
                )
            if max_score is not None and max_score < self.low_score_threshold:
                return self._open_knowledge_answer(
                    query_id, question, retrieval_meta, retrieval_ms)

        # --- Step 2: Generation ---
        t_gen = time.time()
        sources = sorted({c.get("source_path", "unknown") for c in chunks})
        response = grounded_generate(self.runtime, question, chunks)
        gen_ms = (time.time() - t_gen) * 1000

        # --- Step 3: Self-RAG reflection ---
        reflection_scores = {}
        confidence = retrieval_meta.get("confidence", 0.5)
        reflection_failed = False

        if self.reflection:
            try:
                reflection_scores = self.reflection.full_reflection(
                    question, chunks, response)
                confidence = reflection_scores.get("confidence", confidence)
            except Exception:
                reflection_failed = True
                logger.warning(
                    "Self-RAG reflection failed for query_id=%s, "
                    "proceeding without reflection scores",
                    query_id,
                    exc_info=True,
                )

        # --- Step 4: Confidence gating ---
        if confidence < self.confidence_gate:
            response = (
                f"I found some code but I'm not confident it answers your "
                f"question well (confidence: {confidence:.0%}). Here's my "
                f"best attempt:\n\n{response}"
            )

        result = SmartAnswerResult(
            answer=response,
            sources=sources,
            chunk_count=len(chunks),
            chunks=chunks,
            citations=sources_list(chunks),
            confidence=confidence,
            reflection=reflection_scores,
            retrieval_strategy=retrieval_meta.get("strategy", "standard"),
            retrieval_attempts=retrieval_meta.get("attempts", 1),
        )

        # --- Step 5: Telemetry ---
        self._log_event(
            query_id, question, result, retrieval_ms, gen_ms)
        # A failed reflection leaves confidence at its unmeasured default
        # (1.0 for plain retrieval); do not feed that back as an outcome.
        if not reflection_failed:
            self._route_feedback(question, result, retrieval_meta)

        return result

    def _log_event(self, query_id: str, question: str,
                    result: SmartAnswerResult,
                    retrieval_ms: float, gen_ms: float) -> None:
        """Log to telemetry store if available."""
        if not self.telemetry:
            return

        try:
            event = QueryEvent(
                query_id=query_id,
                query_text=question,
                timestamp=time.time(),
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=gen_ms,
                chunk_ids=[c.get("id", "") for c in (result.chunks or [])],
                chunk_scores=[],
                source_files=result.sources,
                answer_snippet=result.answer[:500],
                confidence=result.confidence,
                reflection_relevant=result.reflection.get("relevant", 0),
                reflection_supported=result.reflection.get("supported", 0),
                reflection_useful=result.reflection.get("useful", 0),
            )
            self.telemetry.log(event)
        except Exception:
            logger.warning(
                "Telemetry logging failed for query_id=%s",
                query_id,
                exc_info=True,
            )

    _OPEN_KNOWLEDGE_PREFIX = (
        "[Open Knowledge Mode] No indexed sources matched your question. "
        "This answer comes from the model's general knowledge and may not "
        "be specific to your codebase.\n\n"
    )

    _OPEN_KNOWLEDGE_SYSTEM_PROMPT = (
        "You are a code assistant. No indexed sources matched this question, "
        "so answer from your general knowledge. Say so plainly when you are "
        "not sure."
    )

    def _open_knowledge_answer(
        self,
        query_id: str,
        question: str,
        retrieval_meta: Dict,
        retrieval_ms: float,
    ) -> SmartAnswerResult:
        """Generate an answer without RAG context when retrieval fails.

        Uses the LLM's parametric knowledge with a clear disclaimer.
        """
        t_gen = time.time()
        # Without an explicit prompt the runtime default applies, which tells
        # the model to answer ONLY from the (here empty) context.
        response = self.runtime.generate(
            question, [], system_prompt=self._OPEN_KNOWLEDGE_SYSTEM_PROMPT)
        gen_ms = (time.time() - t_gen) * 1000

        result = SmartAnswerResult(
            answer=self._OPEN_KNOWLEDGE_PREFIX + response,
            sources=[],
            chunk_count=0,
            confidence=0.1,
            retrieval_strategy="open_knowledge_fallback",
            retrieval_attempts=retrieval_meta.get("attempts", 1),
        )
        self._log_event(query_id, question, result, retrieval_ms, gen_ms)
        self._route_feedback(question, result, retrieval_meta)
        return result

    def _route_feedback(
        self,
        question: str,
        result: SmartAnswerResult,
        retrieval_meta: Optional[Dict] = None,
    ) -> None:
        """Send the answer outcome into the compounding feedback loop."""
        if not self.feedback_router:
            return

        try:
            from core.feedback_router import Outcome

            metadata: Dict[str, Any] = {
                "source_files": list(result.sources),
                "retrieval_attempts": result.retrieval_attempts,
            }
            if retrieval_meta and retrieval_meta.get("strategy_id"):
                metadata["strategy_id"] = retrieval_meta["strategy_id"]

            outcome = Outcome(
                query=question,
                answer=result.answer,
                score=result.confidence,
                source="smart_orchestrator",
                category=result.retrieval_strategy,
                context_chunks=result.chunk_count,
                metadata=metadata,
            )
            self.feedback_router.route(outcome)
        except Exception:
            logger.warning(
                "Feedback routing failed for question=%r",
                question[:80],
                exc_info=True,
            )
