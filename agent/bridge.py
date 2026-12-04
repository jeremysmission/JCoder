"""
Agent <-> Self-Learning Bridge: connects the autonomous agent to JCoder's
self-learning pipeline. Completed tasks feed back into experience replay,
telemetry, meta-cognitive strategy selection, and active learning.
Every self-learning module is optional -- degrades gracefully.
"""
from __future__ import annotations
import hashlib, logging, time
from typing import Any, Callable, Dict, List, Optional, Tuple
from agent.core import Agent, AgentResult
from core.outcome_verification import OutcomeEvidence, OutcomeVerifier, evaluate_outcome, verified_reward

log = logging.getLogger(__name__)

# Self-learning imports (all optional)
try: from core.telemetry import TelemetryStore, QueryEvent
except ImportError: TelemetryStore = QueryEvent = None  # type: ignore[assignment,misc]
try: from core.experience_replay import ExperienceStore
except ImportError: ExperienceStore = None  # type: ignore[assignment,misc]
try: from core.active_learner import ActiveLearner
except ImportError: ActiveLearner = None  # type: ignore[assignment,misc]
try: from core.meta_cognitive import MetaCognitiveController, classify_query
except ImportError: MetaCognitiveController = classify_query = None  # type: ignore[assignment,misc]
try: from core.smart_orchestrator import SmartOrchestrator
except ImportError: SmartOrchestrator = None  # type: ignore[assignment,misc]
try: from core.corrective_retrieval import CorrectiveRetriever
except ImportError: CorrectiveRetriever = None  # type: ignore[assignment,misc]
try: from core.knowledge_graph import CodeKnowledgeGraph
except ImportError: CodeKnowledgeGraph = None  # type: ignore[assignment,misc]
try: from core.prompt_evolver import PromptEvolver
except ImportError: PromptEvolver = None  # type: ignore[assignment,misc]
try: from core.adversarial_self_play import AdversarialSelfPlay
except ImportError: AdversarialSelfPlay = None  # type: ignore[assignment,misc]
try: from core.rapid_digest import RapidDigester
except ImportError: RapidDigester = None  # type: ignore[assignment,misc]
try: from core.stigmergy import StigmergicBooster
except ImportError: StigmergicBooster = None  # type: ignore[assignment,misc]
try: from core.cascade import ModelCascade
except ImportError: ModelCascade = None  # type: ignore[assignment,misc]
try: from core.config import load_config
except ImportError: load_config = None  # type: ignore[assignment,misc]
try: from agent.llm_backend import create_backend
except ImportError: create_backend = None  # type: ignore[assignment,misc]
try: from agent.memory import AgentMemory
except ImportError: AgentMemory = None  # type: ignore[assignment,misc]
try: from core.procedural_memory import ProceduralMemory, ProceduralExperience
except ImportError: ProceduralMemory = ProceduralExperience = None  # type: ignore[assignment,misc]
try: from core.quality_diversity import QualityDiversityArchive, QDSolution, compute_behavior
except ImportError: QualityDiversityArchive = QDSolution = compute_behavior = None  # type: ignore[assignment,misc]
try: from core.continual_learner import ContinualLearner
except ImportError: ContinualLearner = None  # type: ignore[assignment,misc]
try: from core.self_learning_pipeline import SelfLearningPipeline
except ImportError: SelfLearningPipeline = None  # type: ignore[assignment,misc]
try: from core.star_reasoner import STaRReasoner
except ImportError: STaRReasoner = None  # type: ignore[assignment,misc]
try: from core.best_of_n import BestOfNGenerator
except ImportError: BestOfNGenerator = None  # type: ignore[assignment,misc]
try: from core.reflection import ReflectionEngine
except ImportError: ReflectionEngine = None  # type: ignore[assignment,misc]

from agent.bridge_learning import BridgeLearningMixin, tool_sequence
from agent.bridge_playbook import BridgePlaybookMixin
from agent.bridge_strategies import AGENT_RETRIEVAL_CONFIDENCE, BridgeStrategyMixin


class AgentBridge(BridgeStrategyMixin, BridgeLearningMixin, BridgePlaybookMixin):
    """Connects the agent to JCoder's self-learning pipeline."""

    def __init__(self, agent: Agent, telemetry: Optional[Any] = None,
                 experience_store: Optional[Any] = None,
                 active_learner: Optional[Any] = None,
                 meta_cognitive: Optional[Any] = None,
                 memory: Optional[Any] = None,
                 procedural_memory: Optional[ProceduralMemory] = None,
                 qd_archive: Optional[Any] = None,
                 continual_learner: Optional[Any] = None,
                 pipeline: Optional[Any] = None,
                 smart_orchestrator: Optional[Any] = None,
                 cascade: Optional[Any] = None,
                 cycle_marker: Optional[Any] = None,
                 learned_context: bool = False,
                 playbook: Optional[Any] = None,
                 distiller: Optional[Any] = None,
                 playbook_in_prompt: bool = True,
                 outcome_verifier: Optional[OutcomeVerifier] = None):
        self.agent = agent
        # core.learning_digest.CycleMarker: when the last study cycle ran.
        self.cycle_marker = cycle_marker
        # Whether prime_agent() shows the agent what earlier runs learned.
        self.learned_context_enabled = bool(learned_context)
        # core.playbook.PlaybookStore and core.lesson_distiller.LessonDistiller:
        # checked lessons go in front of the agent, each run proposes new ones.
        self.playbook = playbook
        self.distiller = distiller
        self.playbook_in_prompt = bool(playbook_in_prompt)
        self.outcome_verifier = outcome_verifier
        self._playbook_shown: List[int] = []
        self.telemetry = telemetry
        self.experience = experience_store
        self.active = active_learner
        self.meta = meta_cognitive
        self.memory = memory
        self.procedural_memory = procedural_memory
        self.qd_archive = qd_archive
        self.continual_learner = continual_learner
        self.pipeline = pipeline
        self.smart_orchestrator = smart_orchestrator
        self.cascade = cascade
        active = [n for n, m in [("telemetry", telemetry), ("experience", experience_store),
                  ("active", active_learner), ("meta_cog", meta_cognitive),
                  ("memory", memory), ("procedural_memory", procedural_memory),
                  ("qd_archive", qd_archive), ("continual_learner", continual_learner),
                  ("pipeline", pipeline), ("smart_orchestrator", smart_orchestrator),
                  ("cascade", cascade)] if m]
        log.info("AgentBridge: modules active: %s", active or "(none)")

    def on_task_complete(self, task: str, result: AgentResult) -> None:
        """Called after agent finishes. Feeds data back to self-learning."""
        evidence = getattr(result, "verification", None)
        if self.outcome_verifier is not None or not isinstance(evidence, OutcomeEvidence):
            evidence = evaluate_outcome(self.outcome_verifier, task, result)
        result.verification = evidence
        reward = verified_reward(evidence)
        tid = hashlib.sha256(f"{task}:{time.time()}".encode()).hexdigest()[:12]
        # Telemetry
        if self.telemetry and QueryEvent:
            try:
                self.telemetry.log(QueryEvent(
                    query_id=tid, query_text=task[:500], timestamp=time.time(),
                    generation_latency_ms=result.total_elapsed_s * 1000,
                    chunk_ids=[s.tool_name for s in result.steps],
                    answer_snippet=result.summary[:500],
                    confidence=reward, outcome_verdict=evidence.verdict,
                    verifier_id=evidence.verifier_id,
                    outcome_independent=evidence.independent))
            except Exception as exc: log.warning("Telemetry: %s", exc)
        # Experience replay (successes and failures)
        if self.experience and reward is not None:
            try:
                confidence = reward
                if reward == 1.0:
                    stored = self.experience.store(
                        exp_id=tid, query=task, answer=result.summary,
                        source_files=self._extract_source_files(result),
                        confidence=confidence, verification=evidence)
                else:
                    # negative=True: kept as a failure (never served as an
                    # example to imitate) and exempt from the quality gate,
                    # which used to reject every failed task unseen.
                    stored = self.experience.store(
                        exp_id=tid, query=task,
                        answer=f"[FAIL] {result.summary}",
                        source_files=self._extract_source_files(result),
                        confidence=confidence, negative=True, verification=evidence)
                if stored is False:
                    # The store has its own quality gate (minimum confidence,
                    # length, code-like content); say so instead of assuming
                    # the experience was kept.
                    log.debug("Experience not stored (rejected by the store's "
                              "quality gate): confidence=%.2f", confidence)
            except Exception as exc: log.warning("Experience: %s", exc)
        # Meta-cognitive outcome
        if reward is not None and self.meta and hasattr(self.meta, "report_outcome"):
            try:
                # "agent" is a bookkeeping arm of its own: the tool loop is
                # not one of the pipeline strategies the controller samples,
                # so its outcome must not be credited to any of those.
                self.meta.report_outcome(task, "agent",
                    reward,
                    latency_ms=result.total_elapsed_s * 1000)
            except Exception as exc: log.warning("Meta-cog: %s", exc)
        # Active learner (borderline tasks get frontier scoring)
        if self.active and hasattr(self.active, "score_queries"):
            try:
                # Missing evidence is an unresolved candidate, not an observed
                # failure or a fabricated high-confidence success.
                self.active.score_queries([task], None if reward is None else [reward])
            except Exception as exc: log.warning("Active learner: %s", exc)
        # Agent memory (store successful task results for future recall)
        if reward == 1.0 and self.memory and hasattr(self.memory, "ingest_task_result"):
            try:
                self.memory.ingest_task_result(task=task, result=result)
            except Exception as exc: log.warning("Agent memory: %s", exc)
        if reward is not None and self.procedural_memory and ProceduralExperience is not None:
            try:
                # Keyed by the task alone.  The key used to include the
                # result summary, which is not known before a run, so
                # nothing stored could ever be looked up again.  The action
                # is the procedure that was followed (the tool sequence).
                state_key = getattr(self.procedural_memory, "state_key", None)
                state_hash = (state_key(task) if callable(state_key) else
                              hashlib.sha256(task.encode()).hexdigest())
                self.procedural_memory.store(
                    ProceduralExperience(
                        state_hash=state_hash,
                        action=tool_sequence(result),
                        outcome=result.summary,
                        success=reward == 1.0,
                        metadata={"iterations": result.iterations,
                                  "tokens": result.total_input_tokens + result.total_output_tokens,
                                  "verification": evidence.to_dict()},
                    )
                )
            except Exception as exc:
                log.warning("Procedural memory: %s", exc)
        # Quality-diversity archive
        if reward is not None and self.qd_archive and QDSolution is not None and compute_behavior is not None:
            try:
                sig = classify_query(task) if classify_query else None
                if sig:
                    behavior = compute_behavior(
                        query_complexity=sig.complexity,
                        answer_type=sig.query_type,
                        # Same neutral value select_strategy() looks up
                        # with: the tool loop measures no retrieval
                        # confidence, and the outcome is already the fitness.
                        retrieval_confidence=AGENT_RETRIEVAL_CONFIDENCE,
                    )
                    fitness = reward
                    self.qd_archive.add(QDSolution(
                        config={"strategy": "agent",
                                "iterations": result.iterations},
                        fitness=fitness, behavior=behavior))
            except Exception as exc:
                log.warning("QD archive: %s", exc)
        # Playbook: credit the lessons this run was shown, distil new ones.
        self.learn_lessons(task, result)
        # Keep the append-only stores within their declared limits.
        self.maintain()

    def suggest_next_study(self) -> Optional[str]:
        """Ask active_learner what the agent should study next.
        Filters out topics the agent already has strong memory of."""
        if not self.active or not hasattr(self.active, "top_learning_opportunities"):
            return None
        try:
            opps = self.active.top_learning_opportunities(limit=5)
            if not opps:
                return None
            for t in opps:
                query = t.get("query", "")
                # Skip topics the memory already covers well
                if self.memory and query:
                    try:
                        if self._memory_covers(query):
                            log.debug("Skipping known topic: %s", query[:80])
                            continue
                    except Exception:
                        log.debug("Memory search unavailable for study suggestion", exc_info=True)
                return (f"Study topic (value={t.get('learning_value', 0):.2f}, "
                        f"uncertainty={t.get('uncertainty', 0):.2f}): {query}")
            return None  # all suggestions already known
        except Exception as exc:
            log.warning("Study suggestion failed: %s", exc)
            return None

    def get_memory_stats(self) -> Dict[str, Any]:
        """Return statistics from the agent's memory, or empty dict if unavailable."""
        if not self.memory or not hasattr(self.memory, "stats"):
            return {}
        try:
            return self.memory.stats()
        except Exception as exc:
            log.warning("Memory stats failed: %s", exc)
            return {}

    def check_regression(self, config: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Run continual learner regression check. Returns check result or None."""
        if not self.continual_learner or not hasattr(self.continual_learner, "check_regression"):
            return None
        try:
            check = self.continual_learner.check_regression(config=config)
            if not check.passed:
                log.warning("Regression detected in: %s", check.failed_capabilities)
            return {
                "passed": check.passed,
                "failed": check.failed_capabilities,
                "scores": check.scores,
                "baselines": check.baselines,
            }
        except Exception as exc:
            log.warning("Regression check failed: %s", exc)
            return None

    def pipeline_health(self) -> Dict[str, Any]:
        """Get self-learning pipeline health report."""
        if not self.pipeline or not hasattr(self.pipeline, "system_health"):
            return {}
        try:
            return self.pipeline.system_health()
        except Exception as exc:
            log.warning("Pipeline health failed: %s", exc)
            return {}

    def wrap_rag_callback(self, base_cb: Callable[[str], str]) -> Callable[[str], str]:
        """Wrap a RAG callback with telemetry logging."""
        def wrapped(query: str) -> str:
            t0 = time.time()
            answer = base_cb(query)
            if self.telemetry and QueryEvent:
                try:
                    qid = hashlib.sha256(f"rag:{query}:{t0}".encode()).hexdigest()[:12]
                    self.telemetry.log(QueryEvent(
                        query_id=qid, query_text=f"[rag_tool] {query[:450]}",
                        timestamp=t0, retrieval_latency_ms=(time.time() - t0) * 1000,
                        answer_snippet=(answer or "")[:500], confidence=None))
                except Exception as exc: log.debug("RAG telemetry: %s", exc)
            return answer
        return wrapped

    def get_agent_trajectory(self, result: AgentResult) -> Dict[str, Any]:
        """Convert AgentResult into a trajectory dict for experience replay."""
        steps = [{"action": f"{s.tool_name}({_summarize_args(s.tool_args)})",
                  "observation": s.tool_result[:300], "success": s.tool_success}
                 for s in result.steps]
        return {"task": "",  # caller fills
                "steps": steps,
                "outcome": "success" if result.success else "failure",
                "summary": result.summary[:500],
                "tokens": {"input": result.total_input_tokens,
                           "output": result.total_output_tokens,
                           "total": result.total_input_tokens + result.total_output_tokens},
                "iterations": result.iterations,
                "elapsed_s": round(result.total_elapsed_s, 2)}

    @staticmethod
    def _extract_source_files(result: AgentResult) -> List[str]:
        """Pull file paths touched by file tools."""
        paths = set()
        for s in result.steps:
            if s.tool_name in ("read_file", "write_file", "edit_file") and s.tool_success:
                p = s.tool_args.get("path", "")
                if p: paths.add(p)
        return sorted(paths)


# ---------------------------------------------------------------------------
# Adapters (Finding 1 fix: bridge stack shape mismatch)
# ---------------------------------------------------------------------------

class _BackendRuntimeAdapter:
    """Adapts an agent LLM backend to the Runtime.generate() interface.

    SelfLearningPipeline calls runtime.generate(question, context_chunks).
    The agent backend exposes backend.chat(messages, tools, ...).
    """

    def __init__(self, backend: Any):
        self._backend = backend

    def generate(
        self,
        question: str,
        context_chunks: List[str],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        ctx = "\n\n".join(context_chunks[:10]) if context_chunks else ""
        user_content = f"{question}\n\nContext:\n{ctx}" if ctx else question
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})
        kwargs: Dict[str, Any] = {"tools": []}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        resp = self._backend.chat(messages, **kwargs)
        # content is None when the model answered with tool calls or nothing
        return getattr(resp, "content", "") or ""

    def close(self) -> None:
        pass


class _FederatedRetrieverAdapter:
    """Adapts FederatedSearch to the RetrievalEngine.retrieve() interface.

    SelfLearningPipeline calls retriever.retrieve(query) -> List[Dict].
    FederatedSearch exposes search(query, top_k, indexes) and embeds the
    query itself, so no vector is passed in.  (``embedder`` is accepted for
    callers that still pass one; it is not used.)

    Each returned dict is the chunk's metadata plus, as
    ``RetrievalEngine._retrieve_federated`` produces:

    * ``id``              -- the chunk's own id, else a hash of its content
                             (stable across queries; a result position is not)
    * ``federated_index`` -- which index the chunk came from
    * ``federated_score`` -- the raw rank-fusion (RRF) score.  It is not a
                             similarity: a perfect match scores about 0.016.
    * ``score``           -- that score relative to the best hit of this
                             search (1.0 = best), for callers that order or
                             boost by score.
    """

    def __init__(self, federated: Any, embedder: Any = None, top_k: int = 10):
        self._federated = federated
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        try:
            results = self._federated.search(query, top_k=self._top_k) or []
        except Exception as exc:
            # Logged as a warning: at debug level a wrong call signature made
            # every retrieval return [] without anyone noticing.
            log.warning("Federated retriever failed: %s", exc)
            return []

        def raw_score(result: Any) -> float:
            try:
                return float(getattr(result, "score", 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        best = max((raw_score(r) for r in results), default=0.0)
        chunks: List[Dict[str, Any]] = []
        for r in results:
            metadata = getattr(r, "metadata", None)
            meta = dict(metadata) if isinstance(metadata, dict) else {}
            content = getattr(r, "content", "") or meta.get("content") or ""
            index_name = getattr(r, "index_name", "") or ""
            meta["content"] = content
            meta.setdefault("source_path", getattr(r, "source", "") or "")
            meta["id"] = str(
                meta.get("id") or meta.get("chunk_id")
                or getattr(r, "chunk_id", "")
                or _content_id(index_name, content))
            meta["federated_index"] = index_name
            meta["federated_score"] = raw_score(r)
            meta["score_kind"] = "rank_fusion"
            meta["score"] = round(raw_score(r) / best, 6) if best > 0 else 0.0
            chunks.append(meta)
        return chunks


def _content_id(index_name: str, content: str) -> str:
    """Stable id for a chunk that carries none: index name + content hash."""
    digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
    return f"{index_name}:{digest[:16]}"


def _reflection_score_fn(reflection: Any) -> Callable[[str, List[Any], str], float]:
    """Adapt a ReflectionEngine to BestOfNGenerator's ``reflection_fn``.

    BestOfN calls ``fn(question, context_chunks, candidate) -> 0..1`` with the
    chunks as plain strings; the engine wants dicts.  Only the two checks
    that depend on the candidate are run (support and usefulness, in the
    engine's own 4:3 weighting): chunk relevance is the same for every
    candidate, so scoring it per candidate would only add model calls.
    """
    def score(question: str, context_chunks: List[Any], candidate: str) -> float:
        chunks = [
            c if isinstance(c, dict) else {"content": str(c), "source_path": "context"}
            for c in (context_chunks or [])
        ]
        supported = float(reflection.score_support(candidate, chunks))
        useful = float(reflection.score_usefulness(question, candidate))
        return max(0.0, min(1.0, (0.4 * supported + 0.3 * useful) / 0.7))
    return score

# ---------------------------------------------------------------------------
# Lazy compatibility wrappers for bridge_factory exports.
# ---------------------------------------------------------------------------

def create_wired_agent(*args, **kwargs):
    """Compatibility wrapper that avoids an import cycle at module import time."""
    from agent.bridge_factory import create_wired_agent as _create_wired_agent

    return _create_wired_agent(*args, **kwargs)


def _try_init_continual(*args, **kwargs):
    """Compatibility wrapper that avoids an import cycle at module import time."""
    from agent.bridge_factory import _try_init_continual as _factory_try_init_continual

    return _factory_try_init_continual(*args, **kwargs)


def _summarize_args(args: Dict[str, Any], max_len: int = 80) -> str:
    parts = []
    for k, v in args.items():
        s = str(v)
        parts.append(f"{k}={s[:37]}..." if len(s) > 40 else f"{k}={s}")
    joined = ", ".join(parts)
    return joined[:max_len - 3] + "..." if len(joined) > max_len else joined
