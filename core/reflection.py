"""
Reflection Engine (Self-RAG)
----------------------------
Implements Self-RAG style reflection tokens for self-assessment.

Three reflection signals:
  ISREL  -- Are the retrieved chunks relevant to the query?
  ISSUP  -- Does the retrieved evidence support the generated answer?
  ISUSE  -- Is the final answer useful and complete?

Each produces a 0.0-1.0 confidence score. These signals drive:
- Corrective retrieval (re-query on low ISREL)
- Hallucination detection (low ISSUP)
- Quality gating (low ISUSE triggers fallback)
- Telemetry logging for feedback loops

Uses the same LLM endpoint as the main runtime (no extra model needed).
"""

from __future__ import annotations

import re
import threading
from typing import Dict, List, Optional, Tuple

from core.llm_text import strip_reasoning
from core.runtime import Runtime


# Lightweight prompts that extract a 0-10 score from the LLM.
# Kept short to minimize latency; the LLM only needs to output a number.

_ISREL_PROMPT = (
    "Rate 0-10 how relevant these code chunks are to the question. "
    "Output ONLY a single integer 0-10.\n\n"
    "Question: {question}\n\n"
    "Chunks:\n{chunks}\n\n"
    "Relevance score:"
)

_ISSUP_PROMPT = (
    "Rate 0-10 how well the evidence supports this answer. "
    "Output ONLY a single integer 0-10.\n\n"
    "Answer: {answer}\n\n"
    "Evidence:\n{chunks}\n\n"
    "Support score:"
)

_ISUSE_PROMPT = (
    "Rate 0-10 the overall quality and usefulness of this answer "
    "to the question. Output ONLY a single integer 0-10.\n\n"
    "Question: {question}\n\n"
    "Answer: {answer}\n\n"
    "Usefulness score:"
)

_SCORE_RE = re.compile(
    r"(?:I would rate this (?:a|an)\s+|(?:score|rating)\s*:\s*)?"
    r"(?P<value>\d+(?:\.\d+)?)"
    r"(?:\s*(?:/|out of)\s*(?P<scale>10))?[.!]?",
    re.IGNORECASE,
)


def _try_score(text: Optional[str]) -> Optional[float]:
    """Parse a 0-10 score from LLM output as 0.0-1.0; None when there is none."""
    # Digits inside a reasoning block are scratch work, not the score.
    # Judge instructions ask for one score. Do not scrape a convenient digit
    # from an error, a negative/out-of-range score, or a multi-score narrative.
    m = _SCORE_RE.fullmatch(strip_reasoning(text or "").strip())
    if m:
        token = m.group("value")
        value = float(token)
        if value > 10:
            return None
        if m.group("scale") is not None or "." not in token:
            return value / 10.0
        # A decimal such as "0.8" is already a 0-1 fraction; "7.5" is 0-10.
        return value if value <= 1.0 else value / 10.0
    return None


def _extract_score(text: Optional[str]) -> float:
    """Parse an integer 0-10 from LLM output, return as 0.0-1.0."""
    value = _try_score(text)
    return 0.5 if value is None else value  # default when parse fails


class ReflectionEngine:
    """
    Self-assessment engine using the project's existing LLM endpoint.
    Produces ISREL, ISSUP, ISUSE confidence scores (0.0-1.0).
    """

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self._tally = threading.local()

    def _score(self, raw: Optional[str]) -> float:
        """The judge's score; an unreadable reply counts 0.5 and is tallied."""
        value = _try_score(raw)
        if value is None:
            self._tally.unparsed = getattr(self._tally, "unparsed", 0) + 1
            return 0.5
        return value

    def score_relevance(self, question: str,
                        chunks: List[Dict]) -> float:
        """ISREL: Are chunks relevant to the query? Returns 0.0-1.0."""
        if not self._has_text(chunks):
            # Nothing retrieved is not "somewhat relevant": do not ask (an
            # unparseable reply would even score it 0.5).
            return 0.0
        chunk_text = self._format_chunks(chunks)
        prompt = _ISREL_PROMPT.format(question=question, chunks=chunk_text)
        raw = self.runtime.generate(
            question=prompt, context_chunks=[],
            system_prompt="You are a relevance evaluator. Output only a number.",
            temperature=0.0, max_tokens=8,
        )
        return self._score(raw)

    def score_support(self, answer: str,
                      chunks: List[Dict]) -> float:
        """ISSUP: Does evidence support the answer? Returns 0.0-1.0."""
        if not (answer or "").strip() or not self._has_text(chunks):
            # No answer, or no evidence: there is nothing to support.
            return 0.0
        chunk_text = self._format_chunks(chunks)
        prompt = _ISSUP_PROMPT.format(answer=answer, chunks=chunk_text)
        raw = self.runtime.generate(
            question=prompt, context_chunks=[],
            system_prompt="You are a factual support evaluator. Output only a number.",
            temperature=0.0, max_tokens=8,
        )
        return self._score(raw)

    def score_usefulness(self, question: str, answer: str) -> float:
        """ISUSE: Is the answer useful? Returns 0.0-1.0."""
        if not (answer or "").strip():
            # An empty answer is useless whatever a judge says about it.
            return 0.0
        prompt = _ISUSE_PROMPT.format(question=question, answer=answer)
        raw = self.runtime.generate(
            question=prompt, context_chunks=[],
            system_prompt="You are a quality evaluator. Output only a number.",
            temperature=0.0, max_tokens=8,
        )
        return self._score(raw)

    def full_reflection(self, question: str, chunks: List[Dict],
                        answer: str) -> Dict[str, float]:
        """
        Run all three reflection checks. Returns dict with keys:
        relevant, supported, useful, confidence (aggregate), and unparsed:
        how many of the three judge replies held no score (each then
        counts 0.5).  With all three unreadable the confidence is a
        placeholder, not a measurement.
        """
        self._tally.unparsed = 0
        rel = self.score_relevance(question, chunks)
        sup = self.score_support(answer, chunks)
        use = self.score_usefulness(question, answer)
        # Weighted aggregate: support matters most (hallucination guard)
        confidence = 0.3 * rel + 0.4 * sup + 0.3 * use
        return {
            "relevant": rel,
            "supported": sup,
            "useful": use,
            "confidence": round(confidence, 3),
            "unparsed": getattr(self._tally, "unparsed", 0),
        }

    @staticmethod
    def _has_text(chunks: List[Dict]) -> bool:
        return any(str(c.get("content") or "").strip() for c in chunks or [])

    @staticmethod
    def _format_chunks(chunks: List[Dict], max_chars: int = 2000) -> str:
        """Format chunks for reflection prompts, truncating to limit."""
        parts = []
        total = 0
        for c in chunks:
            text = str(c.get("content") or "")[:500]
            src = c.get("source_path", "?")
            part = f"[{src}]\n{text}"
            if total + len(part) > max_chars:
                break
            parts.append(part)
            total += len(part)
        return "\n---\n".join(parts) if parts else "(no chunks)"
