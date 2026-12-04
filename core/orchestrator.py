"""
Orchestrator
------------
Coordinates retrieval and generation into a single answer pipeline.

Non-programmer explanation:
This is the conductor of the orchestra.
It tells each component when to play:
1. Retrieval engine finds relevant code.
2. Runtime sends that code + your question to the LLM.
3. You get an answer grounded in real code.
"""

import concurrent.futures
from dataclasses import dataclass
from typing import List, Optional

from .context_builder import GROUNDED_SYSTEM_PROMPT, format_passages, sources_list
from .retrieval_engine import RetrievalEngine
from .runtime import DEFAULT_SYSTEM_PROMPT, Runtime


def grounded_generate(runtime, question: str, chunks: List[dict]) -> str:
    """Generate from retrieved chunks, shown to the model numbered and labelled.

    Each chunk is passed as "[n] where it is from" + its text, so the model
    can cite what it used; the chunks used to be passed bare, with no way
    to tell one source from another.  A runtime still on the built-in
    prompt gets the citing instructions; a prompt the caller configured is
    left alone.
    """
    blocks = format_passages(chunks)
    if getattr(runtime, "_system_prompt", None) == DEFAULT_SYSTEM_PROMPT:
        return runtime.generate(question, blocks, system_prompt=GROUNDED_SYSTEM_PROMPT)
    return runtime.generate(question, blocks)


@dataclass
class AnswerResult:
    """Structured response from the orchestrator."""
    answer: str
    sources: List[str]
    chunk_count: int
    chunks: Optional[List[dict]] = None
    # "[n] label" for each chunk, numbered as the model saw them
    citations: Optional[List[str]] = None


class Orchestrator:
    """
    Single entry point for answering questions.
    Composes retrieval + generation with source tracking.
    """

    def __init__(self, retriever: RetrievalEngine, runtime: Runtime,
                 timeout: float = 300.0):
        self.retriever = retriever
        self.runtime = runtime
        self._timeout = timeout

    def answer(self, question: str) -> AnswerResult:
        """
        End-to-end: retrieve context, generate answer, return with sources.

        Timeout enforcement relies on HTTP client timeouts set on the
        retriever and runtime.  The ThreadPoolExecutor wrapper provides a
        secondary safety net but cannot forcibly stop a blocking call --
        the worker thread will complete in the background if the HTTP
        client timeout fires first.
        """
        # No "with" block: its exit calls shutdown(wait=True), which would
        # block on the still-running worker and defeat the timeout.
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self._answer_sync, question)
        try:
            return future.result(timeout=self._timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(
                f"Pipeline exceeded {self._timeout}s timeout"
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _answer_sync(self, question: str) -> AnswerResult:
        """Synchronous answer pipeline (runs inside timeout wrapper)."""
        chunks = self.retriever.retrieve(question)

        if not chunks:
            return AnswerResult(
                answer="No relevant code found in the index.",
                sources=[],
                chunk_count=0,
            )

        sources = list({c.get("source_path", "unknown") for c in chunks})

        response = grounded_generate(self.runtime, question, chunks)

        return AnswerResult(
            answer=response,
            sources=sorted(sources),
            chunk_count=len(chunks),
            chunks=chunks,
            citations=sources_list(chunks),
        )
