"""
Retrieval Engine
----------------
Combines embedding, hybrid search, and reranking into one pipeline.
Optionally uses FederatedSearch to query multiple FTS5 indexes at once.

Non-programmer explanation:
This is the part that:
1) Converts your question into a fingerprint (embedding).
2) Runs both vector and keyword search (hybrid).
   -- Or, if federated search is wired in, searches ALL indexes at once.
3) Re-scores the top results with a smarter model (reranker).
4) Returns the best code chunks for the LLM to read.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional

from .context_builder import ContextOptions, build_context
from .index_engine import IndexEngine
from .interfaces import IEmbedder, IReranker

if TYPE_CHECKING:
    from .federated_search import FederatedSearch

log = logging.getLogger(__name__)


class RetrievalEngine:
    """
    Orchestrates: embed query -> hybrid search -> rerank -> return top chunks.

    When a FederatedSearch instance is provided, retrieve() fans out across
    all registered FTS5 indexes instead of hitting a single IndexEngine.
    Single-index mode is preserved as the default.
    """

    # Defaults for the optional stages, so an engine put together piece by
    # piece (tests, adapters) behaves like one built without them.
    context_options = None
    local_rerank = False

    def __init__(
        self,
        embedder: IEmbedder,
        index: IndexEngine,
        reranker: Optional[IReranker] = None,
        top_k: int = 50,
        rerank_top_n: int = 10,
        federated: Optional[FederatedSearch] = None,
        context_options: Optional[ContextOptions] = None,
        local_rerank: bool = False,
    ):
        self.embedder = embedder
        self.index = index
        self.reranker = reranker
        self.top_k = top_k
        self.rerank_top_n = rerank_top_n
        self.federated = federated
        # None keeps the plain "top N in rank order" behaviour.  With
        # options, results are diversified, widened with their neighbouring
        # passages and ordered for the prompt (core/context_builder.py).
        self.context_options = context_options
        # Cross-encoder rerank in this process (FlashRank on the CPU) for
        # paths that have no reranker server.
        self.local_rerank = local_rerank

    def retrieve(self, query: str) -> List[Dict]:
        """
        Full retrieval pipeline: embed -> search -> rerank.

        If a FederatedSearch is wired in and has indexes registered,
        it is used instead of the single-index path. Results are converted
        to the same List[Dict] format callers expect.
        """
        if self.federated and self.federated.list_indexes():
            return self._retrieve_federated(query)
        return self._retrieve_single(query)

    def _retrieve_single(self, query: str) -> List[Dict]:
        """Original single-index path: embed -> hybrid search -> rerank."""
        # Step 1: Embed the query (skipped when the index has no vectors to
        # compare it with: no model or server is touched for a keyword index)
        query_vector = None
        if getattr(self.index, "has_vectors", True) is not False:
            prefix = getattr(self.index, "query_prefix", "")
            prefix = prefix if isinstance(prefix, str) else ""
            query_vector = self.embedder.embed_single(prefix + query)

        # Step 2: Hybrid search (FAISS vectors + FTS5 keywords)
        candidates = self.index.hybrid_search(query_vector, query, self.top_k)

        if not candidates:
            return []

        document_index = getattr(self.index, "is_document_index", False) is True
        pool = self._pool_size()

        # Step 3: Rerank if available
        if self.reranker and self.reranker.enabled:
            docs = [c[1].get("content", "") for c in candidates]
            try:
                reranked = self.reranker.rerank(query, docs, pool)
            except Exception as exc:
                # Reranking is an optional refinement: a reranker outage
                # must not throw away the candidates already retrieved.
                log.warning("Reranker failed, using fused order: %s", exc)
            else:
                return self._finish(
                    [candidates[idx][1] for idx, _score in reranked], self.index.neighbors
                    if document_index else None)

        metas = [meta for _score, meta in candidates]
        if document_index:
            # hybrid_search reranks older indexes itself; a document index
            # leaves it to this level so it happens once.
            metas = self._local_rerank(query, metas, pool)
        return self._finish(metas, self.index.neighbors if document_index else None)

    def _pool_size(self) -> int:
        """How many reranked candidates to keep before the final selection."""
        if self.context_options is None:
            return self.rerank_top_n
        return max(self.rerank_top_n * 3, 20)

    def _local_rerank(self, query: str, metas: List[Dict], keep: int) -> List[Dict]:
        """Cross-encoder rerank in this process, when enabled and available."""
        if not self.local_rerank or len(metas) < 2:
            return metas
        from .fusion import rerank_candidates
        reranked = rerank_candidates(query, [(0.0, m) for m in metas], keep)
        return [meta for _score, meta in reranked]

    def _finish(self, metas: List[Dict], fetch) -> List[Dict]:
        """Final selection: plain top N, or the context builder."""
        if self.context_options is None:
            return metas[: self.rerank_top_n]

        def neighbours(meta: Dict, before: int, after: int) -> List[Dict]:
            return fetch(meta, before, after) if fetch is not None else []

        return build_context(metas, self.rerank_top_n, self.context_options,
                             neighbours if fetch is not None else None)

    def _retrieve_federated(self, query: str) -> List[Dict]:
        """Federated path: fan out across all registered FTS5 indexes."""
        results = self.federated.search(query, top_k=self.top_k)
        if not results:
            return []

        # Convert SearchResult objects to the metadata dicts callers expect
        candidates = []
        for sr in results:
            meta = dict(sr.metadata) if sr.metadata else {}
            meta.setdefault("content", sr.content)
            meta.setdefault("source_path", sr.source)
            meta["federated_index"] = sr.index_name
            meta["federated_score"] = sr.score
            # Rank-fusion scores say where a chunk ranked, not how relevant it
            # is: the best possible hit scores about 1/60.  Consumers must not
            # compare them with a 0-1 relevance threshold.
            meta["score_kind"] = "rank_fusion"
            candidates.append(meta)

        fetch = getattr(self.federated, "neighbors", None)
        fetch = fetch if callable(fetch) else None
        pool = self._pool_size()

        # Rerank across the merged results if available
        if self.reranker and self.reranker.enabled:
            docs = [c.get("content", "") for c in candidates]
            try:
                reranked = self.reranker.rerank(query, docs, pool)
            except Exception as exc:
                log.warning("Reranker failed, using fused order: %s", exc)
            else:
                return self._finish([candidates[idx] for idx, _score in reranked], fetch)

        return self._finish(self._local_rerank(query, candidates, pool), fetch)
