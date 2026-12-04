"""
Federated Search
----------------
Search across multiple IndexEngine instances and merge results with RRF.

Non-programmer explanation:
JCoder has several knowledge bases (Stack Overflow, code docs, personal
memory, etc.). This module runs one query across ALL of them at once,
then merges the rankings so the single best answer floats to the top
regardless of which index it came from.
"""

import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import recency as _recency
from .embedding_engine import EmbeddingEngine
from .index_engine import IndexEngine

log = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Single result from a federated search."""
    content: str
    source: str
    index_name: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _content_hash(text: str) -> str:
    """Fast 64-char hex digest for deduplication."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


class _SearchCache:
    """Thread-safe LRU cache for federated search results."""

    def __init__(self, maxsize: int = 128, ttl_s: float = 300.0):
        self._maxsize = maxsize
        self._ttl_s = ttl_s
        self._cache: Dict[str, Tuple[float, List]] = {}  # key -> (timestamp, results)
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[List]:
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            ts, results = entry
            if time.monotonic() - ts > self._ttl_s:
                del self._cache[key]
                return None
            return results

    def put(self, key: str, results: List) -> None:
        if self._maxsize <= 0:
            return
        with self._lock:
            if len(self._cache) >= self._maxsize:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                del self._cache[oldest_key]
            self._cache[key] = (time.monotonic(), results)

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()

    @staticmethod
    def make_key(query: str, top_k: int, indexes: Optional[List[str]]) -> str:
        raw = f"{query}|{top_k}|{sorted(indexes) if indexes else '*'}"
        return hashlib.sha256(raw.encode()).hexdigest()


class FederatedSearch:
    """Search across multiple IndexEngine instances with result fusion."""

    def __init__(
        self,
        embedding_engine: Optional[EmbeddingEngine] = None,
        rrf_k: int = 60,
        max_workers: int = 8,
        cache_maxsize: int = 128,
        cache_ttl_s: float = 300.0,
        min_quality: int = 0,
        recency: Optional[Dict[str, Any]] = None,
    ):
        # Recency bias, per index: {"indexes": [names] or "*",
        # "half_life_days": 30, "strength": 0.3, "floor": 0.25}.  Meant for
        # indexes whose content ages (agent memory, harvested research), not
        # for reference books.  None or no index names = off.
        self._recency = self._parse_recency(recency)
        self._indexes: Dict[str, IndexEngine] = {}
        self._weights: Dict[str, float] = {}
        self._embedder = embedding_engine
        self._rrf_k = rrf_k
        self._max_workers = max_workers
        self._min_quality = min_quality
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_lock = threading.Lock()
        self._cache = _SearchCache(maxsize=cache_maxsize, ttl_s=cache_ttl_s)
        # Index generations the cached results were computed against.
        self._cached_generations: tuple = ()

    # -- Index management --------------------------------------------------

    def add_index(self, name: str, index: IndexEngine, weight: float = 1.0):
        """Register an index for federated search.

        Weight controls how much this index's results are boosted in RRF.
        Example: agent_memory weight=1.5 prefers personal experience.
        """
        if weight <= 0:
            raise ValueError(f"Weight must be positive, got {weight}")
        self._indexes[name] = index
        self._weights[name] = weight
        self._cache.invalidate()

    def remove_index(self, name: str):
        """Unregister an index."""
        self._indexes.pop(name, None)
        self._weights.pop(name, None)
        self._cache.invalidate()

    # -- Search ------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 10,
        indexes: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """Search across all (or specified) indexes and merge results.

        1. Embed query once (if embedder available).
        2. Search each index independently via hybrid or FTS5-only.
        3. Apply per-index weight multipliers in RRF.
        4. Deduplicate by content hash.
        5. Return top_k ranked results.
        """
        # Results cached before an index was updated (add_vectors / save /
        # load bump IndexEngine._generation) must not be served afterwards.
        generations = self._index_generations()
        if generations != self._cached_generations:
            self._cache.invalidate()
            self._cached_generations = generations

        # Check cache first
        cache_key = self._cache.make_key(query, top_k, indexes)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        targets = self._resolve_targets(indexes)
        if not targets:
            return []

        query_vectors = self._query_vectors(query, targets)

        # Parallel search across all targeted indexes
        per_index = self._search_all(targets, query, query_vectors, top_k)

        # RRF merge with dedup
        now = time.time()
        merged: Dict[str, Dict[str, Any]] = {}
        for name, results in per_index:
            weight = self._weights[name]
            age_shift: List[float] = []
            if results and self._recency_applies(name):
                results, age_shift = self._order_by_recency(
                    results, now, keyword_only=query_vectors.get(name) is None)
            for rank, (score, meta) in enumerate(results):
                position = rank + (age_shift[rank] if age_shift else 0.0)
                rrf_score = weight * (1.0 / (self._rrf_k + position + 1))
                # "content" can be present but None (e.g. contentless FTS5)
                content = meta.get("content") or ""
                h = _content_hash(content)

                if h in merged:
                    merged[h]["rrf"] += rrf_score
                    if rrf_score > merged[h]["best_rrf"]:
                        merged[h]["result"] = self._make_result(
                            meta, name, rrf_score,
                        )
                        merged[h]["best_rrf"] = rrf_score
                else:
                    merged[h] = {
                        "rrf": rrf_score,
                        "best_rrf": rrf_score,
                        "result": self._make_result(meta, name, rrf_score),
                    }

        # Sort by total RRF score, patch final score, return top_k
        ranked = sorted(merged.values(), key=lambda x: x["rrf"], reverse=True)
        output: List[SearchResult] = []
        for entry in ranked[:top_k]:
            r = entry["result"]
            r.score = entry["rrf"]
            output.append(r)

        self._cache.put(cache_key, output)
        return output

    def search_by_index(
        self, query: str, index_name: str, top_k: int = 10,
    ) -> List[SearchResult]:
        """Search a specific index only."""
        if index_name not in self._indexes:
            return []
        return self.search(query, top_k=top_k, indexes=[index_name])

    def neighbors(self, meta: Dict[str, Any], before: int = 1, after: int = 1
                  ) -> List[Dict[str, Any]]:
        """Passages around a search hit, from the index it came from.

        Empty when that index does not record where a passage sits in its
        document (the older index formats).
        """
        index = self._indexes.get(str(meta.get("federated_index", "")))
        fetch = getattr(index, "neighbors", None)
        if index is None or not callable(fetch):
            return []
        try:
            found = fetch(meta, before, after)
        except Exception as exc:
            log.debug("Neighbour lookup failed: %s", exc)
            return []
        return found if isinstance(found, list) else []

    # -- Info --------------------------------------------------------------

    def list_indexes(self) -> List[Dict[str, Any]]:
        """Return info about registered indexes."""
        return [
            {
                "name": name,
                "count": idx.count,
                "weight": self._weights[name],
            }
            for name, idx in self._indexes.items()
        ]

    def stats(self) -> Dict[str, Any]:
        """Total chunks across all indexes, per-index breakdown."""
        per_index = {
            name: idx.count for name, idx in self._indexes.items()
        }
        return {
            "total_chunks": sum(per_index.values()),
            "index_count": len(per_index),
            "per_index": per_index,
        }

    def close(self):
        """Shut down the thread pool (if active) and release index handles.

        Index connections reopen lazily on the next search, so registered
        engines stay usable; closing them here releases the SQLite file
        locks (Windows cannot replace or delete an open index DB).
        """
        with self._pool_lock:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None
        for index in list(self._indexes.values()):
            close = getattr(index, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    log.debug("Index close failed: %s", exc)

    # -- Internals ---------------------------------------------------------

    @staticmethod
    def _parse_recency(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(raw, dict):
            return None
        names = raw.get("indexes")
        if names in ("*", "all"):
            selected: Any = "*"
        elif isinstance(names, (list, tuple, set)) and names:
            selected = {str(n) for n in names}
        else:
            return None
        try:
            return {
                "indexes": selected,
                "half_life_days": float(raw.get("half_life_days",
                                                _recency.DEFAULT_HALF_LIFE_DAYS)),
                "strength": min(1.0, max(0.0, float(raw.get("strength",
                                                            _recency.DEFAULT_STRENGTH)))),
                "floor": min(1.0, max(0.0, float(raw.get("floor", _recency.DEFAULT_FLOOR)))),
            }
        except (TypeError, ValueError):
            log.warning("Ignoring invalid recency settings: %r", raw)
            return None

    def _recency_applies(self, name: str) -> bool:
        if not self._recency or self._recency["strength"] <= 0:
            return False
        selected = self._recency["indexes"]
        return selected == "*" or name in selected

    def _order_by_recency(self, results: List, now: float, keyword_only: bool
                          ) -> Tuple[List, List[float]]:
        """Reorder one index's results by relevance x freshness.

        Returns the reordered results and, for each, an age shift in
        [0, 1) to add to its rank.

        Rank-fusion scores are nearly flat (1/61, 1/62, ...): scaling them
        by age would let any newer passage overtake a far better older one.
        Keyword scores do say how much better a match is, so the blend is
        done inside the index on scores scaled to its best hit, and the
        fused rank follows the new order.  Between indexes, age moves a
        result by less than one rank: it settles ties and nothing more.
        """
        settings = self._recency
        strength = settings["strength"]
        scores = [float(score) for score, _meta in results]
        top = max(scores)
        kind = results[0][1].get("score_kind") if isinstance(results[0][1], dict) else None
        magnitudes = (kind == "bm25") if kind else keyword_only
        usable = magnitudes and top > 0 and min(scores) >= 0
        total = len(results)
        rows = []
        for position, (score, meta) in enumerate(results):
            relevance = scores[position] / top if usable else 1.0 - position / total
            stamp = self._timestamp_of(meta)
            position_in_index = meta.get("insert_position") if isinstance(meta, dict) else None
            if _recency.age_days(stamp, now) is None and position_in_index is not None:
                # No date stored: the latest rows added count as the newest.
                floor = settings["floor"]
                freshness = floor + (1.0 - floor) * float(position_in_index)
            else:
                freshness = _recency.recency_weight(
                    stamp, now,
                    half_life_days=settings["half_life_days"], floor=settings["floor"])
            blended = relevance * ((1.0 - strength) + strength * freshness)
            rows.append((blended, position, score, meta, strength * (1.0 - freshness)))
        rows.sort(key=lambda row: (-row[0], row[1]))
        return [(row[2], row[3]) for row in rows], [row[4] for row in rows]

    @staticmethod
    def _timestamp_of(meta: Dict[str, Any]) -> Any:
        for key in ("ingested_at", "timestamp", "created_at", "ingestion_date",
                    "updated_at", "date"):
            value = meta.get(key)
            if value:
                return value
        return None

    def _query_vectors(self, query: str, targets: List[str]) -> Dict[str, Any]:
        """Query vector for each target index that can use one.

        Nothing is embedded when no target has vectors.  Indexes embedded
        with a query prefix get a vector made with that prefix; the query
        is embedded once per distinct prefix.  An embedder outage degrades
        to keyword search instead of failing the whole search.
        """
        vectors: Dict[str, Any] = {}
        if self._embedder is None:
            return vectors
        by_prefix: Dict[str, Any] = {}
        for name in targets:
            index = self._indexes[name]
            if getattr(index, "has_vectors", True) is False:
                continue
            prefix = getattr(index, "query_prefix", "")
            prefix = prefix if isinstance(prefix, str) else ""
            if prefix not in by_prefix:
                try:
                    by_prefix[prefix] = self._embedder.embed_single(prefix + query)
                except Exception as exc:
                    log.warning("Query embedding failed (keyword search only): %s", exc)
                    by_prefix[prefix] = None
            if by_prefix[prefix] is not None:
                vectors[name] = by_prefix[prefix]
        return vectors

    def _index_generations(self) -> tuple:
        """Content generation of every registered index (0 if unknown)."""
        out = []
        for name, index in list(self._indexes.items()):
            generation = getattr(index, "_generation", 0)
            out.append((name, generation if isinstance(generation, int) else 0))
        return tuple(out)

    def _resolve_targets(self, indexes: Optional[List[str]]) -> List[str]:
        """Return list of valid index names to search."""
        if indexes is None:
            return list(self._indexes.keys())
        return [n for n in indexes if n in self._indexes]

    def _search_all(
        self,
        targets: List[str],
        query: str,
        query_vector: Optional[np.ndarray],
        top_k: int,
    ) -> List[Tuple[str, List]]:
        """Search all target indexes, parallel when >1 index.

        ``query_vector`` is one vector for every index, or a dict of
        vectors by index name (indexes without an entry search by keyword).
        """
        mq = self._min_quality

        def vector_for(name: str):
            if isinstance(query_vector, dict):
                return query_vector.get(name)
            return query_vector

        if len(targets) <= 1:
            # Single index -- no thread overhead
            results = []
            for name in targets:
                r = self._search_single(
                    self._indexes[name], query, vector_for(name), top_k,
                    min_quality=mq, with_position=self._recency_applies(name),
                )
                results.append((name, r))
            return results

        # Lazy-init thread pool (reused across searches)
        with self._pool_lock:
            if self._pool is None:
                workers = min(self._max_workers, len(targets))
                self._pool = ThreadPoolExecutor(max_workers=workers)

        def _do_search(name: str) -> Tuple[str, List]:
            r = self._search_single(
                self._indexes[name], query, vector_for(name), top_k,
                min_quality=mq, with_position=self._recency_applies(name),
            )
            return (name, r)

        futures = {
            self._pool.submit(_do_search, name): name
            for name in targets
        }
        # Collect results, preserving deterministic order by index name
        result_map: Dict[str, List] = {}
        for future in as_completed(futures):
            try:
                name, hits = future.result()
                result_map[name] = hits
            except Exception as exc:
                log.warning(
                    "Federated search failed for index %s: %s",
                    futures[future],
                    exc,
                )
        # Return in original target order for deterministic RRF
        return [(name, result_map[name]) for name in targets
                if name in result_map]

    @staticmethod
    def _search_single(
        index: IndexEngine,
        query_text: str,
        query_vector: Optional[np.ndarray],
        k: int,
        min_quality: int = 0,
        with_position: bool = False,
    ) -> List:
        """Search one IndexEngine, using hybrid or FTS5-only.

        ``with_position`` asks an index without stored dates for each hit's
        place in insertion order, which recency then uses as its clock.
        """
        # Lazy FTS5: no metadata preloaded, query DB directly. This must be
        # checked before the hybrid path: sparse-only engines still carry an
        # (empty) FAISS index object, and hybrid_search maps keyword hits
        # through metadata, which is empty here.
        if not index.metadata and getattr(index, "is_document_index", False) is True:
            # Document index: keyword search, plus vectors when it has them.
            return index.hybrid_search(query_vector, query_text, k)
        if not index.metadata and hasattr(index, "search_fts5_direct"):
            if with_position:
                try:
                    return index.search_fts5_direct(
                        query_text, k, min_quality=min_quality, with_position=True)
                except TypeError:
                    pass                  # an index type that cannot report it
            return index.search_fts5_direct(query_text, k, min_quality=min_quality)
        if query_vector is not None and index.index is not None:
            return index.hybrid_search(query_vector, query_text, k)
        # FTS5 with preloaded metadata (small indexes, .meta.json)
        kw_results = index.search_keywords(query_text, k)
        results = []
        total = len(index.metadata)
        for idx, score in kw_results:
            if 0 <= idx < total:
                meta = index.metadata[idx]
                if with_position and isinstance(meta, dict):
                    # Rows are kept in the order they were added.
                    meta = dict(meta, insert_position=(idx + 1) / total)
                results.append((score, meta))
        return results

    @staticmethod
    def _make_result(
        meta: Dict[str, Any], index_name: str, score: float,
    ) -> SearchResult:
        """Build a SearchResult from index metadata."""
        return SearchResult(
            content=meta.get("content") or "",
            source=meta.get("source_path", meta.get("source", "")),
            index_name=index_name,
            score=score,
            metadata=meta,
        )
