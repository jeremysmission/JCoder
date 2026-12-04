"""
Document index search
---------------------
The part of IndexEngine that searches schema-2 document indexes
(core/doc_index.py): keyword search with abbreviation expansion and
closeness boosts, optional vectors, and "give me the passages around this
one".  Kept as a mixin so index_engine.py stays readable.

A document index keeps passages, their place in the document and the
glossary in SQLite; nothing is preloaded.  Vectors, when present, live in
<name>.faiss with the SQLite rowid as the vector id.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    import faiss
    if not hasattr(faiss, "IndexFlatIP"):
        faiss = None  # type: ignore[assignment]
except ImportError:
    faiss = None  # type: ignore[assignment]

from .fusion import dbsf_fusion, rrf_fusion

log = logging.getLogger("core.index_engine")


class DocumentIndexMixin:
    """Mixed into IndexEngine; uses its connection, path and fusion settings."""

    def _doc_cache_for_path(self) -> Dict:
        cache = getattr(self, "_doc_cache", None)
        if cache is None or cache.get("path") != self._db_path:
            cache = {"path": self._db_path}
            self._doc_cache = cache
        return cache

    @property
    def is_document_index(self) -> bool:
        """True when the open database is a schema-2 document index."""
        cache = self._doc_cache_for_path()
        if "is_doc" not in cache:
            conn = self._get_fts_conn() if self._db_path else None
            if conn is None:
                return False
            from . import doc_index
            cache["is_doc"] = doc_index.is_document_index(conn)
        return bool(cache["is_doc"])

    def index_info(self) -> Dict[str, str]:
        """Settings stored in a document index ({} for older indexes)."""
        cache = self._doc_cache_for_path()
        if "info" not in cache:
            conn = self._get_fts_conn() if self._db_path else None
            if conn is None:
                return {}
            from . import doc_index
            cache["info"] = doc_index.read_info(conn)
        return cache["info"]

    @property
    def query_prefix(self) -> str:
        """Text put before a query before embedding it for this index.

        Some embedding models are trained with task prefixes; an index
        records the one its passages were embedded with so queries match.
        """
        if not self._db_path or not self.is_document_index:
            return ""
        return self.index_info().get("embed_query_prefix", "")

    def glossary(self) -> Dict[str, List[str]]:
        """Abbreviations defined in this index's documents."""
        cache = self._doc_cache_for_path()
        if "glossary" not in cache:
            if not self.is_document_index:
                cache["glossary"] = {}
            else:
                from . import doc_index
                cache["glossary"] = doc_index.load_glossary(self._get_fts_conn())
        return cache["glossary"]

    def _doc_vectors(self):
        """The vector file of a document index, loaded on first use."""
        cache = self._doc_cache_for_path()
        if "vectors" not in cache:
            cache["vectors"] = None
            path = self._db_path[: -len(".fts5.db")] + ".faiss" \
                if self._db_path.endswith(".fts5.db") else ""
            if faiss is not None and path and os.path.exists(path):
                try:
                    cache["vectors"] = faiss.read_index(path)
                except Exception as exc:
                    log.warning("Could not read %s (keyword search only): %s", path, exc)
        return cache["vectors"]

    @property
    def has_vectors(self) -> bool:
        """Whether a query vector would be used by this index at all."""
        if self._sparse_only and self.metadata:
            return False
        if self.metadata:
            return self.index is not None and getattr(self.index, "ntotal", 0) > 0
        if self._db_path and self.is_document_index:
            vectors = self._doc_vectors()
            return vectors is not None and getattr(vectors, "ntotal", 0) > 0
        return False

    # Switches for measuring what each query-side technique contributes
    # (evaluation/retrieval_metrics.py):
    #   "proximity": bool   question words found close together count again
    #   "glossary": bool    abbreviations spelled out and long forms shortened
    #   "expansion": "fused" (default: the plain ranking, with the expanded
    #                query as a part-weight second opinion) or "alone" (the
    #                expanded query replaces the plain one)
    #   "weights": (text, section, path, id) column weights
    # Empty = the defaults, with the column weights stored in the index.
    doc_query_options: Dict[str, Any] = {}

    def _doc_match(self, expression: str, k: int, score: str) -> List[Tuple[int, float]]:
        conn = self._get_fts_conn()
        if conn is None:
            return []
        try:
            rows = conn.execute(
                f"SELECT rowid, {score} AS score FROM chunks WHERE chunks MATCH ? "
                "ORDER BY score LIMIT ?", (expression, k)).fetchall()
        except sqlite3.OperationalError as exc:
            if not self._fts5_error_logged:
                log.warning("FTS5 document query error (logged once): %s", exc)
                self._fts5_error_logged = True
            return []
        # FTS5 rank is negative (lower = better); invert for consistency.
        return [(int(rowid), -float(rank)) for rowid, rank in rows]

    def _doc_keyword_hits(self, query: str, k: int) -> List[Tuple[int, float]]:
        from .query_processing import build_match_expression, fuse_second_opinion

        options = self.doc_query_options or {}
        plain = build_match_expression(query, None, proximity=False)
        if plain == '""':
            return []
        glossary = self.glossary() if options.get("glossary", True) else None
        expanded = build_match_expression(
            query, glossary, proximity=bool(options.get("proximity", True)))
        score = "rank"
        if options.get("weights"):
            score = "bm25(chunks, %s)" % ", ".join(
                f"{float(weight):g}" for weight in options["weights"])
        if expanded == plain:
            return self._doc_match(plain, k, score)
        if options.get("expansion") == "alone":
            return self._doc_match(expanded, k, score)
        return fuse_second_opinion(
            self._doc_match(plain, k, score), self._doc_match(expanded, k, score))[:k]

    def _doc_vector_hits(self, query_vector, k: int) -> List[Tuple[int, float]]:
        vectors = self._doc_vectors()
        if vectors is None or query_vector is None or getattr(vectors, "ntotal", 0) == 0:
            return []
        query = np.asarray([query_vector], dtype=np.float32)
        if query.shape[-1] != vectors.d:
            cache = self._doc_cache_for_path()
            if not cache.get("dim_warned"):
                cache["dim_warned"] = True
                log.warning(
                    "Query vector has %d dimensions but %s was embedded with %d; "
                    "keyword search only. Re-embed the index or use its model.",
                    query.shape[-1], os.path.basename(self._db_path), vectors.d)
            return []
        scores, ids = vectors.search(query, min(k, vectors.ntotal))
        return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def _search_document(self, query_vector, query_text: str, k: int
                         ) -> List[Tuple[float, Dict]]:
        """Keyword (and, with vectors, hybrid) search of a document index."""
        from . import doc_index

        keyword = self._doc_keyword_hits(query_text, k)
        dense = self._doc_vector_hits(query_vector, k)
        if dense:
            if self.fusion_method == "dbsf":
                fused = dbsf_fusion(dense, keyword)
            else:
                fused = rrf_fusion(dense, keyword, self.rrf_k)
            ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
            kind = "rank_fusion" if self.fusion_method != "dbsf" else "score_fusion"
        else:
            ranked = keyword[:k]
            kind = "bm25"
        conn = self._get_fts_conn()
        if conn is None or not ranked:
            return []
        rows = doc_index.fetch_rows(conn, [rowid for rowid, _score in ranked])
        results = []
        for rowid, score in ranked:
            meta = rows.get(rowid)
            if meta is not None:
                meta["score_kind"] = kind
                results.append((score, meta))
        return results

    def neighbors(self, meta: Dict, before: int = 1, after: int = 1) -> List[Dict]:
        """Passages around ``meta`` in its document, in reading order.

        Empty for indexes that do not record a passage's position.
        """
        if not self._db_path or not self.is_document_index:
            return []
        doc_id, seq = meta.get("doc_id"), meta.get("seq")
        if not doc_id or seq is None:
            return []
        from . import doc_index
        return doc_index.fetch_neighbors(self._get_fts_conn(), doc_id, int(seq), before, after)
