"""Query-time result deduplication.

Catches residual duplicates that slipped past ingestion-time dedup by
comparing search results using content hashing and optional embedding
cosine similarity.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

try:
    from ingestion.text_normalizer import normalize_text
except ImportError:
    from text_normalizer import normalize_text


def deduplicate_results(
    results: List[Dict[str, Any]],
    content_key: str = "content",
    similarity_threshold: float = 0.85,
    embeddings_key: str = "embedding",
) -> List[Dict[str, Any]]:
    """Remove duplicate results from a RAG search result list.

    Two-pass approach:
    1. Exact: SHA-256 on normalized content text.
    2. Cosine: if embeddings are present, skip results whose embedding is
       >= ``similarity_threshold`` similar to an already-kept result.

    Preserves original ordering (first occurrence wins).
    """
    if not results:
        return results

    seen_hashes: set = set()
    kept: List[Dict[str, Any]] = []
    kept_embeddings: list = []

    for r in results:
        text = r.get(content_key, "")
        normed = normalize_text(text)
        if not normed and isinstance(text, str) and text.strip():
            # Normalization removed everything (e.g. a result holding only
            # short numbers): compare the raw text so that distinct results
            # are not merged into one.
            normed = text.strip()
        h = hashlib.sha256(normed.encode()).hexdigest()

        # Pass 1: exact on normalized text
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        # Pass 2: cosine similarity on embeddings (if available)
        emb = r.get(embeddings_key)
        if emb is not None and kept_embeddings:
            try:
                import numpy as np

                emb_arr = np.asarray(emb, dtype=np.float32)
                norm_e = np.linalg.norm(emb_arr)
                if norm_e > 0:
                    is_dup = False
                    for prev_emb in kept_embeddings:
                        cos_sim = float(
                            np.dot(emb_arr, prev_emb)
                            / (norm_e * np.linalg.norm(prev_emb))
                        )
                        if cos_sim >= similarity_threshold:
                            is_dup = True
                            break
                    if is_dup:
                        continue
                    kept_embeddings.append(emb_arr)
                else:
                    kept_embeddings.append(emb_arr)
            except (ImportError, ValueError):
                pass  # numpy not available, skip cosine check
        elif emb is not None:
            try:
                import numpy as np

                kept_embeddings.append(np.asarray(emb, dtype=np.float32))
            except (ImportError, ValueError):
                pass

        kept.append(r)

    return kept
