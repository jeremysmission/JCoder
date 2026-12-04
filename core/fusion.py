"""
Retrieval fusion methods for combining dense and sparse search results.
----------------------------------------------------------------------
Extracted from index_engine.py to maintain the 500-line module limit.

Two methods available:
  - RRF (Reciprocal Rank Fusion): rank-based, ignores score magnitudes.
    Best for zero-shot/no-training-data scenarios.
  - DBSF (Distribution-Based Score Fusion): normalizes scores using
    mean +/- 3*std, uses actual score values. Better when score
    magnitudes are meaningful.

Both return a dict mapping chunk index -> fused score.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Dict, List, Tuple

log = logging.getLogger(__name__)

# Optional FlashRank reranker (lightweight, no server required).
#
# The package pulls in onnxruntime, about 0.3 s of import time.  It is
# imported when a reranker is first built, not here, so commands that never
# rerank (and every `--help`) do not pay for it.
HAS_FLASHRANK = importlib.util.find_spec("flashrank") is not None
Ranker = None           # filled by _import_flashrank(); tests may replace these
RerankRequest = None

# FlashRank's own defaults, spelled out so the local copy can be checked
# before Ranker() is built: Ranker() downloads the model when its directory
# is missing, which an offline pipeline must never do.
_FLASHRANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
_FLASHRANK_CACHE_DIR = "/tmp"
# Other FlashRank models, used when the default is not on disk but one of
# these already is (best quality first).
_FLASHRANK_ALTERNATIVES = (
    "ms-marco-MiniLM-L-12-v2", "ms-marco-MultiBERT-L-12", "rank-T5-flan",
)

_FLASHRANK_RANKER = None  # lazy init
_FLASHRANK_UNAVAILABLE = False  # set once; avoids retrying every query
_FLASHRANK_LOADED = ""  # name of the model in use, for `doctor`


def _import_flashrank() -> bool:
    """Bind ``Ranker`` / ``RerankRequest`` on first use."""
    global Ranker, RerankRequest, HAS_FLASHRANK
    if Ranker is not None and RerankRequest is not None:
        return True
    try:
        import flashrank
    except ImportError:
        HAS_FLASHRANK = False
        return False
    Ranker = Ranker or flashrank.Ranker
    RerankRequest = RerankRequest or flashrank.RerankRequest
    return True


def flashrank_model_location():
    """``(model_name, cache_dir)`` of a reranker model already on disk.

    ``JCODER_FLASHRANK_MODEL`` / ``JCODER_FLASHRANK_CACHE`` choose one
    explicitly.  Otherwise the default model is looked for, then the
    alternatives.  Returns ``("", cache_dir)`` when none is present: nothing
    is ever downloaded implicitly.
    """
    cache_dir = os.environ.get("JCODER_FLASHRANK_CACHE", "").strip() or _FLASHRANK_CACHE_DIR
    wanted = os.environ.get("JCODER_FLASHRANK_MODEL", "").strip()
    names = [wanted] if wanted else [_FLASHRANK_MODEL, *_FLASHRANK_ALTERNATIVES]
    for name in names:
        if _holds_model(os.path.join(cache_dir, name)):
            return name, cache_dir
    return "", cache_dir


def _holds_model(folder: str) -> bool:
    """True when the folder has a model file in it.  An empty folder (an
    interrupted download leaves one) is not a model: taking it for one made
    every search try to load it and fail."""
    try:
        return any(entry.lower().endswith(".onnx") for entry in os.listdir(folder))
    except OSError:
        return False


def _get_flashrank():
    global _FLASHRANK_RANKER, _FLASHRANK_UNAVAILABLE, _FLASHRANK_LOADED
    if not HAS_FLASHRANK:
        return None
    if _FLASHRANK_RANKER is None and not _FLASHRANK_UNAVAILABLE:
        model_name, cache_dir = flashrank_model_location()
        if not model_name:
            _FLASHRANK_UNAVAILABLE = True
            log.warning(
                "No FlashRank model found under %s; reranking disabled "
                "(it is never downloaded implicitly). Set "
                "JCODER_FLASHRANK_CACHE / JCODER_FLASHRANK_MODEL to a "
                "local copy.", os.path.abspath(cache_dir),
            )
            return None
        try:
            if not _import_flashrank():
                raise ImportError("flashrank is not importable")
            _FLASHRANK_RANKER = Ranker(model_name=model_name, cache_dir=cache_dir)
            _FLASHRANK_LOADED = model_name
        except Exception as exc:
            _FLASHRANK_UNAVAILABLE = True
            log.warning("FlashRank reranker failed to load: %s", exc)
            return None
        log.info("FlashRank reranker loaded")
    return _FLASHRANK_RANKER


def rrf_fusion(
    vector_results: List[Tuple[int, float]],
    keyword_results: List[Tuple[int, float]],
    rrf_k: int = 60,
) -> Dict[int, float]:
    """Reciprocal Rank Fusion: rank-based, ignores score magnitudes."""
    scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(vector_results):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, (idx, _) in enumerate(keyword_results):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
    return scores


def dbsf_fusion(
    vector_results: List[Tuple[int, float]],
    keyword_results: List[Tuple[int, float]],
) -> Dict[int, float]:
    """Distribution-Based Score Fusion: normalizes using mean +/- 3*std.

    Unlike RRF, DBSF uses actual score magnitudes. Each retriever's
    scores are normalized to [0, 1] using the distribution within that
    retriever's results (mean +/- 3 standard deviations as bounds).
    Normalized scores are then summed across retrievers.

    Ref: LlamaIndex QueryFusionRetriever, Qdrant hybrid queries.
    """

    def _normalize(results: List[Tuple[int, float]]) -> Dict[int, float]:
        if not results:
            return {}
        scores = [s for _, s in results]
        mean = sum(scores) / len(scores)
        if len(scores) > 1:
            var = sum((s - mean) ** 2 for s in scores) / len(scores)
            std = var ** 0.5
        else:
            std = 0.0
        if std == 0:
            # One result, or all equal: every score sits on the mean, which
            # the mean +/- 3*std mapping places at 0.5 (not 0 = "missing").
            return {idx: 0.5 for idx, _ in results}
        lo = mean - 3 * std
        span = 6 * std if std > 0 else 1.0
        return {idx: max(0.0, min(1.0, (s - lo) / span)) for idx, s in results}

    v_norm = _normalize(vector_results)
    k_norm = _normalize(keyword_results)

    fused: Dict[int, float] = {}
    for idx, score in v_norm.items():
        fused[idx] = fused.get(idx, 0.0) + score
    for idx, score in k_norm.items():
        fused[idx] = fused.get(idx, 0.0) + score
    return fused


def rerank_candidates(
    query_text: str,
    candidates: List[Tuple[float, dict]],
    k: int,
) -> List[Tuple[float, dict]]:
    """Rerank candidates using FlashRank if available.

    Returns top-k candidates reranked by cross-encoder score.
    Falls back to original order if FlashRank unavailable.
    """
    if not HAS_FLASHRANK or len(candidates) <= 1:
        return candidates[:k]

    try:
        ranker = _get_flashrank()
        if ranker is None:
            return candidates[:k]
        # IndexEngine metadata keeps the chunk text under "content".
        passages = [
            {
                "id": i,
                "text": (
                    m.get("content") or m.get("text")
                    or m.get("search_content") or ""
                )[:1000],
            }
            for i, (_, m) in enumerate(candidates)
        ]
        if RerankRequest is None and not _import_flashrank():
            return candidates[:k]
        rerank_req = RerankRequest(query=query_text, passages=passages)
        reranked = ranker.rerank(rerank_req)
        results = []
        for item in reranked[:k]:
            orig_idx = int(item["id"])
            results.append((float(item["score"]), candidates[orig_idx][1]))
        return results
    except Exception as exc:
        log.warning("FlashRank reranking failed, using original order: %s", exc)
        return candidates[:k]
