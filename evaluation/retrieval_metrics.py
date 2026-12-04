"""
Retrieval metrics
-----------------
Scores a search configuration against a list of questions with known
answers, without any chat model.

Non-programmer explanation:
"Did the search get better?" needs a number.  Each test question comes
with one or more short text fragments that the right passage must contain.
For every question the search is run and we note at which position (if at
all) a passage with such a fragment comes back:

  hit@k   share of questions answered within the first k passages
  MRR     mean of 1/position of the first right passage (1.0 = always first)
  nDCG@k  like hit@k, but right passages count more the higher they rank

Question file: one JSON object per line,
  {"question": "...", "expect": ["fragment", "another acceptable fragment"],
   "doc": "optional part of the document title or file name"}
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

_SPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """Lower case, punctuation and line breaks flattened, for fragment matching."""
    return _SPACE.sub(" ", _PUNCT.sub(" ", (text or "").lower())).strip()


def load_questions(path: str) -> List[Dict[str, Any]]:
    """Read a JSON-lines (or JSON array) question file."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = handle.read().strip()
    if not raw:
        return []
    if raw.startswith("["):
        items = json.loads(raw)
    else:
        items = [json.loads(line) for line in raw.splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
    questions = []
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict) or not item.get("question"):
            raise ValueError(f"{path}: entry {number} has no 'question'")
        expect = item.get("expect") or []
        if isinstance(expect, str):
            expect = [expect]
        if not expect:
            raise ValueError(f"{path}: entry {number} has no 'expect' fragments")
        questions.append({**item, "expect": [str(e) for e in expect]})
    return questions


def is_relevant(passage: Dict[str, Any], item: Dict[str, Any]) -> bool:
    """True when the passage contains one of the question's fragments."""
    wanted_doc = normalize(str(item.get("doc") or ""))
    if wanted_doc:
        where = normalize(" ".join(str(passage.get(key) or "") for key in
                                   ("doc_title", "source_path", "context")))
        if wanted_doc not in where:
            return False
    text = normalize(str(passage.get("content") or ""))
    return any(normalize(fragment) in text for fragment in item["expect"] if fragment.strip())


def score_ranking(relevant: Sequence[bool], top_k: int) -> Dict[str, float]:
    """Metrics for one question from its relevance flags, best first."""
    flags = list(relevant)[:top_k]
    first = next((position for position, flag in enumerate(flags, 1) if flag), 0)
    dcg = sum(1.0 / math.log2(position + 1)
              for position, flag in enumerate(flags, 1) if flag)
    ideal = sum(1.0 / math.log2(position + 1)
                for position in range(1, min(sum(flags), top_k) + 1)) or 1.0
    return {"first": float(first), "rr": 1.0 / first if first else 0.0,
            "ndcg": dcg / ideal if any(flags) else 0.0}


def evaluate(retrieve: Callable[[str], List[Dict[str, Any]]],
             questions: Sequence[Dict[str, Any]], top_k: int = 10) -> Dict[str, Any]:
    """Run every question through ``retrieve`` and aggregate the metrics."""
    cutoffs = sorted({1, 3, 5, top_k})
    hits = {k: 0 for k in cutoffs}
    rr_total = 0.0
    ndcg_total = 0.0
    misses: List[str] = []
    per_question = []
    chars_total = 0
    for item in questions:
        passages = retrieve(item["question"])[:top_k]
        chars_total += sum(len(str(p.get("content") or "")) for p in passages)
        scores = score_ranking([is_relevant(p, item) for p in passages], top_k)
        first = int(scores["first"])
        for k in cutoffs:
            if first and first <= k:
                hits[k] += 1
        rr_total += scores["rr"]
        ndcg_total += scores["ndcg"]
        if not first:
            misses.append(item["question"])
        per_question.append({"question": item["question"], "first": first})
    count = max(1, len(questions))
    summary: Dict[str, Any] = {"questions": len(questions)}
    for k in cutoffs:
        summary[f"hit@{k}"] = hits[k] / count
    summary["mrr"] = rr_total / count
    summary[f"ndcg@{top_k}"] = ndcg_total / count
    # How much text the model would be handed: a setting that finds more only
    # by returning longer passages shows up here.
    summary["mean_context_chars"] = chars_total / count
    summary["misses"] = misses
    summary["per_question"] = per_question
    return summary


def evaluate_library(engine: Any, questions: Sequence[Dict[str, Any]], top_k: int = 10,
                     context_options: Optional[Any] = None, embedder: Any = None,
                     local_rerank: bool = False, candidates: int = 0) -> Dict[str, Any]:
    """Evaluate an opened document library through the real retrieval engine."""
    from core.retrieval_engine import RetrievalEngine

    retriever = RetrievalEngine(
        embedder, engine, None, top_k=candidates or max(top_k * 6, 30),
        rerank_top_n=top_k, context_options=context_options, local_rerank=local_rerank)
    return evaluate(retriever.retrieve, questions, top_k)


# What each technique contributes: every row switches one thing off (or on)
# against the full pipeline.  Query-side switches go to the index
# (doc_query_options); the rest are context-builder settings.
ABLATIONS: List[Dict[str, Any]] = [
    {"name": "full pipeline", "query": {}, "context": {}},
    {"name": "plain ranked hits (no variety, no neighbours)", "query": {}, "context": None},
    {"name": "no neighbouring passages", "query": {}, "context": {"neighbor_window": 0}},
    {"name": "no variety selection", "query": {}, "context": {"mmr_lambda": 1.0}},
    {"name": "wider neighbours (2 each side)", "query": {},
     "context": {"neighbor_window": 2, "max_passage_chars": 6000}},
    {"name": "no closeness boost", "query": {"proximity": False}, "context": {}},
    {"name": "no abbreviation expansion", "query": {"glossary": False}, "context": {}},
    {"name": "no query expansion at all", "query": {"proximity": False, "glossary": False},
     "context": {}},
    {"name": "expanded query alone, not fused", "query": {"expansion": "alone"}, "context": {}},
    {"name": "section titles not searched", "query": {"weights": (1.0, 0.0, 0.5, 0.0)},
     "context": {}},
    {"name": "section titles weighted x4", "query": {"weights": (1.0, 4.0, 0.5, 0.0)},
     "context": {}},
    {"name": "bare keyword search (all of the above off)",
     "query": {"proximity": False, "glossary": False, "weights": (1.0, 0.0, 0.5, 0.0)},
     "context": None},
]


def ablation(engine: Any, questions: Sequence[Dict[str, Any]], top_k: int = 10,
             rows: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Run the question set once per configuration; returns one summary each."""
    from core.context_builder import ContextOptions

    results = []
    saved = getattr(engine, "doc_query_options", {})
    try:
        for row in rows or ABLATIONS:
            engine.doc_query_options = dict(row.get("query") or {})
            context = row.get("context")
            options = None if context is None else ContextOptions.from_mapping(
                {"context_order": "rank", **context})
            summary = evaluate_library(engine, questions, top_k=top_k, context_options=options)
            summary["name"] = row["name"]
            results.append(summary)
    finally:
        engine.doc_query_options = saved
    return results
