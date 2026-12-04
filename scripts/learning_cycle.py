"""
Automated Learning Cycle (Sprint 13)
-------------------------------------
Runs a complete learn-evaluate loop:

Phase 1: Baseline eval (record scores per category)
Phase 2: Generate study queries from weak categories
Phase 3: Run study engine on each query (generates telemetry, experience, memory)
Phase 4: Close feedback loop (distill weak topics)
Phase 5: Re-eval (record new scores)
Phase 6: Compare and report delta

Each cycle is also shown what is new since the last one (new failures,
weak answers, study candidates and lessons from the learning stores,
core/learning_digest.py): the list is printed and saved as
``whats_new.txt``, and the questions the system newly struggled with are
studied first (``--recent-share`` of the study queries, 0 = off).

Usage:
    python scripts/learning_cycle.py --eval-set evaluation/agent_eval_set_200.json
    python scripts/learning_cycle.py --eval-set evaluation/agent_eval_set_200.json --phases 1,2,3
    python scripts/learning_cycle.py --report-only --cycle-dir logs/learning_cycles/cycle_001
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from core.llm_text import strip_reasoning
from scripts.provider_cli import add_provider_arguments, resolve_chat_target

# The model server comes from the provider layer (scripts/provider_cli.py):
# --provider / --model / --endpoint, else the active model server -- also
# when these functions are imported and the caller chose no target.  The
# values below are the Ollama path, used only when Ollama is named:
# --endpoint, JCODER_OLLAMA_ENDPOINT, or provider "legacy".
LEGACY_MODEL = "phi4:14b-q4_K_M"
LEGACY_ENDPOINT = "http://localhost:11434"
DEFAULT_MODEL = os.environ.get("JCODER_EVAL_MODEL", LEGACY_MODEL)
OLLAMA_ENDPOINT = os.environ.get("JCODER_OLLAMA_ENDPOINT", LEGACY_ENDPOINT).rstrip("/")

# scripts.provider_cli.ChatTarget chosen by main() or use_chat_target().
# None = not chosen: the judge resolves the active model server itself, on
# first use (_default_chat_target).
_CHAT = None
_DEFAULT_CHAT = None      # what that resolution found
_DEFAULT_RETRY_AT = 0.0   # time.monotonic() before which a failure is not retried


def use_chat_target(target) -> None:
    """Send the retrieval judge's prompts to ``target`` (a ChatTarget).

    For callers that import this module (scripts/autonomous_improve.py);
    main() does the same from its own flags.
    """
    global _CHAT
    _CHAT = target


def _default_chat_target():
    """The active model server, for callers that chose no chat target.

    core/improvement_flywheel.py imports run_baseline_eval and never calls
    use_chat_target(); the judge then used to go straight to Ollama on
    localhost:11434.  Now it is the active provider, resolved on first use.
    Returns None when there is nothing to ask -- JCoder is detached, no
    model server is running, the profile is unusable: the reason is printed
    (not more than every 30 s) and no other server is contacted instead.
    A library call must not end the process, so nothing exits here.
    """
    global _DEFAULT_CHAT, _DEFAULT_RETRY_AT
    import core.providers as providers
    from scripts.provider_cli import chat_target_or_raise

    try:
        if _DEFAULT_CHAT is not None:
            providers.select_provider(None)  # detached since? saved state only
            return _DEFAULT_CHAT
        if time.monotonic() < _DEFAULT_RETRY_AT:
            return None
        _DEFAULT_CHAT = chat_target_or_raise(
            legacy_model=DEFAULT_MODEL, legacy_endpoint=OLLAMA_ENDPOINT,
            model_env="JCODER_EVAL_MODEL", endpoint_env="JCODER_OLLAMA_ENDPOINT",
            timeout_s=30)
        return _DEFAULT_CHAT
    except providers.ProviderError as exc:
        if _DEFAULT_CHAT is not None or time.monotonic() >= _DEFAULT_RETRY_AT:
            print(f"[WARN] Retrieval judge skipped: {exc}", file=sys.stderr, flush=True)
        _DEFAULT_CHAT = None
        _DEFAULT_RETRY_AT = time.monotonic() + 30.0
        return None


def _fix_stdout():
    if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Phase 1: Baseline eval
# ---------------------------------------------------------------------------

def run_baseline_eval(
    eval_set_path: str,
    index_dir: str,
    output_path: str,
) -> Dict[str, Any]:
    """Run eval and record scores per category."""
    print(f"[Phase 1] Baseline eval: {eval_set_path}")
    t0 = time.time()

    with open(eval_set_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # Simple FTS5-based eval (no live LLM needed)
    results = []
    category_scores: Dict[str, List[float]] = {}

    for q in questions:
        qid = q.get("id", "")
        category = q.get("category", "general")
        question_text = q.get("question", "")

        # Retrieve context
        context = _hybrid_retrieve(question_text, index_dir)
        has_context = len(context) > 0

        # Score: keyword overlap + optional LLM judge
        expected = q.get("expected_keywords", [])
        kw_score = _keyword_score(context, expected)

        # LLM-as-judge for context relevancy (RAGAS-style)
        llm_score = _llm_judge_score(question_text, context, expected)
        # Combined: 40% keyword overlap + 60% LLM judge (if available)
        # Weight calibrated by autonomous failure analyzer:
        # LLM judge finds relevant context that keyword scorer misses
        score = 0.3 * kw_score + 0.7 * llm_score if llm_score > 0 else kw_score

        results.append({
            "question_id": qid,
            "category": category,
            "score": score,
            "keyword_score": kw_score,
            "llm_judge_score": llm_score,
            "has_context": has_context,
            "context_chunks": len(context),
        })

        category_scores.setdefault(category, []).append(score)

    # Compute category averages
    category_avgs = {
        cat: sum(scores) / len(scores)
        for cat, scores in category_scores.items()
    }

    overall = sum(r["score"] for r in results) / len(results) if results else 0.0

    report = {
        "timestamp": _timestamp(),
        "eval_set": eval_set_path,
        "total_questions": len(questions),
        "overall_score": round(overall, 4),
        "category_scores": {k: round(v, 4) for k, v in category_avgs.items()},
        "elapsed_s": round(time.time() - t0, 1),
        "results": results,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"  [OK] Overall: {overall:.2%} | Categories: {len(category_avgs)}")
    for cat, avg in sorted(category_avgs.items(), key=lambda x: x[1]):
        print(f"    {cat}: {avg:.2%}")

    return report


# ---------------------------------------------------------------------------
# Phase 2: Generate study queries
# ---------------------------------------------------------------------------

def generate_study_queries(
    baseline_report: Dict[str, Any],
    eval_set_path: str,
    n_queries: int = 50,
    weakness_threshold: float = 0.5,
    recent_queries: Optional[List[Dict[str, Any]]] = None,
    recent_share: float = 0.3,
) -> List[Dict[str, str]]:
    """Generate study queries targeting weak categories.

    The lowest-scoring questions are chosen and returned easy-to-hard (a
    curriculum).  ``recent_queries`` (see
    core.learning_digest.study_candidates) are questions the system newly
    struggled with since the last cycle; up to ``recent_share`` of the
    study queries are taken from them, ahead of the eval questions.
    """
    print(f"[Phase 2] Generating {n_queries} study queries from weak categories")

    with open(eval_set_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # Find weak categories
    cat_scores = baseline_report.get("category_scores", {})
    weak_cats = [
        cat for cat, score in cat_scores.items()
        if score < weakness_threshold
    ]

    if not weak_cats:
        # Fall back to bottom 3
        sorted_cats = sorted(cat_scores.items(), key=lambda x: x[1])
        weak_cats = [cat for cat, _ in sorted_cats[:3]]

    print(f"  Weak categories: {weak_cats}")

    result_scores = {
        r["question_id"]: r["score"]
        for r in baseline_report.get("results", [])
    }

    # Select questions from weak categories
    weak_questions = [
        q for q in questions
        if q.get("category", "") in weak_cats
    ]
    # Chosen lowest score first.  Both sorts used reverse=True, so when
    # there were more candidates than n_queries the cycle studied the
    # questions it already answered best and cut the ones it failed.  (The
    # order they are studied in is set below and stays easy-to-hard.)
    weak_questions.sort(
        key=lambda q: result_scores.get(q.get("id", ""), 0.0),
    )

    # Also add lowest-scoring questions regardless of category
    all_by_score = sorted(
        questions,
        key=lambda q: result_scores.get(q.get("id", ""), 1.0),
    )

    study = []
    seen = set()
    # What is new since the last cycle goes first, within its share.
    recent_cap = max(0, int(n_queries * max(0.0, min(1.0, recent_share))))
    for rq in (recent_queries or [])[:recent_cap]:
        qid = rq.get("id", "")
        if not rq.get("question") or qid in seen:
            continue
        seen.add(qid)
        study.append({
            "id": qid,
            "question": rq["question"],
            "category": rq.get("category", "recent"),
            "baseline_score": rq.get("baseline_score", 0.0),
            "source": rq.get("source", "recent"),
        })
    n_recent = len(study)
    if n_recent:
        print(f"  New since the last cycle: {n_recent} question(s) studied first")
    for q in weak_questions + all_by_score:
        qid = q.get("id", "")
        if qid in seen:
            continue
        seen.add(qid)
        study.append({
            "id": qid,
            "question": q.get("question", ""),
            "category": q.get("category", ""),
            "baseline_score": result_scores.get(qid, 0.0),
            "source": "eval",
        })
        if len(study) >= n_queries:
            break

    # New findings stay in front (newest first; the eval never scored
    # them).  The eval questions follow as a curriculum, easy to hard.
    study = study[:n_recent] + sorted(
        study[n_recent:], key=lambda q: q["baseline_score"], reverse=True)

    print(f"  [OK] Generated {len(study)} study queries")
    return study


# ---------------------------------------------------------------------------
# Phase 3: Run study engine
# ---------------------------------------------------------------------------

def run_study_engine(
    study_queries: List[Dict[str, str]],
    index_dir: str,
    telemetry_db: str = "_telemetry/agent_events.db",
    experience_db: str = "_experience/agent_replay.db",
) -> Dict[str, Any]:
    """Run each study query through retrieval and log telemetry."""
    print(f"[Phase 3] Running study engine on {len(study_queries)} queries")
    t0 = time.time()

    studied = 0
    errors = 0

    for i, sq in enumerate(study_queries, 1):
        question = sq.get("question", "")
        try:
            context = _fts5_retrieve(question, index_dir)
            # Log to telemetry (if db exists)
            _log_study_event(
                telemetry_db, sq.get("id", ""),
                question, len(context),
            )
            studied += 1
        except Exception as exc:
            errors += 1
            if i <= 3:
                print(f"  [WARN] Query {i}: {exc}")

    elapsed = time.time() - t0
    print(f"  [OK] Studied {studied}/{len(study_queries)} queries in {elapsed:.1f}s")

    return {
        "studied": studied,
        "errors": errors,
        "elapsed_s": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Phase 5: Re-eval
# ---------------------------------------------------------------------------

def run_reeval(
    eval_set_path: str,
    index_dir: str,
    output_path: str,
) -> Dict[str, Any]:
    """Run post-learning evaluation."""
    print(f"[Phase 5] Re-evaluation")
    return run_baseline_eval(eval_set_path, index_dir, output_path)


# ---------------------------------------------------------------------------
# Phase 6: Compare and report
# ---------------------------------------------------------------------------

def compare_and_report(
    baseline: Dict[str, Any],
    reeval: Dict[str, Any],
    cycle_dir: str,
) -> Dict[str, Any]:
    """Compare baseline vs re-eval scores and generate report."""
    print(f"[Phase 6] Comparing baseline vs re-eval")

    base_cats = baseline.get("category_scores", {})
    re_cats = reeval.get("category_scores", {})

    deltas = {}
    for cat in set(list(base_cats.keys()) + list(re_cats.keys())):
        base_score = base_cats.get(cat, 0.0)
        re_score = re_cats.get(cat, 0.0)
        delta = re_score - base_score
        deltas[cat] = {
            "baseline": round(base_score, 4),
            "reeval": round(re_score, 4),
            "delta": round(delta, 4),
            "improved": delta > 0,
        }

    overall_delta = reeval.get("overall_score", 0) - baseline.get("overall_score", 0)
    improved_cats = sum(1 for d in deltas.values() if d["improved"])
    regressed_cats = sum(1 for d in deltas.values() if d["delta"] < -0.01)

    report = {
        "timestamp": _timestamp(),
        "overall_baseline": baseline.get("overall_score", 0),
        "overall_reeval": reeval.get("overall_score", 0),
        "overall_delta": round(overall_delta, 4),
        "categories_improved": improved_cats,
        "categories_regressed": regressed_cats,
        "category_deltas": deltas,
    }

    report_path = Path(cycle_dir) / "comparison_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"  Overall: {baseline.get('overall_score', 0):.2%} -> "
          f"{reeval.get('overall_score', 0):.2%} (delta: {overall_delta:+.2%})")
    print(f"  Categories improved: {improved_cats} | Regressed: {regressed_cats}")

    for cat, d in sorted(deltas.items(), key=lambda x: x[1]["delta"], reverse=True):
        marker = "+" if d["improved"] else ("-" if d["delta"] < 0 else "=")
        print(f"    [{marker}] {cat}: {d['baseline']:.2%} -> {d['reeval']:.2%} ({d['delta']:+.2%})")

    return report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hybrid_retrieve(question: str, index_dir: str, top_k: int = 5) -> List[str]:
    """Hybrid FAISS+FTS5 retrieval with RRF fusion."""
    fts5_results = _fts5_retrieve(question, index_dir, top_k=top_k * 2)

    # Try FAISS semantic search
    faiss_results = []
    engine = None
    try:
        from core.config import load_config
        from core.embedding_engine import EmbeddingEngine
        import faiss as _faiss
        import numpy as np

        # Only the embedder is needed: do not resolve (and probe) the chat
        # provider once per question.
        cfg = load_config(resolve_provider=False)
        engine = EmbeddingEngine(cfg.embedder, timeout=15)
        query_vec = engine.embed_single(question)

        idx_path = Path(index_dir)
        for faiss_file in idx_path.glob("*.faiss"):
            try:
                index = _faiss.read_index(str(faiss_file))
                if index.ntotal == 0:
                    continue
                meta_file = faiss_file.with_suffix(".faiss.meta.json")
                if not meta_file.exists():
                    continue
                import json as _json
                with open(meta_file, "r", encoding="utf-8") as mf:
                    meta = _json.load(mf)
                D, I = index.search(query_vec.reshape(1, -1), min(5, index.ntotal))
                for idx_val, score in zip(I[0], D[0]):
                    if 0 <= idx_val < len(meta):
                        text = meta[idx_val].get("text", "")[:500]
                        if text:
                            faiss_results.append((float(score), text))
            except Exception:
                continue
    except Exception:
        pass  # Fall back to FTS5-only
    finally:
        # Also when embedding failed: the engine holds an HTTP client (and
        # its sockets) from the moment it is built.
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass

    # RRF fusion: merge FTS5 and FAISS results
    rrf_k = 60
    scored: Dict[str, float] = {}
    for rank, text in enumerate(fts5_results):
        scored[text] = scored.get(text, 0) + 1.0 / (rrf_k + rank + 1)
    for rank, (_, text) in enumerate(sorted(faiss_results, key=lambda x: -x[0])):
        scored[text] = scored.get(text, 0) + 1.0 / (rrf_k + rank + 1)

    if scored:
        fused = sorted(scored.items(), key=lambda x: -x[1])
        return [text for text, _ in fused[:top_k]]
    return fts5_results[:top_k]


def _fts5_retrieve(question: str, index_dir: str, top_k: int = 5) -> List[str]:
    """Quick FTS5 search across indexes using OR query for better recall."""
    _STOPWORDS = {
        "a", "an", "the", "is", "it", "in", "on", "to", "of", "for",
        "and", "or", "with", "how", "do", "i", "you", "what", "can",
        "does", "should", "would", "that", "this", "be", "are", "was",
        "were", "been", "have", "has", "had", "will", "by", "from", "at",
        "not", "no", "but", "if", "my", "me", "we", "they", "its",
        "using", "write", "explain", "example", "showing", "when",
        "between", "difference", "implement", "create",
    }
    # Technical terms that signal a specific language/domain — boost these
    _TECH_TERMS = {
        "rust", "fn", "impl", "struct", "trait", "ownership", "borrow",
        "bash", "shell", "grep", "awk", "sed", "pipe", "chmod",
        "javascript", "async", "await", "promise", "typescript",
        "python", "decorator", "generator", "comprehension",
        "goroutine", "channel", "defer", "interface",
    }

    results = []
    idx_path = Path(index_dir)
    if not idx_path.exists():
        return results

    words = [
        w for w in question.split()
        if (w.isalnum() or w.replace("_", "").isalnum())
        and w.lower() not in _STOPWORDS
        and len(w) > 1
    ]
    if not words:
        return results

    # Boost technical terms by doubling them in the query
    boosted = []
    for w in words:
        boosted.append(w)
        if w.lower() in _TECH_TERMS:
            boosted.append(w)  # double weight

    fts_query = " OR ".join(boosted)

    scored_results: List[tuple] = []
    for entry in idx_path.iterdir():
        if not entry.name.endswith(".fts5.db"):
            continue
        try:
            conn = sqlite3.connect(str(entry))
            rows = conn.execute(
                "SELECT search_content, rank FROM chunks "
                "WHERE chunks MATCH ? ORDER BY rank LIMIT ?",
                (fts_query, 3),
            ).fetchall()
            conn.close()
            for text, rank in rows:
                scored_results.append((float(rank), text[:500]))
        except Exception:
            continue

    # Sort by BM25 rank (lower = better match)
    scored_results.sort(key=lambda x: x[0])
    return [text for _, text in scored_results[:top_k]]


def _keyword_score(contexts: List[str], expected: List[str]) -> float:
    """Score based on keyword overlap."""
    if not expected:
        return 0.5 if contexts else 0.0

    combined = " ".join(contexts).lower()
    hits = sum(1 for kw in expected if kw.lower() in combined)
    return hits / len(expected)


def _llm_judge_score(
    question: str,
    contexts: List[str],
    expected_keywords: List[str],
    model: Optional[str] = None,
    endpoint: Optional[str] = None,
    chat: Any = None,
) -> float:
    """Use LLM-as-judge to score retrieval quality (RAGAS-style).

    Scores context_relevancy: does the retrieved context contain
    information needed to answer the question?
    Returns a float 0.0-1.0.

    The judge is the model server of ``chat`` (default: the target main()
    / use_chat_target() chose, else the active model server).  An explicit
    ``endpoint`` (a full native Ollama /api/generate URL) means that Ollama
    server.  0.0 when the judge cannot be reached, as before -- and when
    JCoder is detached or no model server is running.
    """
    chat = chat if chat is not None else _CHAT
    if not contexts:
        return 0.0
    if chat is None and not endpoint:
        chat = _default_chat_target()
        if chat is None:
            return 0.0

    context_text = "\n---\n".join(c[:300] for c in contexts[:5])
    prompt = (
        "You are a retrieval quality judge. Given a question and retrieved "
        "context chunks, rate how relevant the context is for answering the "
        "question.\n\n"
        f"Question: {question}\n\n"
        f"Expected concepts: {', '.join(expected_keywords)}\n\n"
        f"Retrieved context:\n{context_text}\n\n"
        "Rate the context relevancy on a scale of 0 to 10, where:\n"
        "0 = completely irrelevant\n"
        "5 = partially relevant (some useful info)\n"
        "10 = highly relevant (contains key concepts needed)\n\n"
        "Respond with ONLY a single integer 0-10, nothing else."
    )

    try:
        if chat is not None and not chat.native and not endpoint:
            # 5 tokens is the native budget; a model that reasons first needs
            # room to get to its one-number answer.
            answer = chat.complete(prompt, temperature=0.0, max_tokens=1024).strip()
        else:
            import httpx

            if not endpoint:
                base = chat.endpoint if chat is not None else OLLAMA_ENDPOINT
                endpoint = base + "/api/generate"
            r = httpx.post(
                endpoint,
                json={"model": model or (chat.model if chat is not None else DEFAULT_MODEL),
                      "prompt": prompt, "stream": False,
                      "options": {"num_predict": 5, "temperature": 0.0}},
                timeout=30,
                headers=chat.headers() if chat is not None else None,
            )
            # Reasoning text is full of digits; the score is the first integer
            # of the visible answer only.
            answer = strip_reasoning(r.json().get("response", "") or "").strip()
        # Extract first integer from response
        for token in answer.split():
            token_clean = token.strip(".,;:!")
            if token_clean.isdigit():
                score = int(token_clean)
                return min(max(score / 10.0, 0.0), 1.0)
        return 0.0
    except Exception:
        return 0.0


def whats_new_for_cycle(
    since: Any,
    stores: Optional[Dict[str, Any]] = None,
    per_source: int = 10,
) -> Tuple[str, List[Dict[str, Any]]]:
    """What the learning stores recorded since the last cycle.

    Returns ``(text, study_queries)``: the dated list for the log and the
    questions the system newly struggled with, in the shape
    generate_study_queries takes as ``recent_queries``.  ``stores`` maps
    collect_whats_new argument names to stores; by default the agent's
    stores that exist on disk are opened (and closed again).  Never
    raises: a cycle must run without its digest.
    """
    try:
        from core.learning_digest import (
            close_stores, collect_whats_new, format_whats_new,
            open_default_stores, study_candidates,
        )
        opened = stores is None
        stores = open_default_stores() if opened else stores
        try:
            findings = collect_whats_new(since, per_source=per_source, **stores)
        finally:
            if opened:
                close_stores(stores)
        return (format_whats_new(findings, since, max_chars=4000),
                study_candidates(findings, limit=per_source * 2))
    except Exception as exc:
        print(f"  [WARN] What-is-new digest skipped: {exc}")
        return "", []


def _log_study_event(db_path: str, qid: str, question: str, chunks: int) -> None:
    """Log a study event to telemetry."""
    db = Path(db_path)
    if not db.parent.exists():
        return
    try:
        conn = sqlite3.connect(str(db))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_events (
                query_id TEXT, question TEXT, chunks_found INTEGER,
                timestamp REAL
            )
        """)
        conn.execute(
            "INSERT INTO study_events VALUES (?, ?, ?, ?)",
            (qid, question[:500], chunks, time.time()),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def _load_distillation_config() -> dict:
    """Load distillation settings from config/agent.yaml."""
    cfg_path = _ROOT / "config" / "agent.yaml"
    if not cfg_path.exists():
        return {"enabled": False}
    try:
        import yaml
        with open(cfg_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("agent", {}).get("distillation", {"enabled": False})
    except ImportError:
        pass
    # Fallback: regex parse
    text = cfg_path.read_text(encoding="utf-8")
    import re
    section = re.search(r"distillation:\s*\n((?:\s+\w+:.*\n)+)", text)
    if not section:
        return {"enabled": False}
    cfg: dict = {}
    for line in section.group(1).splitlines():
        m = re.match(r"\s+(\w+):\s*(.*)", line)
        if m:
            k, v = m.group(1), m.group(2).strip().strip('"').strip("'")
            if v.lower() == "true":
                cfg[k] = True
            elif v.lower() == "false":
                cfg[k] = False
            else:
                try:
                    cfg[k] = float(v) if "." in v else int(v)
                except ValueError:
                    cfg[k] = v
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Automated Learning Cycle")
    parser.add_argument("--eval-set", default=str(_ROOT / "evaluation" / "agent_eval_set_200.json"),
                        help="Eval question set")
    parser.add_argument("--index-dir", default=str(_ROOT / "data" / "indexes"),
                        help="FTS5 index directory")
    parser.add_argument("--cycle-dir", default=None,
                        help="Output directory for this cycle (auto-generated if omitted)")
    parser.add_argument("--phases", default="1,2,3,4,5,6",
                        help="Comma-separated phase numbers to run (default: 1,2,3,4,5,6)")
    parser.add_argument("--study-queries", type=int, default=50,
                        help="Number of study queries to generate")
    parser.add_argument("--report-only", action="store_true",
                        help="Only generate comparison report from existing cycle data")
    parser.add_argument("--recent-share", type=float, default=0.3,
                        help="Share of the study queries taken from what is new "
                             "since the last cycle (0 = eval questions only)")
    add_provider_arguments(parser, LEGACY_MODEL, LEGACY_ENDPOINT,
                           model_env="JCODER_EVAL_MODEL",
                           endpoint_env="JCODER_OLLAMA_ENDPOINT")
    args = parser.parse_args(argv)

    phases = set(int(p) for p in args.phases.split(","))
    if not args.report_only and phases & {1, 5}:
        # Only the eval phases ask the retrieval judge.  Resolved here, never
        # at import: this probes local ports.
        use_chat_target(resolve_chat_target(
            legacy_model=LEGACY_MODEL, legacy_endpoint=LEGACY_ENDPOINT,
            provider=args.provider, model=args.model, endpoint=args.endpoint,
            api_key_env=args.api_key_env, model_env="JCODER_EVAL_MODEL",
            endpoint_env="JCODER_OLLAMA_ENDPOINT", timeout_s=30,
        ))

    # Set up cycle directory
    if args.cycle_dir:
        cycle_dir = args.cycle_dir
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cycle_dir = str(_ROOT / "logs" / "learning_cycles" / f"cycle_{stamp}")
    Path(cycle_dir).mkdir(parents=True, exist_ok=True)

    baseline_path = Path(cycle_dir) / "baseline_eval.json"
    reeval_path = Path(cycle_dir) / "reeval.json"
    study_path = Path(cycle_dir) / "study_queries.json"

    print(f"{'=' * 60}")
    print(f"Learning Cycle: {cycle_dir}")
    print(f"Phases: {sorted(phases)}")
    print(f"{'=' * 60}\n")

    baseline = None
    reeval = None

    # What is new since the last cycle (read before this one writes anything)
    from core.learning_digest import CycleMarker
    marker = CycleMarker(_ROOT / "logs" / "learning_cycles" / "last_cycle.json")
    since = marker.last()
    recent_queries: List[Dict[str, Any]] = []
    if not args.report_only and args.recent_share > 0:
        digest, recent_queries = whats_new_for_cycle(since)
        if digest:
            print(digest + "\n")
            with open(Path(cycle_dir) / "whats_new.txt", "w", encoding="utf-8") as f:
                f.write(digest + "\n")

    # Phase 1: Baseline
    if 1 in phases:
        baseline = run_baseline_eval(args.eval_set, args.index_dir, str(baseline_path))
        print()

    # Load baseline if not just run
    if baseline is None and baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    # Phase 2: Generate study queries
    if 2 in phases and baseline:
        study_queries = generate_study_queries(
            baseline, args.eval_set, n_queries=args.study_queries,
            recent_queries=recent_queries, recent_share=args.recent_share,
        )
        with open(study_path, "w", encoding="utf-8") as f:
            json.dump(study_queries, f, indent=2)
        print()

    # Phase 3: Run study engine
    if 3 in phases and study_path.exists():
        with open(study_path, "r", encoding="utf-8") as f:
            study_queries = json.load(f)
        study_result = run_study_engine(study_queries, args.index_dir)
        with open(Path(cycle_dir) / "study_result.json", "w", encoding="utf-8") as f:
            json.dump(study_result, f, indent=2)
        print()

    # Phase 4: Close feedback loop via distillation
    if 4 in phases:
        print("[Phase 4] Distill weak topics via strong model")
        distill_cfg = _load_distillation_config()
        if not distill_cfg.get("enabled", False):
            print("  Distillation disabled in config/agent.yaml — skipping")
        elif baseline is None:
            print("  No baseline results — skipping distillation")
        else:
            try:
                from scripts.distill_weak_topics import run_distillation
                distill_result = run_distillation(
                    eval_results=baseline.get("results", []),
                    eval_set_path=args.eval_set,
                    index_dir=args.index_dir,
                    model=distill_cfg.get("model", "gpt-5"),
                    top=distill_cfg.get("top", 20),
                    budget_usd=distill_cfg.get("budget_usd", 2.0),
                    resume=distill_cfg.get("resume", True),
                )
                with open(Path(cycle_dir) / "distillation_result.json", "w", encoding="utf-8") as f:
                    json.dump(distill_result, f, indent=2)
                print(f"  Distilled {distill_result.get('distilled', 0)} topics, "
                      f"cost: ${distill_result.get('total_cost', 0):.2f}")
            except ImportError:
                print("  distill_weak_topics.py not available — skipping")
            except Exception as exc:
                print(f"  Distillation error: {exc}")
        print()

    # Phase 5: Re-eval
    if 5 in phases:
        reeval = run_reeval(args.eval_set, args.index_dir, str(reeval_path))
        print()

    # Load reeval if not just run
    if reeval is None and reeval_path.exists():
        with open(reeval_path, "r", encoding="utf-8") as f:
            reeval = json.load(f)

    # Phase 6: Compare
    if 6 in phases and baseline and reeval:
        compare_and_report(baseline, reeval, cycle_dir)
        print()

    # A cycle that studied something is finished: the next one's "what is
    # new" starts here.
    if not args.report_only and 3 in phases:
        try:
            marker.mark(cycle_dir=str(cycle_dir))
        except OSError as exc:
            print(f"[WARN] Could not record the cycle time: {exc}")

    print(f"{'=' * 60}")
    print(f"Cycle complete: {cycle_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    _fix_stdout()
    main()
