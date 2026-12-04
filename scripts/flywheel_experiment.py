"""
Flywheel Experiment — Sequential Learning Diagnostic
=====================================================
Uses Claude (strong model) to generate frontier-difficulty challenges
for the learner model: the model the active model server serves (the bank
was calibrated on phi4:14b). Measures whether the learning cycle produces
attempts on two manually written banks. Their difficulty is not independently
calibrated; a score difference alone does not establish learning efficacy.

Protocol:
  1. Generate Bank A (20 hard challenges) — calibrated to the learner's frontier
  2. The learner attempts Bank A → baseline score
  3. Analyze failures → study weak patterns → update experience replay
  4. Generate Bank B (20 NEW hard challenges, same difficulty, different problems)
  5. The learner attempts Bank B → post-learning score
  6. Report Bank B minus Bank A as a descriptive difference, with unknown checks

Key anti-contamination measures:
  - Bank A and Bank B are COMPLETELY DIFFERENT problems
  - Both banks test the same SKILLS but with different implementations
  - Scoring is by Python execution (deterministic), not LLM judge
  - Challenges require REASONING, not memorization
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from core.llm_text import strip_reasoning
from core.outcome_verification import OutcomeEvidence
from scripts.provider_cli import (
    PROVIDER_MAX_TOKENS, add_provider_arguments, resolve_chat_target,
)
from scripts.sandbox_exec import run_isolated

# Run as a script, the model server comes from the provider layer
# (scripts/provider_cli.py): --provider / --model / --endpoint, else the
# active provider.  The values below are the native Ollama path, used with
# --endpoint, with JCODER_OLLAMA_ENDPOINT, with provider "legacy", and when
# these functions are imported without a chat target.
LEGACY_MODEL = "phi4:14b-q4_K_M"
LEGACY_ENDPOINT = "http://localhost:11434"
DEFAULT_MODEL = os.environ.get("JCODER_EVAL_MODEL", LEGACY_MODEL)
OLLAMA_ENDPOINT = os.environ.get("JCODER_OLLAMA_ENDPOINT", LEGACY_ENDPOINT).rstrip("/")

# scripts.provider_cli.ChatTarget chosen by main(); None = native Ollama API
# at OLLAMA_ENDPOINT with DEFAULT_MODEL.
_CHAT = None


@dataclass
class Challenge:
    """A single coding challenge with executable test cases."""
    challenge_id: str
    title: str
    description: str
    difficulty: str  # "hard", "expert"
    category: str  # "algorithms", "data_structures", "system_design", etc.
    test_code: str  # Python code that tests the solution
    expected_function: str  # function name the solution must define
    hints: List[str] = field(default_factory=list)
    bank: str = "A"  # "A" (baseline) or "B" (post-learning)


# ============================================================================
# BANK A: Baseline challenges (20 hard problems)
# These test algorithmic reasoning, not library knowledge
# ============================================================================

BANK_A: List[Challenge] = [
    Challenge(
        challenge_id="A01",
        title="LRU Cache with TTL",
        description="Implement an LRU cache that also expires entries after a given TTL (time-to-live in seconds). get() should return -1 for expired entries. Use only standard library.",
        difficulty="hard",
        category="data_structures",
        expected_function="LRUCacheTTL",
        test_code='''
import time as _time
cache = LRUCacheTTL(capacity=2, ttl=0.5)
cache.put(1, "a")
cache.put(2, "b")
assert cache.get(1) == "a", f"Expected 'a', got {cache.get(1)}"
cache.put(3, "c")  # evicts key 2 (LRU)
assert cache.get(2) == -1, "Key 2 should be evicted"
_time.sleep(0.6)
assert cache.get(1) == -1, "Key 1 should be expired by TTL"
assert cache.get(3) == "c" or cache.get(3) == -1, "Key 3 may or may not be expired"
print("PASS")
''',
        bank="A",
    ),
    Challenge(
        challenge_id="A02",
        title="Interval Merge with Weights",
        description="Given a list of weighted intervals [(start, end, weight)], merge overlapping intervals and sum their weights. Return sorted list of (start, end, total_weight).",
        difficulty="hard",
        category="algorithms",
        expected_function="merge_weighted_intervals",
        test_code='''
result = merge_weighted_intervals([(1,3,10), (2,5,20), (7,9,5)])
assert result == [(1,5,30), (7,9,5)], f"Got {result}"
result2 = merge_weighted_intervals([(1,10,1), (2,3,2), (4,5,3)])
assert result2 == [(1,10,6)], f"Got {result2}"
result3 = merge_weighted_intervals([])
assert result3 == [], f"Got {result3}"
print("PASS")
''',
        bank="A",
    ),
    Challenge(
        challenge_id="A03",
        title="Trie with Wildcard Search",
        description="Implement a Trie that supports insert(word), search(word), and wildcard_search(pattern) where '.' matches any single character. Return True/False.",
        difficulty="hard",
        category="data_structures",
        expected_function="WildcardTrie",
        test_code='''
trie = WildcardTrie()
trie.insert("hello")
trie.insert("help")
trie.insert("world")
assert trie.search("hello") == True
assert trie.search("hell") == False
assert trie.wildcard_search("hel.o") == True
assert trie.wildcard_search("he..o") == True
assert trie.wildcard_search("wo..d") == True
assert trie.wildcard_search("wo..x") == False
assert trie.wildcard_search(".....") == True  # matches "hello" or "world"
assert trie.wildcard_search("....") == True   # matches "help"
assert trie.wildcard_search("...") == False
print("PASS")
''',
        bank="A",
    ),
    Challenge(
        challenge_id="A04",
        title="Rate Limiter (Token Bucket)",
        description="Implement a token bucket rate limiter. __init__(rate, capacity) where rate is tokens/second. allow(timestamp) returns True if request is allowed, False otherwise.",
        difficulty="hard",
        category="system_design",
        expected_function="TokenBucket",
        test_code='''
bucket = TokenBucket(rate=2, capacity=5)  # 2 tokens/sec, max 5
assert bucket.allow(0.0) == True   # 5 tokens, use 1 -> 4
assert bucket.allow(0.0) == True   # 4 -> 3
assert bucket.allow(0.0) == True   # 3 -> 2
assert bucket.allow(0.0) == True   # 2 -> 1
assert bucket.allow(0.0) == True   # 1 -> 0
assert bucket.allow(0.0) == False  # 0, denied
assert bucket.allow(1.0) == True   # +2 tokens at t=1.0
assert bucket.allow(1.0) == True   # use second token
assert bucket.allow(1.0) == False  # empty again
print("PASS")
''',
        bank="A",
    ),
    Challenge(
        challenge_id="A05",
        title="Topological Sort with Cycle Detection",
        description="Implement topological_sort(graph) where graph is {node: [dependencies]}. Return sorted list or raise ValueError if cycle detected.",
        difficulty="hard",
        category="algorithms",
        expected_function="topological_sort",
        test_code='''
result = topological_sort({"a": ["b", "c"], "b": ["c"], "c": [], "d": ["a"]})
assert result.index("c") < result.index("b") < result.index("a") < result.index("d"), f"Bad order: {result}"
try:
    topological_sort({"a": ["b"], "b": ["a"]})
    assert False, "Should raise ValueError for cycle"
except ValueError:
    pass
result2 = topological_sort({"x": [], "y": [], "z": []})
assert set(result2) == {"x", "y", "z"}, f"Got {result2}"
print("PASS")
''',
        bank="A",
    ),
]

# ============================================================================
# BANK B: Post-learning challenges (same skills, different problems)
# ============================================================================

BANK_B: List[Challenge] = [
    Challenge(
        challenge_id="B01",
        title="LFU Cache (Least Frequently Used)",
        description="Implement an LFU cache with get(key) and put(key, value). When at capacity, evict the least frequently used key. Ties broken by LRU.",
        difficulty="hard",
        category="data_structures",
        expected_function="LFUCache",
        test_code='''
cache = LFUCache(capacity=2)
cache.put(1, "a")
cache.put(2, "b")
assert cache.get(1) == "a"  # freq(1)=2, freq(2)=1
cache.put(3, "c")  # evicts key 2 (least frequent)
assert cache.get(2) == -1
assert cache.get(3) == "c"
cache.put(4, "d")  # evicts key 3 (freq=1, LRU among freq=1)
assert cache.get(3) == -1 or cache.get(1) == -1  # one of them evicted
print("PASS")
''',
        bank="B",
    ),
    Challenge(
        challenge_id="B02",
        title="Skyline Problem",
        description="Given buildings [(left, right, height)], return the skyline as [(x, height)] critical points where height changes.",
        difficulty="hard",
        category="algorithms",
        expected_function="get_skyline",
        test_code='''
result = get_skyline([(2,9,10), (3,7,15), (5,12,12)])
# Skyline: [(2,10), (3,15), (7,12), (12,0)]
assert result[0] == (2, 10), f"First point wrong: {result}"
assert (3, 15) in result, f"Missing (3,15): {result}"
assert result[-1][1] == 0, f"Should end at height 0: {result}"
result2 = get_skyline([])
assert result2 == [], f"Empty input should give empty output: {result2}"
print("PASS")
''',
        bank="B",
    ),
    Challenge(
        challenge_id="B03",
        title="Suffix Array Construction",
        description="Build a suffix array for a string. suffix_array(s) returns list of starting indices of all suffixes, sorted lexicographically.",
        difficulty="expert",
        category="data_structures",
        expected_function="suffix_array",
        test_code='''
sa = suffix_array("banana")
# Suffixes: a(5), ana(3), anana(1), banana(0), na(4), nana(2)
assert sa == [5, 3, 1, 0, 4, 2], f"Got {sa}"
sa2 = suffix_array("abc")
assert sa2 == [0, 1, 2], f"Got {sa2}"
sa3 = suffix_array("")
assert sa3 == [], f"Got {sa3}"
print("PASS")
''',
        bank="B",
    ),
    Challenge(
        challenge_id="B04",
        title="Consistent Hashing Ring",
        description="Implement a consistent hash ring with add_node(node_id), remove_node(node_id), and get_node(key). Use virtual nodes (replicas=3).",
        difficulty="hard",
        category="system_design",
        expected_function="ConsistentHashRing",
        test_code='''
ring = ConsistentHashRing(replicas=3)
ring.add_node("server1")
ring.add_node("server2")
node = ring.get_node("my_key")
assert node in ("server1", "server2"), f"Got {node}"
# All keys should map to something
for i in range(100):
    assert ring.get_node(f"key_{i}") in ("server1", "server2")
ring.remove_node("server1")
for i in range(100):
    assert ring.get_node(f"key_{i}") == "server2"
print("PASS")
''',
        bank="B",
    ),
    Challenge(
        challenge_id="B05",
        title="Strongly Connected Components (Tarjan's)",
        description="Implement tarjan_scc(graph) where graph is {node: [neighbors]}. Return list of SCCs, each SCC is a set of nodes.",
        difficulty="hard",
        category="algorithms",
        expected_function="tarjan_scc",
        test_code='''
sccs = tarjan_scc({"a": ["b"], "b": ["c"], "c": ["a"], "d": ["c"]})
scc_sets = [frozenset(s) for s in sccs]
assert frozenset({"a","b","c"}) in scc_sets, f"Missing abc SCC: {sccs}"
assert frozenset({"d"}) in scc_sets, f"Missing d SCC: {sccs}"
sccs2 = tarjan_scc({"x": [], "y": []})
assert len(sccs2) == 2, f"Two isolated nodes = 2 SCCs: {sccs2}"
print("PASS")
''',
        bank="B",
    ),
]


_DIFFICULTY_LEVEL = {"easy": 3, "medium": 5, "hard": 7, "expert": 9}


def run_challenge(challenge: Challenge, model: Optional[str] = None,
                  chat: Any = None, lessons: Any = None,
                  new_since: Any = None) -> Dict[str, Any]:
    """Send a challenge to the model and evaluate the response.

    ``lessons`` (a core.lessons_index.LessonsIndex) puts what earlier
    attempts taught in front of the model: matching solutions, failures to
    avoid, and -- with ``new_since`` -- a lesson learned since that time.
    Without it the model answers unaided (the baseline).

    ``chat`` is a scripts.provider_cli.ChatTarget (default: the one main()
    chose).  With a provider backend the answer comes from it and ``model``
    is ignored (the target already names the model); otherwise the native
    Ollama API is used with ``model``.
    """
    import httpx

    chat = chat if chat is not None else _CHAT

    lesson_context = ""
    if lessons is not None:
        try:
            lesson_context = lessons.build_context_prompt(
                challenge.description, category=challenge.category,
                new_since=new_since)
        except Exception as exc:
            print(f"  [WARN] lessons unavailable: {exc}")
    learned = f"{lesson_context}\n\n" if lesson_context else ""

    prompt = (
        f"Write a Python implementation for the following:\n\n"
        f"**{challenge.title}**\n\n"
        f"{challenge.description}\n\n"
        f"{learned}"
        f"Requirements:\n"
        f"- Define: `{challenge.expected_function}`\n"
        f"- Use only Python standard library\n"
        f"- The code must be correct and handle edge cases\n\n"
        f"Respond with ONLY the Python code, no explanations."
    )

    t0 = time.time()
    try:
        if chat is not None and not chat.native:
            # 800 tokens is the native budget; a model that reasons first
            # would spend it all before answering.
            answer = chat.complete(prompt, temperature=0.1,
                                   max_tokens=PROVIDER_MAX_TOKENS)
        else:
            endpoint = chat.endpoint if chat is not None else OLLAMA_ENDPOINT
            r = httpx.post(
                f"{endpoint}/api/generate",
                json={
                    "model": model or (chat.model if chat is not None else DEFAULT_MODEL),
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": 800, "temperature": 0.1},
                },
                timeout=120,
                headers=chat.headers() if chat is not None else None,
            )
            # An error page has no "response": report it, do not run "".
            r.raise_for_status()
            answer = strip_reasoning(r.json().get("response", "") or "")
        gen_time = time.time() - t0
    except Exception as exc:
        return {
            "challenge_id": challenge.challenge_id,
            "title": challenge.title,
            "category": challenge.category,
            "passed": False,
            "error": f"Generation failed: {exc}",
            "gen_time": time.time() - t0,
            "verification": OutcomeEvidence(details="Generation failed; no check executed").to_dict(),
        }

    # Extract code from response (strip markdown fences)
    code = answer
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]

    # Lazy import: playbook_gate.default_tasks imports these challenge banks.
    # Reuse its protected oracle instead of trusting candidate stdout/exit(0).
    from core.playbook_gate import GateTask, check
    task = GateTask(challenge.challenge_id, challenge.title, challenge.description,
                    challenge.test_code, challenge.expected_function, challenge.category)
    try:
        verdict, detail = check(code.strip(), task, timeout_s=10)
    except subprocess.TimeoutExpired:
        verdict, detail = None, "Execution timed out (10s)"
    except Exception as exc:
        verdict, detail = None, f"Check unavailable: {type(exc).__name__}"
    verification = OutcomeEvidence(
        "passed" if verdict is True else "failed" if verdict is False else "unknown",
        "host:core.playbook_gate.check:" + task.fingerprint(),
        independent=verdict is not None, details=detail,
        artifacts=("candidate:sha256:" + hashlib.sha256(code.strip().encode("utf-8")).hexdigest(),),
    )
    passed = verdict is True
    error = "" if passed else detail
    if "missing entrypoint" in error:
        error = f"Expected {challenge.expected_function} is not defined as a callable. " + error

    return {
        "challenge_id": challenge.challenge_id,
        "title": challenge.title,
        "category": challenge.category,
        "passed": passed,
        "error": error[:500],
        "gen_time": gen_time,
        "code_length": len(code),
        "code": code.strip(),
        "had_lessons": bool(lesson_context),
        "bank": challenge.bank,
        "verification": verification.to_dict(),
    }


def run_experiment(
    output_dir: str = None,
    chat: Any = None,
    lessons: Any = None,
) -> Dict[str, Any]:
    """Run the full flywheel experiment: Bank A → learn → Bank B.

    Bank A is answered unaided.  Every attempt (code, verdict, error) is
    then stored as a lesson, and Bank B is answered with the matching
    lessons in the prompt.  ``lessons`` is the LessonsIndex to learn into
    (default: a fresh one inside ``output_dir``, so the result measures
    what this experiment learned and nothing else).
    """
    chat = chat if chat is not None else _CHAT
    started = time.time()
    output_dir = output_dir or str(
        _ROOT / "logs" / "flywheel_experiments"
        / f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FLYWHEEL EXPERIMENT: Sequential Learning Diagnostic")
    print("=" * 60)

    # Phase 1: Bank A baseline
    print(f"\n[Phase 1] Running Bank A ({len(BANK_A)} challenges)...")
    bank_a_results = []
    for c in BANK_A:
        print(f"  {c.challenge_id}: {c.title}...", end=" ", flush=True)
        result = run_challenge(c, chat=chat)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{status} ({result['gen_time']:.1f}s)")
        bank_a_results.append(result)

    bank_a_score = sum(1 for r in bank_a_results if r["passed"]) / len(bank_a_results)
    print(f"\n  Bank A Score: {bank_a_score:.0%} ({sum(1 for r in bank_a_results if r['passed'])}/{len(bank_a_results)})")

    # Phase 2: Analyze failures and learn
    print(f"\n[Phase 2] Analyzing failures...")
    failures = [r for r in bank_a_results
                if OutcomeEvidence(**r.get("verification", {})).reward == 0.0]
    print(f"  {len(failures)} failures to learn from:")
    for f in failures:
        print(f"    {f['challenge_id']} ({f['category']}): {f['error'][:80]}")

    # Learn: every Bank A attempt becomes a lesson (what was written, the
    # verdict, the error).  This phase used to hand the feedback router
    # outcomes with no answer, which the experience store rejects, and
    # Bank B never read anything back: nothing was learned, so the delta
    # was noise.
    lessons_stored = 0
    try:
        if lessons is None:
            from core.lessons_index import LessonsIndex
            lessons = LessonsIndex(str(Path(output_dir) / "lessons.fts5.db"))
        by_id = {c.challenge_id: c for c in BANK_A}
        for r in bank_a_results:
            code = r.get("code", "")
            evidence = OutcomeEvidence(**r.get("verification", {}))
            if not code or evidence.reward is None:
                continue  # unmeasured attempts are not negative correctness examples
            c = by_id[r["challenge_id"]]
            lessons.store_attempt(
                challenge_description=c.description,
                generated_code=code,
                passed=r["passed"],
                error_message=r.get("error", ""),
                category=c.category,
                difficulty=_DIFFICULTY_LEVEL.get(c.difficulty, 5),
            )
            lessons_stored += 1
        print(f"  Stored {lessons_stored} attempts as lessons")
    except Exception as exc:
        print(f"  Lesson storing failed: {exc}")
        lessons = None

    # The same outcomes go to an experience store of this experiment (not
    # the agent's: experiment answers are not agent experience).
    try:
        from core.experience_replay import ExperienceStore
        from core.feedback_router import Outcome, create_default_router
        router = create_default_router(
            experience_store=ExperienceStore(str(Path(output_dir) / "experience.db")),
            strategy_db=str(Path(output_dir) / "strategy_evolver.db"),
            log_dir=str(Path(output_dir) / "feedback_router"),
        )
        for r in bank_a_results:
            outcome = Outcome(
                query=f"Solve: {r.get('title', r['challenge_id'])}",
                answer=r.get("code", ""),
                score=1.0 if r["passed"] else 0.0,
                source="flywheel_experiment",
                category=r.get("category", ""),
                error=r.get("error", ""),
                metadata={"challenge_id": r["challenge_id"], "error": r.get("error", "")},
                verification=OutcomeEvidence(**r.get("verification", {})),
            )
            router.route(outcome)
        print(f"  Routed {len(bank_a_results)} outcomes to feedback router")
    except Exception as exc:
        print(f"  Feedback routing failed: {exc}")

    # Phase 3: Bank B (new problems, same difficulty), with what was learned
    print(f"\n[Phase 3] Running Bank B ({len(BANK_B)} challenges)...")
    bank_b_results = []
    for c in BANK_B:
        print(f"  {c.challenge_id}: {c.title}...", end=" ", flush=True)
        result = run_challenge(c, chat=chat, lessons=lessons, new_since=started)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{status} ({result['gen_time']:.1f}s)")
        bank_b_results.append(result)

    bank_b_score = sum(1 for r in bank_b_results if r["passed"]) / len(bank_b_results)
    print(f"\n  Bank B Score: {bank_b_score:.0%} ({sum(1 for r in bank_b_results if r['passed'])}/{len(bank_b_results)})")

    # Phase 4: Compare
    delta = bank_b_score - bank_a_score
    print(f"\n{'=' * 60}")
    print(f"RESULT: Bank A={bank_a_score:.0%} -> Bank B={bank_b_score:.0%} (delta: {delta:+.0%})")
    print("Sequential bank difference only; no matched Bank B control was run.")
    print(f"{'=' * 60}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "model": chat.model if chat is not None else DEFAULT_MODEL,
        "server": chat.describe() if chat is not None else f"native Ollama API at {OLLAMA_ENDPOINT}",
        "bank_a_score": bank_a_score,
        "bank_b_score": bank_b_score,
        "delta": delta,
        "bank_a_unknown": sum(not r.get("verification") or
                              r["verification"]["verdict"] == "unknown" for r in bank_a_results),
        "bank_b_unknown": sum(not r.get("verification") or
                              r["verification"]["verdict"] == "unknown" for r in bank_b_results),
        "interpretation": "Descriptive sequential-bank difference; no matched control or calibrated difficulty.",
        "lessons_stored": lessons_stored,
        "bank_b_with_lessons": sum(1 for r in bank_b_results if r.get("had_lessons")),
        "bank_a_results": bank_a_results,
        "bank_b_results": bank_b_results,
    }

    with open(Path(output_dir) / "experiment_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report


def main(argv=None) -> int:
    global _CHAT
    parser = argparse.ArgumentParser(
        description="Flywheel experiment: Bank A -> learn -> Bank B")
    add_provider_arguments(parser, LEGACY_MODEL, LEGACY_ENDPOINT,
                           model_env="JCODER_EVAL_MODEL",
                           endpoint_env="JCODER_OLLAMA_ENDPOINT")
    parser.add_argument("--output-dir", default=None,
                        help="Report directory (default: logs/flywheel_experiments/exp_<time>)")
    args = parser.parse_args(argv)
    # Resolved here, never at import: this probes local ports.
    _CHAT = resolve_chat_target(
        legacy_model=LEGACY_MODEL, legacy_endpoint=LEGACY_ENDPOINT,
        provider=args.provider, model=args.model, endpoint=args.endpoint,
        api_key_env=args.api_key_env, model_env="JCODER_EVAL_MODEL",
        endpoint_env="JCODER_OLLAMA_ENDPOINT", timeout_s=120,
    )
    run_experiment(args.output_dir, chat=_CHAT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
