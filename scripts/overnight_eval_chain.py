"""Overnight autonomous eval chain.

Monitors running evals, kicks off next steps when they complete:
1. Wait for Codex 250 to finish
2. Run 3-way comparison
3. Run git-hard 100 on Codex
4. Generate expanded tests from all failures
5. Run Claude distillation on failures (FREE)
6. Index distilled content into RAG

Usage:
    python scripts/overnight_eval_chain.py
    python scripts/overnight_eval_chain.py --local-results evaluation/results_local_<model>/eval_results.json

Step 5 turns eval failures into training pairs whose instructions are the
eval questions themselves.  Training or indexing on them means the eval set
is no longer held out, so the step only runs with --distill-eval-failures.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

EVAL_DIR = _ROOT / "evaluation"
# The repo venv when there is one (Windows or POSIX layout), else this interpreter.
_VENV_CANDIDATES = [
    _ROOT / ".venv" / "Scripts" / "python.exe",
    _ROOT / ".venv" / "bin" / "python",
]
VENV_PYTHON = next((str(p) for p in _VENV_CANDIDATES if p.exists()), sys.executable)

DEFAULT_WAIT_TIMEOUT_S = 12 * 3600


def wait_for_file_count(results_path: Path, target: int, poll_s: int = 60,
                        timeout_s: float | None = DEFAULT_WAIT_TIMEOUT_S):
    """Poll until results file has target number of entries.

    Raises TimeoutError after ``timeout_s`` (None = wait forever): if the
    eval being waited on has died, the file never fills up and this used to
    poll until someone killed the process.
    """
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        have = 0
        if results_path.exists():
            try:
                data = json.loads(results_path.read_text(encoding="utf-8"))
                have = len(data)
                if have >= target:
                    return data
            except Exception:
                pass
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(
                f"{results_path} has {have}/{target} entries after {timeout_s:.0f}s")
        print(f"  Waiting... ({time.strftime('%H:%M:%S')})", flush=True)
        time.sleep(poll_s)


def load_question_map(eval_set_path: Path) -> dict:
    """Eval-set questions by id ({} when the file is missing or unreadable)."""
    try:
        rows = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {q["id"]: q for q in rows if isinstance(q, dict) and "id" in q}


def run_comparison(baseline_path: str, candidate_path: str, label: str):
    """Run eval_compare.py between two result sets."""
    print(f"\n{'='*60}")
    print(f"COMPARISON: {label}")
    print(f"{'='*60}")
    result = subprocess.run(
        [VENV_PYTHON, str(_ROOT / "scripts" / "eval_compare.py"),
         "--baseline", baseline_path, "--candidate", candidate_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    print(result.stdout)
    return result.stdout


def collect_failures(results_path: Path) -> list[dict]:
    """Extract failed or low-scoring questions."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    failures = []
    for r in data:
        if not r.get("passed") or r.get("score", 1.0) < 0.7:
            failures.append(r)
    return failures


def generate_expanded_tests(failures: list[dict], output_path: Path,
                            questions: dict | None = None):
    """Create expanded test questions targeting failure categories.

    ``questions`` maps question id -> eval-set entry.  Result rows carry no
    question text, so without it an expanded test asked the model to improve
    on "question <id>" with nothing to answer and no keywords to score.
    Failures whose question cannot be found are skipped.
    """
    questions = questions or {}
    by_category = {}
    for f in failures:
        cat = f.get("category", "unknown")
        by_category.setdefault(cat, []).append(f)

    expanded = []
    for cat, fails in by_category.items():
        for f in fails:
            qid = f.get("question_id", "")
            original = questions.get(qid, {})
            original_q = f.get("question") or original.get("question", "")
            if not original_q:
                print(f"  [SKIP] {qid}: question text not found in the eval set")
                continue
            expanded.append({
                "id": f"expanded_{qid}",
                "category": cat,
                "difficulty": "advanced",
                "question": f"{original_q}\n\n"
                           f"(A previous attempt at this question scored {f.get('score', 0):.2f} "
                           f"and was insufficient.) Provide a thorough, "
                           f"production-quality answer with complete code, all imports, "
                           f"error handling, and type hints.",
                "expected_keywords": list(original.get("expected_keywords", [])),
                "expected_imports": list(original.get("expected_imports", [])),
                "scoring": {
                    "has_code": 0.3,
                    "has_correct_api": 0.3,
                    "has_imports": 0.1,
                    "is_runnable": 0.2,
                    "cites_source": 0.1,
                },
                "meta": {
                    "original_score": f.get("score", 0),
                    "original_answer": f.get("answer", "")[:500],
                    "source": "failure_expansion",
                },
            })

    output_path.write_text(
        json.dumps(expanded, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(expanded)} expanded tests -> {output_path}")
    return expanded


def distill_failures_with_claude(failures: list[dict], output_dir: Path,
                                 questions: dict | None = None):
    """Use Claude Max (FREE) to generate expert answers for failed questions.

    ``questions`` maps question id -> eval-set entry; eval result rows have
    no "question" field, so without the map every failure was skipped and
    zero pairs were written.
    """
    questions = questions or {}
    output_dir.mkdir(parents=True, exist_ok=True)

    system = (
        "You are an expert Python/RAG/AI developer. A student model got this "
        "question wrong. Provide the definitive correct answer with: "
        "1) Complete working code with all imports, "
        "2) Step-by-step explanation of WHY this approach is correct, "
        "3) Common mistakes to avoid. "
        "Write for a model that needs to learn this pattern permanently."
    )

    pairs = []
    for i, f in enumerate(failures):
        qid = f.get("question_id", f"q_{i}")
        original_q = f.get("question") or questions.get(qid, {}).get("question", "")
        if not original_q:
            print(f"  [{i+1}/{len(failures)}] SKIP — {qid}: question text not found")
            continue

        prompt = (
            f"Question the student got wrong (scored {f.get('score', 0):.2f}):\n"
            f"{original_q}\n\n"
            f"Student's incorrect answer:\n{f.get('answer', 'No answer')[:1000]}\n\n"
            f"Provide the expert correct answer."
        )

        try:
            result = subprocess.run(
                ["claude", "-p", "--output-format", "json", "--system-prompt", system],
                input=prompt.replace("\x00", " "),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=1800,
                env={**os.environ, "ANTHROPIC_API_KEY": ""},
            )
            if result.returncode == 0:
                envelope = json.loads(result.stdout)
                expert_answer = envelope.get("result", "")
                pairs.append({
                    "instruction": original_q,
                    "input": "",
                    "output": expert_answer,
                    "category": f.get("category", ""),
                    "original_score": f.get("score", 0),
                    "source": "claude_max_distillation",
                    # These pairs come from eval questions: after training
                    # or indexing on them that eval set is not held out.
                    "eval_question_id": qid,
                })
                print(f"  [{i+1}/{len(failures)}] OK — {qid}")
            else:
                print(f"  [{i+1}/{len(failures)}] FAIL — {qid}: exit {result.returncode}")
        except Exception as e:
            print(f"  [{i+1}/{len(failures)}] ERROR — {qid}: {e}")

    pairs_path = output_dir / "distilled_training_pairs.jsonl"
    with open(pairs_path, "w", encoding="utf-8") as fp:
        for p in pairs:
            fp.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Distilled {len(pairs)} training pairs -> {pairs_path}")
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Overnight autonomous eval chain")
    ap.add_argument("--codex-results",
                    default=str(EVAL_DIR / "results_codex_250" / "eval_results.json"))
    ap.add_argument("--local-results",
                    default=os.environ.get(
                        "JCODER_LOCAL_RESULTS",
                        str(EVAL_DIR / "results_local_qwen36_rag250_fixed" / "eval_results.json")),
                    help="eval_results.json of the local model under test")
    ap.add_argument("--claude-results",
                    default=str(EVAL_DIR / "results_claude_max_250" / "eval_results.json"))
    ap.add_argument("--eval-set", default=str(EVAL_DIR / "agent_eval_set_250_rag.json"),
                    help="Eval set the results were produced from (question text, keywords)")
    ap.add_argument("--target-count", type=int, default=250)
    ap.add_argument("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT_S,
                    help="Give up waiting for --codex-results after this many seconds (0 = never)")
    ap.add_argument("--distill-dir",
                    default=str(Path(os.environ.get(
                        "JCODER_DISTILL_DIR", _ROOT / "data" / "distillation"))
                        / "failure_distillation"))
    ap.add_argument("--distill-eval-failures", action="store_true",
                    help="Run step 5 (writes training pairs built from eval questions; "
                         "that eval set is then no longer held out)")
    args = ap.parse_args(argv)

    t0 = time.time()

    # Step 1: Wait for Codex 250 if not done
    codex_results = Path(args.codex_results)
    qwen_results = Path(args.local_results)
    claude_results = Path(args.claude_results)
    questions = load_question_map(Path(args.eval_set))
    if not questions:
        print(f"[WARN] eval set {args.eval_set} not readable: expanded tests and "
              f"distillation need its question text and will skip every failure")

    print("Step 1: Checking Codex 250 completion...")
    try:
        codex_data = wait_for_file_count(
            codex_results, args.target_count, timeout_s=args.wait_timeout or None)
    except TimeoutError as exc:
        print(f"[FAIL] {exc}; is the eval that writes it still running?")
        return 1
    print(f"  Codex 250 COMPLETE: {len(codex_data)} questions")

    # Step 2: 3-way comparison
    print("\nStep 2: Running 3-way comparisons...")
    run_comparison(str(claude_results), str(qwen_results), "Claude vs Qwen")
    run_comparison(str(codex_results), str(qwen_results), "Codex vs Qwen")
    run_comparison(str(claude_results), str(codex_results), "Claude vs Codex")

    # Step 3: Collect all failures across models
    print("\nStep 3: Collecting failures...")
    qwen_fails = collect_failures(qwen_results)
    print(f"  Qwen failures: {len(qwen_fails)}")

    # Step 4: Generate expanded tests from failures
    print("\nStep 4: Generating expanded tests...")
    expanded_path = EVAL_DIR / "expanded_failure_tests.json"
    generate_expanded_tests(qwen_fails, expanded_path, questions)

    # Step 5: Distill failures with Claude Max (FREE)
    if args.distill_eval_failures:
        print("\nStep 5: Distilling failures with Claude Max (FREE)...")
        print(f"[WARN] The pairs are built from questions of {Path(args.eval_set).name}: "
              f"do not report scores on that set for a model trained or indexed on them.")
        distill_failures_with_claude(qwen_fails, Path(args.distill_dir), questions)
    else:
        print("\nStep 5: skipped (pass --distill-eval-failures to build training pairs "
              "from eval failures; that makes the eval set non-held-out)")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Overnight chain complete in {elapsed/60:.1f} minutes")
    print(f"{'='*60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
