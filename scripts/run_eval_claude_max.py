"""Run eval set against Claude Max via CLI (FREE — no API key).

Sends each question to Claude via `claude -p` (Max subscription auth),
scores with the same AgentEvalRunner scorer used for local models.
Results are directly comparable to run_eval_local.py output.

Usage:
    python scripts/run_eval_claude_max.py
    python scripts/run_eval_claude_max.py --eval-set evaluation/agent_eval_set_250_rag.json --max 10
    python scripts/run_eval_claude_max.py --output-dir evaluation/results_claude_max_250
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from evaluation.agent_eval_runner import AgentEvalRunner, EvalResult


SYSTEM_PROMPT = (
    "You are a coding assistant. Answer the following question clearly and "
    "concisely. Include code examples in markdown code blocks when appropriate. "
    "Include relevant imports. Cite sources if applicable."
)


def _query_claude_max(question: str, timeout_s: int = 1800) -> tuple[str, float]:
    """Call Claude via Max subscription CLI. FREE. No API key.

    Returns (answer_text, elapsed_seconds).
    ANTHROPIC_API_KEY must be blank for Max auth.
    Prompts delivered via STDIN (Windows CreateProcess safety).
    """
    cmd = [
        "claude", "-p",
        "--output-format", "json",
        "--system-prompt", SYSTEM_PROMPT,
    ]
    prompt = question.replace("\x00", " ")

    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env={**os.environ, "ANTHROPIC_API_KEY": ""},
        )
        elapsed = time.time() - t0

        if p.returncode != 0:
            return f"[ERROR: claude exit code {p.returncode}: {p.stderr[:200]}]", elapsed

        try:
            envelope = json.loads(p.stdout)
            answer = envelope.get("result", "")
            return answer, elapsed
        except json.JSONDecodeError:
            return p.stdout[:2000] if p.stdout else "[ERROR: empty response]", elapsed

    except subprocess.TimeoutExpired:
        return "[ERROR: timed out]", time.time() - t0
    except FileNotFoundError:
        return "[ERROR: claude CLI not found — is Claude Code installed?]", 0.0


def main():
    parser = argparse.ArgumentParser(description="Run eval with Claude Max (FREE)")
    parser.add_argument("--eval-set", default=str(_ROOT / "evaluation" / "agent_eval_set_250_rag.json"))
    parser.add_argument("--output-dir", default="evaluation/results_claude_max_250")
    parser.add_argument("--max", type=int, default=0, help="Max questions (0=all)")
    parser.add_argument("--category", action="append", help="Filter by category")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-question timeout (s)")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    # Verify Claude CLI available
    try:
        p = subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=10)
        print(f"[OK] Claude CLI: {p.stdout.strip()}")
    except Exception as e:
        print(f"[FAIL] Claude CLI not available: {e}")
        sys.exit(1)

    # Verify no API key (Max auth)
    if os.environ.get("ANTHROPIC_API_KEY", ""):
        print("[WARN] ANTHROPIC_API_KEY is set — clearing for Max subscription auth")

    runner = AgentEvalRunner(args.eval_set, agent=None, output_dir=args.output_dir)

    issues = runner.validate_eval_set()
    if issues:
        print(f"[WARN] {len(issues)} eval set issues")
    else:
        print(f"[OK] Eval set valid: {len(runner.questions)} questions")

    qs = runner.questions
    if args.category:
        cats = {c.lower() for c in args.category}
        qs = [q for q in qs if q["category"].lower() in cats]
    if args.max > 0:
        qs = qs[:args.max]

    print(f"\nRunning {len(qs)} questions with Claude Max (FREE)")
    print(f"Output: {args.output_dir}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "eval_results.json"

    completed = {}
    if not args.no_resume and results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                # A row whose "answer" is an error placeholder is not done:
                # leave it out so the question is asked again.
                if str(r.get("answer", "")).startswith(("[ERROR", "[TIMEOUT")):
                    continue
                completed[r["question_id"]] = r
        print(f"Resuming: {len(completed)} previously completed\n")
        from evaluation.agent_eval_runner import scorer_version_note
        if scorer_version_note(completed.values()):
            print(scorer_version_note(completed.values()) + "\n")

    results: list[EvalResult] = []
    total = len(qs)
    t0_all = time.time()

    for idx, q in enumerate(qs, 1):
        qid = q["id"]

        if qid in completed:
            prev = completed[qid]
            results.append(EvalResult.from_stored(prev))
            print(f"  [{idx}/{total}] {qid}: RESUMED (score={prev['score']:.2f})")
            continue

        print(f"  [{idx}/{total}] {qid}: running...", end="", flush=True)

        answer, elapsed = _query_claude_max(q["question"], timeout_s=args.timeout)

        sub = runner.score_answer(q, answer)
        score = sub.get("weighted_total", 0.0)
        er = EvalResult(
            question_id=qid,
            category=q["category"],
            score=round(score, 4),
            subscores=sub,
            answer=answer,
            elapsed_s=round(elapsed, 3),
            tokens_used=0,
            passed=score >= 0.5,
        )
        results.append(er)
        completed[qid] = asdict(er)
        tag = "PASS" if er.passed else "FAIL"
        print(f" {tag} (score={er.score:.2f}, {er.elapsed_s:.1f}s)")

        # Incremental save
        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            # everything completed so far, not only this invocation's subset
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(results_path)

    total_time = time.time() - t0_all

    runner._completed = completed
    report_text = runner.report(results, str(output_dir / "eval_report.md"))

    s = runner.summary(results)
    print(f"\n{'='*60}")
    print(f"Model: Claude Max (FREE via claude -p)")
    print(f"Questions: {s['total']}")
    print(f"Passed: {s.get('passed', 0)} ({s.get('pass_rate', 0):.1%})")
    print(f"Avg score: {s.get('avg_score', 0):.4f}")
    print(f"Avg latency: {s.get('avg_latency_s', 0):.1f}s")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"\nPer category:")
    for cat, info in s.get("per_category", {}).items():
        print(f"  {cat:15s}: {info['avg_score']:.3f} avg, {info['pass_rate']:.0%} pass ({info['count']}q)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
