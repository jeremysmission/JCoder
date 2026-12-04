r"""Run eval set against OpenAI Codex CLI (subscription auth).

Same scorer as Qwen and Claude evals — direct 3-way comparison.

Usage (from the repo root, in a PowerShell where Codex is authenticated):
    .venv\Scripts\python.exe scripts\run_eval_codex.py --max 5
    .venv\Scripts\python.exe scripts\run_eval_codex.py --eval-set evaluation/agent_eval_set_250_rag.json
"""
from __future__ import annotations

import argparse
import json
import shutil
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


SYSTEM_CONTEXT = (
    "You are a coding assistant. Answer the following question clearly and "
    "concisely. Include code examples in markdown code blocks when appropriate. "
    "Include relevant imports. Cite sources if applicable."
)


def _codex_command() -> str | None:
    """Resolve the Codex CLI executable in a Windows-friendly way."""
    if sys.platform == "win32":
        return shutil.which("codex.cmd") or shutil.which("codex.exe") or shutil.which("codex")
    return shutil.which("codex")


def _query_codex(question: str, timeout_s: int = 1800) -> tuple[str, float]:
    prompt = f"{SYSTEM_CONTEXT}\n\nQuestion: {question}\n\nAnswer:"
    codex_cmd = _codex_command()
    if not codex_cmd:
        return "[ERROR: codex CLI not found]", 0.0

    t0 = time.time()
    try:
        p = subprocess.run(
            [codex_cmd, "exec", "-"],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        elapsed = time.time() - t0

        if p.returncode != 0:
            return f"[ERROR: codex exit code {p.returncode}: {p.stderr[:200]}]", elapsed

        return p.stdout.strip() if p.stdout else "[ERROR: empty response]", elapsed

    except subprocess.TimeoutExpired:
        return "[ERROR: timed out]", time.time() - t0
    except FileNotFoundError:
        return "[ERROR: codex CLI not found]", 0.0


def main():
    parser = argparse.ArgumentParser(description="Run eval with Codex CLI")
    parser.add_argument("--eval-set", default=str(_ROOT / "evaluation" / "agent_eval_set_250_rag.json"))
    parser.add_argument("--output-dir", default="evaluation/results_codex_250")
    parser.add_argument("--max", type=int, default=0, help="Max questions (0=all)")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    try:
        codex_cmd = _codex_command()
        if not codex_cmd:
            raise FileNotFoundError("codex CLI not found on PATH")
        p = subprocess.run([codex_cmd, "--version"], capture_output=True, text=True, timeout=10)
        print(f"[OK] Codex CLI: {p.stdout.strip()}")
    except Exception as e:
        print(f"[FAIL] Codex CLI not available: {e}")
        sys.exit(1)

    runner = AgentEvalRunner(args.eval_set, agent=None, output_dir=args.output_dir)
    print(f"[OK] Eval set: {len(runner.questions)} questions")

    qs = runner.questions
    if args.max > 0:
        qs = qs[:args.max]

    print(f"\nRunning {len(qs)} questions with Codex CLI")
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
        answer, elapsed = _query_codex(q["question"], timeout_s=args.timeout)

        sub = runner.score_answer(q, answer)
        score = sub.get("weighted_total", 0.0)
        er = EvalResult(
            question_id=qid, category=q["category"], score=round(score, 4),
            subscores=sub, answer=answer, elapsed_s=round(elapsed, 3),
            tokens_used=0, passed=score >= 0.5,
        )
        results.append(er)
        completed[qid] = asdict(er)
        tag = "PASS" if er.passed else "FAIL"
        print(f" {tag} (score={er.score:.2f}, {er.elapsed_s:.1f}s)")

        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            # everything completed so far, not only this invocation's subset
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(results_path)

    total_time = time.time() - t0_all
    runner._completed = completed
    runner.report(results, str(output_dir / "eval_report.md"))

    s = runner.summary(results)
    print(f"\n{'='*60}")
    print(f"Model: Codex CLI")
    print(f"Questions: {s['total']}")
    print(f"Passed: {s.get('passed', 0)} ({s.get('pass_rate', 0):.1%})")
    print(f"Avg score: {s.get('avg_score', 0):.4f}")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
