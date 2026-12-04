"""Re-score eval results using Claude as a semantic judge (FREE via Max).

Takes existing eval_results.json (with model answers) and re-evaluates
each answer using Claude as an expert judge instead of keyword matching.
Produces a parallel results file for direct comparison.

Usage:
    python scripts/run_judge_rescore.py --results evaluation/results_qwen36_agentic_vague/eval_results.json
    python scripts/run_judge_rescore.py --results evaluation/results_claude_agentic_vague/eval_results.json
    python scripts/run_judge_rescore.py --results evaluation/results_local_qwen36_rag250_fixed/eval_results.json --max 20
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from core.llm_text import strip_reasoning

MAX_CONSECUTIVE_ERRORS = 3

JUDGE_SYSTEM_PROMPT = (
    "You are a senior Python/AI engineer evaluating coding assistant responses. "
    "You score answers on technical merit, not style. "
    "A strategic answer with correct reasoning scores well even without code. "
    "A code-heavy answer with wrong approach scores poorly even with good syntax. "
    "Return ONLY valid JSON, no other text."
)

JUDGE_TEMPLATE = """Evaluate this coding assistant response.

QUESTION:
{question}

MODEL'S ANSWER:
{answer}

Score each dimension 0-10:
- correctness: Is the technical approach correct? Would it solve the problem?
- completeness: Does it address the full scope of what was asked?
- code_quality: If code is present, is it well-structured and idiomatic? (5 if no code but good explanation)
- practical_utility: Would a developer find this useful in real work?
- would_execute: Would the code run without errors? (5 if no code but approach is sound)

Return ONLY this JSON:
{{"correctness": N, "completeness": N, "code_quality": N, "practical_utility": N, "would_execute": N, "brief_rationale": "one sentence"}}"""


def parse_judge_json(raw: str) -> dict:
    """Extract the judge's JSON verdict from its raw text.

    Reasoning (``<think>...</think>``) is removed first: it routinely
    contains braces and would be picked up instead of the verdict.
    """
    text = strip_reasoning(raw or "")
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            return {"error": f"bad JSON in response: {exc}"}
    return {"error": f"no JSON in response: {text[:200]}"}


def missing_question_ids(results: list, questions: dict) -> list:
    """Result ids that have no question in the eval set (cannot be judged)."""
    return [r["question_id"] for r in results if r["question_id"] not in questions]


def load_judged(judge_path: Path) -> dict:
    """Previously judged rows by id; rows where the judge call failed are left out."""
    if not judge_path.exists():
        return {}
    with open(judge_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return {r["question_id"]: r for r in rows
            if "error" not in (r.get("judge_subscores") or {})}


def _call_claude_judge(question: str, answer: str, timeout_s: int = 1800) -> dict:
    prompt = JUDGE_TEMPLATE.format(
        question=question,
        # Judge the visible answer, not the model's hidden reasoning (which
        # would also use up the 4000-character window).
        answer=strip_reasoning(answer or "")[:4000],
    ).replace("\x00", " ")

    cmd = [
        "claude", "-p",
        "--output-format", "json",
        "--system-prompt", JUDGE_SYSTEM_PROMPT,
    ]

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

        if p.returncode != 0:
            return {"error": f"exit {p.returncode}: {p.stderr[:200]}"}

        envelope = json.loads(p.stdout)
        return parse_judge_json(envelope.get("result", ""))

    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except (json.JSONDecodeError, FileNotFoundError) as exc:
        return {"error": str(exc)}


def _load_eval_set(eval_set_path: str) -> dict[str, dict]:
    with open(eval_set_path, "r", encoding="utf-8") as f:
        return {q["id"]: q for q in json.load(f)}


def _judge_score_to_normalized(judge: dict) -> float:
    dims = ["correctness", "completeness", "code_quality", "practical_utility", "would_execute"]
    vals = [judge.get(d, 0) for d in dims]
    return round(sum(vals) / (len(dims) * 10), 4)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Re-score eval results with Claude-as-judge")
    ap.add_argument("--results", required=True, help="Path to eval_results.json to re-score")
    ap.add_argument("--eval-set", default="evaluation/agent_eval_set_250_rag.json")
    ap.add_argument("--output-dir", default="", help="Output dir (default: {results_dir}_judge/)")
    ap.add_argument("--max", type=int, default=0, help="Max questions to judge (0=all)")
    ap.add_argument("--timeout", type=int, default=1800, help="Seconds per judge call")
    ap.add_argument("--allow-missing-questions", action="store_true",
                    help="Judge answers whose question id is not in --eval-set anyway "
                         "(the judge then sees a placeholder instead of the question)")
    args = ap.parse_args(argv)

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"[ERROR] Results file not found: {results_path}")
        sys.exit(1)

    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    eval_set_path = _ROOT / args.eval_set
    if eval_set_path.exists():
        questions = _load_eval_set(str(eval_set_path))
    else:
        questions = {}

    # Judging an answer without its question produces a meaningless score.
    # The default eval set does not match every results file, so check.
    missing = missing_question_ids(results, questions)
    if missing and not args.allow_missing_questions:
        where = eval_set_path if eval_set_path.exists() else f"{eval_set_path} (file not found)"
        print(f"[ERROR] {len(missing)} of {len(results)} result ids are not in the eval set "
              f"{where} (e.g. {', '.join(missing[:3])}).")
        print("        Pass the eval set these results were produced from with --eval-set, "
              "or --allow-missing-questions to judge them without question text.")
        sys.exit(1)

    if not args.output_dir:
        out_dir = results_path.parent.parent / (results_path.parent.name + "_judge")
    else:
        out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judge_path = out_dir / "judge_results.json"
    completed: dict[str, dict] = {}
    if judge_path.exists():
        completed = load_judged(judge_path)
        print(f"[RESUME] {len(completed)} already judged")
    errored: list[str] = []
    consecutive_errors = 0

    todo = [r for r in results if r["question_id"] not in completed]
    if args.max > 0:
        todo = todo[:args.max]

    print(f"[START] Judging {len(todo)} answers ({len(completed)} done, {len(results)} total)")
    print(f"[OUTPUT] {out_dir}")
    print()

    for i, r in enumerate(todo, 1):
        qid = r["question_id"]
        q = questions.get(qid, {})
        question_text = q.get("question", f"[question text not found for {qid}]")
        answer_text = r.get("answer", "")

        print(f"  [{i}/{len(todo)}] {qid}: judging...", end=" ", flush=True)
        t0 = time.time()
        judge = _call_claude_judge(question_text, answer_text, args.timeout)
        elapsed = time.time() - t0

        if "error" in judge:
            # A failed judge call is not a verdict of 0.0: leave the answer
            # unjudged so the next run retries it.
            print(f"ERROR ({judge['error']}) -- not recorded")
            errored.append(qid)
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"[FAIL] {consecutive_errors} consecutive judge failures; stopping")
                break
            continue
        else:
            consecutive_errors = 0
            judge_score = _judge_score_to_normalized(judge)
            print(f"judge={judge_score:.2f} (kw={r['score']:.2f}, delta={judge_score - r['score']:+.2f}) {elapsed:.0f}s")

        entry = {
            "question_id": qid,
            "category": r.get("category", ""),
            "keyword_score": r["score"],
            "judge_score": judge_score,
            "judge_subscores": judge,
            "keyword_subscores": r.get("subscores", {}),
            "delta": round(judge_score - r["score"], 4),
            "elapsed_s": round(elapsed, 1),
        }
        completed[qid] = entry

        tmp = judge_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(judge_path)

    all_results = list(completed.values())
    print()
    print("=" * 60)
    print(f"JUDGE RESCORE COMPLETE: {len(all_results)} questions")
    print("=" * 60)

    if all_results:
        kw_avg = sum(r["keyword_score"] for r in all_results) / len(all_results)
        judge_avg = sum(r["judge_score"] for r in all_results) / len(all_results)
        delta_avg = judge_avg - kw_avg
        print(f"  Keyword avg:  {kw_avg:.4f}")
        print(f"  Judge avg:    {judge_avg:.4f}")
        print(f"  Delta:        {delta_avg:+.4f}")
        print()

        biggest_up = sorted(all_results, key=lambda x: x["delta"], reverse=True)[:5]
        biggest_down = sorted(all_results, key=lambda x: x["delta"])[:5]
        print("Biggest judge upgrades (keyword undervalued):")
        for r in biggest_up:
            print(f"  {r['question_id']}: kw={r['keyword_score']:.2f} -> judge={r['judge_score']:.2f} ({r['delta']:+.2f})")
        print()
        print("Biggest judge downgrades (keyword overvalued):")
        for r in biggest_down:
            print(f"  {r['question_id']}: kw={r['keyword_score']:.2f} -> judge={r['judge_score']:.2f} ({r['delta']:+.2f})")

    report_path = out_dir / "judge_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        model_name = results_path.parent.name
        f.write(f"# Claude-as-Judge Rescore: {model_name}\n\n")
        f.write(f"| Metric | Keyword | Judge | Delta |\n")
        f.write(f"|:---|:---:|:---:|:---:|\n")
        if all_results:
            f.write(f"| Average | {kw_avg:.4f} | {judge_avg:.4f} | {delta_avg:+.4f} |\n\n")
        f.write("## Per-Question\n\n")
        f.write("| ID | Category | Keyword | Judge | Delta | Rationale |\n")
        f.write("|:---|:---|:---:|:---:|:---:|:---|\n")
        for r in sorted(all_results, key=lambda x: x["delta"]):
            rationale = r.get("judge_subscores", {}).get("brief_rationale", "")
            f.write(f"| {r['question_id']} | {r['category']} | {r['keyword_score']:.2f} | {r['judge_score']:.2f} | {r['delta']:+.2f} | {rationale} |\n")

    print(f"\nReport: {report_path}")
    if errored:
        print(f"[WARN] {len(errored)} answer(s) could not be judged and were not recorded; "
              f"re-run to retry them.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
