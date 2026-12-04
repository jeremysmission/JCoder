r"""Pass@1 execution testing for eval results.

Extracts Python code blocks from model answers and actually runs them.
Tests whether keyword-scored "correct" answers produce executable code.

Safety: each answer runs with ``python -I`` in its own throwaway directory,
with a 30s timeout and an environment stripped of the caller's variables
(no API keys).  That limits damage; it is NOT a sandbox -- the code still
has the current user's file-system and network access, so only run this
on answers from models you trust or inside a VM/container.
Many answers will fail on missing imports (torch, lancedb, etc.) —
that's expected and tracked separately from logic errors.

Usage:
    python scripts\run_eval_execution.py --results evaluation\results_local_qwen36_rag250_fixed\eval_results.json
    python scripts\run_eval_execution.py --results evaluation\results_claude_max_250\eval_results.json --max 20
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from core.llm_text import strip_reasoning

PYTHON = sys.executable

ERROR_PREFIXES = ("[ERROR", "[TIMEOUT")

# One implementation for every script that executes model-written code.
from scripts.sandbox_exec import _FENCE, python_blocks, run_isolated, sandbox_env  # noqa: F401


def _extract_code_blocks(text: str) -> list[str]:
    return python_blocks(text)


def _syntax_check(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError line {e.lineno}: {e.msg}"


def _classify_error(stderr: str) -> str:
    if "ModuleNotFoundError" in stderr or "ImportError" in stderr:
        m = re.search(r"No module named ['\"]([^'\"]+)['\"]", stderr)
        mod = m.group(1) if m else "unknown"
        return f"import:{mod}"
    if "FileNotFoundError" in stderr:
        return "file_not_found"
    if "ConnectionError" in stderr or "URLError" in stderr:
        return "network"
    if "CUDA" in stderr or "cuda" in stderr:
        return "cuda_unavailable"
    if "NameError" in stderr:
        return "name_error"
    if "TypeError" in stderr:
        return "type_error"
    if "AttributeError" in stderr:
        return "attribute_error"
    if "ValueError" in stderr:
        return "value_error"
    return "runtime_error"


def _run_code(code: str, timeout_s: int = 30) -> dict:
    try:
        t0 = time.time()
        p = run_isolated(code, timeout_s)
        elapsed = time.time() - t0

        if p.returncode == 0:
            return {
                "status": "pass",
                "exit_code": 0,
                "elapsed_s": round(elapsed, 2),
                "stdout_len": len(p.stdout),
                "error_class": "",
            }
        else:
            return {
                "status": "fail",
                "exit_code": p.returncode,
                "elapsed_s": round(elapsed, 2),
                "error_class": _classify_error(p.stderr),
                "stderr_head": p.stderr[:300],
            }
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "exit_code": -1,
            "elapsed_s": timeout_s,
            "error_class": "timeout",
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pass@1 execution testing")
    ap.add_argument("--results", required=True, help="Path to eval_results.json")
    ap.add_argument("--output-dir", default="", help="Output dir (default: {results_dir}_exec/)")
    ap.add_argument("--max", type=int, default=0, help="Max questions (0=all)")
    ap.add_argument("--timeout", type=int, default=30, help="Seconds per execution")
    ap.add_argument("--categories", default="", help="Comma-separated category filter")
    args = ap.parse_args(argv)

    results_path = Path(args.results)
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    if args.categories:
        cats = set(args.categories.split(","))
        results = [r for r in results if r.get("category") in cats]

    if not args.output_dir:
        out_dir = results_path.parent.parent / (results_path.parent.name + "_exec")
    else:
        out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exec_path = out_dir / "exec_results.json"
    completed: dict[str, dict] = {}
    if exec_path.exists():
        with open(exec_path, "r", encoding="utf-8") as f:
            completed = {r["question_id"]: r for r in json.load(f)}
        print(f"[RESUME] {len(completed)} already tested")

    todo = [r for r in results if r["question_id"] not in completed]
    if args.max > 0:
        todo = todo[:args.max]

    print(f"[START] Testing {len(todo)} answers ({len(completed)} done)")
    print(f"[OUTPUT] {out_dir}")
    print()

    stats = {"pass": 0, "fail": 0, "timeout": 0, "no_code": 0, "syntax_error": 0}
    error_classes: dict[str, int] = {}
    skipped_errors = 0

    def _save() -> None:
        tmp = exec_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(exec_path)

    for i, r in enumerate(todo, 1):
        qid = r["question_id"]
        answer = r.get("answer", "") or ""
        if answer.startswith(ERROR_PREFIXES):
            # The model call failed: there is no answer to execute.  It used
            # to be scored 0.5 as "no code", inflating the execution average.
            print(f"  [{i}/{len(todo)}] {qid}: SKIPPED (generation failed: {answer[:40]})")
            skipped_errors += 1
            continue
        blocks = _extract_code_blocks(answer)

        if not blocks:
            print(f"  [{i}/{len(todo)}] {qid}: NO CODE BLOCK")
            entry = {
                "question_id": qid, "category": r.get("category", ""),
                "keyword_score": r["score"], "exec_status": "no_code",
                "exec_score": 0.5, "error_class": "",
                "blocks_found": 0,
            }
            stats["no_code"] += 1
            completed[qid] = entry
            _save()  # this branch used to skip the incremental save
            continue

        combined = "\n\n".join(blocks)
        ok, err = _syntax_check(combined)
        if not ok:
            print(f"  [{i}/{len(todo)}] {qid}: SYNTAX ERROR ({err})")
            entry = {
                "question_id": qid, "category": r.get("category", ""),
                "keyword_score": r["score"], "exec_status": "syntax_error",
                "exec_score": 0.0, "error_class": "syntax",
                "blocks_found": len(blocks), "error_detail": err,
            }
            stats["syntax_error"] += 1
            completed[qid] = entry
        else:
            result = _run_code(combined, args.timeout)
            status = result["status"]
            ec = result.get("error_class", "")

            if status == "pass":
                label = "PASS"
                exec_score = 1.0
            elif ec.startswith("import:"):
                label = f"IMPORT ({ec})"
                exec_score = 0.7
            elif ec == "network":
                label = "NETWORK (expected)"
                exec_score = 0.7
            elif ec == "cuda_unavailable":
                label = "CUDA (expected)"
                exec_score = 0.7
            elif ec == "file_not_found":
                label = "FILE (expected)"
                exec_score = 0.6
            else:
                label = f"FAIL ({ec})"
                exec_score = 0.0

            print(f"  [{i}/{len(todo)}] {qid}: {label} (kw={r['score']:.2f}) {result['elapsed_s']:.1f}s")
            stats[status] += 1
            error_classes[ec] = error_classes.get(ec, 0) + 1

            entry = {
                "question_id": qid, "category": r.get("category", ""),
                "keyword_score": r["score"], "exec_status": status,
                "exec_score": exec_score, "error_class": ec,
                "blocks_found": len(blocks), "elapsed_s": result.get("elapsed_s", 0),
            }
            if "stderr_head" in result:
                entry["stderr_head"] = result["stderr_head"]
            completed[qid] = entry

        _save()

    if skipped_errors:
        print(f"[WARN] {skipped_errors} answer(s) were failed generations and were not tested")

    all_results = list(completed.values())
    total = len(all_results)

    print()
    print("=" * 60)
    print(f"EXECUTION TEST COMPLETE: {total} questions")
    print("=" * 60)

    if total:
        exec_pass = sum(1 for r in all_results if r["exec_status"] == "pass")
        exec_partial = sum(1 for r in all_results if r["exec_score"] >= 0.6 and r["exec_status"] != "pass")
        exec_fail = sum(1 for r in all_results if r["exec_score"] == 0.0)
        no_code = sum(1 for r in all_results if r["exec_status"] == "no_code")
        kw_avg = sum(r["keyword_score"] for r in all_results) / total
        exec_avg = sum(r["exec_score"] for r in all_results) / total

        print(f"  Clean pass:     {exec_pass}/{total} ({exec_pass/total*100:.1f}%)")
        print(f"  Partial (env):  {exec_partial}/{total} ({exec_partial/total*100:.1f}%) — import/network/cuda/file errors")
        print(f"  Real failure:   {exec_fail}/{total} ({exec_fail/total*100:.1f}%) — logic/type/name errors")
        print(f"  No code block:  {no_code}/{total} ({no_code/total*100:.1f}%)")
        print(f"  Keyword avg:    {kw_avg:.4f}")
        print(f"  Execution avg:  {exec_avg:.4f}")
        print(f"  Delta:          {exec_avg - kw_avg:+.4f}")
        print()

        if error_classes:
            print("Error breakdown:")
            for ec, count in sorted(error_classes.items(), key=lambda x: -x[1]):
                if ec:
                    print(f"  {ec}: {count}")

    report_path = out_dir / "exec_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        model_name = results_path.parent.name
        f.write(f"# Pass@1 Execution Test: {model_name}\n\n")
        if total:
            f.write(f"| Metric | Value |\n|:---|:---:|\n")
            f.write(f"| Clean pass | {exec_pass}/{total} ({exec_pass/total*100:.1f}%) |\n")
            f.write(f"| Env-blocked (partial) | {exec_partial}/{total} |\n")
            f.write(f"| Real failure | {exec_fail}/{total} |\n")
            f.write(f"| No code | {no_code}/{total} |\n")
            f.write(f"| Keyword avg | {kw_avg:.4f} |\n")
            f.write(f"| Execution avg | {exec_avg:.4f} |\n\n")
        f.write("## Per-Question\n\n")
        f.write("| ID | Category | KW Score | Exec | Error | Detail |\n")
        f.write("|:---|:---|:---:|:---:|:---|:---|\n")
        for r in sorted(all_results, key=lambda x: x["exec_score"]):
            detail = r.get("error_detail", r.get("stderr_head", ""))[:60]
            f.write(f"| {r['question_id']} | {r['category']} | {r['keyword_score']:.2f} | {r['exec_status']} | {r['error_class']} | {detail} |\n")

    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
