r"""Verify eval results against unit test assertions.

Takes existing eval_results.json and runs the code through actual unit tests
from the eval set's execution_tests field.

Usage:
    python scripts\verify_unit_tests.py --results evaluation\results_codex_weakness_v1\eval_results.json --eval-set evaluation\weakness_probe_v1.json
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from core.llm_text import strip_reasoning

PYTHON = sys.executable

# One implementation for every script that executes model-written code.
from scripts.sandbox_exec import _FENCE, python_blocks, run_isolated, sandbox_env  # noqa: F401


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--eval-set", required=True)
    args = ap.parse_args(argv)

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    questions = json.loads((_ROOT / args.eval_set).read_text(encoding="utf-8"))
    qmap = {q["id"]: q for q in questions}

    passed_count = 0
    total = 0

    for r in results:
        qid = r["question_id"]
        q = qmap.get(qid)
        if not q or "execution_tests" not in q:
            continue
        test_code = q["execution_tests"].get("test_code", "")
        if not test_code:
            continue
        total += 1

        answer = r.get("answer", "")
        blocks = python_blocks(answer)
        code = blocks[0] if blocks else ""
        if not code:
            print(f"  {qid}: NO CODE BLOCK (kw={r['score']})")
            continue

        combined = code + "\n\n" + test_code
        try:
            # python -I, own temp dir, stripped environment (see run_isolated).
            p = run_isolated(combined, timeout_s=15)
            ok = p.returncode == 0 and "PASS" in p.stdout
            if ok:
                passed_count += 1
                print(f"  {qid}: PASS (kw={r['score']})")
            else:
                err = (p.stderr or p.stdout)[:120].replace("\n", " ")
                print(f"  {qid}: FAIL (kw={r['score']}) {err}")
        except subprocess.TimeoutExpired:
            print(f"  {qid}: TIMEOUT (kw={r['score']})")

    print(f"\nUNIT TEST RESULTS: {passed_count}/{total} PASS ({passed_count/total*100:.1f}%)" if total else "No tests found")
    return passed_count, total


if __name__ == "__main__":
    main()
