r"""Blind, execution-graded coding test between contestants (e.g. Claude vs the local model).

Three steps, kept apart so nobody sees the answers before answering:

  export   Write the questions (statement only) to <dir>/questions/<id>.md and
           the hidden tests to <dir>/key/<id>.json.  Contestants are given
           only the questions folder.
  (answer) Each contestant writes <dir>/answers/<name>/<id>.py.  The local
           model's agent can do this with `run-local`.
  grade    Refuses until every contestant has a file for every question
           (``--allow-missing`` counts a missing file as a fail), then runs
           each answer against the key in the sandbox and writes
           <dir>/results/<name>.jsonl and a side-by-side summary.

Usage:
  python scripts/blind_code_test.py export --bank data/eval/banks/codeforces_268.json \
        --dir data/eval/blind/run1 --per-band 2 --exclude-results data/eval/runs/calib_cf.jsonl
  python scripts/blind_code_test.py run-local --dir data/eval/blind/run1 --name qwen
  python scripts/blind_code_test.py grade --dir data/eval/blind/run1 --names claude,qwen
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _tasks(banks, per_band, seed, exclude):
    from core.playbook_gate import load_tasks
    rng = random.Random(seed)
    chosen = []
    for bank in banks:
        tasks = [t for t in load_tasks(bank) if t.task_id not in exclude]
        if per_band and any(t.rating for t in tasks):
            bands = collections.defaultdict(list)
            for t in tasks:
                bands[t.rating // 200 * 200].append(t)
            for band in sorted(bands):
                items = bands[band]
                rng.shuffle(items)
                chosen += items[:per_band]
        else:
            chosen += tasks
    return chosen


def export(args):
    exclude = set()
    for path in args.exclude_results or []:
        with open(path, encoding="utf-8") as fh:
            exclude |= {json.loads(l)["task"] for l in fh if l.strip()}
    tasks = _tasks(args.bank, args.per_band, args.seed, exclude)
    if args.function_bank:
        from core.playbook_gate import load_tasks
        extra = [t for b in args.function_bank for t in load_tasks(b) if t.task_id not in exclude]
        random.Random(args.seed).shuffle(extra)
        tasks += extra[:args.functions]
    root = Path(args.dir)
    if (root / "key").exists():
        sys.exit(f"{root} already has a key; pick a new --dir")
    (root / "questions").mkdir(parents=True, exist_ok=True)
    (root / "key").mkdir(parents=True, exist_ok=True)
    manifest = []
    for t in tasks:
        kind = "program" if t.io_tests else "function"
        how = ("Answer with a complete Python 3 program that reads standard input and "
               "writes standard output." if t.io_tests else
               f"Answer with Python code that defines `{t.expected_function}`.")
        (root / "questions" / f"{_safe(t.task_id)}.md").write_text(
            f"# {t.title or t.task_id}\n\n{t.prompt()}\n\n---\n{how} Standard library only. "
            f"Save it as answers/<your name>/{_safe(t.task_id)}.py\n", encoding="utf-8")
        (root / "key" / f"{_safe(t.task_id)}.json").write_text(json.dumps({
            "id": t.task_id, "title": t.title, "description": t.description,
            "test_code": t.test_code, "expected_function": t.expected_function,
            "category": t.category, "io_tests": t.io_tests, "time_limit": t.time_limit,
            "rating": t.rating}), encoding="utf-8")
        manifest.append({"id": _safe(t.task_id), "kind": kind, "rating": t.rating,
                         "category": t.category})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Exported {len(manifest)} questions to {root / 'questions'}; key kept in {root / 'key'}")


def _safe(task_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)


def run_local(args):
    """The local model answers through JCoder's agent: question text only,
    an empty folder and an empty memory per question, no playbook."""
    root = Path(args.dir)
    out = root / "answers" / args.name
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    from cli.agent_cmd import _build_stack
    from cli.playbook_cmd import _run_isolated
    work = tempfile.mkdtemp(prefix="jcoder_blind_")
    stack = _build_stack(working_dir=work, max_iterations=args.max_iterations)
    agent = stack["agent"]
    base = agent._system_prompt
    log = open(root / f"run_{args.name}.log", "a", encoding="utf-8")
    for item in manifest:
        target = out / f"{item['id']}.py"
        if target.exists():
            continue
        for name in os.listdir(work):
            p = os.path.join(work, name)
            shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
        question = (root / "questions" / f"{item['id']}.md").read_text(encoding="utf-8")
        t0 = time.time()
        try:
            result = _run_isolated(agent, base, question + "\n\nWrite the answer to solution.py "
                                   "in the current folder, then finish.", "")
            note = f"iterations={result.iterations} tokens={result.total_tokens}"
        except Exception as exc:
            note = f"error {exc!r}"[:200]
        sol = Path(work) / "solution.py"
        target.write_text(sol.read_text(encoding="utf-8", errors="replace")
                          if sol.exists() else "", encoding="utf-8")
        line = f"{item['id']}: {time.time() - t0:.0f}s {note}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    shutil.rmtree(work, ignore_errors=True)


def grade(args):
    from core.playbook_gate import GateTask, check
    root = Path(args.dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    names = args.names.split(",")
    missing = {n: [m["id"] for m in manifest if not (root / "answers" / n / f"{m['id']}.py").exists()]
               for n in names}
    if any(missing.values()) and not args.allow_missing:
        sys.exit("Not grading yet; answers missing: " +
                 "; ".join(f"{n}: {len(v)}" for n, v in missing.items() if v))
    (root / "results").mkdir(exist_ok=True)
    table = collections.defaultdict(dict)
    for name in names:
        with open(root / "results" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for m in manifest:
                key = json.loads((root / "key" / f"{m['id']}.json").read_text(encoding="utf-8"))
                task = GateTask(key["id"], key["title"], key["description"], key["test_code"],
                                key["expected_function"], key["category"],
                                io_tests=key["io_tests"], time_limit=key["time_limit"],
                                rating=key["rating"])
                path = root / "answers" / name / f"{m['id']}.py"
                code = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
                ok, detail = check(code, task)
                table[m["id"]][name] = ok
                fh.write(json.dumps({"id": m["id"], "rating": m["rating"], "kind": m["kind"],
                                     "pass": ok, "detail": detail[:400]}) + "\n")
    lines = ["| Question | Rating | " + " | ".join(names) + " |",
             "|---|---|" + "---|" * len(names)]
    for m in manifest:
        lines.append(f"| {m['id']} | {m['rating'] or m['kind']} | " + " | ".join(
            "pass" if table[m["id"]][n] else "fail" for n in names) + " |")
    totals = {n: sum(table[m["id"]][n] for m in manifest) for n in names}
    lines.append("| **Total** | | " + " | ".join(f"**{totals[n]}/{len(manifest)}**"
                                              for n in names) + " |")
    summary = "\n".join(lines)
    (root / "results" / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--bank", action="append", required=True)
    e.add_argument("--function-bank", action="append", default=[])
    e.add_argument("--functions", type=int, default=0)
    e.add_argument("--dir", required=True)
    e.add_argument("--per-band", type=int, default=2)
    e.add_argument("--seed", type=int, default=77)
    e.add_argument("--exclude-results", action="append", default=[])
    r = sub.add_parser("run-local")
    r.add_argument("--dir", required=True)
    r.add_argument("--name", default="local")
    r.add_argument("--max-iterations", type=int, default=25)
    g = sub.add_parser("grade")
    g.add_argument("--dir", required=True)
    g.add_argument("--names", required=True)
    g.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    {"export": export, "run-local": run_local, "grade": grade}[args.cmd](args)


if __name__ == "__main__":
    main()
