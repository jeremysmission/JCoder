"""Generate hard eval questions from real git history.

Takes meaningful commits (fixes, features, refactors) and creates eval pairs:
  - Question: "Here's the code BEFORE. Here's the problem. Fix it."
  - Answer key: The actual commit diff (written by top-tier AI on max thinking)

This tests whether Qwen can match what Claude/Codex produced on real production code.

Usage:
    python scripts/generate_git_eval.py
    python scripts/generate_git_eval.py --min-diff 10 --max-diff 200 --limit 100
"""
from __future__ import annotations

import argparse
import hashlib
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

CURRICULUM_PATH = _ROOT / "data" / "git_curriculum" / "commits_filtered.jsonl"
OUTPUT_DIR = _ROOT / "evaluation"

# Commit types that make good eval questions
FIX_PREFIXES = ["fix:", "fix(", "bugfix:", "hotfix:"]
FEAT_PREFIXES = ["feat:", "feat(", "add:", "add(", "implement:", "wire:"]
REFACTOR_PREFIXES = ["refactor:", "refactor(", "redesign:", "perf:", "harden:", "stabilize:"]

def _repo_path(name: str, dirname: str, drive_root: bool = False) -> str:
    """Location of a mined repository.

    $JCODER_REPO_<NAME> wins; otherwise the directory is looked up relative
    to this checkout (next to it, or at the root of its drive), which is
    where the repositories live on the original machine.
    """
    override = os.environ.get("JCODER_REPO_" + name.upper(), "").strip()
    if override:
        return override
    base = Path(_ROOT.anchor) if drive_root else _ROOT.parent
    return str(base / dirname)


REPO_PATHS = {
    "hybridrag_v1_educational": _repo_path("hybridrag_v1_educational", "HybridRAG3_Educational", drive_root=True),
    "hybridrag_v2": _repo_path("hybridrag_v2", "HybridRAG_V2_Dev2", drive_root=True),
    "corpusforge": _repo_path("corpusforge", "CorpusForge_Hustle"),
    "jcoder": os.environ.get("JCODER_REPO_JCODER", "").strip() or str(_ROOT),
    "side_hustle": _repo_path("side_hustle", "Side Hustle RAG Business"),
    "ionogram_quality_tracker": _repo_path("ionogram_quality_tracker", "Ionogram_Quality_Tracker"),
    "career_moves": _repo_path("career_moves", "Career Moves"),
    "limitless_app": _repo_path("limitless_app", "LimitlessApp_V2"),
}


def classify_commit(subject: str) -> str:
    s = subject.lower()
    for p in FIX_PREFIXES:
        if s.startswith(p):
            return "fix"
    for p in FEAT_PREFIXES:
        if s.startswith(p):
            return "feature"
    for p in REFACTOR_PREFIXES:
        if s.startswith(p):
            return "refactor"
    return "other"


def get_file_before(repo_path: str, sha: str, filepath: str) -> str:
    """Get the file content BEFORE this commit."""
    try:
        result = subprocess.run(
            ["git", "show", f"{sha}~1:{filepath}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=repo_path, timeout=10,
        )
        return result.stdout if result.returncode == 0 else ""
    except Exception:
        return ""


def get_file_after(repo_path: str, sha: str, filepath: str) -> str:
    """Get the file content AFTER this commit."""
    try:
        result = subprocess.run(
            ["git", "show", f"{sha}:{filepath}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=repo_path, timeout=10,
        )
        return result.stdout if result.returncode == 0 else ""
    except Exception:
        return ""


def build_question(commit: dict, before_code: str, diff: str, commit_type: str) -> dict:
    """Build an eval question from a commit."""
    subject = commit["subject"]
    body = commit.get("body", "")
    repo = commit["repo"]
    files = commit.get("files_changed", [])
    py_files = [f for f in files if f.endswith(".py")]
    primary_file = py_files[0] if py_files else files[0] if files else "unknown"

    if commit_type == "fix":
        question = (
            f"You are working on the {repo} project. "
            f"There is a bug in `{primary_file}`. "
            f"The issue is described as: \"{subject}\"\n"
        )
        if body:
            question += f"Additional context: {body}\n"
        question += (
            f"\nHere is the current code:\n"
            f"```python\n{before_code[:3000]}\n```\n\n"
            f"Fix this bug. Show the corrected code with an explanation of what was wrong "
            f"and how your fix addresses it."
        )
        difficulty = "hard"

    elif commit_type == "feature":
        question = (
            f"You are working on the {repo} project. "
            f"You need to implement: \"{subject}\"\n"
        )
        if body:
            question += f"Additional context: {body}\n"
        question += (
            f"\nHere is the existing code you need to modify or extend:\n"
            f"```python\n{before_code[:3000]}\n```\n\n"
            f"Implement this feature. Show the complete modified code with an explanation "
            f"of your approach."
        )
        difficulty = "hard"

    elif commit_type == "refactor":
        question = (
            f"You are working on the {repo} project. "
            f"The task is: \"{subject}\"\n"
        )
        if body:
            question += f"Additional context: {body}\n"
        question += (
            f"\nHere is the code to refactor:\n"
            f"```python\n{before_code[:3000]}\n```\n\n"
            f"Refactor this code. Show the improved version with an explanation of "
            f"what you changed and why."
        )
        difficulty = "advanced"

    else:
        return None

    qid = f"git_{commit['sha'][:8]}_{commit_type}"

    # Build scoring keywords from the diff
    diff_lines = diff.split("\n")
    added_lines = [l[1:].strip() for l in diff_lines if l.startswith("+") and not l.startswith("+++")]
    keywords = set()
    for line in added_lines:
        for token in line.split():
            clean = token.strip("(){}[],:;='\".#@")
            if len(clean) > 3 and clean.isidentifier():
                keywords.add(clean)

    top_keywords = sorted(keywords, key=len, reverse=True)[:15]

    return {
        "id": qid,
        "category": f"git_{commit_type}",
        "difficulty": difficulty,
        "question": question,
        "expected_keywords": top_keywords,
        "expected_imports": [],
        "scoring": {
            "has_code": 0.3,
            "has_correct_api": 0.3,
            "has_imports": 0.1,
            "is_runnable": 0.2,
            "cites_source": 0.1,
        },
        "meta": {
            "repo": repo,
            "sha": commit["sha"],
            "date": commit["date"],
            "subject": subject,
            "file": primary_file,
            "actual_diff": diff[:5000],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Generate eval questions from git history")
    parser.add_argument("--min-diff", type=int, default=10, help="Min diff lines to consider")
    parser.add_argument("--max-diff", type=int, default=200, help="Max diff lines (skip huge refactors)")
    parser.add_argument("--limit", type=int, default=100, help="Max questions to generate")
    args = parser.parse_args()

    if not CURRICULUM_PATH.exists():
        print(f"[FAIL] Run mine_git_curriculum.py first — {CURRICULUM_PATH} not found")
        sys.exit(1)

    # Load mined commits
    commits = []
    with open(CURRICULUM_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                commits.append(json.loads(line))

    print(f"Loaded {len(commits)} meaningful commits")

    questions = []
    skipped = {"no_py": 0, "too_small": 0, "too_large": 0, "no_before": 0, "other": 0}

    for c in commits:
        if len(questions) >= args.limit:
            break

        commit_type = classify_commit(c["subject"])
        if commit_type == "other":
            continue

        # Only Python file changes
        py_files = [f for f in c.get("files_changed", []) if f.endswith(".py")]
        if not py_files:
            skipped["no_py"] += 1
            continue

        diff_lines = c.get("diff_lines", 0)
        if diff_lines < args.min_diff:
            skipped["too_small"] += 1
            continue
        if diff_lines > args.max_diff:
            skipped["too_large"] += 1
            continue

        # Get the before-state of the primary Python file
        repo_path = REPO_PATHS.get(c["repo"], "")
        if not repo_path or not Path(repo_path).exists():
            continue

        primary_file = py_files[0]
        before_code = get_file_before(repo_path, c["sha"], primary_file)
        if not before_code or len(before_code) < 50:
            skipped["no_before"] += 1
            continue

        diff_text = c.get("diff", "")
        q = build_question(c, before_code, diff_text, commit_type)
        if q:
            questions.append(q)
            print(f"  [{len(questions)}/{args.limit}] {commit_type:8s} | {c['repo']:25s} | {c['subject'][:50]}")

    # Save
    out_path = OUTPUT_DIR / "git_eval_hard.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)

    # Stats
    by_type = {}
    by_repo = {}
    for q in questions:
        t = q["category"]
        by_type[t] = by_type.get(t, 0) + 1
        r = q["meta"]["repo"]
        by_repo[r] = by_repo.get(r, 0) + 1

    print(f"\n{'='*60}")
    print(f"Generated: {len(questions)} hard eval questions")
    print(f"Output: {out_path}")
    print(f"\nBy type:")
    for t, n in sorted(by_type.items()):
        print(f"  {t}: {n}")
    print(f"\nBy repo:")
    for r, n in sorted(by_repo.items()):
        print(f"  {r}: {n}")
    print(f"\nSkipped: {sum(skipped.values())} total")
    for reason, n in skipped.items():
        if n > 0:
            print(f"  {reason}: {n}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
