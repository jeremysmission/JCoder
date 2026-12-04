"""Mine git history from all RAG repos into a chronological learning curriculum.

Extracts commit message + diff pairs from:
  1. HybridRAG Educational (V1) — Feb 2026, the beginning
  2. HybridRAG V2 — Apr 2026, the evolution
  3. CorpusForge — Apr 2026, pipeline engineering

Outputs:
  - data/git_curriculum/commits_raw.jsonl — all commits chronologically
  - data/git_curriculum/commits_filtered.jsonl — meaningful commits only
  - data/git_curriculum/curriculum_stats.json — summary

Later steps:
  - Enrich with Claude Max (FREE) for expert explanations
  - Index into FTS5+FAISS for RAG
  - Export as training pairs for QLoRA

Usage:
    python scripts/mine_git_curriculum.py
    python scripts/mine_git_curriculum.py --max-diff-lines 500
    python scripts/mine_git_curriculum.py --enrich --limit 50
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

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


REPOS = [
    {
        "name": "hybridrag_v1_educational",
        "path": _repo_path("hybridrag_v1_educational", "HybridRAG3_Educational", drive_root=True),
        "description": "HybridRAG V1 — original RAG system, learned the basics",
    },
    {
        "name": "hybridrag_v2",
        "path": _repo_path("hybridrag_v2", "HybridRAG_V2_Dev2", drive_root=True),
        "description": "HybridRAG V2 — router, CRAG, entity extraction, production eval",
    },
    {
        "name": "corpusforge",
        "path": _repo_path("corpusforge", "CorpusForge_Hustle"),
        "description": "CorpusForge — 60+ format parsing, batch embedding, pipeline engineering",
    },
    {
        "name": "jcoder",
        "path": os.environ.get("JCODER_REPO_JCODER", "").strip() or str(_ROOT),
        "description": "JCoder — AI coding assistant with self-learning, RAG, agent framework",
    },
    {
        "name": "side_hustle",
        "path": _repo_path("side_hustle", "Side Hustle RAG Business"),
        "description": "Side Hustle — RAG apps for law firms and hospital clinics",
    },
    {
        "name": "ionogram_quality_tracker",
        "path": _repo_path("ionogram_quality_tracker", "Ionogram_Quality_Tracker"),
        "description": "Ionogram Quality Tracker — AI analysis of ionogram data",
    },
    {
        "name": "career_moves",
        "path": _repo_path("career_moves", "Career Moves"),
        "description": "Career Moves — Python learning, cert prep, AI apps cross-training",
    },
    {
        "name": "limitless_app",
        "path": _repo_path("limitless_app", "LimitlessApp_V2"),
        "description": "Limitless App — chat recording, perpetual context, RAG recycling",
    },
]

SKIP_PREFIXES = ["chore: sanitize", "chore(sanitize)", "Merge branch", "Merge pull"]

MEANINGFUL_PREFIXES = [
    "feat", "fix", "refactor", "perf", "add", "wire", "implement",
    "redesign", "harden", "stabilize", "upgrade", "migrate",
]

OUTPUT_DIR = _ROOT / "data" / "git_curriculum"


def mine_repo(repo: dict, max_diff_lines: int) -> list[dict]:
    """Extract all commits from a repo with messages and diffs."""
    path = repo["path"]
    if not Path(path).exists():
        print(f"  [SKIP] {path} not found")
        return []

    commits = []

    result2 = subprocess.run(
        ["git", "log", "--format=%H", "--reverse", "--no-merges"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=path, timeout=60,
    )
    hashes = [h.strip() for h in result2.stdout.strip().split("\n") if h.strip()]

    print(f"  {len(hashes)} commits to process...")

    for i, sha in enumerate(hashes):
        # Get message
        msg_result = subprocess.run(
            ["git", "log", "-1", "--format=%as%n%an%n%s%n%b", sha],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=path, timeout=10,
        )
        lines = msg_result.stdout.strip().split("\n")
        if len(lines) < 3:
            continue

        date = lines[0]
        author = lines[1]
        subject = lines[2]
        body = "\n".join(lines[3:]).strip() if len(lines) > 3 else ""

        # Get diff (limited size) — --no-ext-diff avoids binary file crashes
        try:
            diff_result = subprocess.run(
                ["git", "diff", f"{sha}~1", sha, "--stat", "--no-color", "--no-ext-diff"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=path, timeout=10,
            )
            stat = diff_result.stdout.strip() if diff_result.returncode == 0 else ""
        except Exception:
            stat = ""

        # Get actual diff — only text source files, skip binaries
        try:
            diff_result2 = subprocess.run(
                ["git", "diff", f"{sha}~1", sha, "--no-color", "--no-ext-diff",
                 "--", "*.py", "*.yaml", "*.yml", "*.toml", "*.bat", "*.md"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=path, timeout=15,
            )
            diff_lines = diff_result2.stdout.split("\n") if diff_result2.returncode == 0 else []
        except Exception:
            diff_lines = []
        if len(diff_lines) > max_diff_lines:
            diff_text = "\n".join(diff_lines[:max_diff_lines]) + f"\n... ({len(diff_lines) - max_diff_lines} more lines truncated)"
        else:
            diff_text = diff_result2.stdout

        # Get files changed
        files_result = subprocess.run(
            ["git", "diff", f"{sha}~1", sha, "--name-only"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=path, timeout=10,
        )
        files_changed = [f.strip() for f in files_result.stdout.strip().split("\n") if f.strip()]

        commits.append({
            "sha": sha[:12],
            "date": date,
            "author": author,
            "subject": subject,
            "body": body,
            "repo": repo["name"],
            "repo_description": repo["description"],
            "files_changed": files_changed,
            "files_count": len(files_changed),
            "diff_stat": stat,
            "diff": diff_text,
            "diff_lines": min(len(diff_lines), max_diff_lines),
        })

        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(hashes)} processed...", flush=True)

    return commits


def is_meaningful(commit: dict) -> bool:
    """Filter out trivial commits."""
    subject = commit["subject"].lower()

    for skip in SKIP_PREFIXES:
        if subject.startswith(skip.lower()):
            return False

    if commit["files_count"] == 0:
        return False

    if commit["diff_lines"] < 3:
        return False

    # Keep if any meaningful prefix
    for prefix in MEANINGFUL_PREFIXES:
        if subject.startswith(prefix):
            return True

    # Keep if has Python file changes
    if any(f.endswith(".py") for f in commit["files_changed"]):
        return True

    # Keep if diff is substantial
    if commit["diff_lines"] > 20:
        return True

    return True


def enrich_with_claude(commits: list[dict], limit: int = 50) -> list[dict]:
    """Use Claude Max (FREE) to generate expert explanations of each commit."""
    system = (
        "You are an expert Python/RAG developer reviewing git commits. "
        "For each commit, write a concise teaching explanation (2-4 paragraphs) covering: "
        "1) What problem this commit solves, "
        "2) How the code change works, "
        "3) What RAG/AI/Python pattern or principle this demonstrates. "
        "Write for a developer learning to build RAG systems."
    )

    enriched = []
    for i, c in enumerate(commits[:limit]):
        prompt = (
            f"Repo: {c['repo']} — {c['repo_description']}\n"
            f"Date: {c['date']}\n"
            f"Commit: {c['subject']}\n"
            f"Body: {c['body']}\n"
            f"Files: {', '.join(c['files_changed'][:10])}\n"
            f"Diff stat: {c['diff_stat']}\n\n"
            f"Diff:\n{c['diff'][:3000]}\n\n"
            f"Explain this commit as a teaching moment for someone learning RAG development."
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
                c["claude_explanation"] = envelope.get("result", "")
                c["enriched"] = True
                status = "OK"
            else:
                c["claude_explanation"] = ""
                c["enriched"] = False
                status = "FAIL"
        except Exception as e:
            c["claude_explanation"] = ""
            c["enriched"] = False
            status = f"ERROR: {e}"

        enriched.append(c)
        print(f"  [{i+1}/{min(limit, len(commits))}] {status} — {c['subject'][:60]}")

    return enriched


def main():
    parser = argparse.ArgumentParser(description="Mine git history into learning curriculum")
    parser.add_argument("--max-diff-lines", type=int, default=300,
                        help="Max diff lines per commit (default 300)")
    parser.add_argument("--enrich", action="store_true",
                        help="Enrich with Claude Max explanations (FREE)")
    parser.add_argument("--limit", type=int, default=50,
                        help="Max commits to enrich (default 50)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_commits = []
    t0 = time.time()

    for repo in REPOS:
        print(f"\n{'='*60}")
        print(f"Mining: {repo['name']} — {repo['path']}")
        print(f"{'='*60}")

        commits = mine_repo(repo, args.max_diff_lines)
        all_commits.extend(commits)
        print(f"  Extracted: {len(commits)} commits")

    # Sort chronologically
    all_commits.sort(key=lambda c: c["date"])
    print(f"\nTotal: {len(all_commits)} commits, sorted chronologically")
    print(f"Date range: {all_commits[0]['date']} → {all_commits[-1]['date']}")

    # Save raw
    raw_path = OUTPUT_DIR / "commits_raw.jsonl"
    with open(raw_path, "w", encoding="utf-8") as f:
        for c in all_commits:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Raw: {raw_path} ({raw_path.stat().st_size / 1024 / 1024:.1f} MB)")

    # Filter meaningful
    meaningful = [c for c in all_commits if is_meaningful(c)]
    filtered_path = OUTPUT_DIR / "commits_filtered.jsonl"
    with open(filtered_path, "w", encoding="utf-8") as f:
        for c in meaningful:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Filtered: {len(meaningful)}/{len(all_commits)} meaningful commits")
    print(f"Filtered: {filtered_path} ({filtered_path.stat().st_size / 1024 / 1024:.1f} MB)")

    # Per-repo breakdown
    repo_counts = {}
    for c in meaningful:
        repo_counts[c["repo"]] = repo_counts.get(c["repo"], 0) + 1

    # Stats
    stats = {
        "total_commits": len(all_commits),
        "meaningful_commits": len(meaningful),
        "filtered_out": len(all_commits) - len(meaningful),
        "date_range": f"{all_commits[0]['date']} to {all_commits[-1]['date']}",
        "per_repo": repo_counts,
        "mined_at": datetime.now().isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    stats_path = OUTPUT_DIR / "curriculum_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    print(f"\nPer repo:")
    for repo, count in repo_counts.items():
        print(f"  {repo}: {count} meaningful commits")

    # Enrich with Claude if requested
    if args.enrich:
        print(f"\n{'='*60}")
        print(f"Enriching {min(args.limit, len(meaningful))} commits with Claude Max (FREE)")
        print(f"{'='*60}")
        enriched = enrich_with_claude(meaningful, args.limit)
        enriched_path = OUTPUT_DIR / "commits_enriched.jsonl"
        with open(enriched_path, "w", encoding="utf-8") as f:
            for c in enriched:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        ok = sum(1 for c in enriched if c.get("enriched"))
        print(f"Enriched: {ok}/{len(enriched)} commits")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Done in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
