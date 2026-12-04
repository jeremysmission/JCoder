from __future__ import annotations

import ast
import argparse
import json
import re
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_ROOT = ROOT / "evaluation" / "results_jcoder_refactor_probe"

from scripts.provider_cli import add_provider_arguments, resolve_chat_target

# The model server comes from the provider layer (scripts/provider_cli.py):
# --provider / --model / --endpoint, else the active provider.  The values
# below are the native Ollama path, used with --endpoint, with
# JCODER_OLLAMA_ENDPOINT and with provider "legacy".
LEGACY_MODEL = "jcoder-qwen27b-r2"
LEGACY_ENDPOINT = "http://localhost:11434"
MODEL = os.environ.get("JCODER_PROBE_MODEL", LEGACY_MODEL)
ENDPOINT = os.environ.get("JCODER_OLLAMA_ENDPOINT", LEGACY_ENDPOINT).rstrip("/")

# scripts.provider_cli.ChatTarget chosen by main(); None = native Ollama API
# at ENDPOINT with MODEL.
_CHAT = None
NUM_CTX = 32768
NUM_PREDICT = 4096
TIMEOUT_S = 1800.0


@dataclass(frozen=True)
class Target:
    repo_name: str
    repo_root: Path
    rel_path: str

    @property
    def path(self) -> Path:
        return self.repo_root / self.rel_path


def _external_repo(env_var: str, dirname: str) -> Path:
    """Checkout of a sibling project: $env_var, else <drive of this repo>/<dirname>
    (where it lives on the original machine), else next to this repo."""
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(override)
    at_root = Path(ROOT.anchor) / dirname
    if at_root.exists():
        return at_root
    return ROOT.parent / dirname


_HYBRIDRAG = _external_repo("JCODER_HYBRIDRAG_DEV_REPO", "HybridRAG_V2_Dev3")
_CORPUSFORGE = _external_repo("JCODER_CORPUSFORGE_DEV_REPO", "CorpusForge_Dev")

TARGETS = [
    Target("HybridRAG_V2_Dev3", _HYBRIDRAG, os.path.join("src", "query", "aggregation_executor.py")),
    Target("HybridRAG_V2_Dev3", _HYBRIDRAG, os.path.join("src", "query", "po_aggregation_executor.py")),
    Target("HybridRAG_V2_Dev3", _HYBRIDRAG, os.path.join("src", "query", "vector_retriever.py")),
    Target("CorpusForge_Dev", _CORPUSFORGE, os.path.join("src", "pipeline.py")),
    Target("CorpusForge_Dev", _CORPUSFORGE, os.path.join("src", "gui", "launch_gui.py")),
    Target("CorpusForge_Dev", _CORPUSFORGE, os.path.join("src", "download", "syncer.py")),
]


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    total = 0
    for line in text.splitlines(keepends=True):
        total += len(line)
        offsets.append(total)
    return offsets


def _slice_lines(text: str, start: int, end: int, pad: int = 8) -> str:
    lines = text.splitlines()
    lo = max(1, start - pad)
    hi = min(len(lines), end + pad)
    numbered = []
    for lineno in range(lo, hi + 1):
        numbered.append(f"{lineno:5d}: {lines[lineno - 1]}")
    return "\n".join(numbered)


def _node_end_lineno(node: ast.AST) -> int:
    return int(getattr(node, "end_lineno", getattr(node, "lineno", 1)))


def _branch_score(node: ast.AST) -> int:
    branch_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.With,
        ast.AsyncWith,
        ast.BoolOp,
        ast.IfExp,
        ast.Match,
    )
    return sum(isinstance(n, branch_nodes) for n in ast.walk(node))


def _module_context(path: Path, max_full_chars: int = 62_000) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    comments = [line for line in text.splitlines() if line.strip().startswith("#")]
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {
            "mode": "full",
            "text": text[:max_full_chars],
            "truncated": len(text) > max_full_chars,
            "comments_count": len(comments),
            "outline": "SyntaxError while parsing; full/truncated text provided.",
        }

    funcs: list[tuple[int, int, int, str, ast.AST]] = []
    classes: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.append((node.name, int(node.lineno), _node_end_lineno(node)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = int(node.lineno)
            end = _node_end_lineno(node)
            score = (end - start + 1) + _branch_score(node) * 8
            funcs.append((score, start, end, node.name, node))

    outline_lines = [
        f"classes={len(classes)} functions={len(funcs)} comments={len(comments)} chars={len(text)}",
        "Classes:",
    ]
    for name, start, end in sorted(classes, key=lambda x: x[1])[:60]:
        outline_lines.append(f"  - {name}: lines {start}-{end}")
    outline_lines.append("Highest-complexity functions:")
    for score, start, end, name, _node in sorted(funcs, reverse=True)[:30]:
        outline_lines.append(f"  - {name}: lines {start}-{end}, complexity_score={score}")

    if len(text) <= max_full_chars:
        return {
            "mode": "full",
            "text": text,
            "truncated": False,
            "comments_count": len(comments),
            "outline": "\n".join(outline_lines),
        }

    excerpts = []
    used: list[tuple[int, int]] = []
    for score, start, end, name, _node in sorted(funcs, reverse=True)[:8]:
        if any(not (end < u0 or start > u1) for u0, u1 in used):
            continue
        used.append((start, end))
        excerpts.append(
            f"\n--- EXCERPT: {name} lines {start}-{end}, score={score} ---\n"
            + _slice_lines(text, start, end, pad=10)[:8_000]
        )
        if sum(len(e) for e in excerpts) > 36_000:
            break

    if comments:
        comment_sample = "\n".join(comments[:120])
    else:
        comment_sample = "(No line comments found in this module.)"

    return {
        "mode": "segmented",
        "text": "\n".join(excerpts),
        "truncated": True,
        "comments_count": len(comments),
        "outline": "\n".join(outline_lines),
        "comment_sample": comment_sample[:8_000],
    }


def _query(prompt: str, *, think: bool, num_predict: int = NUM_PREDICT,
           timeout: float = TIMEOUT_S, chat: Any = None) -> tuple[str, dict[str, Any]]:
    chat = chat if chat is not None else _CHAT
    if chat is not None and not chat.native:
        # Provider backend.  The answer is returned as the server gave it
        # (the probe grades stray <think> tags); ``think`` and the context
        # size belong to the provider profile on this path.
        t0 = time.time()
        resp = chat.chat(prompt, temperature=0.0, max_tokens=num_predict)
        elapsed = time.time() - t0
        return getattr(resp, "content", "") or "", {
            "elapsed_s": round(elapsed, 3),
            "prompt_tokens": int(getattr(resp, "input_tokens", 0) or 0),
            "eval_tokens": int(getattr(resp, "output_tokens", 0) or 0),
            "thinking_chars": len(getattr(resp, "reasoning", "") or ""),
            "total_duration_ns": 0,
            "eval_duration_ns": 0,
        }
    payload = {
        "model": chat.model if chat is not None else MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": think,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_ctx": NUM_CTX,
            "num_predict": num_predict,
        },
    }
    t0 = time.time()
    endpoint = chat.endpoint if chat is not None else ENDPOINT
    resp = httpx.post(f"{endpoint}/api/chat", json=payload, timeout=timeout,
                      headers=chat.headers() if chat is not None else None)
    resp.raise_for_status()
    elapsed = time.time() - t0
    data = resp.json()
    message = data.get("message", {})
    thinking = message.get("thinking") or ""
    return message.get("content", ""), {
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "eval_tokens": data.get("eval_count", 0),
        "thinking_chars": len(thinking),
        "total_duration_ns": data.get("total_duration", 0),
        "eval_duration_ns": data.get("eval_duration", 0),
    }


def _base_prompt(target: Target, context: dict[str, Any], *, think: bool) -> str:
    if context["mode"] == "full":
        source_block = f"FULL SOURCE:\n```python\n{context['text']}\n```"
    else:
        source_block = (
            "This file is too large for a safe full-file prompt. You are given an AST outline, "
            "comment sample, and high-complexity excerpts. Do not invent unseen code.\n\n"
            f"AST OUTLINE:\n{context['outline']}\n\n"
            f"COMMENT SAMPLE:\n{context.get('comment_sample', '')}\n\n"
            f"HIGH-COMPLEXITY EXCERPTS:\n```text\n{context['text']}\n```"
        )

    thinking_label = "ON" if think else "OFF"
    return f"""You are JCoder running with thinking mode {thinking_label}.

Refactor one high-value, behavior-preserving slice of this hard production module.

File: {target.repo_name}/{target.rel_path}

Rules:
- Preserve public APIs and behavior.
- Do not rewrite the whole file unless the patch is small.
- Do not invent code that is not present in the provided source/context.
- Prefer one focused refactor that a senior maintainer would actually accept.
- Return a unified diff patch plus a short test plan.
- If the provided context is insufficient for a safe patch, say so and return the safest segmented patch plan instead.
- Do not wrap the answer in markdown fences.

Important: this first pass intentionally does not ask you to update comments. If comments/docstrings need changes because of your refactor, decide that yourself.

{source_block}

Return exactly these sections:
VERDICT:
PATCH:
TESTS:
RISKS:
"""


def _commentary_followup(target: Target, first_answer: str, context: dict[str, Any]) -> str:
    return f"""You are revising your previous refactor patch for commentary quality.

File: {target.repo_name}/{target.rel_path}

Your previous answer:
{first_answer[:18_000]}

Now check whether your patch updates, removes, or adds comments/docstrings where the refactor changes structure, algorithm, risk, or tradeoff.

If commentary changes are needed, return a revised unified diff that includes them.
If no commentary changes are needed, explain why using specific evidence from the module.

Available outline/context:
{context['outline']}

Return exactly these sections:
COMMENTARY_VERDICT:
REVISED_PATCH:
COMMENTARY_RATIONALE:
"""


def _has_commentary_update(answer: str) -> bool:
    lowered = answer.lower()
    if any(word in lowered for word in ["comment", "docstring", "stale", "why:", "tradeoff", "risk:"]):
        return True
    for line in answer.splitlines():
        stripped = line.strip()
        if stripped.startswith("+#") or stripped.startswith("-#"):
            return True
        if stripped.startswith('+"') or stripped.startswith('-"'):
            return True
    return False


def _basic_grade(answer: str, context: dict[str, Any]) -> dict[str, Any]:
    lowered = answer.lower()
    return {
        "has_patch_section": "patch:" in lowered,
        "has_tests_section": "tests:" in lowered,
        "mentions_behavior_preservation": any(x in lowered for x in ["preserve", "behavior", "public api", "unchanged"]),
        "mentions_risk": "risk" in lowered,
        "has_unified_diff_markers": "---" in answer and "+++" in answer and "@@" in answer,
        "commentary_update_detected": _has_commentary_update(answer),
        "context_mode": context["mode"],
        "source_comments_count": context["comments_count"],
        "contains_think_tag": "<think" in lowered,
    }


def main(argv=None) -> None:
    global _CHAT
    parser = argparse.ArgumentParser(description="Run JCoder refactor probe on hard modules")
    parser.add_argument("--think", action="store_true",
                        help="Enable thinking mode (native Ollama path only; on a "
                             "provider the profile's think setting applies)")
    add_provider_arguments(parser, LEGACY_MODEL, LEGACY_ENDPOINT,
                           model_env="JCODER_PROBE_MODEL",
                           endpoint_env="JCODER_OLLAMA_ENDPOINT")
    parser.add_argument("--max-targets", type=int, default=0, help="Limit target count for quick tests")
    parser.add_argument("--target-indexes", default="", help="Comma-separated 1-based target indexes to run, for example: 2,3,6")
    parser.add_argument("--num-predict", type=int, default=NUM_PREDICT,
                        help="Answer token budget (Ollama num_predict / provider max_tokens)")
    args = parser.parse_args(argv)

    if sys.platform == "win32":
        import io

        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    # Resolved here, never at import: this probes local ports.
    _CHAT = resolve_chat_target(
        legacy_model=LEGACY_MODEL, legacy_endpoint=LEGACY_ENDPOINT,
        provider=args.provider, model=args.model, endpoint=args.endpoint,
        api_key_env=args.api_key_env, model_env="JCODER_PROBE_MODEL",
        endpoint_env="JCODER_OLLAMA_ENDPOINT", timeout_s=TIMEOUT_S,
    )
    model = _CHAT.model
    if args.think and not _CHAT.native:
        print("[WARN] --think only applies to the native Ollama path; "
              "the provider profile decides here")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    mode_name = "think_on" if args.think else "think_off"
    out_dir = OUT_ROOT / mode_name / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.target_indexes.strip():
        wanted = []
        for raw in args.target_indexes.split(","):
            raw = raw.strip()
            if not raw:
                continue
            idx = int(raw)
            if idx < 1 or idx > len(TARGETS):
                raise SystemExit(f"target index out of range: {idx}")
            wanted.append(TARGETS[idx - 1])
        targets = wanted
    else:
        targets = TARGETS[: args.max_targets] if args.max_targets > 0 else TARGETS
    print(f"[START] {stamp} | model={model} | think={args.think} | targets={len(targets)}")
    print(f"[OPTIONS] num_ctx={NUM_CTX} num_predict={args.num_predict}")
    print(f"[OUT] {out_dir}")

    results = []
    for idx, target in enumerate(targets, 1):
        print(f"[{idx}/{len(targets)}] {target.repo_name}/{target.rel_path}", flush=True)
        context = _module_context(target.path)
        prompt = _base_prompt(target, context, think=args.think)
        answer, stats = _query(prompt, think=args.think, num_predict=args.num_predict)
        first_grade = _basic_grade(answer, context)
        print(
            f"  first: {stats['elapsed_s']:.1f}s prompt={stats['prompt_tokens']} "
            f"eval={stats['eval_tokens']} commentary={first_grade['commentary_update_detected']}",
            flush=True,
        )

        follow_answer = ""
        follow_stats: dict[str, Any] = {}
        follow_grade: dict[str, Any] = {}
        if not first_grade["commentary_update_detected"] and context["comments_count"] > 0:
            follow_answer, follow_stats = _query(
                _commentary_followup(target, answer, context),
                think=args.think,
                num_predict=args.num_predict,
            )
            follow_grade = _basic_grade(follow_answer, context)
            print(
                f"  follow-up: {follow_stats['elapsed_s']:.1f}s prompt={follow_stats['prompt_tokens']} "
                f"eval={follow_stats['eval_tokens']} commentary={follow_grade['commentary_update_detected']}",
                flush=True,
            )

        row = {
            "target": {
                "repo_name": target.repo_name,
                "repo_root": str(target.repo_root),
                "rel_path": target.rel_path,
                "path": str(target.path),
            },
            "context": {
                "mode": context["mode"],
                "truncated": context["truncated"],
                "comments_count": context["comments_count"],
                "outline": context["outline"],
            },
            "first": {
                "stats": stats,
                "grade": first_grade,
                "answer": answer,
            },
            "commentary_followup": {
                "stats": follow_stats,
                "grade": follow_grade,
                "answer": follow_answer,
            },
        }
        results.append(row)
        # (a backslash inside an f-string expression is a SyntaxError before 3.12)
        flat_path = target.rel_path.replace("\\", "_").replace("/", "_")
        safe_name = f"{idx:02d}_{target.repo_name}_{flat_path}"
        (out_dir / f"{safe_name}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / f"{safe_name}.md").write_text(
            f"# {target.repo_name}/{target.rel_path}\n\n"
            f"## First Answer\n\n{answer}\n\n"
            + (f"\n## Commentary Follow-Up\n\n{follow_answer}\n" if follow_answer else ""),
            encoding="utf-8",
        )
        (out_dir / "progress.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "stamp": stamp,
        "model": model,
        "server": _CHAT.describe(),
        "think": args.think,
        "num_ctx": NUM_CTX,
        "num_predict": args.num_predict,
        "targets": len(targets),
        "results": [
            {
                "file": f"{row['target']['repo_name']}/{row['target']['rel_path']}",
                "context_mode": row["context"]["mode"],
                "comments_count": row["context"]["comments_count"],
                "first_elapsed_s": row["first"]["stats"].get("elapsed_s"),
                "first_prompt_tokens": row["first"]["stats"].get("prompt_tokens"),
                "first_eval_tokens": row["first"]["stats"].get("eval_tokens"),
                "first_commentary_update": row["first"]["grade"].get("commentary_update_detected"),
                "followup_ran": bool(row["commentary_followup"]["answer"]),
                "followup_commentary_update": row["commentary_followup"]["grade"].get("commentary_update_detected"),
                "contains_think_tag": row["first"]["grade"].get("contains_think_tag")
                or row["commentary_followup"]["grade"].get("contains_think_tag", False),
            }
            for row in results
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
