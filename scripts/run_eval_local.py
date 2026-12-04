"""Run eval set against a local chat model (no full agent loop).

Sends each question directly to the model, scores the response
using AgentEvalRunner's deterministic scorer.

Which server is used:
  * default               -> the active model server (config/providers.yaml,
    attach state, JCODER_PROVIDER / JCODER_BASE_URL / JCODER_API_KEY, or
    ``--provider``; ``auto`` tries Strata first)
  * ``--endpoint`` given  -> the native Ollama API at that endpoint
  * provider ``legacy``   -> the old default, Ollama at http://localhost:11434
  * detached, or no model server running -> the reason is printed, exit 2

Usage (from the repo root):
    python scripts/run_eval_local.py
    python scripts/run_eval_local.py --max 10
    python scripts/run_eval_local.py --provider strata
    python scripts/run_eval_local.py --provider ollama --model phi4-mini --max 10
    python scripts/run_eval_local.py --eval-set evaluation/agent_eval_set.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Project root
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

# Windows stdout fix
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from core.llm_text import strip_reasoning
from evaluation.agent_eval_runner import AgentEvalRunner, EvalResult

try:
    import httpx
except ImportError:
    print("[FAIL] httpx not installed")
    sys.exit(1)


LEGACY_MODEL = "phi4-mini"
LEGACY_ENDPOINT = "http://localhost:11434"

# Answers that record a transport failure, not something the model said.
ERROR_PREFIXES = ("[ERROR", "[TIMEOUT")
MAX_CONSECUTIVE_ERRORS = 3


def is_error_answer(answer) -> bool:
    """True for a placeholder answer written when the model call failed."""
    return isinstance(answer, str) and answer.startswith(ERROR_PREFIXES)


def default_output_dir(model: str) -> str:
    """Per-model results directory, so two models never share a resume file."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model or "").strip("_") or "model"
    return f"evaluation/results_local_{safe}"


def load_completed(results_path: Path) -> dict:
    """Previously scored rows by question id; failed rows are left out so they re-run."""
    completed = {}
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                if not is_error_answer(r.get("answer")):
                    completed[r["question_id"]] = r
    return completed


def check_run_meta(output_dir: Path, meta: dict, resume: bool) -> str:
    """Bind a results directory to one model and eval set.

    Returns "" when the run may proceed (and records ``meta``), otherwise the
    reason resuming would mix results from a different run.
    """
    meta_path = output_dir / "run_meta.json"
    results_path = output_dir / "eval_results.json"
    if resume and results_path.exists():
        if not meta_path.exists():
            return (f"{results_path} exists but has no run_meta.json, so the model "
                    f"that produced it is unknown")
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return f"{meta_path} is unreadable ({exc})"
        # The endpoint is recorded but not compared: a discovered provider
        # may listen on a different port on every start.
        diff = [k for k in ("model", "eval_set")
                if str(prev.get(k, "")) != str(meta.get(k, ""))]
        if diff:
            return "; ".join(
                f"{k}: previous run {prev.get(k)!r}, this run {meta.get(k)!r}" for k in diff)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ""


def _resolve_backend(provider_name, timeout_s: float):
    """(backend, provider) for the configured provider, or (None, None) for legacy.

    Only call from main(): resolving a provider probes local ports.
    """
    from agent.llm_backend import create_backend_for
    from core.providers import resolve_provider

    provider = resolve_provider(provider_name or None, resolve_model=True)
    if provider is None:
        return None, None
    return create_backend_for(provider, timeout_s=timeout_s), provider


def _query_backend(backend, prompt: str, temperature: float = 0.1,
                   max_tokens: int = 4096) -> tuple[str, int]:
    """Send a prompt through a provider backend and return (answer, token_count)."""
    resp = backend.chat(
        [{"role": "user", "content": prompt}],
        tools=None, temperature=temperature, max_tokens=max_tokens,
    )
    tokens = int(getattr(resp, "input_tokens", 0) or 0) + int(getattr(resp, "output_tokens", 0) or 0)
    return strip_reasoning(resp.content or ""), tokens


def _query_ollama(prompt: str, model: str, endpoint: str,
                  temperature: float = 0.1, timeout: float = 1800.0,
                  think: bool = False, num_ctx: int = 32768,
                  api_key: str = "") -> tuple[str, int]:
    """Send a prompt to Ollama via /api/chat and return (response_text, token_count).

    Uses /api/chat (not /api/generate) because /api/generate silently ignores
    the ``think`` parameter, causing Qwen3 models to burn the entire token
    budget on hidden reasoning tokens and return empty or timeout.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": think,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
    }
    resp = httpx.post(
        f"{endpoint.rstrip('/')}/api/chat",
        json=payload,
        timeout=timeout,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
    )
    resp.raise_for_status()
    data = resp.json()
    msg = data.get("message", {})
    # Inline <think>...</think> would otherwise be scored as the answer.
    text = strip_reasoning(msg.get("content", "") or "")
    tokens = (data.get("eval_count", 0) or 0) + (data.get("prompt_eval_count", 0) or 0)
    return text, tokens


def _build_prompt(question: str) -> str:
    """Wrap the eval question in a coding assistant prompt."""
    return (
        "You are a coding assistant. Answer the following question clearly and "
        "concisely. Include code examples in markdown code blocks when appropriate. "
        "Include relevant imports. Cite sources if applicable.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run eval with a local chat model")
    parser.add_argument("--model", default=None,
                        help=f"Model name (default: the model the server serves; "
                             f"{LEGACY_MODEL} only with provider 'legacy' or --endpoint)")
    parser.add_argument("--endpoint", default=None,
                        help=f"URL of an Ollama server: use its native API for this run "
                             f"instead of the active model server (provider 'legacy' "
                             f"uses {LEGACY_ENDPOINT})")
    parser.add_argument("--provider", default=None,
                        help="Provider profile from config/providers.yaml (default: the "
                             "active model server; 'ollama' or 'legacy' to use Ollama)")
    parser.add_argument("--api-key-env", default="",
                        help="Env var holding a bearer key for --endpoint (Ollama path only)")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Answer token limit on the provider path")
    parser.add_argument("--eval-set", default=str(_ROOT / "evaluation" / "agent_eval_set_200.json"))
    parser.add_argument("--output-dir", default="",
                        help="Results directory (default: evaluation/results_local_<model>)")
    parser.add_argument("--max", type=int, default=0, help="Max questions (0=all)")
    parser.add_argument("--category", action="append", help="Filter by category")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=1800.0, help="Per-question timeout (s)")
    parser.add_argument("--think", action="store_true", help="Enable Qwen thinking mode for hard-limit probing")
    parser.add_argument("--num-ctx", type=int, default=32768,
                        help="Ollama num_ctx option (native Ollama path only)")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    backend = None
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.endpoint is None:
        # No explicit Ollama endpoint: the active model server decides.
        try:
            backend, provider = _resolve_backend(args.provider, args.timeout)
        except Exception as e:
            # Detached, no model server running, unusable profile, missing
            # key: print it and stop (ProviderError -> exit 2).  Never fall
            # back to a hardcoded server; backend is None below only for an
            # explicit provider "legacy" (or with --endpoint).
            from scripts.provider_cli import provider_failure_exit
            provider_failure_exit(e, args.provider)
        if backend is not None:
            if args.model:
                backend.model = args.model
            else:
                args.model = getattr(backend, "model", "") or provider.model
            args.endpoint = provider.base_url
            print(f"[OK] Provider {provider.name}: {args.endpoint} (model={args.model})")
    if backend is None:
        args.model = args.model or LEGACY_MODEL
        args.endpoint = args.endpoint or LEGACY_ENDPOINT
        # Verify Ollama connectivity
        try:
            r = httpx.get(f"{args.endpoint.rstrip('/')}/api/tags", timeout=5,
                          headers={"Authorization": f"Bearer {api_key}"} if api_key else None)
            models = [m["name"] for m in r.json().get("models", [])]
            if not any(args.model in m for m in models):
                print(f"[WARN] Model '{args.model}' not found in Ollama. Available: {models}")
        except Exception as e:
            print(f"[FAIL] Cannot connect to Ollama at {args.endpoint}: {e}")
            sys.exit(1)

    if not args.output_dir:
        args.output_dir = default_output_dir(args.model)

    # A results directory belongs to one model: never resume another model's answers.
    problem = check_run_meta(
        Path(args.output_dir),
        {"model": args.model, "endpoint": args.endpoint,
         "eval_set": str(Path(args.eval_set).resolve())},
        resume=not args.no_resume,
    )
    if problem:
        print(f"[FAIL] Refusing to resume in {args.output_dir}: {problem}.")
        print("       Pass --no-resume to overwrite it, or --output-dir for a fresh directory.")
        sys.exit(1)

    runner = AgentEvalRunner(args.eval_set, agent=None, output_dir=args.output_dir)

    # Validate first
    issues = runner.validate_eval_set()
    if issues:
        print(f"[WARN] {len(issues)} eval set issues:")
        for i in issues[:5]:
            print(f"  - {i}")
        # Continue anyway -- warnings not fatal
    else:
        print(f"[OK] Eval set valid: {len(runner.questions)} questions")

    # Filter
    qs = runner.questions
    if args.category:
        cats = {c.lower() for c in args.category}
        qs = [q for q in qs if q["category"].lower() in cats]
    if args.max > 0:
        qs = qs[:args.max]

    print(f"\nRunning {len(qs)} questions with model={args.model}, temp={args.temperature}")
    print(f"Qwen thinking: {'ON' if args.think else 'OFF'} | Timeout: {args.timeout:.0f}s/question")
    print(f"Output: {args.output_dir}\n")

    # Load previous results for resume
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "eval_results.json"
    completed = {}
    if not args.no_resume and results_path.exists():
        completed = load_completed(results_path)
        print(f"Resuming: {len(completed)} previously completed\n")
        from evaluation.agent_eval_runner import scorer_version_note
        if scorer_version_note(completed.values()):
            print(scorer_version_note(completed.values()) + "\n")

    results: list[EvalResult] = []
    errored: list[str] = []
    consecutive_errors = 0
    total = len(qs)
    t0_all = time.time()

    for idx, q in enumerate(qs, 1):
        qid = q["id"]

        # Resume check
        if qid in completed:
            prev = completed[qid]
            results.append(EvalResult.from_stored(prev))
            print(f"  [{idx}/{total}] {qid}: RESUMED (score={prev['score']:.2f})")
            continue

        prompt = _build_prompt(q["question"])
        print(f"  [{idx}/{total}] {qid}: running...", end="", flush=True)

        t0 = time.time()
        failure = ""
        try:
            if backend is not None:
                answer, tokens = _query_backend(
                    backend, prompt, temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            else:
                answer, tokens = _query_ollama(
                    prompt, args.model, args.endpoint,
                    temperature=args.temperature, timeout=args.timeout,
                    think=args.think, num_ctx=args.num_ctx, api_key=api_key,
                )
        except httpx.TimeoutException:
            failure = f"[TIMEOUT after {args.timeout:.0f}s]"
        except Exception as e:
            failure = f"[ERROR: {type(e).__name__}: {e}]"
        elapsed = time.time() - t0

        if failure:
            # A failed call is not an answer: do not score it, do not save it,
            # so the question runs again on the next (resumed) invocation.
            errored.append(qid)
            consecutive_errors += 1
            print(f" {failure} -- not recorded")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"[FAIL] {consecutive_errors} consecutive failures; "
                      f"stopping (is the model server up?)")
                break
            continue
        consecutive_errors = 0

        sub = runner.score_answer(q, answer)
        score = sub.get("weighted_total", 0.0)
        er = EvalResult(
            question_id=qid,
            category=q["category"],
            score=round(score, 4),
            subscores=sub,
            answer=answer,
            elapsed_s=round(elapsed, 3),
            tokens_used=tokens,
            passed=score >= 0.5,
        )
        results.append(er)
        completed[qid] = asdict(er)
        tag = "PASS" if er.passed else "FAIL"
        print(f" {tag} (score={er.score:.2f}, {er.elapsed_s:.1f}s)")

        # Incremental save: everything completed so far, including resumed
        # rows outside this invocation's --max/--category filter.
        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(results_path)

    total_time = time.time() - t0_all

    # Generate report
    runner._completed = completed
    report_text = runner.report(results, str(output_dir / "eval_report.md"))

    # Print summary
    s = runner.summary(results)
    print(f"\n{'='*60}")
    print(f"Model: {args.model}")
    print(f"Questions: {s['total']}")
    print(f"Passed: {s.get('passed', 0)} ({s.get('pass_rate', 0):.1%})")
    print(f"Avg score: {s.get('avg_score', 0):.4f}")
    print(f"Avg latency: {s.get('avg_latency_s', 0):.1f}s")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"\nPer category:")
    for cat, info in s.get("per_category", {}).items():
        print(f"  {cat:15s}: {info['avg_score']:.3f} avg, {info['pass_rate']:.0%} pass ({info['count']}q)")
    print(f"{'='*60}")

    if errored:
        print(f"[WARN] {len(errored)} question(s) failed and were NOT scored or saved "
              f"({', '.join(errored[:5])}{'...' if len(errored) > 5 else ''}); "
              f"re-run to retry them. The summary above covers {len(results)} of {total}.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
