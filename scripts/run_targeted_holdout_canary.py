"""Run a small targeted holdout canary against a local chat model.

This is for the May 10 Qwen QLoRA targeted dataset. It asks held-out
questions that were not used for training and saves the model's visible
answers for manual review before broader eval.

The model server is the active one (config/providers.yaml, attach state,
JCODER_PROVIDER / JCODER_BASE_URL / JCODER_API_KEY, or --provider).  When
JCoder is detached or no model server is running, the script says so and
exits 2.  The fine-tuned model this canary was written for is an Ollama
import, so it is reached by naming Ollama: --provider ollama, --endpoint, or
provider "legacy" (http://localhost:11434, model jcoder-qwen27b-r2).

Usage:
    python scripts/run_targeted_holdout_canary.py --provider strata --max 5
    python scripts/run_targeted_holdout_canary.py --provider ollama --model jcoder-qwen27b-r2 --max 5
    python scripts/run_targeted_holdout_canary.py --endpoint http://localhost:11434 --model jcoder-qwen27b-r2 --think --max 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

try:
    import httpx
except ImportError:
    print("[FAIL] httpx not installed")
    sys.exit(1)


def _load_cases(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    cases: list[dict] = []
    for idx, row in enumerate(rows, 1):
        messages = row.get("messages", [])
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        reference = next((m["content"] for m in messages if m.get("role") == "assistant"), "")
        if not user:
            raise ValueError(f"{path}:{idx} has no user message")
        cases.append({
            "case_index": idx,
            "system": system,
            "question": user,
            "reference_answer": reference,
        })
    return cases


LEGACY_MODEL = "jcoder-qwen27b-r2"
LEGACY_ENDPOINT = "http://localhost:11434"


def _load_completed(results_path: Path) -> dict[int, dict]:
    """Finished cases by index; rows that recorded an error are left out so they re-run."""
    if not results_path.exists():
        return {}
    return {
        int(row["case_index"]): row
        for row in json.loads(results_path.read_text(encoding="utf-8"))
        if not row.get("error")
    }


def _results_name(model: str, think: bool) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    return f"{safe}_{'think_on' if think else 'think_off'}.json"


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


def _query_backend(backend, *, system: str, question: str, temperature: float,
                   num_predict: int) -> tuple[str, int]:
    """Ask through a provider backend; returns the visible answer and token count."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    resp = backend.chat(messages, tools=None, temperature=temperature,
                        max_tokens=num_predict if num_predict > 0 else 4096)
    tokens = int(getattr(resp, "input_tokens", 0) or 0) + int(getattr(resp, "output_tokens", 0) or 0)
    return resp.content or "", tokens


def _query_ollama(
    *,
    endpoint: str,
    model: str,
    system: str,
    question: str,
    think: bool,
    temperature: float,
    timeout: float,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
    api_key: str = "",
) -> tuple[str, int]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    if num_predict > 0:
        payload["options"]["num_predict"] = num_predict
    resp = httpx.post(
        f"{endpoint.rstrip('/')}/api/chat", json=payload, timeout=timeout,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data.get("message", {}).get("content", "") or ""
    tokens = (data.get("eval_count", 0) or 0) + (data.get("prompt_eval_count", 0) or 0)
    return text, tokens


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run targeted QLoRA holdout canary")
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
    parser.add_argument("--eval-data", type=Path, default=_ROOT / "data" / "training_targeted_round1_eval_chatml.json")
    parser.add_argument("--output-dir", type=Path, default=_ROOT / "evaluation" / "results_targeted_holdout_canary")
    parser.add_argument("--max", type=int, default=5, help="Number of holdout cases to run (0=all)")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-ctx", type=int, default=32768)
    parser.add_argument("--num-predict", type=int, default=2048, help="Maximum generated tokens (0=Ollama default)")
    parser.add_argument("--keep-alive", default="0s", help="Ollama keep_alive value; default unloads after each request")
    parser.add_argument("--think", action="store_true", help="Enable Qwen thinking mode deliberately")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    backend = None
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.endpoint is None:
        # No explicit Ollama endpoint: the active model server decides.
        try:
            backend, provider = _resolve_backend(args.provider, args.timeout)
        except Exception as exc:
            # Detached, no model server running, unusable profile, missing
            # key: print it and stop (ProviderError -> exit 2).  Never fall
            # back to a hardcoded server; backend is None below only for an
            # explicit provider "legacy" (or with --endpoint).
            from scripts.provider_cli import provider_failure_exit
            provider_failure_exit(exc, args.provider)
        if backend is not None:
            if args.model:
                backend.model = args.model
            else:
                args.model = getattr(backend, "model", "") or provider.model
            args.endpoint = provider.base_url
            print(f"[PROVIDER] {provider.name}: {args.endpoint}")
    if backend is None:
        args.model = args.model or LEGACY_MODEL
        args.endpoint = args.endpoint or LEGACY_ENDPOINT

    cases = _load_cases(args.eval_data)
    if args.max > 0:
        cases = cases[:args.max]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / _results_name(args.model, args.think)

    completed: dict[int, dict] = {}
    if not args.no_resume:
        # Errored/timed-out cases are not "done": they run again.
        completed = _load_completed(results_path)

    print(f"[START] {len(cases)} holdout canary cases | model={args.model} | think={args.think}")
    print(f"[CONFIG] num_ctx={args.num_ctx} | num_predict={args.num_predict} | keep_alive={args.keep_alive}")
    print(f"[OUTPUT] {results_path}")

    results = list(completed.values())
    for i, case in enumerate(cases, 1):
        case_index = int(case["case_index"])
        if case_index in completed:
            prev = completed[case_index]
            print(f"  [{i}/{len(cases)}] case {case_index}: RESUMED ({prev.get('elapsed_s', 0):.1f}s)")
            continue

        print(f"  [{i}/{len(cases)}] case {case_index}: running...", end="", flush=True)
        t0 = time.time()
        try:
            if backend is not None:
                answer, tokens = _query_backend(
                    backend,
                    system=case["system"],
                    question=case["question"],
                    temperature=args.temperature,
                    num_predict=args.num_predict,
                )
            else:
                answer, tokens = _query_ollama(
                    endpoint=args.endpoint,
                    model=args.model,
                    system=case["system"],
                    question=case["question"],
                    think=args.think,
                    temperature=args.temperature,
                    timeout=args.timeout,
                    num_ctx=args.num_ctx,
                    num_predict=args.num_predict,
                    keep_alive=args.keep_alive,
                    api_key=api_key,
                )
            error = ""
        except httpx.TimeoutException:
            answer = f"[TIMEOUT after {args.timeout:.0f}s]"
            tokens = 0
            error = "timeout"
        except Exception as exc:
            answer = f"[ERROR: {type(exc).__name__}: {exc}]"
            tokens = 0
            error = type(exc).__name__
        elapsed = time.time() - t0

        entry = {
            "case_index": case_index,
            "model": args.model,
            "think": args.think,
            "question": case["question"],
            "answer": answer,
            "reference_answer": case["reference_answer"],
            "elapsed_s": round(elapsed, 3),
            "tokens_used": tokens,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "keep_alive": args.keep_alive,
            "answer_chars": len(answer),
            "contains_think_tag": "<think" in answer.lower(),
            "error": error,
        }
        completed[case_index] = entry
        results = list(completed.values())
        tmp = results_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(results_path)

        status = "ERR" if error else "OK"
        print(f" {status} ({elapsed:.1f}s, {len(answer)} chars, {tokens} tokens)")

    print(f"[DONE] Saved {len(results)} results -> {results_path}")


if __name__ == "__main__":
    main()
