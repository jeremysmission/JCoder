"""Run eval through the FULL JCoder pipeline (retrieval + generation).

Unlike run_eval_api.py (direct API call) and run_eval_local.py (direct
model-server call), this script instantiates the real JCoder stack:

  query -> Runtime.generate(question, retrieved_context) -> score

Supports three modes:
  --backend openai   : GPT-4o or any OpenAI-compatible API
  --backend local    : The active model server (config/providers.yaml,
                       attach state; Strata first).  "ollama" is the old
                       name of this choice and still accepted; Ollama itself
                       is used only with --provider ollama / legacy,
                       --endpoint, or JCODER_OLLAMA_OPENAI_URL.
  --backend agent    : Full Agent loop with tool use

Usage:
    # GPT-4o through JCoder Runtime (generation pipeline only)
    python scripts/run_eval_pipeline.py --backend openai --model gpt-4o --max 10

    # The active model server through JCoder Runtime
    python scripts/run_eval_pipeline.py --backend local --max 10

    # Full Agent loop with GPT-4o
    python scripts/run_eval_pipeline.py --backend agent --model gpt-4o --max 5

    # With RAG retrieval from FTS5 indexes
    python scripts/run_eval_pipeline.py --backend local --rag --max 10

    # Test cascade routing with multiple models
    python scripts/run_eval_pipeline.py --backend openai --model gpt-4o --cascade --max 10

    # Any OpenAI-compatible local server with a bearer key
    python scripts/run_eval_pipeline.py --provider strata --max 10
    python scripts/run_eval_pipeline.py --endpoint http://127.0.0.1:8080/v1 --model my-model --api-key-env MY_SERVER_KEY
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from core.http_factory import is_loopback_url
from core.llm_text import strip_reasoning
from evaluation.agent_eval_runner import AgentEvalRunner, EvalResult

try:
    import httpx
except ImportError:
    print("[FAIL] httpx not installed")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------

# Used when a question is sent WITHOUT retrieved context.  Runtime's default
# prompt says "using ONLY the provided context", which makes a no-RAG run
# measure refusals instead of the model.
NO_RAG_SYSTEM_PROMPT = (
    "You are a coding assistant. Answer the user's question clearly and "
    "concisely from your own knowledge. Include code examples in markdown "
    "code blocks when appropriate, with the relevant imports."
)

ERROR_PREFIXES = ("[ERROR", "[TIMEOUT")
MAX_CONSECUTIVE_ERRORS = 3


def is_error_answer(answer) -> bool:
    """True for a placeholder answer written when the model call failed."""
    return isinstance(answer, str) and answer.startswith(ERROR_PREFIXES)


def load_completed(results_path: Path) -> dict:
    """Previously scored rows by question id; failed rows are left out so they re-run."""
    completed: dict[str, dict] = {}
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                if not is_error_answer(r.get("answer")):
                    completed[r["question_id"]] = r
    return completed


def estimate_tokens(question: str, chunk_texts: list, answer: str) -> int:
    """~4 chars/token estimate for paths that do not report usage (Runtime, cascade)."""
    return (len(question or "") + sum(len(c) for c in chunk_texts or [])
            + len(answer or "")) // 4


def _make_gate(endpoint: str):
    """Loopback endpoints stay localhost-only; any other host is allowlisted by name."""
    from core.network_gate import NetworkGate

    if is_loopback_url(endpoint):
        return NetworkGate(mode="localhost")
    host = urlparse(endpoint).hostname or ""
    return NetworkGate(mode="allowlist", allowlist=[host])


def _build_runtime(endpoint: str, model: str, api_key: str, timeout: float,
                   temperature: float = 0.1):
    """Build a JCoder Runtime pointing at the given endpoint."""
    from core.config import ModelConfig
    from core.runtime import Runtime

    config = ModelConfig(name=model, endpoint=endpoint)
    return Runtime(config, timeout=timeout, gate=_make_gate(endpoint),
                   temperature=temperature, api_key=api_key)


def _build_rag_retriever(data_dir: str, top_k: int = 5):
    """Build a federated FTS5 retriever for RAG context."""
    try:
        from agent.config_loader import load_agent_config, _build_federated, _discover_fts5_indexes
        # Index paths only: no provider is resolved for retrieval.
        config = load_agent_config(resolve_provider=False)
        if data_dir:
            config.federated_data_dir = data_dir
        fed = _build_federated(config, embedding_engine=None)
        if fed:
            print(f"[OK] RAG loaded: {len(fed.list_indexes())} FTS5 indexes")
        return fed
    except Exception as e:
        print(f"[WARN] RAG setup failed: {e}")
        return None


def _retrieve_context(fed, question: str, top_k: int = 5) -> list[dict]:
    """Retrieve RAG chunks for a question. Returns list of chunk dicts."""
    if fed is None:
        return []
    try:
        results = fed.search(question, top_k=top_k)
        chunks = []
        for r in results:
            content = getattr(r, "content", str(r))[:800]
            source = getattr(r, "source", getattr(r, "index_name", "unknown"))
            chunks.append({
                "content": content,
                "source_path": source,
                "id": f"rag_{hash(content) & 0xFFFFFF:06x}",
            })
        return chunks
    except Exception as e:
        print(f"[WARN] RAG retrieval failed: {e}")
        return []


def _build_agent(endpoint: str, model: str, api_key: str, timeout: float):
    """Build a full JCoder Agent with tools."""
    from agent.llm_backend import create_backend
    from agent.core import Agent
    from agent.tools import ToolRegistry

    backend_type = "openai"
    if "anthropic" in endpoint:
        backend_type = "anthropic"

    backend = create_backend(
        backend_type=backend_type,
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        timeout_s=timeout,
    )
    tools = ToolRegistry(working_dir=str(_ROOT))
    return Agent(
        backend=backend,
        tools=tools,
        max_iterations=10,
        max_tokens_budget=100_000,
    )


def _build_cascade(endpoint: str, model: str, api_key: str, timeout: float):
    """Build a ModelCascade with the given model as the primary level."""
    from core.config import ModelConfig
    from core.cascade import ModelCascade, CascadeLevel, estimate_answer_confidence

    config = ModelConfig(name=model, endpoint=endpoint, api_key=api_key)
    gate = _make_gate(endpoint)

    levels = [
        CascadeLevel(name="primary", model_config=config,
                      max_complexity=1.0, timeout_s=int(timeout)),
    ]
    return ModelCascade(levels, gate=gate, confidence_fn=estimate_answer_confidence)


# ---------------------------------------------------------------------------
# Cost tracking (same as run_eval_api.py)
# ---------------------------------------------------------------------------

_COST_TABLE = {
    "gpt-5.4":       {"input": 10.0,  "output": 30.0},
    "gpt-5":         {"input": 10.0,  "output": 30.0},
    "gpt-4.1":       {"input": 2.0,   "output": 8.0},
    "gpt-4.1-mini":  {"input": 0.4,   "output": 1.6},
    "gpt-4.1-nano":  {"input": 0.1,   "output": 0.4},
    "gpt-4o":        {"input": 2.5,   "output": 10.0},
    "gpt-4o-mini":   {"input": 0.15,  "output": 0.6},
}


def _estimate_cost(model: str, tokens: int) -> float:
    rates = _COST_TABLE.get(model, {"input": 0.0, "output": 0.0})
    # Rough 60/40 input/output split
    return (tokens * 0.6 * rates["input"] + tokens * 0.4 * rates["output"]) / 1_000_000


def _is_local(model: str) -> bool:
    """Legacy name-based guess; kept for callers. main() decides by endpoint."""
    return any(m in model.lower() for m in ("phi4", "phi-4", "qwen", "llama", "mistral", "devstral"))


def endpoint_is_local(endpoint: str) -> bool:
    """A model served from this machine has no API cost and needs no cloud key.

    Decided by where the endpoint points, not by what the model is called:
    "qwen" served by a cloud API costs money, and a local model whose name
    is not on a list must not be refused for lack of OPENAI_API_KEY.
    """
    return is_loopback_url(endpoint)


def resolve_api_key(local: bool, api_key_env: str = "", environ=None) -> str:
    """Bearer key for the endpoint.

    ``--api-key-env`` names the variable explicitly.  Without it a cloud
    endpoint uses OPENAI_API_KEY (as before) and a local endpoint uses
    JCODER_API_KEY -- the OpenAI key is never sent to a local server.
    """
    env = os.environ if environ is None else environ
    if api_key_env:
        return env.get(api_key_env, "")
    return env.get("JCODER_API_KEY", "") if local else env.get("OPENAI_API_KEY", "")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# --backend local with an explicit provider "legacy" (the old Ollama address).
LEGACY_OLLAMA_OPENAI_URL = "http://localhost:11434/v1"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run eval through the full JCoder pipeline")
    parser.add_argument("--backend", default="openai",
                        choices=["openai", "local", "ollama", "agent"],
                        help="openai: a cloud OpenAI-compatible API; local: the active "
                             "model server (ollama = old name for local); agent: the "
                             "full agent loop")
    parser.add_argument("--model", default=None,
                        help="Model name (default: the provider's model, else gpt-4o)")
    parser.add_argument("--endpoint", default="",
                        help="API endpoint (auto-detected from backend)")
    parser.add_argument("--provider", default="",
                        help="Provider profile from config/providers.yaml; supplies "
                             "endpoint, model and key (overrides --endpoint)")
    parser.add_argument("--active-provider", action="store_true",
                        help="Use the active provider (config/providers.yaml, "
                             "JCODER_PROVIDER, attach state) for any --backend. "
                             "Implied by --backend local without --endpoint.")
    parser.add_argument("--api-key-env", default="",
                        help="Env var holding the bearer key (default: OPENAI_API_KEY for "
                             "cloud endpoints, JCODER_API_KEY for local ones)")
    parser.add_argument("--eval-set",
                        default=str(_ROOT / "evaluation" / "agent_eval_set_200.json"))
    parser.add_argument("--output-dir", default="", help="Output dir")
    parser.add_argument("--max", type=int, default=0, help="Max questions")
    parser.add_argument("--category", action="append", help="Filter by category")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--rag", action="store_true",
                        help="Include RAG context from FTS5 indexes")
    parser.add_argument("--rag-dir", default="", help="FTS5 index directory")
    parser.add_argument("--rag-top-k", type=int, default=5)
    parser.add_argument("--cascade", action="store_true",
                        help="Use ModelCascade routing")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--budget", type=float, default=5.0,
                        help="Max spend in USD (0=unlimited, ignored for local)")
    args = parser.parse_args(argv)
    if args.backend == "local":
        args.backend = "ollama"  # one code path; the old name is in result paths

    provider_key = ""
    # The local backend without an endpoint means "the model server JCoder is
    # attached to", never a hardcoded localhost:11434.  The old URL is used
    # only when it is named: --endpoint, JCODER_OLLAMA_OPENAI_URL, or an
    # explicit provider "legacy".  No server running is a ProviderError.
    ollama_env = os.environ.get("JCODER_OLLAMA_OPENAI_URL", "").strip()
    implied = args.backend == "ollama" and not args.endpoint and not ollama_env
    if args.provider or args.active_provider or implied:
        # Resolved here, never at import: this probes local ports.
        from core.providers import resolve_provider
        from scripts.provider_cli import provider_failure_exit
        try:
            provider = resolve_provider(args.provider or None, resolve_model=True)
        except Exception as e:
            # ProviderError (detached, unusable profile, missing key): the
            # message as it is, exit 2.  Never a fallback server.
            provider_failure_exit(e, args.provider)
        # provider is None only for an explicit "legacy": the endpoint
        # defaults below apply (the old Ollama address for the local backend).
        if provider is not None:
            if provider.kind == "anthropic":
                print(f"[FAIL] Provider {provider.name!r} speaks the Anthropic protocol; "
                      f"this script needs an OpenAI-compatible endpoint")
                sys.exit(1)
            args.endpoint = provider.chat_base_url
            args.model = args.model or provider.model
            provider_key = provider.api_key
            print(f"[OK] Provider {provider.name}: {args.endpoint} (model={args.model})")
    args.model = args.model or "gpt-4o"

    # Endpoint defaults
    if not args.endpoint:
        if args.backend == "ollama":
            args.endpoint = ollama_env or LEGACY_OLLAMA_OPENAI_URL
        elif args.backend == "openai":
            args.endpoint = "https://api.openai.com/v1"
        elif args.backend == "agent":
            args.endpoint = "https://api.openai.com/v1"

    # API key: required for anything that is not on this machine
    is_local = endpoint_is_local(args.endpoint)
    api_key = provider_key or resolve_api_key(is_local, args.api_key_env)
    if not is_local and not api_key:
        key_name = args.api_key_env or "OPENAI_API_KEY"
        print(f"[FAIL] {key_name} not set (required for the non-local endpoint {args.endpoint})")
        sys.exit(1)

    # Output dir
    if not args.output_dir:
        model_slug = args.model.replace(".", "_").replace(":", "_").replace("/", "_")
        mode = f"pipeline_{args.backend}"
        if args.rag:
            mode += "_rag"
        if args.cascade:
            mode += "_cascade"
        args.output_dir = f"evaluation/results_{mode}_{model_slug}"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Build pipeline components ---
    print(f"[OK] Backend: {args.backend}")
    print(f"[OK] Model: {args.model}")
    print(f"[OK] Endpoint: {args.endpoint}")

    runtime = None
    agent = None
    cascade = None
    fed = None

    if args.backend == "agent":
        print("[OK] Building full Agent pipeline...")
        agent = _build_agent(args.endpoint, args.model, api_key, args.timeout)
        print(f"[OK] Agent ready (max_iterations=10)")
    elif args.cascade:
        print("[OK] Building ModelCascade...")
        cascade = _build_cascade(args.endpoint, args.model, api_key, args.timeout)
        print(f"[OK] Cascade ready ({len(cascade.levels)} levels)")
    else:
        print("[OK] Building Runtime...")
        runtime = _build_runtime(args.endpoint, args.model, api_key, args.timeout,
                                 temperature=args.temperature)
        print("[OK] Runtime ready")

    # Connectivity check
    if runtime:
        try:
            answer = runtime.generate("Reply with exactly: HELLO", [],
                                      system_prompt=NO_RAG_SYSTEM_PROMPT)
            print(f"[OK] Runtime verified: {strip_reasoning(answer).strip()!r}")
        except Exception as e:
            print(f"[FAIL] Runtime check failed: {e}")
            sys.exit(1)
    elif cascade:
        try:
            result = cascade.route("Reply with exactly: HELLO", [])
            print(f"[OK] Cascade verified: {result.answer.strip()!r} (model={result.model_used})")
        except Exception as e:
            print(f"[FAIL] Cascade check failed: {e}")
            sys.exit(1)

    # RAG setup
    if args.rag:
        rag_dir = args.rag_dir or str(_ROOT / "data" / "indexes")
        fed = _build_rag_retriever(rag_dir, args.rag_top_k)

    # Eval runner
    runner = AgentEvalRunner(args.eval_set, agent=agent, output_dir=args.output_dir)
    issues = runner.validate_eval_set()
    if issues:
        print(f"[WARN] {len(issues)} eval set issues (continuing)")
    else:
        print(f"[OK] Eval set valid: {len(runner.questions)} questions")

    qs = runner.questions
    if args.category:
        cats = {c.lower() for c in args.category}
        qs = [q for q in qs if q["category"].lower() in cats]
    if args.max > 0:
        qs = qs[:args.max]

    print(f"\nRunning {len(qs)} questions | backend={args.backend} | "
          f"model={args.model} | rag={'ON' if args.rag else 'OFF'} | "
          f"cascade={'ON' if args.cascade else 'OFF'}")
    if not is_local and args.budget > 0:
        print(f"Budget cap: ${args.budget:.2f}")
    print(f"Output: {args.output_dir}\n")

    # Resume
    results_path = output_dir / "eval_results.json"
    completed: dict[str, dict] = {}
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
    total_tokens = 0
    total_cost = 0.0

    for idx, q in enumerate(qs, 1):
        qid = q["id"]

        if qid in completed:
            prev = completed[qid]
            results.append(EvalResult.from_stored(prev))
            total_tokens += prev.get("tokens_used", 0)
            print(f"  [{idx}/{total}] {qid}: RESUMED (score={prev['score']:.2f})")
            continue

        # Budget guard (API models only)
        if not is_local and args.budget > 0 and total_cost >= args.budget:
            print(f"\n[WARN] Budget cap reached (${total_cost:.2f}). Stopping.")
            break

        print(f"  [{idx}/{total}] {qid}: running...", end="", flush=True)

        # RAG retrieval
        rag_chunks = _retrieve_context(fed, q["question"], args.rag_top_k) if fed else []
        chunk_texts = [c["content"] for c in rag_chunks]

        t0 = time.time()
        answer = ""
        tokens = 0
        failure = ""

        try:
            if args.backend == "agent":
                # Full agent loop
                result = agent.run(q["question"])
                answer = result.summary
                tokens = result.tokens
            elif args.cascade:
                # Cascade routing
                cr = cascade.route(q["question"], chunk_texts)
                answer = cr.answer
            else:
                # Direct Runtime generation.  Without --rag there is no
                # context, so the "ONLY the provided context" default prompt
                # must not be used.
                answer = runtime.generate(
                    q["question"], chunk_texts,
                    system_prompt=None if args.rag else NO_RAG_SYSTEM_PROMPT,
                )
        except Exception as e:
            failure = f"[ERROR: {type(e).__name__}: {e}]"

        elapsed = time.time() - t0

        if failure:
            # A failed call is not an answer: do not score or save it, so the
            # question runs again on the next (resumed) invocation.
            errored.append(qid)
            consecutive_errors += 1
            print(f" {failure} -- not recorded")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"[FAIL] {consecutive_errors} consecutive failures; stopping")
                break
            continue
        consecutive_errors = 0

        # Inline <think>...</think> must not be scored as the answer.
        answer = strip_reasoning(answer or "")
        if not tokens:
            # Runtime/cascade do not report usage; without an estimate the
            # --budget cap could never trigger.
            tokens = estimate_tokens(q["question"], chunk_texts, answer)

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
        total_tokens += tokens

        if not is_local:
            total_cost = _estimate_cost(args.model, total_tokens)

        tag = "PASS" if er.passed else "FAIL"
        cost_str = f", ${total_cost:.3f}" if not is_local else ""
        print(f" {tag} (score={er.score:.2f}, {er.elapsed_s:.1f}s{cost_str})")

        # Incremental save
        # (everything completed so far, including resumed rows outside this
        # invocation's --max/--category filter)
        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(results_path)

    wall_time = time.time() - t0_all

    # Report
    runner._completed = completed
    report_path = str(output_dir / "eval_report.md")
    runner.report(results, report_path)

    # Pipeline metadata
    meta = {
        "backend": args.backend,
        "model": args.model,
        "endpoint": args.endpoint,
        "rag": args.rag,
        "cascade": args.cascade,
        "temperature": args.temperature,
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_cost, 4) if not is_local else 0.0,
        "wall_time_s": round(wall_time, 1),
        "questions_run": len([r for r in results if r.elapsed_s > 0]),
        "questions_errored": errored,
    }
    if args.cascade and cascade:
        meta["cascade_stats"] = cascade.stats()
    with open(output_dir / "pipeline_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Print summary
    s = runner.summary(results)
    print(f"\n{'='*60}")
    print(f"Backend: {args.backend} | Model: {args.model}")
    print(f"RAG: {'ON' if args.rag else 'OFF'} | Cascade: {'ON' if args.cascade else 'OFF'}")
    print(f"Questions: {s['total']}")
    print(f"Passed: {s.get('passed', 0)} ({s.get('pass_rate', 0):.1%})")
    print(f"Avg score: {s.get('avg_score', 0):.4f}")
    print(f"Avg latency: {s.get('avg_latency_s', 0):.1f}s")
    print(f"Total time: {wall_time:.0f}s ({wall_time/60:.1f}min)")
    if not is_local:
        print(f"Estimated cost: ${total_cost:.4f}")
    if args.cascade and cascade:
        cs = cascade.stats()
        print(f"Cascade escalation rate: {cs['escalation_rate']:.1%}")
    print(f"\nPer category:")
    for cat, info in s.get("per_category", {}).items():
        print(f"  {cat:15s}: {info['avg_score']:.3f} avg, {info['pass_rate']:.0%} pass ({info['count']}q)")
    print(f"\nWorst 5:")
    for w in s.get("worst_5", []):
        print(f"  {w['id']}: {w['score']:.4f}")
    print(f"{'='*60}")

    # Cleanup
    if runtime:
        runtime.close()
    if cascade:
        cascade.close()

    if errored:
        print(f"[WARN] {len(errored)} question(s) failed and were NOT scored or saved "
              f"({', '.join(errored[:5])}{'...' if len(errored) > 5 else ''}); "
              f"re-run to retry them. The summary above covers {len(results)} of {total}.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
