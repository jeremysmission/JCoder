r"""Run the Codex-designed neutral eval with real execution tests.

Extracts model's code, appends the question's unit tests,
runs the combined script. PASS only if all assertions pass.

``--model`` names the contestant: ``local`` (alias ``qwen``) is the model
served by the active provider, ``claude`` and ``codex`` are their CLIs.

Usage:
    python scripts\run_neutral_eval.py --model local
    python scripts\run_neutral_eval.py --model local --provider strata
    python scripts\run_neutral_eval.py --model local --provider ollama --local-model qwen3.6:27b-q4_K_M
    python scripts\run_neutral_eval.py --model claude
    python scripts\run_neutral_eval.py --model codex
"""
from __future__ import annotations

import argparse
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
from scripts.provider_cli import add_provider_arguments, resolve_chat_target
from scripts.sandbox_exec import run_isolated

PYTHON = sys.executable

# Run as a script, the model server comes from the provider layer
# (scripts/provider_cli.py): --provider / --model / --endpoint, else the
# active provider.  The values below are the native Ollama path, used with
# --endpoint, with JCODER_OLLAMA_ENDPOINT, with provider "legacy", and when
# these functions are imported without a chat target.
LEGACY_MODEL = "qwen3.6:27b-q4_K_M"
LEGACY_ENDPOINT = "http://localhost:11434"
DEFAULT_MODEL = os.environ.get("JCODER_EVAL_MODEL", LEGACY_MODEL)
OLLAMA_ENDPOINT = os.environ.get("JCODER_OLLAMA_ENDPOINT", LEGACY_ENDPOINT).rstrip("/")

# scripts.provider_cli.ChatTarget chosen by main(); None = native Ollama API
# at OLLAMA_ENDPOINT with DEFAULT_MODEL.
_CHAT = None

SYSTEM_PROMPT = (
    "You are a coding assistant. Return a single Python code block "
    "with the requested function or class. No explanation needed, "
    "just the code. Include necessary imports inside the code block."
)


def _query_qwen(prompt, model=None, timeout=1800, think=False, chat=None):
    """Ask the local model: through the provider backend of ``chat`` (default:
    the target main() chose).  Imported with no target at all (main() always sets one):
    the native Ollama API."""
    chat = chat if chat is not None else _CHAT
    text = f"{SYSTEM_PROMPT}\n\n{prompt}"
    if chat is not None and not chat.native:
        # ``think`` belongs to the provider profile on this path.
        return chat.complete(text, temperature=0)
    import httpx
    payload = {
        "model": model or (chat.model if chat is not None else DEFAULT_MODEL),
        "stream": False, "think": think,
        "messages": [{"role": "user", "content": text}],
        "options": {"temperature": 0, "num_ctx": 32768},
    }
    endpoint = chat.endpoint if chat is not None else OLLAMA_ENDPOINT
    resp = httpx.post(f"{endpoint}/api/chat", json=payload, timeout=timeout,
                      headers=chat.headers() if chat is not None else None)
    resp.raise_for_status()
    # Code is extracted from this text: drop any inline <think>...</think>.
    return strip_reasoning(resp.json().get("message", {}).get("content", "") or "")


def _query_claude(prompt, timeout=1800):
    cmd = ["claude", "-p", "--output-format", "json", "--system-prompt", SYSTEM_PROMPT]
    p = subprocess.run(
        cmd, input=prompt.replace("\x00", " "),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, env={**os.environ, "ANTHROPIC_API_KEY": ""},
    )
    if p.returncode != 0:
        return f"[ERROR: {p.stderr[:200]}]"
    try:
        return json.loads(p.stdout).get("result", "")
    except json.JSONDecodeError:
        return p.stdout[:3000]


def _query_codex(prompt, timeout=1800):
    import shutil
    codex = shutil.which("codex.cmd") or shutil.which("codex.exe") or shutil.which("codex")
    if not codex:
        return "[ERROR: codex CLI not found]"
    cmd = [codex, "exec", "-"]
    full = f"{SYSTEM_PROMPT}\n\n{prompt}"
    p = subprocess.run(
        cmd, input=full, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return p.stdout[:5000] if p.stdout else f"[ERROR: {p.stderr[:200]}]"


def _extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def _run_with_tests(code, test_code, timeout_s=10):
    """Run model-written code plus the question's tests.

    Isolated interpreter (python -I), throwaway working directory and an
    environment without the caller's variables (scripts/sandbox_exec.py);
    it used to run with the full environment, API keys included.
    """
    combined = code + "\n\n" + test_code
    try:
        p = run_isolated(combined, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return {"passed": False, "exit_code": -1, "stdout": "", "stderr": "TIMEOUT"}
    return {
        "passed": p.returncode == 0 and "PASS" in p.stdout,
        "exit_code": p.returncode,
        "stdout": p.stdout[:500],
        "stderr": p.stderr[:500],
    }


def _model_slug(model):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", model).strip("_") or "local"


def main(argv=None):
    global _CHAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["local", "qwen", "claude", "codex"],
                    help="Contestant: local (alias qwen) = the provider's model, "
                         "claude / codex = their CLIs")
    add_provider_arguments(ap, LEGACY_MODEL, LEGACY_ENDPOINT,
                           model_flag="--local-model", model_dest="local_model",
                           model_env="JCODER_EVAL_MODEL",
                           endpoint_env="JCODER_OLLAMA_ENDPOINT")
    ap.add_argument("--eval-set", default="evaluation/codex_neutral_hard_eval.json")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--think", action="store_true",
                    help="Enable thinking mode (native Ollama path only; on a "
                         "provider the profile's think setting applies)")
    args = ap.parse_args(argv)

    local = args.model in ("local", "qwen")
    if local:
        # Resolved here, never at import: this probes local ports.
        _CHAT = resolve_chat_target(
            legacy_model=LEGACY_MODEL, legacy_endpoint=LEGACY_ENDPOINT,
            provider=args.provider, model=args.local_model, endpoint=args.endpoint,
            api_key_env=args.api_key_env, model_env="JCODER_EVAL_MODEL",
            endpoint_env="JCODER_OLLAMA_ENDPOINT", timeout_s=args.timeout,
        )
        if args.think and not _CHAT.native:
            print("[WARN] --think only applies to the native Ollama path; "
                  "the provider profile decides here")

    with open(_ROOT / args.eval_set, "r", encoding="utf-8") as f:
        questions = json.load(f)
    if args.max > 0:
        questions = questions[:args.max]

    if not args.output_dir:
        name = args.model
        if local:
            # One directory per model: resuming must never mix two models'
            # answers.  The old default model keeps the old directory name.
            name = "qwen" if _CHAT.model == LEGACY_MODEL else _model_slug(_CHAT.model)
        args.output_dir = f"evaluation/results_{name}_neutral"
    out_dir = _ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "neutral_results.json"

    completed = {}
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            completed = {r["question_id"]: r for r in json.load(f)}

    todo = [q for q in questions if q["id"] not in completed]
    print(f"[START] Neutral eval: {args.model} | {len(todo)} questions ({len(completed)} done)")

    for i, q in enumerate(todo, 1):
        qid = q["id"]
        print(f"  [{i}/{len(todo)}] {qid}: ", end="", flush=True)

        t0 = time.time()
        try:
            if local:
                answer = _query_qwen(q["question"], timeout=args.timeout, think=args.think)
            elif args.model == "claude":
                answer = _query_claude(q["question"], timeout=args.timeout)
            else:
                answer = _query_codex(q["question"], timeout=args.timeout)
        except Exception as exc:
            answer = f"[ERROR: {type(exc).__name__}: {exc}]"
        gen_time = time.time() - t0

        code = _extract_code(answer)
        if not code:
            print(f"NO CODE ({gen_time:.0f}s)")
            entry = {"question_id": qid, "category": q["category"],
                     "passed": False, "reason": "no_code", "gen_time": round(gen_time, 1)}
        else:
            tests = q.get("execution_tests", {})
            test_code = tests.get("test_code", "")
            timeout_s = tests.get("timeout_s", 10)

            if test_code:
                result = _run_with_tests(code, test_code, timeout_s)
                status = "PASS" if result["passed"] else "FAIL"
                reason = ""
                if not result["passed"]:
                    reason = result["stderr"][:200] if result["stderr"] else result["stdout"][:200]
                print(f"{status} ({gen_time:.0f}s gen, exit={result['exit_code']})")
                entry = {"question_id": qid, "category": q["category"],
                         "passed": result["passed"], "reason": reason,
                         "gen_time": round(gen_time, 1),
                         "exit_code": result["exit_code"]}
            else:
                print(f"NO TESTS ({gen_time:.0f}s)")
                entry = {"question_id": qid, "category": q["category"],
                         "passed": False, "reason": "no_tests", "gen_time": round(gen_time, 1)}

        completed[qid] = entry
        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(results_path)

    results = list(completed.values())
    passed = sum(1 for r in results if r["passed"])
    total = len(results)

    print(f"\n{'='*60}")
    print(f"NEUTRAL EVAL: {args.model} — {passed}/{total} PASS ({passed/total*100:.1f}%)")
    print(f"{'='*60}")

    cats = {}
    for r in results:
        cat = r["category"]
        if cat not in cats:
            cats[cat] = {"pass": 0, "total": 0}
        cats[cat]["total"] += 1
        if r["passed"]:
            cats[cat]["pass"] += 1

    for cat, data in sorted(cats.items()):
        print(f"  {cat}: {data['pass']}/{data['total']}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print(f"\nFailures:")
        for r in failures:
            print(f"  {r['question_id']}: {r['reason'][:80]}")


if __name__ == "__main__":
    main()
