r"""Blind head-to-head eval: Qwen vs Claude on the same questions.

Answers are anonymized as "Response A" / "Response B" with random
assignment per question. Judge sees no model names.

The local side ("qwen" in the result keys, kept for old result files) is the
model served by the active provider; --provider / --model / --endpoint pick
another one.

Usage:
    python scripts\run_blind_head2head.py --eval-set evaluation\claude_advantage_test.json
    python scripts\run_blind_head2head.py --eval-set evaluation\claude_advantage_test.json --max 3
    python scripts\run_blind_head2head.py --eval-set evaluation\claude_advantage_test.json --provider strata
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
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
    print("[FAIL] httpx required"); sys.exit(1)

from core.llm_text import strip_reasoning
from scripts.provider_cli import add_provider_arguments, resolve_chat_target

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
    "You are a coding assistant. Answer the following question clearly and "
    "concisely. Include code examples in markdown code blocks when appropriate. "
    "Include relevant imports. Cite sources if applicable."
)

JUDGE_SYSTEM = (
    "You are a blind evaluator comparing two coding assistant responses. "
    "You do NOT know which model produced which response. "
    "Judge purely on technical merit: correctness, completeness, insight, "
    "and practical utility. Return ONLY valid JSON."
)

JUDGE_TEMPLATE = """Compare these two responses to the same question.

QUESTION:
{question}

RESPONSE A:
{response_a}

RESPONSE B:
{response_b}

Score each response 0-10 on:
- correctness: Is the technical approach right?
- completeness: Does it fully address the question?
- insight: Does it show deep understanding of WHY, not just WHAT?
- code_quality: If code present, is it correct and idiomatic?
- practical_utility: Would this actually help a developer?

Return ONLY this JSON:
{{"response_a": {{"correctness": N, "completeness": N, "insight": N, "code_quality": N, "practical_utility": N}}, "response_b": {{"correctness": N, "completeness": N, "insight": N, "code_quality": N, "practical_utility": N}}, "winner": "A" or "B" or "tie", "reasoning": "one sentence"}}"""


def _query_qwen(prompt: str, model: str = "",
                endpoint: str = "", timeout: float = 1800,
                think: bool = False, chat=None) -> str:
    """Ask the local model: through the provider backend of ``chat`` (default:
    the target main() chose).  Imported with no target at all (main() always sets one):
    the native Ollama API."""
    chat = chat if chat is not None else _CHAT
    text = f"{SYSTEM_PROMPT}\n\nQuestion: {prompt}\n\nAnswer:"
    if chat is not None and not chat.native and not endpoint:
        # ``think`` belongs to the provider profile on this path.
        return chat.complete(text, temperature=0)
    model = model or (chat.model if chat is not None else DEFAULT_MODEL)
    endpoint = (endpoint or (chat.endpoint if chat is not None else OLLAMA_ENDPOINT)).rstrip("/")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "stream": False, "think": think,
        "options": {"temperature": 0, "num_ctx": 32768},
    }
    resp = httpx.post(f"{endpoint}/api/chat", json=payload, timeout=timeout,
                      headers=chat.headers() if chat is not None else None)
    resp.raise_for_status()
    # The blind judge must compare answers, not one model's visible reasoning.
    return strip_reasoning(resp.json().get("message", {}).get("content", "") or "")


def _query_claude(prompt: str, timeout_s: int = 300) -> str:
    cmd = ["claude", "-p", "--output-format", "json", "--system-prompt", SYSTEM_PROMPT]
    p = subprocess.run(
        cmd, input=f"Question: {prompt}\n\nAnswer:".replace("\x00", " "),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout_s, env={**os.environ, "ANTHROPIC_API_KEY": ""},
    )
    if p.returncode != 0:
        return f"[ERROR: {p.stderr[:200]}]"
    try:
        return json.loads(p.stdout).get("result", "")
    except json.JSONDecodeError:
        return p.stdout[:2000]


def _judge_blind(question: str, resp_a: str, resp_b: str, timeout_s: int = 300) -> dict:
    import re
    prompt = JUDGE_TEMPLATE.format(
        question=question, response_a=resp_a[:3000], response_b=resp_b[:3000],
    ).replace("\x00", " ")
    cmd = ["claude", "-p", "--output-format", "json", "--system-prompt", JUDGE_SYSTEM]
    p = subprocess.run(
        cmd, input=prompt, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout_s,
        env={**os.environ, "ANTHROPIC_API_KEY": ""},
    )
    if p.returncode != 0:
        return {"error": f"exit {p.returncode}"}
    try:
        raw = json.loads(p.stdout).get("result", "")
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            return json.loads(m.group(0))
    except (json.JSONDecodeError, Exception):
        pass
    return {"error": "parse failed"}


def _score_response(scores: dict) -> float:
    dims = ["correctness", "completeness", "insight", "code_quality", "practical_utility"]
    vals = [scores.get(d, 0) for d in dims]
    return round(sum(vals) / (len(dims) * 10), 4)


def main(argv=None):
    global _CHAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--output-dir", default="evaluation/results_blind_h2h")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--think", action="store_true",
                    help="Enable thinking mode (native Ollama path only; on a "
                         "provider the profile's think setting applies)")
    add_provider_arguments(ap, LEGACY_MODEL, LEGACY_ENDPOINT,
                           model_env="JCODER_EVAL_MODEL",
                           endpoint_env="JCODER_OLLAMA_ENDPOINT")
    args = ap.parse_args(argv)

    # Resolved here, never at import: this probes local ports.
    _CHAT = resolve_chat_target(
        legacy_model=LEGACY_MODEL, legacy_endpoint=LEGACY_ENDPOINT,
        provider=args.provider, model=args.model, endpoint=args.endpoint,
        api_key_env=args.api_key_env, model_env="JCODER_EVAL_MODEL",
        endpoint_env="JCODER_OLLAMA_ENDPOINT", timeout_s=args.timeout,
    )
    if args.think and not _CHAT.native:
        print("[WARN] --think only applies to the native Ollama path; "
              "the provider profile decides here")

    with open(args.eval_set, "r", encoding="utf-8") as f:
        questions = json.load(f)
    if args.max > 0:
        questions = questions[:args.max]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "blind_results.json"

    completed = {}
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            completed = {r["question_id"]: r for r in json.load(f)}

    todo = [q for q in questions if q["id"] not in completed]
    other = [r for r in completed.values() if r.get("local_model") != _CHAT.model]
    if other:
        print(f"[WARN] {len(other)} earlier results in {out_dir} came from another "
              f"(or an unrecorded) local model; use a new --output-dir to keep "
              f"models apart")
    print(f"[START] Blind H2H: {len(todo)} questions ({len(completed)} done)")
    print(f"[OUTPUT] {out_dir}\n")

    random.seed(42)

    for i, q in enumerate(todo, 1):
        qid = q["id"]
        qtext = q["question"]

        print(f"  [{i}/{len(todo)}] {qid}")
        print(f"    Querying Qwen...", end=" ", flush=True)
        t0 = time.time()
        try:
            qwen_ans = _query_qwen(qtext, timeout=args.timeout, think=args.think)
        except Exception as exc:
            qwen_ans = f"[ERROR: {type(exc).__name__}: {exc}]"
        qwen_time = time.time() - t0
        print(f"{qwen_time:.0f}s ({len(qwen_ans)} chars)")

        print(f"    Querying Claude...", end=" ", flush=True)
        t0 = time.time()
        try:
            claude_ans = _query_claude(qtext, timeout_s=args.timeout)
        except Exception as exc:
            claude_ans = f"[ERROR: {type(exc).__name__}: {exc}]"
        claude_time = time.time() - t0
        print(f"{claude_time:.0f}s ({len(claude_ans)} chars)")

        coin = random.random() > 0.5
        if coin:
            resp_a, resp_b = qwen_ans, claude_ans
            a_is, b_is = "qwen", "claude"
        else:
            resp_a, resp_b = claude_ans, qwen_ans
            a_is, b_is = "claude", "qwen"

        print(f"    Blind judging (A={a_is[:1].upper()}, B={b_is[:1].upper()})...", end=" ", flush=True)
        t0 = time.time()
        verdict = _judge_blind(qtext, resp_a, resp_b, args.timeout)
        judge_time = time.time() - t0

        if "error" in verdict:
            print(f"ERROR: {verdict['error']}")
            entry = {
                "question_id": qid, "category": q.get("category", ""),
                "local_model": _CHAT.model,
                "error": verdict["error"],
                "qwen_time": round(qwen_time, 1),
                "claude_time": round(claude_time, 1),
            }
        else:
            a_score = _score_response(verdict.get("response_a", {}))
            b_score = _score_response(verdict.get("response_b", {}))
            qwen_score = a_score if a_is == "qwen" else b_score
            claude_score = a_score if a_is == "claude" else b_score
            raw_winner = verdict.get("winner", "tie")
            if raw_winner == "A":
                real_winner = a_is
            elif raw_winner == "B":
                real_winner = b_is
            else:
                real_winner = "tie"

            print(f"Qwen={qwen_score:.2f} Claude={claude_score:.2f} Winner={real_winner} ({judge_time:.0f}s)")

            entry = {
                "question_id": qid, "category": q.get("category", ""),
                "local_model": _CHAT.model,
                "qwen_score": qwen_score, "claude_score": claude_score,
                "winner": real_winner,
                "qwen_time": round(qwen_time, 1),
                "claude_time": round(claude_time, 1),
                "judge_reasoning": verdict.get("reasoning", ""),
                "assignment": {"A": a_is, "B": b_is},
                "raw_verdict": verdict,
            }

        completed[qid] = entry
        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2)
        tmp.replace(results_path)

    results = list(completed.values())
    scored = [r for r in results if "qwen_score" in r]

    print("\n" + "=" * 60)
    print(f"BLIND HEAD-TO-HEAD COMPLETE: {len(scored)} scored")
    print("=" * 60)

    if scored:
        qwen_avg = sum(r["qwen_score"] for r in scored) / len(scored)
        claude_avg = sum(r["claude_score"] for r in scored) / len(scored)
        qwen_wins = sum(1 for r in scored if r["winner"] == "qwen")
        claude_wins = sum(1 for r in scored if r["winner"] == "claude")
        ties = sum(1 for r in scored if r["winner"] == "tie")

        print(f"  Qwen avg:    {qwen_avg:.4f}")
        print(f"  Claude avg:  {claude_avg:.4f}")
        print(f"  Delta:       {claude_avg - qwen_avg:+.4f}")
        print(f"  Qwen wins:   {qwen_wins}")
        print(f"  Claude wins: {claude_wins}")
        print(f"  Ties:        {ties}")
        print()

        cats = {}
        for r in scored:
            cat = r["category"]
            if cat not in cats:
                cats[cat] = {"qwen": [], "claude": [], "wins": {"qwen": 0, "claude": 0, "tie": 0}}
            cats[cat]["qwen"].append(r["qwen_score"])
            cats[cat]["claude"].append(r["claude_score"])
            cats[cat]["wins"][r["winner"]] += 1

        print("Per category:")
        for cat, data in sorted(cats.items()):
            qa = sum(data["qwen"]) / len(data["qwen"])
            ca = sum(data["claude"]) / len(data["claude"])
            w = data["wins"]
            print(f"  {cat}: Qwen={qa:.2f} Claude={ca:.2f} (Q:{w['qwen']} C:{w['claude']} T:{w['tie']})")

    report_path = out_dir / "blind_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Blind Head-to-Head: Qwen vs Claude\n\n")
        f.write(f"Local model (the \"Qwen\" column): {_CHAT.model}\n\n")
        f.write("Answers anonymized as Response A/B with random assignment.\n")
        f.write("Judge (Claude -p) does not know which model produced which answer.\n\n")
        if scored:
            f.write(f"| Metric | Qwen | Claude | Delta |\n|:---|:---:|:---:|:---:|\n")
            f.write(f"| Average | {qwen_avg:.4f} | {claude_avg:.4f} | {claude_avg-qwen_avg:+.4f} |\n")
            f.write(f"| Wins | {qwen_wins} | {claude_wins} | — |\n\n")
            f.write("## Per Question\n\n")
            f.write("| ID | Category | Qwen | Claude | Winner | Reasoning |\n")
            f.write("|:---|:---|:---:|:---:|:---:|:---|\n")
            for r in scored:
                f.write(f"| {r['question_id']} | {r['category']} | {r['qwen_score']:.2f} | {r['claude_score']:.2f} | {r['winner']} | {r.get('judge_reasoning','')} |\n")

    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
