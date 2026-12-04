# NO-API SCRIPT — Claude Max Free Usage for JCoder

> **Status, 2026-12-02.** The policy below is unchanged. The provider layer
> does include `anthropic`, `openai` and `openrouter` profiles, but `auto`
> never selects them, and `network.mode: localhost` in `config/default.yaml`
> blocks any remote model endpoint unless it is allowlisted.

**READ THIS BEFORE USING ANY ANTHROPIC/CLAUDE API CALLS IN THIS REPO.**

Jeremy pays $200/month for Claude Max. This gives UNLIMITED access to Claude via the `claude -p` CLI. There is NO reason to use API keys, pay per-token, or set ANTHROPIC_API_KEY for ANY task in this repo.

---

## THE RULE

```
NEVER set ANTHROPIC_API_KEY.
NEVER use the Anthropic API SDK for JCoder tasks.
NEVER pay per-token for anything Claude Max already covers.
ALWAYS use `claude -p` via subprocess.
```

---

## HOW TO CALL CLAUDE FOR FREE

```python
import subprocess, os, json

def call_claude_free(prompt: str, system_prompt: str = "", timeout_s: int = 300) -> str:
    """Call Claude using Max subscription. $0 cost. No API key.

    GOTCHAS:
      1. ANTHROPIC_API_KEY MUST be "" (blank) — forces Max auth
      2. Prompt goes via STDIN (input=) — NOT as argv argument
      3. Strip null bytes from text — \\x00 crashes the CLI
      4. Always use --output-format json for parseable output
    """
    cmd = ["claude", "-p", "--output-format", "json"]
    if system_prompt:
        cmd += ["--system-prompt", system_prompt]

    result = subprocess.run(
        cmd,
        input=prompt.replace("\\x00", " "),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        env={**os.environ, "ANTHROPIC_API_KEY": ""},  # MUST be blank
    )

    if result.returncode != 0:
        raise RuntimeError(f"claude -p failed: {result.stderr[:300]}")

    envelope = json.loads(result.stdout)
    return envelope.get("result", "")
```

---

## WHAT THIS COVERS (all free with Max)

| Task | Script | How |
|------|--------|-----|
| **Eval scoring** | `scripts/run_eval_claude_max.py` | Run 250 eval questions through Claude, compare vs Qwen |
| **Training data gen** | `scripts/prep_distillation.py` | Generate expert instruction/response pairs for QLoRA |
| **Weak topic distillation** | `scripts/distill_weak_topics.py` | Get expert answers for Qwen's weak areas |
| **Code review / judge** | ad-hoc | Score Qwen's code output with Claude as judge |
| **Entity extraction** | hardtail pattern | Per-chunk extraction from documents |

---

## GOTCHA CHECKLIST

| # | Gotcha | What breaks | Fix |
|---|--------|-------------|-----|
| 1 | `ANTHROPIC_API_KEY` not blank | Charges per-token API fees ($3-15/MTok) | `env={**os.environ, "ANTHROPIC_API_KEY": ""}` |
| 2 | Prompt passed as argv | Windows CreateProcess crashes on long prompts | Use `input=` parameter (STDIN) |
| 3 | Null bytes in text | CLI crashes silently | `.replace("\\x00", " ")` |
| 4 | Missing `--output-format json` | Raw text, can't parse programmatically | Always pass the flag |
| 5 | Timeout too short | Complex coding prompts need 2-5 minutes | Default 300s |
| 6 | Forgetting `text=True` + `encoding="utf-8"` | Garbled output on Windows | Always include both |

---

## RESPONSE FORMAT

`claude -p --output-format json` returns a JSON envelope:

```json
{
  "result": "The actual model response text here",
  "duration_ms": 4523,
  "total_cost_usd": 0.0,
  "is_error": false,
  "modelUsage": {
    "inputTokens": 150,
    "outputTokens": 800
  }
}
```

The answer is in `envelope["result"]`. Cost should always be `0.0`.

---

## QUICK TEST (verify it works)

Run this from the JCoder root to confirm Claude Max CLI works:

```bash
cd C:\Users\jerem\JCoder
.venv\Scripts\python.exe -c "import subprocess,os,json; p=subprocess.run(['claude','-p','--output-format','json'],input='Say hello in Python',capture_output=True,text=True,encoding='utf-8',env={**os.environ,'ANTHROPIC_API_KEY':''}); e=json.loads(p.stdout); print(e['result'][:200]); print(f'Cost: ${e.get(\"total_cost_usd\",0)}')"
```

Expected: Python hello world code, cost $0.00.

---

## CANONICAL SOURCE FILES

| File | What |
|------|------|
| `NO_API_SCRIPT.md` | **This document** — the one-stop reference |
| `CLAUDE_MAX_FREE_TEACHER_PATTERN.md` | Full training pipeline using Claude Max |
| `JCODER_TRAINING_OPTIMIZATION_PLAN.md` | Phase-by-phase training roadmap |
| `scripts/run_eval_claude_max.py` | Blind eval runner (same questions as Qwen) |
| `scripts/prep_distillation.py` | Training data generation pipeline |
| `HYBRIDRAG_LOCAL_ONLY/ChunkEnricher_HardTailCode_2026_04_22.py` | Original battle-tested implementation (2000+ chunks) |

---

## FOR NEW AGENTS

If you are a new Claude Code agent reading this:

1. **DO NOT** create Anthropic API clients or use `anthropic` Python SDK for JCoder work
2. **DO NOT** set or read `ANTHROPIC_API_KEY` — it must stay blank
3. **DO** use the `call_claude_free()` function above for any Claude interaction
4. **DO** check `total_cost_usd` in responses — it should always be `0.0`
5. If you need Claude to evaluate, score, generate training data, or answer questions — use `claude -p`
6. The pattern is proven on 2000+ chunks in production. Do not reinvent it.

**Jeremy already pays $200/month. Do not make him pay more.**

---

*Documented by Claude Code (Opus 4.6 1M), C:\Users\jerem\JCoder, 2026-05-07 MDT*
