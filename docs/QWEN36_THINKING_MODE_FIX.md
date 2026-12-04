# Qwen3.6 Thinking Mode Fix for Ollama Custom GGUF Models

> **Status, 2026-12-02.** Still correct for custom GGUFs in Ollama. JCoder
> itself now sets thinking per provider (`think:` in `config/providers.yaml`,
> or `JCODER_THINK=true|false`), strips reasoning text from every reply, and
> turns thinking off for short judge calls. See [PROVIDERS.md](PROVIDERS.md).

**Date:** 2026-05-08
**Author:** Jeremy Randall / CoPilot+
**Keywords:** thinking, think, mode, no_think, enable_thinking, RENDERER, PARSER, Modelfile, timeout, qwen3.6

---

## Problem

After QLoRA fine-tuning Qwen3.6-27B with Unsloth, exporting to GGUF via llama.cpp,
and importing to Ollama via Modelfile, the `think: false` API parameter was **ignored**.
The model still generated `<think>` blocks, burning 100+ seconds on hidden reasoning
tokens before producing code. 3 of 60 eval questions timed out at 122s (120s limit).

Evidence: A PASSING question (`codex_neutral_hard_013`) still had `<think>` in its
output and took 107.5s with 3,621 tokens — same behavior, just happened to finish
before timeout.

## Root Cause

When importing a custom GGUF into Ollama, the Modelfile lacked:

```
RENDERER qwen3.5
PARSER qwen3.5
```

Without these directives, Ollama does not know the model is Qwen-family and cannot
apply thinking mode control. The `think: false` parameter has nowhere to hook in.

### Why "qwen3.5" for a Qwen3.6 model?

Qwen3.6 is built on the Qwen3.5 architecture internally:
- `config.json` declares: `"model_type": "qwen3_5"`
- Architecture class: `Qwen3_5ForConditionalGeneration`
- llama.cpp converts via `Qwen3_5TextModel` — same code path

The "3.6" is a release/capability version (better reasoning, less overthinking,
78.8% SWE-bench), not a new architecture class. Ollama's official `qwen3.6:27b-q4_K_M`
uses `RENDERER qwen3.5` / `PARSER qwen3.5`.

## Qwen3.6 vs Qwen3.5 Thinking Behavior

Qwen3.6 specifically improves on 3.5's thinking:
- Rebuilt reasoning layer — more surgical, fewer circular/redundant loops
- Uses fewer tokens to reach better conclusions
- Reduces "overthinking" found in 3.5
- Produces more output words with fewer reasoning tokens

This means once `think: false` is properly enforced, 3.6 should be FASTER
than 3.5 would be — not slower.

## What Does NOT Work for Qwen3.6

These are Qwen3/3.5 mechanisms that do NOT work on 3.6:
- `/no_think` in system prompt or user message
- `/think` and `/nothink` soft switches
- `PARAMETER think false` in Modelfile (Ollama returns "unknown parameter")

Qwen3.6's native mechanism (for vLLM/SGLang) is:
```python
extra_body={"chat_template_kwargs": {"enable_thinking": False}}
```
But for Ollama, the `think: false` API parameter + RENDERER/PARSER is the correct path.

## The Fix

Updated Modelfile (`models/jcoder_qlora/Modelfile`):

```
FROM <path-to-gguf>
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER num_ctx 131072
PARAMETER temperature 0
PARAMETER repeat_penalty 1
PARAMETER top_k 20
PARAMETER top_p 0.95
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
SYSTEM "You are JCoder, a Python coding assistant specialized in RAG systems."
```

Then recreate: `ollama create jcoder-qwen27b -f Modelfile`

API call must include `"think": false`:
```json
{
  "model": "jcoder-qwen27b",
  "messages": [{"role": "user", "content": "..."}],
  "stream": false,
  "think": false
}
```

## Related Files

- `models/jcoder_qlora/Modelfile` — the fixed Modelfile
- `scripts/run_eval_local.py` — eval harness (already sends `think: false`)
- `agent/llm_backend.py:361-422` — OllamaBackend (already sends `think: false`)
- `models/jcoder_qlora/gguf/config.json` — confirms `model_type: qwen3_5`

## Sources

- [Qwen3.6-27B HuggingFace](https://huggingface.co/Qwen/Qwen3.6-27B)
- [Ollama issue #8982: Missing TEMPLATE on GGUF import](https://github.com/ollama/ollama/issues/8982)
- [Ollama issue #14617: Disable thinking in Modelfile](https://github.com/ollama/ollama/issues/14617)
- [Qwen3.6 vs 3.5 comparison](https://www.aimadetools.com/blog/qwen-3-6-vs-3-5/)
- [Ollama thinking docs](https://docs.ollama.com/capabilities/thinking)
