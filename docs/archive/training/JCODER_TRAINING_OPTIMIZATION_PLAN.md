# JCoder Training Optimization Plan

**Mission:** Replace $200/mo Codex with JCoder (Qwen3.6 + RAG). Claude stays for complex work.

---

## PHASE 1: BASELINE (NOW — Today)

**Status:** Running

| Task | Status | Notes |
|------|--------|-------|
| Fix Qwen3.6 thinking mode | DONE | `/api/chat` + `think: false` |
| Fix embedder (v1.5 not v2-moe) | DONE | Matches CorpusForge/V2 stack |
| Fix OllamaBackend for agent loop | DONE | Native `/api/chat`, 15s not 41s |
| Run 250-question Qwen3.6 eval | RUNNING | ~3hrs, results streaming |
| Ingest CorpusForge/V2 repo knowledge | DONE | 19,332 new chunks indexed |

**Deliverable:** Eval results by category showing exactly where Qwen3.6 + RAG is strong and weak.

---

## PHASE 2: RAG OPTIMIZATION (Strategy 1 — This Week)

Feed every weakness with targeted RAG content. No weight changes, fast iteration.

### Step 2a: Analyze Eval Weaknesses
```
python scripts/distill_weak_topics.py --results evaluation/results_local_qwen36_rag250_fixed/eval_results.json --top 30
```
- Identify categories scoring below 70%
- List specific question types that fail (missing imports? wrong API? hallucination?)

### Step 2b: Targeted RAG Ingestion
For each weak category, ingest authoritative content:

| Weak Area | RAG Content Source | How |
|-----------|-------------------|-----|
| RAG techniques | Forge research docs, V2 architecture | Already indexed (jcoder_forge_docs) |
| PyTorch/CUDA | PyTorch docs, CUDA examples | Download + chunk via Forge |
| async Python | Python 3.13 asyncio docs | Already in python_docs index |
| Testing patterns | pytest docs, V2 test suite | Already indexed (hybridrag_v2_full) |
| Embedding/vector search | LanceDB, FAISS, nomic docs | Download + chunk |
| LLM/agent patterns | LangChain, AutoGen examples | In download queue (needs network) |

### Step 2c: Self-Learning Cycle
```
python scripts/learning_cycle.py --model qwen3.6:27b-q4_K_M --eval-backend ollama
```
6-phase loop: eval → find weak topics → study (pull from RAG) → distill → re-eval → compare

### Step 2d: Re-Eval
Run 250 again after RAG improvements. Compare scores.
Target: 70%+ on all categories, 85%+ overall.

**When to move to Phase 3:** When RAG improvements plateau — same questions keep failing despite having the right content indexed. That means the model itself needs to get better, not just the retrieval.

---

## PHASE 3: TRAINING DATA GENERATION (Strategy 2 Prep — Next Week)

Use Claude Max (FREE) to generate expert training data.

### Step 3a: Generate Instruction/Response Pairs
```python
# Use the hardtail pattern (see CLAUDE_MAX_FREE_TEACHER_PATTERN.md)
# Target: 500-2000 high-quality pairs focused on weak categories
python scripts/prep_distillation.py --teacher claude-max --count 500
```

Sources for training questions:
1. **Eval failures** — Questions Qwen got wrong, with Claude's expert answers
2. **JCoder codebase** — "Explain this function", "Refactor this", "Add error handling"
3. **CorpusForge/V2 code** — Real production code patterns from our repos
4. **RAG-specific tasks** — "Write a hybrid search function", "Implement RRF"

### Step 3b: Quality Filter
- Remove any pairs where Claude said "I don't know"
- Remove duplicates (cosine similarity > 0.95)
- Add calibration examples (honest uncertainty training)
- Verify code examples actually run

### Step 3c: Export Training JSONL
```
python scripts/prep_distillation.py --export
# Output: data/distillation/training_data.jsonl (Unsloth format)
```

Format:
```json
{"instruction": "Write a function...", "input": "", "output": "```python\ndef ...```"}
```

---

## PHASE 4: QLoRA FINE-TUNE (Strategy 2 — Week 2-3)

### Hardware
- Dual RTX 3090 (48GB total)
- QLoRA on 27B dense: ~18GB for model + ~4GB for adapters = fits single GPU
- Dual GPU (FSDP): larger batch sizes, faster training

### Step 4a: Install Training Stack
```bash
pip install torch transformers peft bitsandbytes accelerate
pip install axolotl  # or unsloth for simpler setup
```

### Step 4b: Configure Training
Key parameters for Qwen3.6-27B QLoRA:
- LoRA rank: 64 (good balance of quality vs memory)
- LoRA alpha: 128
- Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Learning rate: 2e-4
- Epochs: 3
- Batch size: 4 (per GPU), gradient accumulation 4
- 4-bit quantization (NF4)

### Step 4c: Train
```bash
# Single GPU (simpler)
accelerate launch --num_processes 1 train.py

# Dual GPU FSDP (faster)
accelerate launch --num_processes 2 --use_fsdp train.py
```
Expected time: 12-36 hours depending on dataset size and batch config.

### Step 4d: Merge + Deploy
```bash
# Merge adapter weights back into base model
python merge_lora.py --base qwen3.6:27b --adapter output/checkpoint-best

# Convert to GGUF for Ollama
python convert_to_gguf.py --quantize Q4_K_M

# Deploy
ollama create qwen3.6-jcoder -f Modelfile
```

### Step 4e: Eval Fine-Tuned Model
```
python scripts/run_eval_local.py --model qwen3.6-jcoder --eval-set evaluation/agent_eval_set_250_rag.json
```
Compare against baseline Qwen3.6 and phi4.

---

## PHASE 5: ITERATE (Ongoing)

```
         +---> RAG improvements (fast, daily)
         |        ingest new content, re-index, re-eval
EVAL --->|
         |
         +---> Weight training (slow, weekly/biweekly)
                  generate teacher data, QLoRA, merge, deploy
```

### Optimization Cadence
- **Daily:** Ingest new RAG content as discovered (docs, code, research)
- **Weekly:** Run full 250-question eval, compare trends
- **Biweekly:** If weak spots persist despite good RAG, run training round
- **Monthly:** Full re-eval, decide if Codex can be dropped

### Success Criteria
| Metric | Target | Current |
|--------|--------|---------|
| Python category avg | 95%+ | TBD |
| RAG category avg | 70%+ | 88.6% (early) |
| Overall avg | 85%+ | TBD |
| Response time (simple) | <15s | 10-15s |
| Response time (complex) | <120s | 50-80s |
| Canary test (hallucination) | 100% pass | Verified on phi4 |
| One week daily use without Codex | Pass | Not started |

---

## KEY FILES

| File | Purpose |
|------|---------|
| `CLAUDE_MAX_FREE_TEACHER_PATTERN.md` | Claude Max free teacher pattern (NEVER pay API fees) |
| `JCODER_TRAINING_OPTIMIZATION_PLAN.md` | This plan |
| `scripts/run_eval_local.py` | 250-question eval runner |
| `scripts/distill_weak_topics.py` | Weak topic finder |
| `scripts/prep_distillation.py` | Training data pipeline |
| `scripts/learning_cycle.py` | 6-phase self-learning loop |
| `scripts/ingest_repo_knowledge.py` | Repo content ingestion |
| `evaluation/agent_eval_set_250_rag.json` | 250 RAG-focused eval questions |

---

*Plan by Claude Code (Opus 4.6 1M), C:\Users\jerem\JCoder, 2026-05-07 MDT*
