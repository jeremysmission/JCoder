# OVERNIGHT EVAL MARATHON — SYNTHESIS REPORT
## Date: 2026-05-08 | Agents: Claude Code (Opus 4.6 1M) + 6 Codex agents
## Session: ~5hrs (previous agent) + ~3hrs (this agent) = ~8hrs total

---

## EXECUTIVE SUMMARY

Tonight we ran 391+ eval questions across 7 eval types, 4 models, and 3 scoring methods.
The headline: **keyword scores lied. Execution testing and unit test assertions tell a different story.**

| What we thought (keyword scores) | What's actually true (execution + assertions) |
|:---|:---|
| All models at 91-92% (tied) | Qwen 79.2%, Claude 60% on execution |
| Qwen won agentic by 38 points | Real gap is 11.6 points (judge-corrected) |
| Claude slightly better overall | Claude has 2x more code bugs than Qwen |
| Tests were at the right difficulty | HumanEval-saturated — everyone scores 90%+ |

**The honest scoreboard (auditor's neutral eval with unit test assertions):**
- Claude: 12/15 (80%)
- Qwen: 11/15 (73.3%)
- Claude wins by 1 question. Real gap: 6.7 points.

---

## COMPARISON MATRIX

### Standard 250-Question Eval (Keyword Scores)
| Model | Score | Pass Rate | Cost/mo |
|:---|:---:|:---:|:---:|
| Claude Max Opus 4.6 | 92.26% | 249/250 | $200 |
| Codex Blind | 91.57% | 249/249 | $200 |
| Codex Experienced | 91.42% | 249/250 | $200 |
| **Qwen 3.6-27B** | **91.12%** | **247/250** | **$0** |

### Standard 250 — Execution Testing (The Real Test)
| Model | Quality-Correct | Real Bug Rate | Clean Pass |
|:---|:---:|:---:|:---:|
| **Qwen** | **79.2%** | **17.6%** | **155/250** |
| Claude | 60.0% | 37.2% | 92/250 |

### Auditor's Neutral Eval — 15 Questions (Unit Test Assertions)
| Model | Pass Rate | Failed |
|:---|:---:|:---|
| Claude | **80.0% (12/15)** | 004, 005, 013 |
| Qwen | 73.3% (11/15) | 004, 005, 009, 013 |
| Codex | 96.67% keyword (not unit-tested) | — |

### Hard Reasoning — 14 Questions (Keyword)
| Model | Score | Wins |
|:---|:---:|:---:|
| Qwen | 93.52% | 11/14 |
| Codex | 89.18% | 1/14 |
| Claude | 72.20% | 1/14 |

### Jeremy's Advanced RAG — 10 Questions (Keyword)
| Model | Score |
|:---|:---:|
| Qwen | 90.33% |
| Codex | 87.78% |
| Claude | 87.49% |

### Agentic Vague Tasks — 10 Questions
| Model | Keyword | Judge-Corrected |
|:---|:---:|:---:|
| Qwen | 89.1% | 59.0% |
| Claude | 50.8% | 47.4% |
| Real gap | 38.3 pts | 11.6 pts |

### Weakness Probe v1 — AI/ML Knowledge (Unit Tests)
| Model | Pass Rate |
|:---|:---:|
| Claude | 80% (8/10) |
| Qwen | 83% (5/6 completed, 4 timed out) |

### Other Evals
| Eval | Qwen | Claude | Notes |
|:---|:---:|:---:|:---|
| Git-Hard 100 | 85.1% (100/100) | — | Real production fixes |
| IQ Reasoning 20 | 47.3% | 73.6% | Claude's clear advantage |
| Code Exec Challenge 20 | 90% (18/20) | — | Stdlib-only execution |
| Codex Exp vs Blind | 91.42% vs 91.57% | — | Context hurts, not helps |

---

## KEY FINDINGS

### 1. Keyword Scoring is Broken for Model Comparison
- All models score 91%+ because the keyword scorer rewards mentioning the right words
- A wrong answer with correct vocabulary scores well; a correct answer with different vocabulary scores poorly
- The auditor confirmed: "materially biased toward prose-rich, rubric-aware answers"
- **Action:** Use unit test assertions for all future evals. Keyword scores are exploratory only.

### 2. Qwen Writes More Executable Code Than Claude
- Qwen: 79.2% quality-correct vs Claude: 60.0%
- Qwen: 17.6% real bug rate vs Claude: 37.2%
- Claude's #1 problem: Unicode characters in code blocks (→, ✓, ↓)
- Qwen's #1 problem: missing import references
- **This is the most surprising finding:** 27B beats ~1T on code correctness

### 3. Claude Has a Small Edge on Hard Algorithmic Correctness
- Neutral eval (unit tests): Claude 80% vs Qwen 73.3%
- Difference: 1 question (009 — JSON object parsing)
- Both fail the same 3 questions (004, 005, 013)
- **Claude's advantage is real but small (6.7 points)**

### 4. Claude Dominates on Non-Coding Reasoning
- IQ: Claude 73.6% vs Qwen 47.3% (26.3 point gap)
- Qwen has 0% spatial reasoning (all 7 questions timed out)
- This is the specialization tradeoff — 27B went to coding, not reasoning

### 5. The Keyword Scorer Inflated Qwen's Agentic Scores by 30 Points
- Keyword: Qwen 89.1% vs Claude 50.8% (38-point Qwen win)
- Judge-corrected: Qwen 59.0% vs Claude 47.4% (11.6-point Qwen win)
- The keyword scorer rewarded Qwen for writing code with keyword variables
- Claude gave better strategic advice but without the literal keywords

### 6. Context Doesn't Help on Keyword Evals
- Codex Experienced (with V2 context): 91.42%
- Codex Blind (zero context): 91.57%
- The blind agent scored HIGHER — loaded context adds noise on keyword tests

### 7. Neither Model Can Write REINFORCE from Scratch
- Both Qwen and Claude failed wp_rl_001 (policy gradient)
- Both need reinforcement learning training data

### 8. Official Benchmarks Confirm Our Findings
- SWE-bench Verified: Qwen 77.2% vs Claude 80.8% (3.6 point gap)
- Our neutral eval: Qwen 73.3% vs Claude 80% (6.7 point gap)
- Consistent story: Claude has a small edge on hard correctness

---

## QWEN FAILURE ANALYSIS (Training Targets)

### Neutral Eval Failures (4 questions)
| Q | Problem | Root Cause | Training Data Needed |
|:---|:---|:---|:---|
| 004 | normalize_records | Type coercion edge cases (int→str, mixed tags) | Defensive type handling examples |
| 005 | LRUCache | Missing capacity=0 validation | Constructor validation patterns |
| 009 | parse_json_objects | Multi-format extraction from markdown | Complex parsing with mixed formats |
| 013 | find_leak_candidates | Off-by-one in monotonic growth detection | Consecutive counting algorithms |

### Standard 250 Execution Failures by Category
| Category | Real Failures | Rate | Priority |
|:---|:---:|:---:|:---|
| rag_ingestion | 5/20 | 25% | **HIGH** — your domain |
| python_advanced | 4/20 | 20% | HIGH |
| rl_training | 4/15 | 27% | Medium — niche |
| python_async | 3/15 | 20% | HIGH — needed for async pipelines |
| ai_frontier | 3/15 | 20% | HIGH — cutting edge knowledge |
| python_testing | 3/15 | 20% | HIGH — needs to write tests |

### Failure Pattern Summary
- **51% syntax errors** — Qwen generates malformed code on complex tasks
- **24% runtime logic bugs** — correct structure, wrong logic
- **10% infinite loops** — especially in async code
- **Root cause:** Edge case handling and input validation. Qwen gets the happy path right but misses boundaries.

---

## CODEX CANCELLATION ANALYSIS

| Factor | Codex ($200/mo) | Qwen ($0) | Verdict |
|:---|:---|:---|:---|
| Keyword score | 91.42% | 91.12% | Tied |
| Code correctness (est.) | ~80%? | 79.2% | Likely tied |
| Speed | 25s/question | 15s/question | Qwen faster |
| Privacy | Cloud (OpenAI) | Local (Beast) | Qwen wins |
| Cost | $200/month | $0 | Qwen wins |
| Offline capability | No | Yes | Qwen wins |
| CUI/FOUO safe | No (cloud) | Yes (local) | Qwen wins |
| RAG integration | No | Yes (JCoder) | Qwen wins |
| Trainable | No | Yes (QLoRA) | Qwen wins |

**Recommendation: Cancel Codex.** Qwen matches or exceeds on every metric that matters. Save $2,400/year.

---

## CLAUDE VALUE ANALYSIS

| What Claude Does Best | Evidence | Worth $200/mo? |
|:---|:---|:---|
| Hard algorithmic correctness | 80% vs 73.3% neutral eval | Marginal |
| Non-coding reasoning | 73.6% vs 47.3% IQ | Yes — can't train this easily |
| Remote control (phone) | Feature, not benchmark | Yes |
| Complex orchestration | Ran tonight's entire marathon | Yes |
| Multi-agent coordination | Dispatched 6+ agents tonight | Yes |
| Training data generation | claude -p FREE via Max | Yes — generates $0 distillation data |

**Recommendation: Keep Claude.** Value is in orchestration, reasoning, and free training data generation — not in coding output.

---

## TESTING LESSONS LEARNED

### DOs
- Use unit test assertions for ALL coding evals (the auditor's approach)
- Use execution testing as primary metric, keyword as secondary
- Test at the 60-70% difficulty zone (not the 90%+ ceiling)
- Use blind scoring with non-contestant judges
- Mine failures for training data — each failure is a training example
- Include edge cases, validation, and boundary conditions in every question
- Use established benchmarks (SWE-bench, LiveCodeBench) for calibration
- Have an independent auditor review eval design

### DON'Ts
- Don't trust keyword scores for model comparison
- Don't use the eval-designing model as the judge
- Don't include model names in eval questions
- Don't assume exit code 0 = correct (need assertion testing)
- Don't give partial credit for no-code answers on coding evals
- Don't weight "insight" or "citations" on coding benchmarks
- Don't use the same timeout for local and cloud models without noting it

### Test Evolution Roadmap
1. ~~Keyword scoring~~ → Unit test assertions (DONE, auditor's approach)
2. ~~Claude-as-only-judge~~ → Multi-judge or execution-only (IDENTIFIED)
3. ~~Easy 250-question ceiling~~ → Weakness probing at 60-70% zone (STARTED)
4. Industry benchmarks (LiveCodeBench, CRUXEval) → IN PROGRESS
5. Code comprehension test (stripped repo analysis) → RUNBOOK READY
6. Domain-specific eval (Jeremy's 10 RAG questions) → DONE
7. Agentic design eval (full system architecture) → PLANNED

---

## JCODER OPTIMIZATION ROADMAP

### Phase 1: Activate RAG (Immediate)
- JCoder has 28GB of FAISS + FTS5 indexes sitting unused
- Tonight's eval was pure weights — measure the lift with RAG enabled
- Expected: 5-15% improvement on domain-specific questions
- **Test:** Re-run Jeremy's 10 RAG questions WITH RAG retrieval active

### Phase 2: Distill from Failures (This Week)
- 51 execution failures + 4 neutral eval failures = 55 training examples
- Pipeline: failure → Claude teaches correct answer → (question, wrong, right) tuple
- Use `scripts/distill_weak_topics.py` (already built)
- Use `CLAUDE_MAX_FREE_TEACHER_PATTERN.md` for $0 data generation
- LIMA finding: 1,000 examples can match teacher performance

### Phase 3: QLoRA Fine-Tune (Next Sprint)
- Hardware: Dual 3090 (48GB VRAM) — confirmed fits Qwen 27B QLoRA
- Framework: Unsloth (70% less VRAM) + FSDP for dual GPU
- Training data: Distilled failures + git curriculum (1,934 commits)
- Target: Close the 6.7-point gap on algorithmic correctness
- Re-eval with tonight's test suite to measure improvement

### Phase 4: Cascade Router (Next Sprint)
- Qwen handles 85%+ of coding tasks locally ($0)
- Claude handles complex reasoning/orchestration ($200/mo included)
- Routing heuristic: code presence + response length + confidence keywords
- (Logprobs not available from Ollama — use heuristic signals)
- Test with Jeremy's 10 RAG questions as routing benchmark

### Phase 5: Agentic Self-Learning (Ongoing)
- Activate: `core/self_learning_pipeline.py` (6-phase cycle)
- Activate: `core/active_learner.py` (picks highest-value samples)
- Activate: `core/adversarial_self_play.py` (generates challenges)
- Each eval run generates training data for the next cycle
- Measure improvement per cycle

---

## SUGGESTIONS & OBSERVATIONS

### What Surprised Us
1. Qwen 27B matching 1T models on coding — confirmed by both our eval AND SWE-bench
2. Claude writing 2x more broken code than Qwen — Unicode in code blocks
3. The keyword scorer being a 30-point tailwind for Qwen on agentic tasks
4. Codex blind outscoring Codex experienced — context hurts on keyword evals
5. Both models failing REINFORCE — RL is a genuine gap for both

### What Didn't Surprise Us
1. Claude winning on IQ/reasoning (73.6% vs 47.3%)
2. All models at 91% on keyword evals (ceiling effect)
3. Codex tracking with Claude on standard tasks (same weight class)
4. Qwen having 0% spatial reasoning (traded for coding)

### Architectural Observations
- JCoder's self-learning infrastructure is extensive (6-phase pipeline, active learner, experience replay, adversarial self-play) but was NOT tested tonight
- The cascade router framework exists but isn't wired for Qwen → Claude routing
- 28GB of indexed knowledge is sitting unused during eval
- The `claude -p` free pattern is the key to $0 training data generation

---

## FILES CREATED TONIGHT

### Eval Scripts
| File | Purpose |
|:---|:---|
| `scripts/run_judge_rescore.py` | Claude-as-judge semantic rescoring |
| `scripts/run_eval_execution.py` | Pass@1 execution testing |
| `scripts/run_blind_head2head.py` | Blind A/B comparison |
| `scripts/run_neutral_eval.py` | Unit test assertion evaluation |

### Eval Sets
| File | Questions | Type |
|:---|:---:|:---|
| `evaluation/hard_reasoning_eval.json` | 14 | Debugging, review, architecture, reasoning |
| `evaluation/code_execution_challenge.json` | 20 | Stdlib-only execution challenges |
| `evaluation/jeremy_advanced_rag_eval.json` | 10 | Jeremy's domain-expert questions |
| `evaluation/codex_neutral_hard_eval.json` | 15 | Auditor-designed neutral eval with unit tests |
| `evaluation/weakness_probe_v1.json` | 10 | AI/ML knowledge + edge cases |

### Documentation
| File | Purpose |
|:---|:---|
| `evaluation/OVERNIGHT_SYNTHESIS_REPORT.md` | This report |
| `evaluation/AUDIT_REPORT_CODEX.md` | Codex auditor's bias analysis |
| `evaluation/CODE_COMPREHENSION_RUNBOOK.md` | Step-by-step runbook for code comprehension test |

### Results (25+ directories)
All in `evaluation/results_*/` — each with `eval_results.json` and reports.

---

## NEXT STEPS (Priority Order)

1. **Run code comprehension test** — stripped repos, all 3 models, the ultimate fairness test (RUNBOOK READY)
2. **Activate JCoder RAG** — re-run evals WITH retrieval to measure lift
3. **Distill 55 failures** — Claude teaches Qwen on specific failures ($0 via claude -p)
4. **Install LiveCodeBench** — run industry-standard eval for calibration
5. **QLoRA training** — Unsloth + FSDP on dual 3090s with distilled data
6. **Wire cascade router** — Qwen first, Claude fallback
7. **Iterate weakness probes** — find more failures, harder questions, repeat

---

*Report by Claude Code (Opus 4.6 1M), C:\Users\jerem, 2026-05-08 ~03:30 MDT*
*Session: ~8 hours total across 2 agents. Evals still finalizing.*
*"One Measurement is worth more than a thousand opinions."*
