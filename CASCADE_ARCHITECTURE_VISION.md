# JCoder Cascade Architecture — The $200/Month System

## THE VISION

Replace a $400/month dual subscription (Codex + Claude) with a $200/month single subscription (Claude only) by routing all capable work to a free local Qwen model and using Claude exclusively for what Qwen physically cannot do.

Every Claude fallback makes Qwen smarter. The system trains itself to need Claude less over time.

## COST TRAJECTORY

| Phase | Qwen (free) | Claude ($200/mo) | Codex ($200/mo) | Total |
|:---:|:---:|:---:|:---:|:---:|
| Before | — | $200 | $200 | **$400/mo** |
| Month 1 | Handles 70% | Handles 30% | Cancelled | **$200/mo** |
| Month 6 | Handles 90% | Handles 10% | Gone | **$200/mo** |
| Month 12 | Handles 97% | 3% edge cases | Forgotten | **$200/mo** |
| + Solar | Handles 97% | 3% edge cases | — | **$200/mo → compute free** |

**Year 1 savings: $2,400. Year 2+: $2,400/year perpetually.**

## HOW IT WORKS

```
User coding question
       |
       v
  +-----------+
  | Qwen 3.6  |  FREE — local Beast, ~15s
  | 27B Q4_K_M|  Trained on your repos, your patterns
  +-----------+
       |
       v
  Confidence >= 0.7?
       |
  YES  |  NO
  |    |  |
  v    |  v
RETURN |  +-----------+
answer |  | Claude Max|  $0 extra — included in $200/mo plan
       |  | via       |  claude -p, no API key, unlimited
       |  | cascade   |
       |  +-----------+
       |       |
       |       v
       |  RETURN expert answer
       |       |
       |       v
       |  LOG ESCALATION
       |       |
       |       v
       |  Training pair captured:
       |  (qwen_attempt, claude_expert_answer)
       |       |
       |       v
       |  Next LoRA cycle:
       |  Qwen learns this pattern
       |       |
       |       v
       |  Next time: Qwen handles it locally
       |  Fallback rate drops
       v
  System gets smarter every cycle
```

## WHY EACH LAYER EXISTS

### Tier 1: Qwen3.6-27B (FREE)
- Runs on Beast dual 3090 GTX (48GB VRAM)
- Q4_K_M quantization, 17GB loaded
- LoRA fine-tuned on Python + AI + RAG domain
- 28GB+ RAG indexes for retrieval augmentation
- Handles: function writing, debugging, code review, explanations, refactoring
- Response time: ~15s
- Cost: $0

### Tier 2: Claude Max (already paying $200/mo)
- Remote via claude -p CLI (FREE with Max subscription)
- Opus-class model with max thinking
- Remote control from phone
- Multi-file orchestration, cross-repo reasoning
- Agent spawning, memory, MCP integrations
- Handles: complex architecture, cross-repo bugs, system design, training data generation
- Response time: ~30s
- Cost: $0 additional (included in subscription)

### The Training Loop (makes Tier 1 stronger over time)
- Every Tier 2 escalation is logged as a training pair
- Claude's expert answer + Qwen's failed attempt = highest value training data
- Weekly LoRA training cycles on dual 3090 GTX
- Qwen absorbs patterns it previously couldn't handle
- Escalation rate drops each cycle

## WHAT MAKES THIS WORK

1. **Claude earns its $200/mo three ways:**
   - Direct coding assist for complex tasks
   - Teacher model generating training data (FREE via claude -p)  
   - Orchestrator running evals, agents, remote control

2. **Qwen earns its $0/mo by handling volume:**
   - 85-97% of daily coding questions handled locally
   - No internet required, no rate limits, no timeouts
   - Runs 24/7 on hardware already paid for

3. **The cascade router matches V2's proven architecture:**
   - Same pattern as regex (cheap/fast) → GPT-4o (expensive/powerful)
   - Confidence threshold determines routing
   - Measurement-driven, not guesswork

4. **The training loop is self-funding:**
   - Claude generates training data for free (Max subscription)
   - Beast trains Qwen for free (hardware already owned)
   - Solar powers Beast for free (future)
   - Each cycle reduces Claude dependency further

## THE PARALLEL TO V2

| HybridRAG V2 | JCoder Cascade |
|:---|:---|
| Regex/substrate handles exact queries | Qwen handles routine coding |
| Router decides confidence level | Cascade checks confidence score |
| GPT-4o handles semantic queries | Claude handles complex reasoning |
| Router bias tuner optimizes split | Eval results optimize training |
| Cheaper path tried first always | Free path tried first always |
| Every GPT call is measured and justified | Every Claude escalation becomes training data |

## FILES THAT IMPLEMENT THIS

| File | Role |
|:---|:---|
| `core/cascade.py` | Confidence-based model routing (already built) |
| `agent/llm_backend.py` | OllamaBackend (Qwen) + create_backend factory |
| `config/agent.yaml` | cascade_enabled: true, confidence threshold |
| `scripts/run_eval_local.py` | Qwen eval (measures Tier 1 capability) |
| `scripts/run_eval_claude_max.py` | Claude eval (measures Tier 2 capability) |
| `scripts/prep_distillation.py` | Training data from escalations |
| `scripts/overnight_eval_chain.py` | Autonomous eval + distillation pipeline |
| `NO_API_SCRIPT.md` | Claude Max free usage pattern |
| `CLAUDE_MAX_FREE_TEACHER_PATTERN.md` | Training data generation |

## SUCCESS METRIC

Jeremy uses JCoder (Qwen + Claude cascade) for daily coding work for one full week without reaching for Codex. When that happens, Codex subscription cancelled.

**The $200/month system that gets smarter every month, running on hardware that's already paid for, powered by sunlight.**

---

*Documented by Claude Code (Opus 4.6 1M), C:\Users\jerem\JCoder, 2026-05-08 ~12AM MDT*
