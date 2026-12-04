# Eval A/B Comparison Report

Baseline: `results_codex_250` (250 questions)
Candidate: `results_codex_250_blind` (249 questions)

## Overall

| Metric | Baseline | Candidate | Delta |
|--------|----------|-----------|-------|
| Questions | 250 | 249 | -- |
| Pass rate | 249/250 (99.6%) | 249/249 (100.0%) | +0 |
| Avg score | 0.9142 | 0.9162 | +0.0020 |
| Avg latency | 50.2s | 48.4s | -1.8s |

## Per Category

| Category | Baseline Avg | Candidate Avg | Delta | Baseline Pass | Candidate Pass |
|----------|-------------|---------------|-------|--------------|----------------|
| ai_frontier | 0.840 | 0.877 | +0.037 | 93% | 100% |
| python_torch | 0.937 | 0.949 | +0.012 | 100% | 100% |
| rag_chunking | 0.895 | 0.905 | +0.011 | 100% | 100% |
| rag_evaluation | 0.908 | 0.917 | +0.009 | 100% | 100% |
| rag_embedding | 0.922 | 0.928 | +0.006 | 100% | 100% |
| rl_training | 0.846 | 0.849 | +0.003 | 100% | 100% |
| python_async | 0.952 | 0.955 | +0.003 | 100% | 100% |
| rag_ingestion | 0.938 | 0.938 | +0.000 | 100% | 100% |
| python_data | 0.948 | 0.947 | -0.001 | 100% | 100% |
| python_advanced | 0.922 | 0.921 | -0.001 | 100% | 100% |
| rag_retrieval | 0.921 | 0.920 | -0.002 | 100% | 100% |
| python_testing | 0.942 | 0.927 | -0.015 | 100% | 100% |
| agentic_coding | 0.877 | 0.861 | -0.016 | 100% | 100% |
| rag_architecture | 0.935 | 0.919 | -0.016 | 100% | 100% |

## Distillation Targets (Weakest in Baseline)

1. **ai_frontier** -- baseline avg=0.840, candidate avg=0.877, gap=+0.037
2. **rl_training** -- baseline avg=0.846, candidate avg=0.849, gap=+0.003
3. **agentic_coding** -- baseline avg=0.877, candidate avg=0.861, gap=-0.016
4. **rag_chunking** -- baseline avg=0.895, candidate avg=0.905, gap=+0.011
5. **rag_evaluation** -- baseline avg=0.908, candidate avg=0.917, gap=+0.009

## Improved Questions (57)

- **rag_chunk_004** (rag_chunking): 0.71 -> 0.96 (+0.25)
- **af_004** (ai_frontier): 0.47 -> 0.68 (+0.20)
- **af_013** (ai_frontier): 0.68 -> 0.88 (+0.20)
- **py_torch_013** (python_torch): 0.80 -> 1.00 (+0.20)
- **rl_001** (rl_training): 0.75 -> 0.95 (+0.20)
- **af_009** (ai_frontier): 0.66 -> 0.83 (+0.17)
- **rag_ing_001** (rag_ingestion): 0.76 -> 0.93 (+0.16)
- **py_adv_014** (python_advanced): 0.89 -> 1.00 (+0.11)
- **rag_chunk_002** (rag_chunking): 0.87 -> 0.97 (+0.10)
- **rag_eval_010** (rag_evaluation): 0.90 -> 1.00 (+0.10)
- **py_adv_002** (python_advanced): 0.91 -> 1.00 (+0.09)
- **rag_emb_019** (rag_embedding): 0.91 -> 1.00 (+0.09)
- **rag_ret_015** (rag_retrieval): 0.82 -> 0.91 (+0.09)
- **rag_eval_012** (rag_evaluation): 0.85 -> 0.93 (+0.08)
- **py_torch_019** (python_torch): 0.84 -> 0.91 (+0.07)
- ... and 42 more

## Regressed Questions (55)

- **rag_ing_014** (rag_ingestion): 1.00 -> 0.71 (-0.29)
- **af_002** (ai_frontier): 1.00 -> 0.77 (-0.23)
- **rag_eval_009** (rag_evaluation): 0.97 -> 0.77 (-0.20)
- **py_adv_013** (python_advanced): 0.94 -> 0.79 (-0.15)
- **rag_chunk_012** (rag_chunking): 1.00 -> 0.86 (-0.14)
- **rl_011** (rl_training): 0.96 -> 0.85 (-0.11)
- **ac_003** (agentic_coding): 1.00 -> 0.90 (-0.10)
- **ac_009** (agentic_coding): 1.00 -> 0.91 (-0.09)
- **rl_003** (rl_training): 0.95 -> 0.87 (-0.08)
- **py_data_010** (python_data): 0.93 -> 0.86 (-0.08)

## Summary

- **57** questions improved
- **55** questions regressed
- **137** questions unchanged
- Net score delta: +0.0020

