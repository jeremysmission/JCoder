# Eval A/B Comparison Report

Baseline: `results_codex_250` (250 questions)
Candidate: `results_local_qwen36_rag250_fixed` (250 questions)

## Overall

| Metric | Baseline | Candidate | Delta |
|--------|----------|-----------|-------|
| Questions | 250 | 250 | -- |
| Pass rate | 249/250 (99.6%) | 247/250 (98.8%) | -2 |
| Avg score | 0.9142 | 0.9112 | -0.0030 |
| Avg latency | 50.2s | 57.9s | +7.7s |

## Per Category

| Category | Baseline Avg | Candidate Avg | Delta | Baseline Pass | Candidate Pass |
|----------|-------------|---------------|-------|--------------|----------------|
| ai_frontier | 0.840 | 0.887 | +0.048 | 93% | 100% |
| rag_chunking | 0.895 | 0.942 | +0.047 | 100% | 100% |
| rag_evaluation | 0.908 | 0.940 | +0.032 | 100% | 100% |
| python_advanced | 0.922 | 0.947 | +0.025 | 100% | 100% |
| agentic_coding | 0.877 | 0.898 | +0.021 | 100% | 100% |
| python_async | 0.952 | 0.972 | +0.020 | 100% | 100% |
| rl_training | 0.846 | 0.862 | +0.016 | 100% | 100% |
| rag_embedding | 0.922 | 0.936 | +0.014 | 100% | 100% |
| python_torch | 0.937 | 0.926 | -0.011 | 100% | 100% |
| rag_architecture | 0.935 | 0.917 | -0.018 | 100% | 100% |
| python_testing | 0.942 | 0.902 | -0.040 | 100% | 100% |
| rag_ingestion | 0.938 | 0.894 | -0.044 | 100% | 100% |
| python_data | 0.948 | 0.895 | -0.053 | 100% | 93% |
| rag_retrieval | 0.921 | 0.867 | -0.054 | 100% | 93% |

## Distillation Targets (Weakest in Baseline)

1. **ai_frontier** -- baseline avg=0.840, candidate avg=0.887, gap=+0.048
2. **rl_training** -- baseline avg=0.846, candidate avg=0.862, gap=+0.016
3. **agentic_coding** -- baseline avg=0.877, candidate avg=0.898, gap=+0.021
4. **rag_chunking** -- baseline avg=0.895, candidate avg=0.942, gap=+0.047
5. **rag_evaluation** -- baseline avg=0.908, candidate avg=0.940, gap=+0.032

## Improved Questions (104)

- **af_004** (ai_frontier): 0.47 -> 0.71 (+0.24)
- **py_test_012** (python_testing): 0.66 -> 0.90 (+0.24)
- **rl_004** (rl_training): 0.66 -> 0.90 (+0.24)
- **rag_eval_013** (rag_evaluation): 0.79 -> 1.00 (+0.21)
- **af_009** (ai_frontier): 0.66 -> 0.87 (+0.21)
- **rag_ret_027** (rag_retrieval): 0.76 -> 0.96 (+0.20)
- **ac_006** (agentic_coding): 0.77 -> 0.97 (+0.20)
- **ac_012** (agentic_coding): 0.77 -> 0.97 (+0.20)
- **rag_chunk_011** (rag_chunking): 0.80 -> 1.00 (+0.20)
- **py_adv_001** (python_advanced): 0.82 -> 1.00 (+0.18)
- **rl_001** (rl_training): 0.75 -> 0.90 (+0.15)
- **rag_arch_004** (rag_architecture): 0.82 -> 0.96 (+0.15)
- **rl_012** (rl_training): 0.60 -> 0.74 (+0.14)
- **af_007** (ai_frontier): 0.86 -> 1.00 (+0.14)
- **ac_007** (agentic_coding): 0.83 -> 0.97 (+0.13)
- ... and 89 more

## Regressed Questions (76)

- **rag_ret_025** (rag_retrieval): 0.93 -> 0.00 (-0.93)
- **py_data_006** (python_data): 0.93 -> 0.00 (-0.93)
- **rag_ret_022** (rag_retrieval): 0.89 -> 0.00 (-0.89)
- **rag_ing_006** (rag_ingestion): 1.00 -> 0.75 (-0.25)
- **py_test_008** (python_testing): 0.96 -> 0.73 (-0.23)
- **py_test_015** (python_testing): 0.96 -> 0.73 (-0.23)
- **py_test_014** (python_testing): 1.00 -> 0.77 (-0.23)
- **rl_007** (rl_training): 1.00 -> 0.77 (-0.23)
- **rag_eval_005** (rag_evaluation): 0.93 -> 0.73 (-0.20)
- **rag_ing_015** (rag_ingestion): 0.93 -> 0.72 (-0.20)

## Summary

- **104** questions improved
- **76** questions regressed
- **70** questions unchanged
- Net score delta: -0.0030

