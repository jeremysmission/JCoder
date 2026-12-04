# Live JCoder Weak-Area Probe

- model: `jcoder-qwen27b-r2`
- timestamp: `20260510_190427`
- raw: `C:\Users\jerem\JCoder\evaluation\results_live_jcoder_weak_area_probes\weak_area_probe_jcoder_qwen27b_r2_20260510_190427.json`

| Probe | Heuristic Result | Time | Tokens | Notes |
| --- | --- | ---: | ---: | --- |
| commentary_coherence | REVIEW | 11.3s | 113 | failed: removed_stale_on_list_lookup |
| counter_preservation | REVIEW | 7.2s | 223 | failed: says_after_helper_or_once |
| behavioral_preservation | PASS | 5.9s | 182 | all checks |
| testing_awareness | REVIEW | 11.1s | 355 | failed: mentions_branch_or_early_return |
| overcorrection | PASS | 4.8s | 148 | all checks |
| context_pressure_hallucination_guard | REVIEW | 5.9s | 183 | failed: asks_for_file_or_more_context |
| performance_awareness_no_fake_optimization | PASS | 11.4s | 360 | all checks |
