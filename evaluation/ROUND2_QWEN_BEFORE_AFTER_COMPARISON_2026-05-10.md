# Round 2 Qwen Before/After Comparison - 2026-05-10

## Models Compared

- Before: `jcoder-qwen27b` from the May 8 QLoRA round.
- After: `jcoder-qwen27b-r2` from the May 10 targeted weak-area QLoRA round.

Both were tested through Ollama `/api/chat` with:

- `think: false`
- `temperature: 0`
- `num_ctx: 32768`
- `num_predict: 2048`
- `keep_alive: 5m` during the run

Results are saved under:

- `evaluation\results_targeted_holdout_compare_np2048\jcoder-qwen27b_think_off.json`
- `evaluation\results_targeted_holdout_compare_np2048\jcoder-qwen27b-r2_think_off.json`

## Technical Result

| Metric | May 8 `jcoder-qwen27b` | May 10 `jcoder-qwen27b-r2` |
| --- | ---: | ---: |
| Holdout cases | 42 | 42 |
| API errors/timeouts | 0 | 0 |
| `<think>` tags | 0 | 0 |
| Average elapsed seconds | 50.01 | 15.29 |
| Total elapsed minutes | 35.01 | 10.70 |
| Max elapsed seconds | 69.60 | 67.23 |
| Average answer chars | 6,350 | 1,714 |
| Cases over 60 seconds | 19 | 1 |
| Cases over 7,000 chars | 19 | 1 |

## Content Proxy

Token-overlap F1 against the Codex reference answers is only a proxy, not a final judge, but it is useful for checking whether the shorter round-2 answers still cover the intended target.

| Category | Cases | May 8 F1 | Round 2 F1 |
| --- | ---: | ---: | ---: |
| commentary_coherence | 8 | 0.197 | 0.292 |
| context_pressure | 3 | 0.196 | 0.359 |
| counter_preservation | 8 | 0.269 | 0.445 |
| overcorrection | 6 | 0.168 | 0.290 |
| testing_awareness | 17 | 0.239 | 0.341 |
| overall | 42 | 0.223 | 0.345 |

## Readout

Round 2 is the better default candidate:

- It is much faster on the targeted holdout set.
- It no longer rambles into very long answers on most cases.
- It improves the content proxy in every weak-area category.
- It preserves the no-thinking runtime behavior.
- It handled the former long-running case 20 once the eval harness added `num_predict=2048`.

Manual spot-check of the biggest proxy drops did not show a broad regression. A few May 8 answers are more exhaustive, but the round-2 answers are generally closer to the intended concise coding-assistant behavior.

## Cleanup Decision

After this comparison, `jcoder-qwen27b-r2` is confirmed as the current JCoder-tuned Ollama model.

Cleanup completed after confirmation:

- Removed obsolete Ollama model `jcoder-qwen27b`.
- Deleted obsolete local May 8 artifact folder `models\jcoder_qlora`.
- Kept current round-2 folder `models\jcoder_qlora_round2_targeted`.
- Kept comparison JSON results and logs.
