# JCoder Qwen Round 2 Refactor Probe Grades - 2026-05-10

Model: `jcoder-qwen27b-r2`

Primary no-thinking run:
`evaluation/results_jcoder_refactor_probe/think_off/20260510_192440/summary.json`

Scoped thinking rerun:
`evaluation/results_jcoder_refactor_probe/think_on/20260510_194200/summary.json`

Global JCoder default after this eval: `config/agent.yaml` has `ollama_think: false`.

## Rubric

Scores are relative to GPT/Codex best possible work on the same source:

- 90-100: GPT-level patch; likely acceptable after normal review.
- 75-89: useful and mostly safe, but needs careful review/tests.
- 60-74: useful idea, not a safe patch as written.
- Below 60: reject as a patch; use only as weak signal.

Criteria: behavior preservation, patch completeness, specific source awareness, commentary/docstring coherence, test plan quality, and hallucination resistance.

## Results

| Target | No-thinking result | Thinking rerun | Final grade | Decision |
|---|---:|---:|---:|---|
| `HybridRAG_V2_Dev3/src/query/aggregation_executor.py` | 78 | not rerun | B | Useful cleanup, but rationale overstated a non-bug |
| `HybridRAG_V2_Dev3/src/query/po_aggregation_executor.py` | 55 | 35 | D | Reject; broad/incomplete and behavior-risky |
| `HybridRAG_V2_Dev3/src/query/vector_retriever.py` | 62 | 25 | D+ | Reject; no-think placed comments after `return`, think burned budget |
| `CorpusForge_Dev/src/pipeline.py` | 88 | not rerun | A- | Best result; acceptable with tests |
| `CorpusForge_Dev/src/gui/launch_gui.py` | 70 | not rerun | C+/B- | Useful extraction, but optional-key handling regressed |
| `CorpusForge_Dev/src/download/syncer.py` | 64 | 62 | C | Reject as written; progress callback behavior changed/risky |

## Findings

The strongest output was `CorpusForge_Dev/src/pipeline.py`. Qwen identified a real maintainability/safety issue in the large embedding path: `tempfile.mktemp` plus cleanup that could be skipped on early stop or exception. The proposed `NamedTemporaryFile(delete=False)` extraction was focused and testable.

The `aggregation_executor.py` output was useful, but the explanation was not fully trustworthy. The code already assigned `sql, params = _query(...)`; Qwen described that as if the caller ignored the returned tuple. The patch still simplifies the helper and removes fragile `replace('{group_by}', ...)`, but the false diagnosis matters.

The PO executor remains a weak area. No-thinking produced a large dispatcher refactor with a type typo and likely lost the distinction between resolved and normalized filters during validation. Thinking mode picked a narrower ranked-result helper, but hit the 8192-token cap and returned an incomplete patch.

The vector retriever shows the commentary weakness clearly. No-thinking remembered that comments matter, but inserted the new commentary after `return`, making it unreachable/dead. Thinking mode was worse: it spent the whole generation budget and produced no first-pass patch content; only the follow-up produced comment edits.

The GUI refactor was directionally useful, but it changed optional-key behavior. The original guarded `full_reindex`; the proposed helper indexed `settings['pipeline']['full_reindex']` directly while also claiming missing optional sections were safe. That is exactly the kind of branch-preservation issue this training round targeted.

The syncer thinking patch was smaller than the no-thinking one, but it moved stat-error handling into `_submit_next_file` and removed the immediate `maybe_emit_progress()` call from that path. The model claimed progress timing was unchanged, which is not true in all paths, especially initial-fill/discovery-error cases.

## Thinking Mode

For these long refactor prompts, thinking mode did not improve quality overall.

- `po_aggregation_executor.py`: 316.6s, hit `eval=8192`, incomplete.
- `vector_retriever.py`: 307.5s, hit `eval=8192`, first answer effectively empty; follow-up only updated comments.
- `syncer.py`: 99.4s, completed, but introduced a subtle progress-emission regression.

Recommendation: keep thinking mode off for patch generation. Use thinking mode only for short diagnostic prompts or narrowed questions, and treat `eval_tokens == num_predict` as an automatic incomplete-answer warning.

## Current Capability Estimate

Round 2 is materially better than the May 8 model for local coding assistance, especially in speed and targeted weak-area awareness. The earlier holdout comparison showed content proxy F1 improving from `0.223` to `0.345`, and average elapsed time dropping from `50.01s` to `15.29s`.

This live refactor probe says the model is not ready to replace GPT/Codex/Claude for the hardest autonomous refactors. It is usable as a local lower-level coding assistant when JCoder or a human applies guardrails:

- Ask for one narrow slice.
- Require unified diff plus tests.
- Reject outputs that hit `num_predict`.
- Reject patches that change guarded/optional branches without explicit proof.
- Review commentary placement, especially after refactors.
- Run unit tests and targeted behavioral tests before applying.

## Next Eval Improvements

- Capture Ollama hidden-thinking length for future thinking-mode probes.
- Add an automatic completeness gate: require `VERDICT`, `PATCH`, `TESTS`, and `RISKS`.
- Add a static patch check for comments/docstrings added after `return`, `raise`, `break`, or `continue`.
- Add a progress/counter preservation checklist for loops that update stats, callbacks, or manifests.
