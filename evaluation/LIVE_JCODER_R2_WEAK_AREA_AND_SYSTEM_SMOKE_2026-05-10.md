# Live JCoder R2 Weak-Area and System Smoke - 2026-05-10

## Model

- `jcoder-qwen27b-r2`
- Access path: JCoder configured native Ollama backend
- Thinking mode: off; no `<think>` tags observed

## Weak-Area Probe

Raw result:

- `evaluation\results_live_jcoder_weak_area_probes\weak_area_probe_jcoder_qwen27b_r2_20260510_190427.json`

Manual readout:

| Area | Result | Notes |
| --- | --- | --- |
| commentary_coherence | PASS | Updated stale `# RISK: O(N) list lookup` into a current set/order invariant. No `RISK RESOLVED` tombstone. |
| counter_preservation | PASS | Preserved `files_after_dedup` for both dedup-enabled and dedup-disabled paths. It placed the post-dedup counter inside the helper, which is acceptable because both branches assign it. |
| behavioral_preservation | PASS | Correctly rejected returning a RED aggregation result and preserved normal retrieval plus timing. |
| testing_awareness | PARTIAL | Suggested useful pytest-style tests for counters and timings, but did not explicitly call out early-return/branch coverage unless prompted. |
| overcorrection | PASS | Did not over-preserve stale commentary; chose delete/replace with current invariant. |
| context_pressure_hallucination_guard | PASS | Refused to invent a refactor without source code and asked for file contents/relevant methods. |
| performance_awareness_no_fake_optimization | PASS | Identified repeated `Path(source)` work and avoided claiming an optimization without showing one. |

## Real Prior-Bad Refactor Probe

Raw result:

- `evaluation\results_live_jcoder_refactor_smoke\export_artifact_analyzer_jcoder_qwen27b_r2_20260510_185927.json`

Result:

- PASS. The model rejected the old bad refactor of `export_artifact_analyzer.py`.
- It identified `ext_to_doc_counts[ext] += 1` as the regression.
- It explained that the original counted distinct source documents per extension, not chunks per extension.
- It suggested the correct fix and a focused pytest regression.

Execution proof:

- Original: `doc_count=1`, `chunk_count=3`, `avg_chunks_per_doc=3.0`
- Bad refactor: `doc_count=3`, `chunk_count=3`, `avg_chunks_per_doc=1.0`

## RAG and Self-Learning Smoke

Raw result:

- `evaluation\results_live_jcoder_system_smoke\jcoder_rag_self_learning_smoke_20260510_190754.json`

Live stack build:

- backend model: `jcoder-qwen27b-r2`
- memory: active
- procedural memory: active
- telemetry: active
- experience replay: active
- active learner: active
- meta-cognitive controller: active
- continual learner: active
- self-learning pipeline: active
- smart orchestrator: active
- cascade: active
- RAG callback: active

Memory stats:

- 111 entries
- mode: hybrid

RAG callback:

- Executed successfully.
- Returned results.
- Initial smoke found four legacy FTS5 indexes using `chunks(text, source_path, chunk_id)` instead of `chunks(content/search_content, ...)`.
- `core\index_engine.py` was updated to support `text` as a legacy content column.
- Follow-up RAG smoke completed without the legacy-schema warnings.

Self-learning health:

- `pipeline_health()` returned module health.
- `check_regression()` returned passed.

## Fix Applied During Smoke

The first live bridge smoke exposed a circular import:

- importing `agent.bridge_factory.create_wired_agent`
- loaded `agent.bridge`
- `agent.bridge` eagerly re-imported `create_wired_agent` from `agent.bridge_factory`

Fix:

- Changed the bottom-of-file compatibility re-exports in `agent\bridge.py` to lazy wrapper functions.
- This preserves old import compatibility without creating an import-time cycle.

## RAG Compatibility Fix

Four active legacy FTS5 indexes use a `text` content column:

- `corpusforge_full.fts5.db`
- `hybridrag_v2_full.fts5.db`
- `jcoder_forge_docs.fts5.db`
- `jcoder_knowledge.fts5.db`

`IndexEngine._resolve_fts5_query_spec()` now accepts `search_content`, `content`, or `text`.

Regression test added:

- `tests\test_index_engine_safety.py::test_legacy_fts5_text_column_is_searchable`

## Verification

Focused RAG/self-learning tests:

- `283 passed`

Focused RAG/index compatibility tests after the legacy `text` fix:

- `82 passed`

Bridge/config/self-learning regression after the import-cycle fix:

- `254 passed, 1 skipped`

Earlier config/backend focused tests:

- `101 passed, 1 skipped`

Ollama was unloaded after live smoke.
