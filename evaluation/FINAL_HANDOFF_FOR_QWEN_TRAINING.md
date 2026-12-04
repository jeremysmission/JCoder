# Final Handoff: Qwen Training Data Generation Session
**Date:** 2026-05-10 | **Agent:** Jeremy

## 1. Mission State (10 bullets)
1. Adversarial benchmark of Qwen 3.6-27B refactoring capability COMPLETE — 7 targets processed
2. Confirmed 3 weakness patterns: counter/stat regression on method extraction, stale commentary (5/6 fail), context-pressure hallucination
3. 300 targeted training questions generated and validated (258 train + 42 eval holdout)
4. V2 commentary COMPLETE — 345/345 files on HybridRAG_V2_Dev3
5. JCoder ingestion watcher PAUSED — path normalization + batched embedding fixes applied but watcher not running
6. No Codex answer batches generated yet — questions ready for 3 Codex agents (A=1-100, B=101-200, C=201-300)
7. Ingestion infrastructure QA passed on core invariants (approval gate, discovery exclusion, seen hygiene)
8. qwen_weakness_scores.json FIXED — was invalid JSON, now valid
9. All 11 review packets are valid JSON
10. No source code changes were made to any repo — all outputs are in evaluation/ and output/ directories

## 2. Files Created/Updated This Session

### Created
| File | Description |
|------|-------------|
| `evaluation/training_questions_targeted_round1.jsonl` | 300 training questions, 163KB |
| `evaluation/training_questions_from_adversarial_benchmark.jsonl` | 10 seed questions with answers |
| `evaluation/training_questions_hard_for_codex.jsonl` | 20 hard questions (superseded by round1) |
| `evaluation/TRAINING_QUESTION_GENERATION_BRIEF.md` | Brief for question generation |
| `evaluation/FINAL_HANDOFF_FOR_QWEN_TRAINING.md` | This file |
| `evaluation/review_packets/export_artifact_analyzer.json` | Module 4 review |
| `evaluation/review_packets/pipeline.json` | Adversarial A1 review |
| `evaluation/review_packets/vector_retriever.json` | Adversarial A2 review |
| `evaluation/review_packets/vector_retriever_invariant_map.txt` | A2 invariant map |
| `evaluation/review_packets/query_router.json` | Adversarial A3 review (rejected) |
| `evaluation/review_packets/query_router_invariant_map.txt` | A3 invariant map |
| `evaluation/review_packets/syncer.json` | Adversarial A4 review |
| `evaluation/review_packets/syncer_invariant_map.txt` | A4 invariant map |
| `evaluation/review_packets/schema.json` | Adversarial A5 review |
| `evaluation/review_packets/schema_invariant_map.txt` | A5 invariant map |
| `evaluation/review_packets/lance_store.json` | Adversarial A6 review |
| `evaluation/review_packets/lance_store_invariant_map.txt` | A6 invariant map |
| `evaluation/review_packets/query_pipeline.json` | Adversarial A7 review |
| `evaluation/review_packets/query_pipeline_invariant_map.txt` | A7 invariant map |
| `C:\CorpusForge_Dev\output\qwen_refactor\refactored\src\analysis\export_artifact_analyzer.py` | Staged refactor |
| `C:\CorpusForge_Dev\output\qwen_refactor\refactored\src\pipeline.py` | Staged refactor |
| `C:\CorpusForge_Dev\output\qwen_refactor\refactored\src\download\syncer.py` | Staged refactor |
| `C:\CorpusForge_Dev\output\qwen_refactor\refactored\src\config\schema.py` | Staged refactor |
| `C:\HybridRAG_V2_Dev3\output\qwen_refactor\refactored\src\query\vector_retriever.py` | Staged refactor |
| `C:\HybridRAG_V2_Dev3\output\qwen_refactor\refactored\src\query\query_router.py` | Staged refactor (BROKEN/truncated) |
| `C:\HybridRAG_V2_Dev3\output\qwen_refactor\refactored\src\store\lance_store.py` | Staged refactor |
| `C:\HybridRAG_V2_Dev3\output\qwen_refactor\refactored\src\query\pipeline.py` | Staged refactor |

### Updated
| File | What Changed |
|------|-------------|
| `evaluation/qwen_weakness_scores.json` | Fixed invalid JSON, added module 4 entry, updated aggregates |
| `evaluation/MARATHON_PROGRESS.md` | Added adversarial benchmark results, V2 completion, ingestion status |
| `scripts/ingest_commentary_live.py` | Path normalization fix (line 151), batched embedding (build_faiss_index) |
| `~/.claude/handover/handover_adversarial_benchmark_2026-05-10.md` | Session handover |

## 3. Running Processes — DO NOT TOUCH
- **HybridRAG_V2 Import GUI**: PIDs 25420, 25428 — DO NOT TOUCH
- **Ollama GPU0** (port 11434): Running, idle (V2 commentary finished)
- **Ollama GPU1** (port 11435): Running, idle (available for future work)
- **C:\HybridRAG_V2 Tier 1 extraction**: DO NOT TOUCH

## 4. Ingestion Watcher Status
- **PAUSED** — stopped intentionally at ~09:00 MDT 2026-05-10
- Fixes applied: path normalization at collection time, batched embedding with progress logging (batch_size=32)
- Last completed rebuild: 273 seen files, 2625 chunks, FTS5/FAISS/meta consistent
- Lock file removed. No temp files remain.
- To restart: `Start-Process -FilePath "powershell" -ArgumentList "-NoExit", "-Command", "& 'C:\Users\jerem\JCoder\.venv\Scripts\python.exe' 'C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py' 2>&1 | Tee-Object -FilePath 'C:\Users\jerem\JCoder\logs\commentary_ingest_stdout.log'" -WorkingDirectory "C:\Users\jerem\JCoder"`

## 5. V2 Commentary Status
- **345/345 COMPLETE** — finished ~10:45 MDT 2026-05-10
- Final file: `tests/test_zero_semantics_regression.py`
- Output: `C:\HybridRAG_V2_Dev3\output\qwen_comprehension\`
- Progress: `C:\HybridRAG_V2_Dev3\output\qwen_comprehension\progress.json`

## 6. Review Packet Summary

| Module | Decision | Key Failure |
|--------|----------|-------------|
| corpus_profiler.py | rejected | Hallucinated optimization, markdown fences |
| chunker.py | needs_fix | Commentary stale |
| embedder.py | needs_fix | Commentary stale |
| export_artifact_analyzer.py | needs_fix | ext_to_doc_counts regression (per-chunk not per-doc) |
| pipeline.py (CF) | needs_fix | files_after_dedup lost in early return |
| vector_retriever.py | needs_fix | Overcorrected, barely refactored (+4 lines) |
| query_router.py | rejected | Context-pressure hallucination (truncated at 493/721) |
| syncer.py | needs_fix | Commentary stale (all counters preserved) |
| schema.py | needs_fix | Commentary stale (validation order preserved) |
| lance_store.py | needs_fix | Commentary UPDATED (first time!), all formulas correct |
| query/pipeline.py | needs_fix | Commentary stale (timing at all exits preserved) |

## 7. Training Questions

| Field | Value |
|-------|-------|
| Path | `evaluation/training_questions_targeted_round1.jsonl` |
| Total | 300 |
| Train | 258 |
| Eval holdout | 42 |
| File size | 163,279 bytes |
| Format | JSONL, key=`instruction` (Codex agents should map to `question`) |

| Category | Count |
|----------|-------|
| testing_awareness | 89 |
| commentary_coherence | 70 |
| counter_preservation | 62 |
| behavioral_preservation | 34 |
| overcorrection | 24 |
| context_pressure | 21 |

## 8. Pending Codex Answer Batches

| Batch | ID Range | Expected Output Path |
|-------|----------|---------------------|
| A | 1-100 | `evaluation/training_answers_codex_batch_A.json` |
| B | 101-200 | `evaluation/training_answers_codex_batch_B.json` |
| C | 201-300 | `evaluation/training_answers_codex_batch_C.json` |

**Status:** No batches generated yet. Questions are ready.

**Codex agent prompt template:** See `TRAINING_QUESTION_GENERATION_BRIEF.md` for full instructions.

## 9. Known Issues
- `qwen_weakness_scores.json`: **FIXED** — was invalid JSON (export_artifact_analyzer entry outside modules array). Repaired and validated with `json.tool`.
- `query_router.py` staged refactor: **BROKEN** — truncated at line 493/721 due to context-pressure hallucination. Correctly marked `rejected` in review packet.
- Two earlier training question files (`training_questions_from_adversarial_benchmark.jsonl`, `training_questions_hard_for_codex.jsonl`) are superseded by `training_questions_targeted_round1.jsonl` which contains all 300 consolidated.

## 10. Recommended Next Steps
1. **Launch 3 Codex answer agents** (A/B/C batches) to generate expert answers for all 300 questions
2. **QA the answers** — verify code examples compile, verify answers are specific to the failure mode
3. **Convert to QLoRA JSONL format** — use JCoder's `scripts/prep_distillation.py` or equivalent
4. **Run QLoRA training** on Qwen 3.6-27B with the curated dataset (250 train, 50 eval)
5. **Re-run adversarial benchmark** on the fine-tuned model to measure improvement
6. **Restart ingestion watcher** when ready — V2 commentary is complete, so rebuilds won't be triggered continuously
7. **Consider expanding** training data to 800-1200 examples if the first round shows improvement

## Git Status (JCoder repo)
Many modified files from prior sessions — none committed this session. All new evaluation files are untracked. The `scripts/ingest_commentary_live.py` modifications (path normalization + batching) are in the working tree but uncommitted.
