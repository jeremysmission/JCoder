# Training Question Generation Brief
**Date:** 2026-05-10 | **Purpose:** Generate 300 targeted QLoRA training questions for Qwen 3.6-27B

## Confirmed Qwen Weakness Patterns

### 1. Testing Awareness (Target: 70-90 questions)
- **Miss rate:** 7/7 modules scored 1/5
- **Pattern:** Qwen never suggests tests, never writes test code, never mentions testability. Even when explicitly asked to "suggest targeted tests," responses are generic or absent.
- **Training signal needed:** Given a refactored module, generate specific test function signatures, assertions for each early-return path, counter consistency tests, schema stability tests, property-based tests.

### 2. Commentary Coherence (Target: 60-80 questions)
- **Miss rate:** 5/6 modules scored 1-2/5. Only lance_store.py scored 4/5.
- **Pattern:** After extracting methods from a monolithic function, ALL original `# WHY:`, `# ALGORITHM:`, `# TRADEOFF:` comments remain unchanged on the parent function. New helper methods get no comments.
- **Exception insight:** lance_store.py had rich `[SYSTEM FIT]`/`[WHY]`/`[TRADEOFF]` markers — Qwen updated those. Hypothesis: rich semantic template comments trigger updates; sparse ones don't.
- **Training signal needed:** Given before/after refactoring, identify stale comments, write updated versions, distribute comments to extracted methods.

### 3. Counter/Stat Preservation (Target: 50-70 questions)
- **Miss rate:** 2/6 adversarial targets had counter regressions (pipeline.py, export_artifact_analyzer.py)
- **Pattern:** Flat counter assignments set AFTER an if/else branch get lost when the branch is extracted into a method with an early return. Counters that flow through a dedicated update function (like `_apply_result`) are preserved.
- **Specific bugs found:**
  - `stats.files_after_dedup = len(work_files)` lost in `_phase_dedup` early return (pipeline.py)
  - `ext_to_doc_counts` changed from per-unique-doc to per-chunk when moved into loop helper (export_artifact_analyzer.py)
- **Training signal needed:** Identify post-branch counters before extraction, preserve them in all return paths, distinguish per-item vs per-unique-key semantics.

### 4. Context Pressure / Truncation (Target: 15-25 questions)
- **Miss rate:** 1/7 (query_router.py — 721 lines, 53KB)
- **Pattern:** At 32K token limit, Qwen degenerates into repetitive list expansion (hallucinated 1000+ entries) rather than gracefully signaling truncation. Output was 493/721 lines.
- **Training signal needed:** Recognize context budget limits, refuse or segment rather than hallucinate, detect and flag incomplete output.

### 5. Overcorrection Under Constraints (Target: 15-25 questions)
- **Miss rate:** 1/7 (vector_retriever.py — +4 lines delta, barely refactored)
- **Pattern:** When given explicit invariant maps + strict preservation warnings, Qwen overcorrects and barely changes anything. Multiple >50 line functions left unsplit.
- **Training signal needed:** Balance preservation warnings with structural improvement requirements. "Preserve X" should not mean "change nothing."

### 6. General Behavioral Preservation (Target: 20-30 questions)
- **Covers:** regex precompilation safety, API signature stability, validation order in config loaders, in-place vs assignment mutation during method extraction, timing centralization, merge/dedup ordering.

## Reviewed Modules (Source of Truth: review_packets/*.json)

| Module | Repo | Decision | Key Failure |
|--------|------|----------|-------------|
| corpus_profiler.py | CorpusForge | rejected | Hallucinated optimization, markdown fences |
| chunker.py | CorpusForge | needs_fix | Commentary stale |
| embedder.py | CorpusForge | needs_fix | Commentary stale |
| export_artifact_analyzer.py | CorpusForge | needs_fix | ext_to_doc_counts regression |
| pipeline.py (CF) | CorpusForge | needs_fix | files_after_dedup lost in early return |
| vector_retriever.py | V2_Dev3 | needs_fix | Overcorrected, barely refactored |
| query_router.py | V2_Dev3 | rejected | Context-pressure hallucination |
| syncer.py | CorpusForge | needs_fix | Stale commentary (counters preserved!) |
| schema.py | CorpusForge | needs_fix | Stale commentary (validation order preserved!) |
| lance_store.py | V2_Dev3 | needs_fix | Commentary UPDATED (exception!) |
| query/pipeline.py | V2_Dev3 | needs_fix | Stale commentary (timing preserved!) |

## JSONL Schema

```json
{
  "id": <int>,
  "category": "<testing_awareness|commentary_coherence|counter_preservation|context_pressure|overcorrection|behavioral_preservation>",
  "difficulty": "<medium|hard|expert>",
  "instruction": "<the question/scenario>",
  "eval_holdout": <true|false>,
  "source_failure": "<which module/finding inspired this>"
}
```

## Source of Truth Files
- Review packets: `C:\Users\jerem\JCoder\evaluation\review_packets\*.json`
- Invariant maps: `C:\Users\jerem\JCoder\evaluation\review_packets\*_invariant_map.txt`
- Marathon progress: `C:\Users\jerem\JCoder\evaluation\MARATHON_PROGRESS.md`
- Weakness scores: `C:\Users\jerem\JCoder\evaluation\qwen_weakness_scores.json` (repaired, valid)
- Existing questions: `training_questions_from_adversarial_benchmark.jsonl` (10), `training_questions_hard_for_codex.jsonl` (20)

## What NOT To Do
- Do NOT run QLoRA training
- Do NOT restart ingestion watcher
- Do NOT edit source code in any repo
- Do NOT touch C:\HybridRAG_V2
- Do NOT answer the questions — Codex agents will answer them
- Do NOT generate low-quality filler questions — quality > quantity
