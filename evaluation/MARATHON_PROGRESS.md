# Marathon Progress Tracker
**Last updated: 2026-05-09 23:20 MDT**

## Active Jobs

### GPU0 (port 11434) — V2 Commenting
- Script: `C:\HybridRAG_V2_Dev3\scripts\qwen_comprehension_test.py`
- Progress: **125/345 files** (36%)
- Latest file: `scripts/convert_docs_to_docx.py`
- Resume: script has resume support, just rerun it
- Status: RUNNING

### GPU1 (port 11435) — CorpusForge Refactoring (manual, 1-at-a-time)
- Script: manual via Claude sending to Ollama API
- Progress: see Module Review Log below
- Status: ACTIVE — Claude reviewing module by module

### JCoder Ingestion Watcher
- Script: `C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py`
- Files ingested: **257** (144 CorpusForge + 113 V2)
- Index sizes: FTS5 ~6.4MB, FAISS ~3.1MB (~1030 vectors)
- Status: RUNNING (polls every 30s)

## How to Restart After Crash

### Step 1: Start Ollama instances
```powershell
# GPU0 (default, starts with Ollama app or):
# Just launch Ollama normally — it defaults to port 11434

# GPU1 (second instance):
$env:CUDA_VISIBLE_DEVICES = "1"
$env:OLLAMA_HOST = "127.0.0.1:11435"
$env:OLLAMA_MODELS = "C:\Users\jerem\.ollama\models"
& "C:\Users\jerem\AppData\Local\Programs\Ollama\ollama.exe" serve
```

### Step 2: Resume V2 commenting (GPU0)
```powershell
# In a visible PowerShell window:
& "C:\HybridRAG_V2_Dev3\.venv\Scripts\python.exe" "C:\HybridRAG_V2_Dev3\scripts\qwen_comprehension_test.py"
# It auto-resumes from progress.json
```

### Step 3: Resume JCoder ingestion watcher
```powershell
& "C:\Users\jerem\JCoder\.venv\Scripts\python.exe" "C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py"
```

### Step 4: Resume CorpusForge refactoring
- Check this file for which module to do next
- Tell Claude: "resume marathon refactoring from [next module]"
- Claude sends to GPU1/port 11435 one module at a time

## Module Review Log

### CorpusForge Commenting (Phase complete)
- 149/149 files DONE
- 1 timeout: `src/pipeline.py` (needs retry with longer timeout)
- 1 anomaly: `src/parse/parsers/msg_parser.py` (16hr hang)
- Theory of Ops docs generated (tech + non-tech)

### CorpusForge Refactoring Reviews

| # | Module | Grade | Commentary | Refactor | Accepted | Key Findings |
|---|--------|-------|------------|----------|----------|-------------|
| 1 | `src/analysis/corpus_profiler.py` | C- | not scored (pre-rubric) | C- | NO | Markdown fences (prompt bug), hallucinated optimization, missed real hot-path |
| 2 | `src/chunk/chunker.py` | B+ | Phase1 avg 4.5 | Phase2 avg 4.0 | YES (minor fixes) | Precompiled regex (real optimization), good validation, but didn't update commentary |
| 3 | `src/embed/embedder.py` | B+ | Phase1: 4.8/5 | Phase2: 4.2/5 | YES (minor fixes) | 521s, 38K thinking. Extracted retry loop, hardened env parsing, hardened CUDA parsing. Commentary 98% unchanged. |
| 4 | `src/analysis/export_artifact_analyzer.py` | B- | Phase1 avg 4.75 | Phase2 avg 3.6 | NO (needs_fix) | Dead code correctly removed, clean function extraction, but ext_to_doc_counts regression (counts chunks not docs). Commentary not updated. |

### Adversarial Benchmark Reviews (2026-05-10)

Pivoted from sequential to adversarial benchmark mode targeting known weakness: derived counter/stat accounting during method extraction.

| # | Module | Grade | Decision | Key Findings |
|---|--------|-------|----------|-------------|
| A1 | `CorpusForge_Dev/src/pipeline.py` | B+ | needs_fix | 863 lines, 675s. 7 phase methods extracted cleanly. Structural invariants (chunk/vector alignment, stop, checkpoint, live embed) all preserved. BUT stats.files_after_dedup lost in full_reindex early-return path — same counter-regression pattern as module 4. |
| A2 | `HybridRAG_V2_Dev3/src/query/vector_retriever.py` | C+ | needs_fix | Two-call pattern. Invariant map excellent (8 counters, 4 dedup, 8 fallbacks). BUT refactoring was overcorrected — barely changed anything (+4 lines). Regex precompiled at class level, dict.fromkeys dedup. Commentary 118 lines unchanged. Counter-regression NOT tested (no method extraction attempted). |
| A3 | `HybridRAG_V2_Dev3/src/query/query_router.py` | F | rejected | Context-pressure failure. Invariant map excellent (13 fields). But refactor hit 32K token limit — hallucinated 1000+ list entries in _is_document_content_question, truncated file at 493/721 lines. New failure mode: hallucination under context pressure. |
| A4 | `CorpusForge_Dev/src/download/syncer.py` | B+ | needs_fix | Strongest adversarial result. Both long functions extracted cleanly (7 new helpers). All counters preserved through _apply_result. Try/finally checkpoint lifecycle intact. No truncation. Blocked only by stale commentary (59 lines unchanged). |

### Adversarial Benchmark Summary (4 targets, 2026-05-10)

**Confirmed Qwen Weakness Patterns:**
1. **Counter/stat regression on method extraction** — when counters are flat assignments after branches, early returns in extracted methods skip them (pipeline.py `files_after_dedup`, export_artifact_analyzer `ext_to_doc_counts`)
2. **Counter preservation through centralized functions** — when counters flow through a dedicated update function (syncer.py `_apply_result`), extraction preserves them
3. **Commentary coherence** — 0% commentary update rate across all targets (persistent, consistent)
4. **Context-pressure hallucination** — at 32K token limit, Qwen degenerates into repetitive list expansion (query_router.py)
5. **Overcorrection under strict warnings** — when told "preserve everything," Qwen barely refactors (vector_retriever.py)
6. **Testing awareness** — zero test suggestions or test code across all targets

| A5 | `CorpusForge_Dev/src/config/schema.py` | B+ | needs_fix | Clean extraction of load_config into helpers. Validation order + field defaults preserved. Stale commentary only blocker. |
| A6 | `HybridRAG_V2_Dev3/src/store/lance_store.py` | A- | needs_fix | STRONGEST RESULT. All IngestIntegrityReport formulas correct. Commentary UPDATED for first time. 4 long functions extracted. Score defaults preserved. |
| A7 | `HybridRAG_V2_Dev3/src/query/pipeline.py` | A- | needs_fix | Timing at every exit path preserved (6 paths checked). Phased extraction clean. Added INVARIANT comments proactively. Stale commentary blocker. |

**Training Direction:** QLoRA training should focus on (1) commentary update after refactoring — improved on lance_store with rich semantic templates, (2) counter/stat preservation during method extraction with early returns, and (3) test suggestion generation. Hallucination resistance and structural extraction are already strong.

**Confirmed weakness pattern:** Qwen preserves structural/mechanical invariants but loses derived counters/stat accounting when extracting methods with early returns. Seen in both module 4 and A1.

### V2 Commenting Progress
- **345/345 COMPLETE** as of 2026-05-10 ~10:45 MDT
- Final file: tests/test_zero_semantics_regression.py
- GPU0 now idle (Ollama still serving, no active inference)
- Do NOT restart ingestion unless explicitly asked

### JCoder Ingestion
- Watcher paused intentionally (2026-05-10 ~09:00) — V2 commentary kept triggering continuous rebuilds
- Fixed: path normalization at collection time, batched embedding with progress logging
- Last completed rebuild: 273 files, 2625 chunks, FTS5/FAISS/meta all consistent
- Will restart after adversarial benchmark phase completes

## Infrastructure Fixes Applied (2026-05-09 ~23:30)

### Index Separation
- Old `jcoder_commentary.*` removed (backed up at `backup_20260509_231224/`)
- New separated indexes:
  - `jcoder_unreviewed.*` — all Qwen commentary, auto-ingested
  - `jcoder_approved.*` — only reviewed+approved modules (via `approve_module.py`)
- `memory.yaml` updated: `jcoder_approved` weight=1.3, `jcoder_unreviewed` weight=0.0
- JCoder retrieval defaults to approved-only (unreviewed has weight 0)

### Stale Vector Fix
- Rebuild from scratch into temp files, then atomic replace
- FTS5 rebuilt fresh (no appending), WAL/SHM cleaned
- FAISS uses IndexIDMap with explicit IDs for future deletion support
- Content-hash based tracking — re-ingests on file change, not just new files

### Process Safety
- Lock file uses `open(path, "x")` (exclusive create) with stale-PID check
- Tooling files excluded via SKIP_PATHS (validate_refactor.py, etc.)
- Atomic writes via tmp→replace for seen.json and index files

### Review Packets
- Per-module JSON packets at `evaluation/review_packets/`
- Contains: original_hash, refactored_hash, validator_output, scores, decision
- Modules: corpus_profiler (rejected), chunker (needs_fix), embedder (needs_fix)

### Approval Workflow
- `scripts/approve_module.py` promotes modules from unreviewed→approved
- Commands: `--list`, `--rebuild`, `<module_path>`
- Rebuilds approved FAISS+FTS5 from only approved sources

## Codex Review Findings (2026-05-09)
Codex reviewed the orchestration and raised 7 issues. Status:

| # | Issue | Status | Fix |
|---|-------|--------|-----|
| 1 | Ingestion path-based not content-hash | **FIXED** | Switched to SHA256 content hashing, re-ingests on file change |
| 2 | Duplicate processes racing | **FIXED** | Added process lock file with PID check |
| 3 | Refactor script is still batch-capable | NOTED | Using manual API calls for now; --file mode future work |
| 4 | Progress tracker vs progress.json diverge | NOTED | MARATHON_PROGRESS.md is human tracker, progress.json is machine state |
| 5 | Watcher ingests tooling files (validate_refactor.py etc) | **FIXED** | Added SKIP_PATHS exclusion set |
| 6 | Chunker B+ too generous; unsupported perf claims | NOTED | Will tighten scoring going forward |
| 7 | N/A scores polluting averages | NOTED | Will exclude N/A from aggregates going forward |

### Modules remaining for refactoring (CorpusForge src/):
```
src/analysis/export_artifact_analyzer.py
src/analysis/export_metadata_contract.py
src/chunk/chunk_ids.py
src/config/schema.py
src/config/user_modes.py
src/dedup/document_dedup.py
src/download/admission.py
src/download/deduplicator.py
src/download/delta_tracker.py
src/download/hasher.py
src/download/root_alignment.py
src/download/syncer.py
src/download/transfer_manifest.py
src/embed/batch_manager.py
src/embed/embedder.py          <-- NEXT
src/enrichment/contextual_enricher.py
src/export/chunk_checkpoint.py
src/export/packager.py
src/extract/gliner_extractor.py
src/gpu_selector.py
src/gui/app.py
src/gui/dedup_app.py
src/gui/dedup_only_panel.py
src/gui/exe_smoke.py
src/gui/launch_dedup_gui.py
src/gui/launch_gui.py
src/gui/safe_after.py
src/gui/settings_panel.py
src/gui/stats_panel.py
src/gui/testing/gui_boot.py
src/gui/testing/gui_engine.py
src/gui/theme.py
src/gui/transfer_panel.py
src/parse/dispatcher.py
src/parse/quality_scorer.py
src/parse/source_metadata.py
src/parse/parsers/ (20+ parsers)
src/pipeline.py (big one — needs extended timeout)
src/redesign_spike/ (11 files)
src/skip/skip_manager.py
src/util/skip_signal.py
```

## Weakness Tracking Summary

### Scores after 2 modules (5=best, 1=worst)

**Strong (no training needed):**
- Commentary WHY accuracy: 5.0
- Commentary ALGORITHM accuracy: 5.0
- API surface stability: 5.0
- Function extraction: 4.5
- Error handling: 4.5
- Behavioral preservation: 4.5

**Weak (training candidates):**
- Commentary coherence: 2.0 — doesn't update comments after refactoring
- Testing awareness: 2.5 — never suggests tests
- Python idioms: 2.5 — misses modern patterns
- Dead code detection: 3.0 — hasn't found any

**Resolved by prompt fix:**
- Hallucination resistance: jumped 1→5 after prompt fix (no markdown fences, verify claims)

## Key Files
- Weakness rubric: `C:\Users\jerem\JCoder\evaluation\qwen_weakness_rubric.json`
- Weakness scores: `C:\Users\jerem\JCoder\evaluation\qwen_weakness_scores.json`
- Validator: `C:\CorpusForge_Dev\scripts\validate_refactor.py`
- Refactor script: `C:\CorpusForge_Dev\scripts\qwen_refactor_test.py`
- V2 comprehension: `C:\HybridRAG_V2_Dev3\scripts\qwen_comprehension_test.py`
- JCoder ingest: `C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py`
- Refactored output: `C:\CorpusForge_Dev\output\qwen_refactor\refactored\`
- V2 progress: `C:\HybridRAG_V2_Dev3\output\qwen_comprehension\progress.json`
