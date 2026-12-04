# JCoder Ingestion Invariants
**Every fix and QA check must verify ALL of these hold. No exceptions.**

## Index Separation
1. No unreviewed source can be used by default retrieval
   - `jcoder_unreviewed.*` lives in `data/indexes/unreviewed/` (NOT in `data/indexes/`)
   - `memory.yaml` has NO entry for `jcoder_unreviewed`
   - Auto-discovery scans `data/indexes/` only, never subdirectories
   - Verify: `Get-ChildItem data/indexes/*.fts5.db` shows NO unreviewed files

2. No stale prior version remains searchable
   - No `jcoder_commentary.*` files in `data/indexes/`
   - No `.tmp.db`, `.tmp.faiss`, `.tmp.json` files in `data/indexes/`
   - After rebuild, only final files exist (no temp leftovers)
   - Verify: `Get-ChildItem data/indexes/jcoder_commentary*` returns nothing
   - Verify: `Get-ChildItem data/indexes/*.tmp*` returns nothing

## Approval Gate
3. No module can be approved unless review packet decision == "approved"
   - `approve_module.py` checks `decision != "approved"` and blocks everything else
   - This includes: rejected, needs_fix, unknown, typos, missing packet
   - Verify: `python approve_module.py CorpusForge_Dev/src/chunk/chunker.py` prints block message

## Data Integrity
4. Machine state and human tracker must agree
   - `MARATHON_PROGRESS.md` module list matches `review_packets/*.json`
   - `commentary_seen.json` status matches review packet decisions
   - `progress.json` (if used) matches actual processed files

5. All paths normalized before compare/save
   - `commentary_seen.json` uses forward slashes only
   - `review_packets/*.json` uses forward slashes only
   - `approve_module.py` normalizes input before lookup
   - Verify: `Select-String '\\\\' commentary_seen.json` returns no matches

6. No tooling files in indexes
   - `commentary_seen.json` has no entries for validate_refactor.py, qwen_*_test.py, ingest_commentary_live.py
   - `SKIP_PATHS` in ingest script covers all tooling

## Rebuild Safety
7. Rebuild means temp-build then atomic replace
   - Build into `.tmp.db` / `.tmp.faiss` / `.tmp.json`
   - Only after all three are complete, `replace()` over targets
   - Never unlink targets before replace (crash between unlink and replace = data loss)
   - Clean WAL/SHM sidecar files for FTS5

8. No root temp leftovers after rebuild
   - After rebuild completes, no `.tmp.*` files remain anywhere
   - Verify: `Get-ChildItem data/indexes/ -Recurse -Filter *.tmp*` returns nothing

## Process Safety  
9. Single writer per index
   - Lock file prevents duplicate watcher instances
   - Lock uses exclusive create (`open(path, "x")`) with stale PID check
