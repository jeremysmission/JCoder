# Handoff: JCoder Ingestion Fix

## Goal
Make JCoder ingestion approval-aware so unreviewed Qwen commentary cannot ground answers by default, stale vectors do not persist, and module approval is gated by review packets.

## Current Running Jobs

### V2 commenting (GPU0, port 11434)
- Command: `C:\HybridRAG_V2_Dev3\.venv\Scripts\python.exe C:\HybridRAG_V2_Dev3\scripts\qwen_comprehension_test.py`
- PIDs: 35444 (python worker), 34752 (venv launcher child), 34792 (powershell host)
- Progress: **141/345** files, latest: `scripts/generate_ragas_references.py`
- Resume-aware: rerun script, it skips completed files via `progress.json`
- GPU0 at 81% utilization, 22.9GB VRAM

### JCoder ingestion rebuild (CPU only)
- Command: `C:\Users\jerem\JCoder\.venv\Scripts\python.exe C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py`
- PIDs: 27288 (venv python), 6540 (system python worker), 27820 (powershell host)
- Current phase: **rebuilding unreviewed index** — FTS5 temp built (14.7MB), embedding ~266 files on CPU (slow, ~45min total)
- Expected output: `data/indexes/unreviewed/jcoder_unreviewed.fts5.db`, `.faiss`, `_meta.json`
- **Do NOT edit ingest script while PID 6540 is alive.** Stop it first if changes needed.

### Background monitor
- Bash `until` loop watching for `[REBUILD].*Unreviewed:` in log (PID 14852)
- Will print when rebuild completes

### Also running (DO NOT TOUCH)
- HybridRAG_V2 Import GUI: PIDs 25420, 25428 (`C:\HybridRAG_V2\scripts\import_extract_gui.py`)
- Ollama GPU0: PID 30572 (port 11434, serves jcoder-qwen27b for V2 commenting)
- Ollama GPU1: port 11435 (idle, ready for refactoring when module reviews resume)

## Must-Hold Invariants

1. **No unreviewed source in default retrieval.** Unreviewed indexes live in `data/indexes/unreviewed/` subfolder. Auto-discovery scans `data/indexes/` root only. `memory.yaml` has NO entry for `jcoder_unreviewed`.
2. **No stale prior version remains searchable.** No `jcoder_commentary.*` in root. No `.tmp.*` files in root after rebuild completes.
3. **Only `decision == "approved"` can be promoted.** `approve_module.py` checks `decision != "approved"` and blocks everything else including needs_fix, rejected, unknown, typos.
4. **All seen paths normalized to forward slashes.** `commentary_seen.json` must have 0 backslash characters.
5. **Rebuild uses temp files then final replace.** Build into `.tmp.db`/`.tmp.faiss`/`.tmp.json`, then `Path.replace()` over targets. Never unlink targets first.
6. **No root temp/unreviewed files in `data/indexes/`.** After rebuild, verify no `jcoder_unreviewed*` or `*.tmp*` in root.
7. **Machine-readable state matches human tracker.** `MARATHON_PROGRESS.md` module list matches `review_packets/*.json` decisions.

## Files Changed

| File | What Changed |
|------|-------------|
| `scripts/ingest_commentary_live.py` | Separated indexes (unreviewed subfolder), content-hash tracking, exclusive-create lock, SKIP_PATHS for tooling, rebuild via temp→replace, stale vector removal |
| `scripts/approve_module.py` | Only `decision=="approved"` can promote. Path normalization. Approved FTS5 rebuilt via temp→replace. |
| `config/memory.yaml` | Added `jcoder_approved` weight 1.3. Removed `jcoder_unreviewed` entry (was weight 0.0, could crash FederatedSearch). |
| `evaluation/review_packets/corpus_profiler.json` | decision=rejected |
| `evaluation/review_packets/chunker.json` | decision=needs_fix |
| `evaluation/review_packets/embedder.json` | decision=needs_fix |
| `evaluation/INVARIANTS.md` | Full invariant checklist |
| `evaluation/MARATHON_PROGRESS.md` | Infrastructure fixes log, module review table, restart instructions |
| `evaluation/qwen_weakness_rubric.json` | v2 with treatment methods (RAG vs QLoRA vs RLVR), commentary dimensions, N/A handling |
| `evaluation/qwen_weakness_scores.json` | 3 modules scored, N/A excluded from averages |
| `scripts/validate_refactor.py` | Automated validation: syntax, hallucinated changes, stale commentary, over-extraction, size regression |
| `C:\CorpusForge_Dev\scripts\qwen_refactor_test.py` | Fixed prompt (no markdown fences, verify claims, update commentary, modern Python, class size constraints), scaled timeout, fence-strip post-processor, resume support |
| `C:\HybridRAG_V2_Dev3\scripts\qwen_comprehension_test.py` | Added resume support (loads progress.json, skips completed files), scaled timeout for large files |
| `C:\CorpusForge_Dev\output\qwen_refactor\refactored\src\chunk\chunker.py` | Fixed SyntaxWarning (raw string on re.sub) |

## Current Known State

```
PROCESSES:
  V2 commenting PID 35444: ALIVE, 141/345
  Ingest rebuild PID 6540: ALIVE, CPU ~3100s, mid-rebuild

DATA/INDEXES ROOT (should have NO jcoder_commentary or jcoder_unreviewed or .tmp files):
  commentary_seen.json (65KB)
  ingest.lock
  jcoder_demo.*, jcoder_forge_docs.*, jcoder_knowledge.*, jcoder_self.* (pre-existing, unrelated)
  NO jcoder_commentary.* — CORRECT
  NO jcoder_unreviewed.* in root — CORRECT
  NO .tmp files in root — CORRECT

DATA/INDEXES/UNREVIEWED (rebuild in progress):
  jcoder_unreviewed.fts5.tmp.db (14.7MB) — FTS5 built, awaiting FAISS embed+replace

COMMENTARY_SEEN.JSON:
  266 entries, 0 backslashes, 0 tooling matches

REVIEW PACKETS:
  corpus_profiler.py: rejected
  chunker.py: needs_fix
  embedder.py: needs_fix
```

## Known Remaining Issues

1. **Wait for rebuild completion.** PID 6540 is still embedding. Must finish before final QA. Check: `grep "REBUILD.*Unreviewed:" logs/commentary_ingest_stdout.log`
2. **Verify final unreviewed files exist.** After rebuild: `jcoder_unreviewed.fts5.db`, `.faiss`, `_meta.json` in `data/indexes/unreviewed/`. No `.tmp` files remaining.
3. **Remove temp files if crash left them.** Check `data/indexes/unreviewed/*.tmp*` — should be empty after clean rebuild.
4. **Confirm approve_module blocks non-approved.** Run: `python scripts/approve_module.py CorpusForge_Dev/src/chunk/chunker.py` — should print block message.
5. **Confirm auto-discovery does not load unreviewed.** Check `_discover_fts5_indexes` in `agent/config_yaml_helpers.py` — verify it scans root only, not subdirs.
6. **V2 commentary goes into unreviewed too.** Tag it clearly as unreviewed provenance. Not blocking, but worth noting.

## Recovery Commands

### Check rebuild completion
```powershell
Select-String "REBUILD.*Unreviewed:" "C:\Users\jerem\JCoder\logs\commentary_ingest_stdout.log"
Get-ChildItem "C:\Users\jerem\JCoder\data\indexes\unreviewed\jcoder_unreviewed*" | Select-Object Name, Length
```

### Restart ingestion safely
```powershell
# 1. Kill watcher
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*ingest_commentary*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
# 2. Remove lock
Remove-Item "C:\Users\jerem\JCoder\data\indexes\ingest.lock" -Force -ErrorAction SilentlyContinue
# 3. Restart
Start-Process -FilePath "powershell" -ArgumentList "-NoExit", "-Command", "& 'C:\Users\jerem\JCoder\.venv\Scripts\python.exe' 'C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py' 2>&1 | Tee-Object -FilePath 'C:\Users\jerem\JCoder\logs\commentary_ingest_stdout.log'" -WorkingDirectory "C:\Users\jerem\JCoder"
```

### Resume V2 commenting
```powershell
# Check if already running first:
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*qwen_comprehension*" }
# If dead, restart:
Start-Process -FilePath "powershell" -ArgumentList "-NoExit", "-Command", "& 'C:\HybridRAG_V2_Dev3\.venv\Scripts\python.exe' 'C:\HybridRAG_V2_Dev3\scripts\qwen_comprehension_test.py' 2>&1 | Tee-Object -FilePath 'C:\HybridRAG_V2_Dev3\output\qwen_comprehension\stdout.log'" -WorkingDirectory "C:\HybridRAG_V2_Dev3"
```

### Start second Ollama for refactoring (GPU1)
```powershell
$env:CUDA_VISIBLE_DEVICES = "1"
$env:OLLAMA_HOST = "127.0.0.1:11435"
$env:OLLAMA_MODELS = "C:\Users\jerem\.ollama\models"
& "C:\Users\jerem\AppData\Local\Programs\Ollama\ollama.exe" serve
```

## Final QA Checklist

Run each command. Expected result in parentheses.

```powershell
# 1. Import test (PASS: imports without error)
& "C:\Users\jerem\JCoder\.venv\Scripts\python.exe" -c "import importlib.util; spec = importlib.util.spec_from_file_location('test', r'C:\Users\jerem\JCoder\scripts\ingest_commentary_live.py'); print('PASS: imports without error')"

# 2. No old stale indexes in root (empty result)
Get-ChildItem "C:\Users\jerem\JCoder\data\indexes\jcoder_commentary*"

# 3. No unreviewed in root (empty result)
Get-ChildItem "C:\Users\jerem\JCoder\data\indexes\jcoder_unreviewed*"

# 4. No temp files in root (empty result)
Get-ChildItem "C:\Users\jerem\JCoder\data\indexes\*.tmp*"

# 5. Unreviewed indexes in subfolder (3 files: .fts5.db, .faiss, _meta.json)
Get-ChildItem "C:\Users\jerem\JCoder\data\indexes\unreviewed\jcoder_unreviewed*" | Select-Object Name, Length

# 6. No temp files in subfolder (empty result)
Get-ChildItem "C:\Users\jerem\JCoder\data\indexes\unreviewed\*.tmp*"

# 7. memory.yaml has no unreviewed entry (only jcoder_approved)
Select-String "jcoder" "C:\Users\jerem\JCoder\config\memory.yaml"

# 8. Seen.json has 0 backslashes (Backslashes: 0)
$s = Get-Content "C:\Users\jerem\JCoder\data\indexes\commentary_seen.json" -Raw; echo "Backslashes: $(([regex]::Matches($s, '\\')).Count)"

# 9. No tooling in seen (0 matches)
$seen = Get-Content "C:\Users\jerem\JCoder\data\indexes\commentary_seen.json" | ConvertFrom-Json; ($seen.PSObject.Properties.Name | Where-Object { $_ -match "validate_refactor|qwen_comprehension_test|qwen_refactor_test|ingest_commentary" }).Count

# 10. Approve blocks needs_fix (prints block message)
& "C:\Users\jerem\JCoder\.venv\Scripts\python.exe" "C:\Users\jerem\JCoder\scripts\approve_module.py" "CorpusForge_Dev/src/chunk/chunker.py"

# 11. Review packets exist with correct decisions
Get-ChildItem "C:\Users\jerem\JCoder\evaluation\review_packets\*.json" | ForEach-Object { $d = (Get-Content $_.FullName | ConvertFrom-Json); "$($d.module): $($d.decision)" }

# 12. V2 commenting alive
$v2 = Get-Content "C:\HybridRAG_V2_Dev3\output\qwen_comprehension\progress.json" | ConvertFrom-Json; echo "$($v2.Count)/345"

# 13. HybridRAG_V2 import GUI alive (2 PIDs)
Get-Process pythonw* | ForEach-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine } | Where-Object { $_ -like "*import_extract*" }
```

### Pass criteria
- Checks 1-4, 6: empty/pass output
- Check 5: 3 files with nonzero size
- Check 7: only `jcoder_approved` line
- Checks 8-9: 0
- Check 10: block message printed
- Check 11: 3 packets with correct decisions
- Checks 12-13: alive
