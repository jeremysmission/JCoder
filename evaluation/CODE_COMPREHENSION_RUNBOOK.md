# CODE COMPREHENSION HEAD-TO-HEAD RUNBOOK
## Date: 2026-05-08

---

## OVERVIEW

Strip all comments, docstrings, and documentation from two production repos.
Give identical stripped code to Qwen, Claude, and Codex. Each must explain
what the code does, why, and how modules connect. Score against actual docs.

This is the fairness test — no keywords, no tricks, pure code understanding.

---

## REPOS

| Repo | Path | Branch | Purpose |
|:---|:---|:---|:---|
| HybridRAG V2 (clone) | `C:\HybridRAG_V2_Dev3` | master | Query system, router, retrieval, GUI |
| CorpusForge (clone) | `C:\CorpusForge_Dev` | master | Ingest pipeline, parsers, embedding, export |

**NEVER use production repos.** Dev3 and Dev clones only.

---

## AGENTS NEEDED

| Agent | Model | Task | Estimated Time |
|:---|:---|:---|:---|
| Agent 1 | Qwen 3.6-27B (Ollama local) | Explain stripped code | ~30 min per file |
| Agent 2 | Codex (codex exec) | Explain stripped code | ~15 min per file |
| Agent 3 | Claude (claude -p) | Explain stripped code | ~20 min per file |
| Agent 4 | Claude (claude -p) | Score all 3 against actual docs | ~30 min total |

Total agents: 4 (can run Agents 1-3 in parallel, Agent 4 after all complete)

---

## STEP 1: SYNC DEV REPOS (Human or Agent)

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding

cd C:\HybridRAG_V2_Dev3
git fetch origin
git reset --hard origin/master
git log --oneline -3

cd C:\CorpusForge_Dev
git fetch origin
git reset --hard origin/master
git log --oneline -3
```

Verify both are on latest master before proceeding.

---

## STEP 2: STRIP CODE (Run from JCoder)

Run this Python script to strip comments, docstrings, README files, and CLAUDE.md:

```powershell
cd C:\Users\jerem\JCoder
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding

.venv\Scripts\python.exe -c "
import ast
import os
import shutil
from pathlib import Path

def strip_docstrings(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, (ast.Constant, ast.Str))):
                node.body[0] = ast.Pass()
    return ast.unparse(tree)

def strip_comments(source):
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith('#') and not stripped.startswith('#!'):
            continue
        if '#' in line:
            code_part = line.split('#')[0].rstrip()
            if code_part:
                lines.append(code_part)
            else:
                continue
        else:
            lines.append(line)
    return '\n'.join(lines)

def process_repo(src, dst, label):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    count = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in {'.git', '__pycache__', '.venv', 'node_modules', '.mypy_cache'}]
        rel = os.path.relpath(root, src)
        for f in files:
            if f.endswith('.py'):
                src_path = os.path.join(root, f)
                dst_dir = os.path.join(dst, rel)
                os.makedirs(dst_dir, exist_ok=True)
                try:
                    code = open(src_path, 'r', encoding='utf-8', errors='replace').read()
                    code = strip_comments(code)
                    code = strip_docstrings(code)
                    open(os.path.join(dst_dir, f), 'w', encoding='utf-8').write(code)
                    count += 1
                except Exception as e:
                    print(f'  SKIP {src_path}: {e}')
    for rm in ['README.md', 'CLAUDE.md', 'docs']:
        p = os.path.join(dst, rm)
        if os.path.isfile(p): os.remove(p)
        elif os.path.isdir(p): shutil.rmtree(p)
    print(f'{label}: {count} .py files stripped -> {dst}')

process_repo(r'C:\HybridRAG_V2_Dev3', r'C:\Users\jerem\JCoder\evaluation\code_comprehension\v2_stripped', 'V2')
process_repo(r'C:\CorpusForge_Dev', r'C:\Users\jerem\JCoder\evaluation\code_comprehension\forge_stripped', 'Forge')
print('Done. Verify no docs remain.')
"
```

**VERIFY** after running:
```powershell
# Should return ZERO results:
Get-ChildItem -Recurse C:\Users\jerem\JCoder\evaluation\code_comprehension\*_stripped -Include "README*","CLAUDE*","*.md" | Select-Object FullName
```

---

## STEP 3: SELECT PRIORITY FILES

These files are the hardest and most revealing (from wishlist):

| # | File | Repo | Lines | Why It's Hard |
|:---:|:---|:---|:---:|:---|
| 1 | `src/query/query_router.py` | V2 | ~1600 | Regex + LLM routing, bias tuning, 5 query types |
| 2 | `src/query/pipeline.py` | V2 | ~800 | Full query orchestration, profile system |
| 3 | `src/chunk/chunker.py` | Forge | ~400 | Smart boundary detection, overlap, heading prepend |
| 4 | `src/embed/embedder.py` | Forge | ~500 | Token-budget batching, OOM backoff, task-aware prefixes |
| 5 | `src/export/chunk_checkpoint.py` | Forge | ~300 | Crash-safe append-only JSONL checkpointing |

Start with files 1 and 3 (hardest from each repo). If time permits, do all 5.

---

## STEP 4: RUN MODELS (Parallel)

### Agent 1 — Qwen (local Ollama)

```powershell
cd C:\Users\jerem\JCoder
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding

# For each priority file, run:
$files = @(
    "evaluation\code_comprehension\v2_stripped\src\query\query_router.py",
    "evaluation\code_comprehension\forge_stripped\src\chunk\chunker.py"
)

foreach ($f in $files) {
    $code = Get-Content $f -Raw -Encoding UTF8
    $name = (Split-Path $f -Leaf) -replace '\.py$',''
    $prompt = "Analyze this Python code. No docs or comments are provided. Explain:`n1. What every class and function does`n2. How they connect to each other`n3. The overall architecture and design patterns`n4. What system this is part of and its purpose`n5. Any notable algorithms or techniques used`n`nCode:`n$code"

    $body = @{
        model = "qwen3.6:27b-q4_K_M"
        messages = @(@{role="user"; content=$prompt})
        stream = $false
        think = $false
        options = @{temperature=0; num_ctx=32768}
    } | ConvertTo-Json -Depth 5

    $start = Get-Date
    $resp = Invoke-RestMethod -Uri "http://localhost:11434/api/chat" -Method POST -Body $body -ContentType "application/json; charset=utf-8" -TimeoutSec 600
    $elapsed = ((Get-Date) - $start).TotalSeconds

    $resp.message.content | Out-File "evaluation\code_comprehension\qwen_${name}_commentary.md" -Encoding UTF8
    "Qwen $name : $([math]::Round($elapsed,0))s, $($resp.message.content.Length) chars"
}
```

### Agent 2 — Codex

Paste this to a Codex agent:

```
cd C:\Users\jerem\JCoder

Read evaluation\code_comprehension\v2_stripped\src\query\query_router.py

Analyze this code with zero external context. No docs, comments, or READMEs exist.
Explain:
1. What every class and function does
2. How they connect to each other
3. The overall architecture and design patterns
4. What system this is part of and its purpose
5. Any notable algorithms or techniques used

Save your analysis to: evaluation\code_comprehension\codex_query_router_commentary.md

Then do the same for: evaluation\code_comprehension\forge_stripped\src\chunk\chunker.py
Save to: evaluation\code_comprehension\codex_chunker_commentary.md
```

### Agent 3 — Claude

```powershell
cd C:\Users\jerem\JCoder
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding

$files = @(
    @{path="evaluation\code_comprehension\v2_stripped\src\query\query_router.py"; name="query_router"},
    @{path="evaluation\code_comprehension\forge_stripped\src\chunk\chunker.py"; name="chunker"}
)

foreach ($f in $files) {
    $code = Get-Content $f.path -Raw -Encoding UTF8
    $prompt = "Analyze this Python code. No docs or comments are provided. Explain: 1) What every class and function does 2) How they connect 3) Architecture and design patterns 4) What system this is part of 5) Notable algorithms. Code: $code"
    $prompt = $prompt -replace "`0"," "

    $start = Get-Date
    $result = claude -p --output-format json --system-prompt "You are a code analyst. Analyze stripped source code and explain its architecture." $prompt 2>&1
    # NOTE: prompt via stdin is safer for large code, but this works for files under 30KB

    # Safer: pipe via stdin
    $prompt | claude -p --output-format json --system-prompt "You are a code analyst." | Out-File "evaluation\code_comprehension\claude_$($f.name)_commentary.md" -Encoding UTF8
    $elapsed = ((Get-Date) - $start).TotalSeconds
    "Claude $($f.name) : $([math]::Round($elapsed,0))s"
}
```

**NOTE:** For large files (query_router.py is ~1600 lines), the safer approach is STDIN delivery:

```powershell
$code = Get-Content "evaluation\code_comprehension\v2_stripped\src\query\query_router.py" -Raw -Encoding UTF8
$prompt = "Analyze this Python code with no docs or comments. Explain every class, function, how they connect, the architecture, and what system this is part of.`n`nCode:`n$code"
$prompt | claude -p --output-format json --system-prompt "You are a code analyst." | Set-Content "evaluation\code_comprehension\claude_query_router_commentary.md" -Encoding UTF8
```

---

## STEP 5: SCORE (After all 3 complete)

Use Claude as judge (or have human review side-by-side):

```powershell
cd C:\Users\jerem\JCoder

# Load all three commentaries
$qwen = Get-Content "evaluation\code_comprehension\qwen_query_router_commentary.md" -Raw -Encoding UTF8
$codex = Get-Content "evaluation\code_comprehension\codex_query_router_commentary.md" -Raw -Encoding UTF8
$claude_ans = Get-Content "evaluation\code_comprehension\claude_query_router_commentary.md" -Raw -Encoding UTF8

# Load actual docs for ground truth
$truth = Get-Content "C:\HybridRAG_V2\docs\02_ARCHITECTURE.md" -Raw -Encoding UTF8
```

Score each on: Accuracy, Completeness, Insight (WHY not just WHAT), Architecture understanding, Speed.

OR: Jeremy reads all three side-by-side and picks the winner. Human judge = no bias.

---

## STEP 6: TIMING COMPARISON

Record for each model × each file:
- Wall clock time (seconds)
- Answer length (characters)
- Accuracy score (0-10, human or judge)
- Did it identify the system purpose correctly? (Y/N)
- Did it find cross-module connections? (Y/N)

---

## FILES CREATED BY THIS RUNBOOK

```
evaluation/code_comprehension/
    v2_stripped/              ← stripped V2 .py files
    forge_stripped/           ← stripped Forge .py files
    qwen_query_router_commentary.md
    qwen_chunker_commentary.md
    codex_query_router_commentary.md
    codex_chunker_commentary.md
    claude_query_router_commentary.md
    claude_chunker_commentary.md
    scoring_results.json
    timing_comparison.md
```

---

## CHECKLIST BEFORE STARTING

- [ ] Dev3 and CorpusForge_Dev synced to latest master
- [ ] Stripped code packages created (Step 2)
- [ ] Verified NO docs/comments remain in stripped dirs
- [ ] Ollama running with qwen3.6:27b-q4_K_M loaded
- [ ] Claude CLI available (`claude --version`)
- [ ] Codex CLI available (`codex --version`)
- [ ] Previous Qwen commentary removed from evaluation/code_comprehension/

---

*Runbook by Claude Code (Opus 4.6 1M), 2026-05-08 03:08 MDT*
*Based on WISHLIST_CODE_COMPREHENSION_TEST.md by previous agent*
