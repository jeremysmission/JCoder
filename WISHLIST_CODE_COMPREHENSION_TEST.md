# WISHLIST: Code Comprehension Head-to-Head Test

## Concept
Strip ALL comments, docstrings, and READMEs from production repos. Give raw naked code to Qwen and Codex separately. Each must:
1. Explain every module — what it does, why, how it connects
2. Explain all tools, scripts, GUI harnesses
3. Write inline commentary as code comments (for side-by-side review)
4. Generate Technical Theory of Operations (MD + DOCX)
5. Generate Non-Technical Theory of Operations (MD + DOCX)
6. Time everything — speed matters for practical use

## Repos to Use (clones, not production)
- `C:\HybridRAG_V2_Dev3` — V2 query system, router, extraction, GUI
- `C:\Users\jerem\CorpusForge_Dev` — pipeline, parsers, embedding, export
- Verify both are git synced with remote before starting

## Rules
- No lookups — model cannot access internet, RAG, or any other reference
- No comments/docstrings in source — strip them before giving to model
- Time each module's explanation
- Both models get identical stripped code
- Review commentary against actual docs for accuracy scoring

## Scoring
- Accuracy: Did it correctly identify what the code does?
- Completeness: Did it miss any modules or connections?
- Insight: Did it understand the WHY, not just the WHAT?
- Architecture: Did it see how modules connect to each other?
- Speed: How long per module?

## Output Structure
```
evaluation/code_comprehension/
  qwen/
    query_router_commented.py      ← Qwen's inline comments
    theory_of_ops_technical.md
    theory_of_ops_technical.docx
    theory_of_ops_nontechnical.md
    theory_of_ops_nontechnical.docx
    timing.json
  codex/
    query_router_commented.py      ← Codex's inline comments
    theory_of_ops_technical.md
    ...
  comparison/
    accuracy_review.md             ← Claude reviews both
    side_by_side.md
```

## Priority Files (hardest, most revealing)
1. `src/query/query_router.py` — 1600+ lines, regex + LLM routing, bias tuning
2. `src/query/pipeline.py` — full query pipeline orchestration
3. `forge/pipeline.py` — 1677-line 9-stage orchestrator
4. `src/extraction/entity_extractor.py` — regex pattern engine
5. `src/gui/eval_panels/runner.py` — threaded GPU eval runner

*Wishlist by Claude Code (Opus 4.6 1M), 2026-05-08 MDT*
