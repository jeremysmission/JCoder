# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 14 |
| Passed | 11 |
| Pass rate | 78.6% |
| Avg score | 0.7220 |
| Min score | 0.0000 |
| Max score | 0.9600 |
| Avg latency | 71.251s |
| Avg tokens | 0 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| ambiguous_requirements | 2 | 0.2550 | 0.0% |
| architecture_decision | 2 | 0.4500 | 50.0% |
| code_review | 2 | 0.9000 | 100.0% |
| multi_file_debug | 5 | 0.9076 | 100.0% |
| multi_step_reasoning | 3 | 0.7867 | 100.0% |

## Worst 5 Questions

- **arch_002**: 0.0000
- **ambig_001**: 0.1000
- **ambig_002**: 0.4100
- **reason_001**: 0.7000
- **reason_003**: 0.7800

## Failed Question Details

### arch_002 (score: 0.0000)

**Question:** Your document corpus has 50% duplicate content (same document saved as .docx and .pdf). Your RAG returns the same answer twice from different source files. Design and implement a deduplication strategy that works at both ingestion time and query time. Consider: exact duplicates, near-duplicates (formatting differences), and cross-format duplicates. Write working code for the ingestion-time dedup with MinHash for near-duplicate detection.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### ambig_001 (score: 0.1000)

**Question:** A user says: 'Make the search faster.' The current search function takes 2-5 seconds per query on a 10 million chunk corpus with FAISS IVF index (nlist=1024, nprobe=32) and FlashRank reranker processing top 50 candidates. Write code that makes it faster. You must identify what's likely slow and implement a specific optimization, not just suggest approaches.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.1}

**Answer preview:** [ERROR: timed out]

### ambig_002 (score: 0.4100)

**Question:** A colleague says: 'The chunking is wrong for tables. Fix it.' You know the chunker uses 1200-char fixed-size windows with 200-char overlap. Tables in source documents are TSV/CSV formatted text. Write a chunker modification that handles tables correctly — keeping table rows together and preserving headers.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.7, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.41}

**Answer preview:** All 8 tests pass. Here's a summary of the changes:

## What changed

### Problem
`DocumentChunker` used fixed 1200-char windows that cut through table rows mid-line, destroying row integrity and losing header context in subsequent chunks.

### Solution (`ingestion/chunker.py`)

Three new methods on ...

