# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 10 |
| Passed | 5 |
| Pass rate | 50.0% |
| Avg score | 0.5085 |
| Min score | 0.1000 |
| Max score | 0.8800 |
| Avg latency | 239.347s |
| Avg tokens | 0 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| agentic_self_generate | 10 | 0.5085 | 50.0% |

## Worst 5 Questions

- **agent_vague_010**: 0.1000
- **agent_vague_003**: 0.1300
- **agent_vague_006**: 0.2600
- **agent_vague_007**: 0.2600
- **agent_vague_002**: 0.4400

## Failed Question Details

### agent_vague_010 (score: 0.1000)

**Question:** A customer reported that asking 'What failed at Site Alpha last year?' returns nothing, but asking 'Show me failure events at Site Alpha in 2025' works fine. Same data, different words. Fix the system so both work.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.1}

**Answer preview:** [ERROR: timed out]

### agent_vague_003 (score: 0.1300)

**Question:** Users are complaining that some queries take 2 seconds and others take 45 seconds. Figure out a way to understand why and fix it.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.1, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.13}

**Answer preview:** [ERROR: timed out]

### agent_vague_006 (score: 0.2600)

**Question:** The router keeps sending structured data questions to the semantic path instead of the database path. It's costing us money. Fix the routing.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.2, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.26}

**Answer preview:** All green. Here's what was wrong and what I fixed:

## Root Cause

The two routing gate functions — `can_answer_service_events()` and `can_answer_document_catalog()` — were **missing three filter signals** that `extract_question_filters()` already parses:

| Signal | Triggers on | Was checked? |
|--...

### agent_vague_007 (score: 0.2600)

**Question:** We're getting duplicate results in our RAG responses — same content from different source files. The users are noticing. Solve this properly.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.2, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.26}

**Answer preview:** Here's what I built and why:

## The Problem
`search_hybridrag()` returned raw results from HybridRAG3 with zero deduplication. Your knowledge base has versioned docs (`guide_v1.pdf`, `guide_v2.pdf`), repo clones (`HybridRAG3_Clone1`, `Clone2`), and mirrored files — so the vector store happily retur...

### agent_vague_002 (score: 0.4400)

**Question:** Our overnight batch job keeps failing around chunk 40,000. Make it resilient.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.8, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.44}

**Answer preview:** Here's what I did to make the overnight batch job resilient:

## Changes Made (3 files modified, 1 test file added)

### 1. Retry with exponential backoff (`primer_generator_ollama.py`)
`OllamaClient.generate()` now retries up to 3 times on transient errors (timeouts, connection resets) with exponen...

