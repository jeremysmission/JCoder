# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 250 |
| Passed | 249 |
| Pass rate | 99.6% |
| Avg score | 0.9226 |
| Min score | 0.3250 |
| Max score | 1.0000 |
| Avg latency | 34.043s |
| Avg tokens | 0 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| agentic_coding | 20 | 0.8692 | 100.0% |
| ai_frontier | 15 | 0.8739 | 100.0% |
| python_advanced | 20 | 0.9570 | 100.0% |
| python_async | 15 | 0.9459 | 100.0% |
| python_data | 15 | 0.9591 | 100.0% |
| python_testing | 15 | 0.9067 | 93.3% |
| python_torch | 20 | 0.9326 | 100.0% |
| rag_architecture | 15 | 0.9349 | 100.0% |
| rag_chunking | 15 | 0.9204 | 100.0% |
| rag_embedding | 20 | 0.9534 | 100.0% |
| rag_evaluation | 15 | 0.9340 | 100.0% |
| rag_ingestion | 20 | 0.9208 | 100.0% |
| rag_retrieval | 30 | 0.9344 | 100.0% |
| rl_training | 15 | 0.8556 | 100.0% |

## Worst 5 Questions

- **py_test_009**: 0.3250
- **rag_ing_015**: 0.5875
- **rag_arch_009**: 0.6250
- **ac_013**: 0.6833
- **rl_004**: 0.7000

## Failed Question Details

### py_test_009 (score: 0.3250)

**Question:** Write tests for the query router. Create test cases for each of the 5 routes (ENTITY, SEMANTIC, AGGREGATE, TABULAR, CROSS_SUBSTRATE) with 3 example queries each. Assert that the router classifies each correctly. Include edge cases: ambiguous queries that could match multiple routes, very short queries (single word), and queries with no clear route (should default to SEMANTIC).

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.75, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.325}

**Answer preview:** Done. Here's what the test file covers:

**5 route classes, 3 examples each (15 core tests):**
| Route | Signal examples |
|---|---|
| **ENTITY** | P/N lookup, S/N history, named system (AN/FPS-117) |
| **SEMANTIC** | Conceptual how/why, troubleshooting, procedures |
| **AGGREGATE** | "How many", tr...

