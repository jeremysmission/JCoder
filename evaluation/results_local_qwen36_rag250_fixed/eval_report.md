# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 250 |
| Passed | 247 |
| Pass rate | 98.8% |
| Avg score | 0.9112 |
| Min score | 0.0000 |
| Max score | 1.0000 |
| Avg latency | 57.909s |
| Avg tokens | 1647 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| agentic_coding | 20 | 0.8982 | 100.0% |
| ai_frontier | 15 | 0.8875 | 100.0% |
| python_advanced | 20 | 0.9470 | 100.0% |
| python_async | 15 | 0.9719 | 100.0% |
| python_data | 15 | 0.8948 | 93.3% |
| python_testing | 15 | 0.9017 | 100.0% |
| python_torch | 20 | 0.9264 | 100.0% |
| rag_architecture | 15 | 0.9171 | 100.0% |
| rag_chunking | 15 | 0.9418 | 100.0% |
| rag_embedding | 20 | 0.9360 | 100.0% |
| rag_evaluation | 15 | 0.9403 | 100.0% |
| rag_ingestion | 20 | 0.8939 | 100.0% |
| rag_retrieval | 30 | 0.8673 | 93.3% |
| rl_training | 15 | 0.8617 | 100.0% |

## Worst 5 Questions

- **rag_ret_022**: 0.0000
- **rag_ret_025**: 0.0000
- **py_data_006**: 0.0000
- **ac_014**: 0.6250
- **af_005**: 0.6600

## Failed Question Details

### rag_ret_022 (score: 0.0000)

**Question:** Implement an adaptive retrieval strategy that adjusts the number of retrieved chunks based on query complexity. Short factoid queries get k=5 chunks, multi-part questions get k=15 with sub-query decomposition, and open-ended analysis queries get k=25 with MMR diversity. Classify complexity using query length, question word count, and conjunction detection.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### rag_ret_025 (score: 0.0000)

**Question:** Implement a retrieval pipeline with automatic fallback: try LanceDB hybrid search first, if results are poor (top score < 0.4), fall back to pure BM25 with expanded query terms, if still poor, fall back to SQLite FTS5 search across structured tables. Log each fallback step with structlog. Return results with provenance metadata showing which retrieval method produced each result.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### py_data_006 (score: 0.0000)

**Question:** Implement a pyarrow-based parquet reader/writer for chunk data. Write a function that converts a list of chunk dicts (with nested metadata fields) into a pyarrow Table with a defined schema, writes it to a Parquet file with snappy compression, and reads it back with predicate pushdown filtering (e.g., doc_type='technical' AND word_count > 100). Handle the vector column as a fixed-size list of float16.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

