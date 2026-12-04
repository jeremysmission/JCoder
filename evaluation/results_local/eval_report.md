# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 60 |
| Passed | 54 |
| Pass rate | 90.0% |
| Avg score | 0.8458 |
| Min score | 0.0000 |
| Max score | 1.0000 |
| Avg latency | 50.840s |
| Avg tokens | 1629 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| agentic_coding | 2 | 0.8834 | 100.0% |
| ai_frontier | 4 | 0.8165 | 100.0% |
| ai_ml_knowledge | 2 | 1.0000 | 100.0% |
| architecture | 1 | 1.0000 | 100.0% |
| data_transform | 1 | 1.0000 | 100.0% |
| debugging | 1 | 1.0000 | 100.0% |
| python_advanced | 7 | 0.9565 | 100.0% |
| python_async | 4 | 0.9906 | 100.0% |
| python_data | 4 | 0.8187 | 75.0% |
| python_testing | 5 | 0.7717 | 80.0% |
| python_torch | 3 | 0.9262 | 100.0% |
| rag_architecture | 4 | 0.7958 | 75.0% |
| rag_chunking | 2 | 0.9000 | 100.0% |
| rag_embedding | 1 | 0.9571 | 100.0% |
| rag_evaluation | 1 | 0.8958 | 100.0% |
| rag_ingestion | 7 | 0.8702 | 100.0% |
| rag_retrieval | 4 | 0.8143 | 75.0% |
| rl_training | 6 | 0.6600 | 83.3% |
| tooling | 1 | 0.0000 | 0.0% |

## Worst 5 Questions

- **codex_neutral_hard_009**: 0.0000
- **py_test_008**: 0.0000
- **rl_012**: 0.0000
- **rag_arch_014**: 0.3500
- **py_data_004**: 0.4250

## Failed Question Details

### codex_neutral_hard_009 (score: 0.0000)

**Question:** Return a single Python code block defining parse_json_objects(text). It must scan arbitrary text and return every valid top-level JSON object it can decode, including objects inside markdown fences. Ignore malformed JSON and arrays.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### py_test_008 (score: 0.0000)

**Question:** Implement an eval harness test suite that runs a golden question set through the RAG pipeline and asserts minimum quality thresholds. Write tests that: (1) assert faithfulness >= 0.8, (2) assert context precision >= 0.7, (3) assert no regressions vs. saved baseline (read from a JSON file), (4) generate a detailed failure report for any assertions that fail, (5) save current results as the new baseline if all pass. Use pytest fixtures for pipeline setup and result collection.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### rl_012 (score: 0.0000)

**Question:** Implement knowledge distillation from a teacher model (GPT-4o via API) to a student model (local Qwen-2.5-7B with LoRA). Write a pipeline that: sends coding questions to the teacher API, collects high-quality responses, filters by test-case validation, formats as instruction-response JSONL, and kicks off SFT training on the student. Include rate limiting for the API calls.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### rag_arch_014 (score: 0.3500)

**Question:** Implement a versioned RAG pipeline that supports A/B testing different configurations. Create a PipelineVersion class that captures: embedding model, chunk size, retrieval method, reranker settings, and LLM model. Implement a router that sends a configurable percentage of queries to each version, tracks per-version metrics, and supports promoting a version to 100% traffic. Use thread-safe counters.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.5, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.35}

**Answer preview:** import threading
import uuid
import time
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
from enum import Enum

class RetrievalMethod(Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
...

### py_data_004 (score: 0.4250)

**Question:** Implement a numpy float16 vector storage system. Write functions to: (1) save a batch of 768-dim embeddings to a .npy file in float16, (2) load them as memory-mapped arrays, (3) append new embeddings to an existing file (by loading, concatenating, and re-saving), (4) compute batch cosine similarity between a query vector and all stored vectors efficiently using numpy broadcasting. Handle endianness and dtype validation.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.75, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.425}

**Answer preview:** import numpy as np
from pathlib import Path
from typing import Union

def save_embeddings(path: Union[str, Path], embeddings: np.ndarray) -> None:
    """Save a batch of 768-dim embeddings to a .npy file in float16."""
    path = Path(path)
    if not path.suffix == ".npy":
        raise ValueError(...

### rag_ret_025 (score: 0.4250)

**Question:** Implement a retrieval pipeline with automatic fallback: try LanceDB hybrid search first, if results are poor (top score < 0.4), fall back to pure BM25 with expanded query terms, if still poor, fall back to SQLite FTS5 search across structured tables. Log each fallback step with structlog. Return results with provenance metadata showing which retrieval method produced each result.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.75, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.425}

**Answer preview:** import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import lancedb
import structlog

# Configure structlog once
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    context_class=dict,
...

