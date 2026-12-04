# Claude-as-Judge Rescore: results_qwen36_agentic_vague

| Metric | Keyword | Judge | Delta |
|:---|:---:|:---:|:---:|
| Average | 0.9700 | 0.6600 | -0.3100 |

## Per-Question

| ID | Category | Keyword | Judge | Delta | Rationale |
|:---|:---|:---:|:---:|:---:|:---|
| agent_vague_001 | agentic_self_generate | 0.97 | 0.66 | -0.31 | Solid diagnostic approach for RAG retrieval issues with correct use of FAISS similarity_search_with_score, but uses deprecated langchain imports, the response is truncated, and the 0.5 L2 threshold is presented without sufficient caveats about its dependency on embedding model and normalization. |
