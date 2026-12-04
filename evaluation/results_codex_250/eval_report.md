# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 250 |
| Passed | 249 |
| Pass rate | 99.6% |
| Avg score | 0.9142 |
| Min score | 0.4750 |
| Max score | 1.0000 |
| Avg latency | 50.222s |
| Avg tokens | 0 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| agentic_coding | 20 | 0.8768 | 100.0% |
| ai_frontier | 15 | 0.8396 | 93.3% |
| python_advanced | 20 | 0.9219 | 100.0% |
| python_async | 15 | 0.9521 | 100.0% |
| python_data | 15 | 0.9479 | 100.0% |
| python_testing | 15 | 0.9419 | 100.0% |
| python_torch | 20 | 0.9370 | 100.0% |
| rag_architecture | 15 | 0.9352 | 100.0% |
| rag_chunking | 15 | 0.8946 | 100.0% |
| rag_embedding | 20 | 0.9222 | 100.0% |
| rag_evaluation | 15 | 0.9085 | 100.0% |
| rag_ingestion | 20 | 0.9384 | 100.0% |
| rag_retrieval | 30 | 0.9215 | 100.0% |
| rl_training | 15 | 0.8458 | 100.0% |

## Worst 5 Questions

- **af_004**: 0.4750
- **rl_012**: 0.6000
- **py_test_012**: 0.6583
- **af_009**: 0.6600
- **rl_004**: 0.6625

## Failed Question Details

### af_004 (score: 0.4750)

**Question:** Write a vLLM server configuration and launch script that serves a Mixtral-8x7B MoE model across two RTX 3090 GPUs with tensor parallelism. Configure the server with: max_model_len=32768, gpu_memory_utilization=0.90, enable prefix caching for KV cache reuse, enforce eager mode for debugging, and set up the OpenAI-compatible API endpoint. Include a client script that queries the server.

**Subscores:** {'has_code': 1.0, 'has_correct_api': 0.25, 'has_imports': 0.0, 'is_runnable': 0.0, 'cites_source': 1.0, 'weighted_total': 0.475}

**Answer preview:** Use a quantized Mixtral checkpoint for 2x RTX 3090 24GB. Full FP16 Mixtral-8x7B generally will not fit in 48GB VRAM once weights plus KV cache are included.

`serve_mixtral.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1
export VLLM_API_KEY="${VLLM_API_KEY:-local-...

