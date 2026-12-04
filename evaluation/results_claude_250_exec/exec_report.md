# Pass@1 Execution Test: results_claude_max_250

| Metric | Value |
|:---|:---:|
| Clean pass | 92/250 (36.8%) |
| Env-blocked (partial) | 47/250 |
| Real failure | 107/250 |
| No code | 4/250 |
| Keyword avg | 0.9226 |
| Execution avg | 0.5048 |

## Per-Question

| ID | Category | KW Score | Exec | Error | Detail |
|:---|:---|:---:|:---:|:---|:---|
| rag_ret_001 | rag_retrieval | 0.93 | fail | value_error | Warning: You are sending unauthenticated requests to the HF  |
| rag_ret_003 | rag_retrieval | 0.86 | fail | value_error | Warning: You are sending unauthenticated requests to the HF  |
| rag_ret_005 | rag_retrieval | 0.90 | syntax_error | syntax | SyntaxError line 45: invalid syntax |
| rag_ret_006 | rag_retrieval | 0.93 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_007 | rag_retrieval | 1.00 | fail | runtime_error |   File "C:\Users\jerem\AppData\Local\Temp\tmpwismjomr.py", l |
| rag_ret_008 | rag_retrieval | 0.95 | fail | value_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_009 | rag_retrieval | 0.86 | fail | attribute_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_015 | rag_retrieval | 0.82 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_016 | rag_retrieval | 0.93 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_020 | rag_retrieval | 0.96 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_021 | rag_retrieval | 1.00 | fail | value_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_022 | rag_retrieval | 0.96 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_023 | rag_retrieval | 0.90 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_026 | rag_retrieval | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_027 | rag_retrieval | 1.00 | syntax_error | syntax | SyntaxError line 91: invalid syntax |
| rag_ret_029 | rag_retrieval | 0.91 | fail | runtime_error |   File "C:\Users\jerem\AppData\Local\Temp\tmp2n9x8l4b.py", l |
| rag_emb_005 | rag_embedding | 0.88 | syntax_error | syntax | SyntaxError line 102: invalid decimal literal |
| rag_emb_007 | rag_embedding | 1.00 | syntax_error | syntax | SyntaxError line 56: invalid syntax |
| rag_emb_008 | rag_embedding | 0.96 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_emb_009 | rag_embedding | 0.97 | syntax_error | syntax | SyntaxError line 93: leading zeros in decimal integer litera |
| rag_emb_012 | rag_embedding | 0.96 | fail | value_error | Warning: You are sending unauthenticated requests to the HF  |
| rag_emb_019 | rag_embedding | 1.00 | fail | runtime_error | Warning: You are sending unauthenticated requests to the HF  |
| rag_chunk_001 | rag_chunking | 1.00 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_008 | rag_chunking | 0.91 | syntax_error | syntax | SyntaxError line 292: invalid character '→' (U+2192) |
| rag_chunk_009 | rag_chunking | 0.76 | syntax_error | syntax | SyntaxError line 24: '[' was never closed |
| rag_chunk_010 | rag_chunking | 0.87 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_011 | rag_chunking | 0.80 | syntax_error | syntax | SyntaxError line 57: unterminated string literal (detected a |
| rag_chunk_015 | rag_chunking | 0.96 | syntax_error | syntax | SyntaxError line 159: invalid syntax |
| rag_eval_001 | rag_evaluation | 1.00 | syntax_error | syntax | SyntaxError line 123: invalid character '✓' (U+2713) |
| rag_eval_004 | rag_evaluation | 0.96 | fail | runtime_error | Warning: You are sending unauthenticated requests to the HF  |
| rag_eval_005 | rag_evaluation | 0.96 | syntax_error | syntax | SyntaxError line 315: invalid syntax |
| rag_eval_007 | rag_evaluation | 0.95 | syntax_error | syntax | SyntaxError line 155: invalid character '↓' (U+2193) |
| rag_eval_009 | rag_evaluation | 0.73 | syntax_error | syntax | SyntaxError line 161: unterminated string literal (detected  |
| rag_eval_012 | rag_evaluation | 0.93 | syntax_error | syntax | SyntaxError line 430: invalid syntax |
| rag_eval_013 | rag_evaluation | 0.89 | syntax_error | syntax | SyntaxError line 114: invalid character '◄' (U+25C4) |
| rag_eval_015 | rag_evaluation | 1.00 | syntax_error | syntax | SyntaxError line 358: invalid syntax |
| rag_ing_005 | rag_ingestion | 1.00 | syntax_error | syntax | SyntaxError line 126: invalid syntax |
| rag_ing_006 | rag_ingestion | 1.00 | syntax_error | syntax | SyntaxError line 169: invalid syntax |
| rag_ing_008 | rag_ingestion | 0.91 | syntax_error | syntax | SyntaxError line 119: leading zeros in decimal integer liter |
| rag_ing_009 | rag_ingestion | 0.96 | syntax_error | syntax | SyntaxError line 96: invalid syntax |
| rag_ing_013 | rag_ingestion | 0.95 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ing_015 | rag_ingestion | 0.59 | syntax_error | syntax | SyntaxError line 1: invalid character '→' (U+2192) |
| rag_ing_019 | rag_ingestion | 0.80 | syntax_error | syntax | SyntaxError line 59: unterminated string literal (detected a |
| rag_ing_020 | rag_ingestion | 1.00 | syntax_error | syntax | SyntaxError line 317: invalid syntax |
| rag_arch_001 | rag_architecture | 0.91 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_002 | rag_architecture | 0.90 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_006 | rag_architecture | 0.93 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_007 | rag_architecture | 0.96 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\JC |
| rag_arch_009 | rag_architecture | 0.62 | syntax_error | syntax | SyntaxError line 18: invalid decimal literal |
| rag_arch_012 | rag_architecture | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_005 | python_torch | 1.00 | fail | runtime_error | W0508 02:08:07.586000 39372 Lib\site-packages\torch\utils\fl |
| py_torch_011 | python_torch | 0.90 | syntax_error | syntax | SyntaxError line 82: invalid syntax |
| py_torch_013 | python_torch | 0.75 | syntax_error | syntax | SyntaxError line 1: invalid syntax |
| py_torch_014 | python_torch | 0.88 | fail | runtime_error | Warning: You are sending unauthenticated requests to the HF  |
| py_torch_015 | python_torch | 0.85 | timeout | timeout |  |
| py_torch_017 | python_torch | 0.87 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_020 | python_torch | 0.95 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_001 | python_async | 0.97 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_004 | python_async | 0.88 | timeout | timeout |  |
| py_async_012 | python_async | 0.80 | syntax_error | syntax | SyntaxError line 53: f-string: expecting '}' |
| py_data_001 | python_data | 0.97 | syntax_error | syntax | SyntaxError line 33: invalid syntax |
| py_data_002 | python_data | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_004 | python_data | 0.96 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_008 | python_data | 0.96 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_010 | python_data | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_011 | python_data | 0.93 | syntax_error | syntax | SyntaxError line 124: invalid syntax |
| py_adv_003 | python_advanced | 0.96 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_004 | python_advanced | 0.94 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\JC |
| py_adv_005 | python_advanced | 0.90 | syntax_error | syntax | SyntaxError line 77: invalid syntax |
| py_adv_009 | python_advanced | 0.96 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_011 | python_advanced | 1.00 | fail | attribute_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_012 | python_advanced | 0.91 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_013 | python_advanced | 0.94 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_015 | python_advanced | 0.86 | syntax_error | syntax | SyntaxError line 112: invalid character '├' (U+251C) |
| py_adv_016 | python_advanced | 0.95 | syntax_error | syntax | SyntaxError line 146: leading zeros in decimal integer liter |
| py_adv_017 | python_advanced | 0.91 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_018 | python_advanced | 0.96 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_019 | python_advanced | 1.00 | syntax_error | syntax | SyntaxError line 55: invalid syntax |
| py_test_008 | python_testing | 0.93 | syntax_error | syntax | SyntaxError line 234: invalid syntax |
| py_test_014 | python_testing | 1.00 | syntax_error | syntax | SyntaxError line 174: invalid character '├' (U+251C) |
| rl_004 | rl_training | 0.70 | syntax_error | syntax | SyntaxError line 50: unterminated string literal (detected a |
| rl_007 | rl_training | 0.80 | syntax_error | syntax | SyntaxError line 76: f-string: single '}' is not allowed |
| rl_009 | rl_training | 0.80 | syntax_error | syntax | SyntaxError line 170: invalid syntax |
| rl_010 | rl_training | 0.70 | syntax_error | syntax | SyntaxError line 1: invalid character '—' (U+2014) |
| rl_012 | rl_training | 0.74 | syntax_error | syntax | SyntaxError line 184: unterminated triple-quoted string lite |
| rl_013 | rl_training | 0.80 | syntax_error | syntax | SyntaxError line 1: invalid character '—' (U+2014) |
| rl_015 | rl_training | 0.80 | syntax_error | syntax | SyntaxError line 178: invalid decimal literal |
| ac_001 | agentic_coding | 0.90 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_006 | agentic_coding | 0.80 | syntax_error | syntax | SyntaxError line 24: unterminated f-string literal (detected |
| ac_010 | agentic_coding | 0.97 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_012 | agentic_coding | 0.77 | syntax_error | syntax | SyntaxError line 23: unterminated string literal (detected a |
| ac_013 | agentic_coding | 0.68 | syntax_error | syntax | SyntaxError line 43: unterminated f-string literal (detected |
| ac_015 | agentic_coding | 0.77 | syntax_error | syntax | SyntaxError line 70: unterminated string literal (detected a |
| ac_016 | agentic_coding | 0.77 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_017 | agentic_coding | 0.88 | timeout | timeout |  |
| ac_018 | agentic_coding | 0.87 | syntax_error | syntax | SyntaxError line 140: invalid syntax |
| ac_020 | agentic_coding | 0.81 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_004 | ai_frontier | 0.71 | syntax_error | syntax | SyntaxError line 7: invalid decimal literal |
| af_006 | ai_frontier | 0.83 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\JC |
| af_007 | ai_frontier | 0.86 | syntax_error | syntax | SyntaxError line 123: invalid character '←' (U+2190) |
| af_008 | ai_frontier | 0.91 | fail | attribute_error | C:\Users\jerem\JCoder\.venv\Lib\site-packages\huggingface_hu |
| af_010 | ai_frontier | 0.94 | syntax_error | syntax | SyntaxError line 213: invalid character '→' (U+2192) |
| af_011 | ai_frontier | 0.88 | syntax_error | syntax | SyntaxError line 98: invalid syntax |
| af_012 | ai_frontier | 0.75 | syntax_error | syntax | SyntaxError line 65: unterminated string literal (detected a |
| af_013 | ai_frontier | 0.74 | syntax_error | syntax | SyntaxError line 84: unterminated string literal (detected a |
| af_014 | ai_frontier | 0.97 | syntax_error | syntax | SyntaxError line 202: invalid syntax |
| af_015 | ai_frontier | 0.74 | syntax_error | syntax | SyntaxError line 318: unterminated string literal (detected  |
| rag_ing_007 | rag_ingestion | 0.90 | no_code |  |  |
| py_test_002 | python_testing | 0.86 | no_code |  |  |
| py_test_004 | python_testing | 0.82 | no_code |  |  |
| py_test_009 | python_testing | 0.33 | no_code |  |  |
| rag_ret_013 | rag_retrieval | 1.00 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_emb_018 | rag_embedding | 0.89 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_012 | rag_chunking | 0.90 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_eval_003 | rag_evaluation | 1.00 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ing_016 | rag_ingestion | 0.82 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_009 | python_data | 0.87 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_007 | python_advanced | 0.97 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_025 | rag_retrieval | 0.96 | fail | import:rank_bm25 | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_emb_001 | rag_embedding | 0.97 | fail | cuda_unavailable | Warning: You are sending unauthenticated requests to the HF  |
| rag_chunk_002 | rag_chunking | 0.97 | fail | import:heading_prepender | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_004 | rag_chunking | 1.00 | fail | import:unknown | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_004 | rag_architecture | 1.00 | fail | import:tri_store | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_011 | rag_architecture | 0.97 | fail | import:anthropic | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_001 | python_torch | 0.95 | fail | cuda_unavailable | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_002 | python_torch | 0.96 | fail | cuda_unavailable | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_010 | python_torch | 1.00 | fail | import:triton | W0508 02:08:23.117000 28620 Lib\site-packages\torch\utils\fl |
| py_async_007 | python_async | 0.86 | fail | import:aiohttp | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_008 | python_async | 1.00 | fail | import:aiofiles | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_009 | python_async | 0.84 | fail | import:aiohttp | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_010 | python_async | 1.00 | fail | import:aiofiles | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_011 | python_async | 0.96 | fail | import:aiosqlite | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_006 | python_data | 0.93 | fail | import:pandas | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_010 | python_advanced | 1.00 | fail | import:text_normalizer | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_test_005 | python_testing | 0.96 | fail | import:your_module | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_test_012 | python_testing | 0.96 | fail | import:hypothesis | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_001 | rl_training | 1.00 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_002 | rl_training | 0.97 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_003 | rl_training | 0.95 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_005 | rl_training | 0.84 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_006 | rl_training | 1.00 | fail | import:unsloth | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_008 | rl_training | 0.90 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_011 | rl_training | 0.89 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_014 | rl_training | 0.95 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_002 | agentic_coding | 0.87 | fail | import:anthropic | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_003 | agentic_coding | 0.87 | fail | import:langgraph | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_004 | agentic_coding | 0.93 | fail | import:ollama | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_005 | agentic_coding | 0.92 | fail | import:chromadb | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_007 | agentic_coding | 1.00 | fail | import:mcp | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_008 | agentic_coding | 0.97 | fail | import:dspy | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_011 | agentic_coding | 0.97 | fail | import:langchain_core | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_014 | agentic_coding | 0.72 | fail | import:anthropic | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_019 | agentic_coding | 0.95 | fail | import:langgraph | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_001 | ai_frontier | 0.96 | fail | import:llama_cpp | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_002 | ai_frontier | 1.00 | fail | import:vllm | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_003 | ai_frontier | 1.00 | fail | import:auto_gptq | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_005 | ai_frontier | 0.94 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_009 | ai_frontier | 0.89 | fail | import:anthropic | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_002 | rag_retrieval | 0.81 | pass |  |  |
| rag_ret_004 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_010 | rag_retrieval | 0.85 | pass |  |  |
| rag_ret_011 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_012 | rag_retrieval | 0.87 | pass |  |  |
| rag_ret_014 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_017 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_018 | rag_retrieval | 0.79 | pass |  |  |
| rag_ret_019 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_024 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_028 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_030 | rag_retrieval | 1.00 | pass |  |  |
| rag_emb_002 | rag_embedding | 0.87 | pass |  |  |
| rag_emb_003 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_004 | rag_embedding | 0.95 | pass |  |  |
| rag_emb_006 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_010 | rag_embedding | 0.91 | pass |  |  |
| rag_emb_011 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_013 | rag_embedding | 0.95 | pass |  |  |
| rag_emb_014 | rag_embedding | 0.91 | pass |  |  |
| rag_emb_015 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_016 | rag_embedding | 0.93 | pass |  |  |
| rag_emb_017 | rag_embedding | 0.93 | pass |  |  |
| rag_emb_020 | rag_embedding | 1.00 | pass |  |  |
| rag_chunk_003 | rag_chunking | 0.89 | pass |  |  |
| rag_chunk_005 | rag_chunking | 0.90 | pass |  |  |
| rag_chunk_006 | rag_chunking | 0.91 | pass |  |  |
| rag_chunk_007 | rag_chunking | 0.96 | pass |  |  |
| rag_chunk_013 | rag_chunking | 0.97 | pass |  |  |
| rag_chunk_014 | rag_chunking | 1.00 | pass |  |  |
| rag_eval_002 | rag_evaluation | 0.81 | pass |  |  |
| rag_eval_006 | rag_evaluation | 0.95 | pass |  |  |
| rag_eval_008 | rag_evaluation | 0.91 | pass |  |  |
| rag_eval_010 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_011 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_014 | rag_evaluation | 0.91 | pass |  |  |
| rag_ing_001 | rag_ingestion | 0.96 | pass |  |  |
| rag_ing_002 | rag_ingestion | 0.96 | pass |  |  |
| rag_ing_003 | rag_ingestion | 0.96 | pass |  |  |
| rag_ing_004 | rag_ingestion | 0.91 | pass |  |  |
| rag_ing_010 | rag_ingestion | 1.00 | pass |  |  |
| rag_ing_011 | rag_ingestion | 0.90 | pass |  |  |
| rag_ing_012 | rag_ingestion | 0.98 | pass |  |  |
| rag_ing_014 | rag_ingestion | 0.95 | pass |  |  |
| rag_ing_017 | rag_ingestion | 0.97 | pass |  |  |
| rag_ing_018 | rag_ingestion | 0.89 | pass |  |  |
| rag_arch_003 | rag_architecture | 0.91 | pass |  |  |
| rag_arch_005 | rag_architecture | 0.96 | pass |  |  |
| rag_arch_008 | rag_architecture | 1.00 | pass |  |  |
| rag_arch_010 | rag_architecture | 1.00 | pass |  |  |
| rag_arch_013 | rag_architecture | 0.97 | pass |  |  |
| rag_arch_014 | rag_architecture | 0.89 | pass |  |  |
| rag_arch_015 | rag_architecture | 1.00 | pass |  |  |
| py_torch_003 | python_torch | 0.96 | pass |  |  |
| py_torch_004 | python_torch | 0.86 | pass |  |  |
| py_torch_006 | python_torch | 0.96 | pass |  |  |
| py_torch_007 | python_torch | 1.00 | pass |  |  |
| py_torch_008 | python_torch | 1.00 | pass |  |  |
| py_torch_009 | python_torch | 1.00 | pass |  |  |
| py_torch_012 | python_torch | 0.93 | pass |  |  |
| py_torch_016 | python_torch | 0.96 | pass |  |  |
| py_torch_018 | python_torch | 1.00 | pass |  |  |
| py_torch_019 | python_torch | 0.88 | pass |  |  |
| py_async_002 | python_async | 1.00 | pass |  |  |
| py_async_003 | python_async | 1.00 | pass |  |  |
| py_async_005 | python_async | 0.97 | pass |  |  |
| py_async_006 | python_async | 1.00 | pass |  |  |
| py_async_013 | python_async | 1.00 | pass |  |  |
| py_async_014 | python_async | 0.95 | pass |  |  |
| py_async_015 | python_async | 0.96 | pass |  |  |
| py_data_003 | python_data | 0.95 | pass |  |  |
| py_data_005 | python_data | 1.00 | pass |  |  |
| py_data_007 | python_data | 0.92 | pass |  |  |
| py_data_012 | python_data | 0.96 | pass |  |  |
| py_data_013 | python_data | 0.96 | pass |  |  |
| py_data_014 | python_data | 1.00 | pass |  |  |
| py_data_015 | python_data | 0.96 | pass |  |  |
| py_adv_001 | python_advanced | 0.96 | pass |  |  |
| py_adv_002 | python_advanced | 1.00 | pass |  |  |
| py_adv_006 | python_advanced | 1.00 | pass |  |  |
| py_adv_008 | python_advanced | 1.00 | pass |  |  |
| py_adv_014 | python_advanced | 1.00 | pass |  |  |
| py_adv_020 | python_advanced | 0.91 | pass |  |  |
| py_test_001 | python_testing | 1.00 | pass |  |  |
| py_test_003 | python_testing | 1.00 | pass |  |  |
| py_test_006 | python_testing | 1.00 | pass |  |  |
| py_test_007 | python_testing | 0.95 | pass |  |  |
| py_test_010 | python_testing | 0.93 | pass |  |  |
| py_test_011 | python_testing | 0.93 | pass |  |  |
| py_test_013 | python_testing | 0.97 | pass |  |  |
| py_test_015 | python_testing | 0.96 | pass |  |  |
| ac_009 | agentic_coding | 0.97 | pass |  |  |
