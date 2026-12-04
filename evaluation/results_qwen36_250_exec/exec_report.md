# Pass@1 Execution Test: results_local_qwen36_rag250_fixed

| Metric | Value |
|:---|:---:|
| Clean pass | 155/250 (62.0%) |
| Env-blocked (partial) | 41/250 |
| Real failure | 51/250 |
| No code | 3/250 |
| Keyword avg | 0.9112 |
| Execution avg | 0.7400 |

## Per-Question

| ID | Category | KW Score | Exec | Error | Detail |
|:---|:---|:---:|:---:|:---|:---|
| rag_ret_015 | rag_retrieval | 0.91 | fail | value_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_027 | rag_retrieval | 0.96 | syntax_error | syntax | SyntaxError line 7: invalid character '’' (U+2019) |
| rag_emb_012 | rag_embedding | 0.91 | fail | value_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_004 | rag_chunking | 0.80 | syntax_error | syntax | SyntaxError line 1: invalid syntax |
| rag_chunk_011 | rag_chunking | 1.00 | syntax_error | syntax | SyntaxError line 7: invalid syntax |
| rag_eval_005 | rag_evaluation | 0.73 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| rag_ing_001 | rag_ingestion | 0.75 | syntax_error | syntax | SyntaxError line 1: invalid syntax |
| rag_ing_005 | rag_ingestion | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ing_006 | rag_ingestion | 0.75 | syntax_error | syntax | SyntaxError line 7: unterminated string literal (detected at |
| rag_ing_009 | rag_ingestion | 0.80 | syntax_error | syntax | SyntaxError line 1: invalid syntax |
| rag_ing_015 | rag_ingestion | 0.72 | syntax_error | syntax | SyntaxError line 4: invalid decimal literal |
| rag_ing_018 | rag_ingestion | 0.89 | fail | attribute_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ing_019 | rag_ingestion | 0.80 | syntax_error | syntax | SyntaxError line 68: unterminated string literal (detected a |
| rag_arch_004 | rag_architecture | 0.96 | fail | value_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_010 | rag_architecture | 0.80 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| rag_arch_014 | rag_architecture | 0.93 | timeout | timeout |  |
| rag_arch_015 | rag_architecture | 0.77 | syntax_error | syntax | SyntaxError line 49: closing parenthesis ']' does not match  |
| py_torch_005 | python_torch | 1.00 | fail | runtime_error | W0508 02:07:00.392000 43388 Lib\site-packages\torch\utils\fl |
| py_torch_010 | python_torch | 0.86 | fail | attribute_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_013 | python_torch | 0.71 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| py_async_002 | python_async | 1.00 | timeout | timeout |  |
| py_async_012 | python_async | 1.00 | syntax_error | syntax | SyntaxError line 5: invalid syntax |
| py_async_013 | python_async | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_015 | python_async | 0.95 | timeout | timeout |  |
| py_data_002 | python_data | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_004 | python_data | 0.95 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_data_012 | python_data | 0.96 | fail | attribute_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_005 | python_advanced | 0.88 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_010 | python_advanced | 1.00 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_011 | python_advanced | 1.00 | fail | attribute_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_016 | python_advanced | 0.95 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_017 | python_advanced | 0.80 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| py_adv_019 | python_advanced | 0.96 | syntax_error | syntax | SyntaxError line 117: invalid syntax |
| py_adv_020 | python_advanced | 0.91 | fail | type_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_test_001 | python_testing | 0.97 | syntax_error | syntax | SyntaxError line 4: invalid syntax |
| py_test_002 | python_testing | 0.97 | fail | runtime_error | .ERROR:root:Unexpected error: Server Error
F..WARNING:root:T |
| py_test_008 | python_testing | 0.73 | syntax_error | syntax | SyntaxError line 2: invalid character '├' (U+251C) |
| py_test_014 | python_testing | 0.77 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| py_test_015 | python_testing | 0.73 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| rl_004 | rl_training | 0.90 | syntax_error | syntax | SyntaxError line 3: unterminated string literal (detected at |
| rl_007 | rl_training | 0.77 | syntax_error | syntax | SyntaxError line 7: unterminated string literal (detected at |
| rl_009 | rl_training | 0.80 | timeout | timeout |  |
| rl_010 | rl_training | 0.70 | syntax_error | syntax | SyntaxError line 5: invalid decimal literal |
| rl_012 | rl_training | 0.74 | syntax_error | syntax | SyntaxError line 4: invalid decimal literal |
| rl_013 | rl_training | 0.80 | syntax_error | syntax | SyntaxError line 2: invalid syntax |
| ac_001 | agentic_coding | 0.90 | fail | runtime_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_018 | agentic_coding | 0.90 | timeout | timeout |  |
| af_005 | ai_frontier | 0.66 | syntax_error | syntax | SyntaxError line 3: invalid syntax |
| af_007 | ai_frontier | 1.00 | fail | runtime_error | 
Loading weights:   0%|          | 0/148 [00:00<?, ?it/s]
Lo |
| af_008 | ai_frontier | 0.91 | fail | runtime_error | Warning: You are sending unauthenticated requests to the HF  |
| af_013 | ai_frontier | 0.77 | syntax_error | syntax | SyntaxError line 69: unterminated string literal (detected a |
| rag_ret_022 | rag_retrieval | 0.00 | no_code |  |  |
| rag_ret_025 | rag_retrieval | 0.00 | no_code |  |  |
| py_data_006 | python_data | 0.00 | no_code |  |  |
| rag_emb_018 | rag_embedding | 0.90 | fail | file_not_found | Warning: You are sending unauthenticated requests to the HF  |
| ac_017 | agentic_coding | 0.95 | fail | file_not_found | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_001 | rag_retrieval | 0.84 | fail | import:unknown | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_008 | rag_retrieval | 0.95 | fail | import:unknown | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_014 | rag_retrieval | 1.00 | fail | import:unknown | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_016 | rag_retrieval | 0.93 | fail | import:pandas | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_emb_004 | rag_embedding | 0.85 | fail | import:nomic | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_009 | rag_chunking | 0.93 | fail | import:langchain | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_012 | rag_chunking | 0.90 | fail | import:pandas | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_chunk_013 | rag_chunking | 1.00 | fail | import:nltk | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_eval_007 | rag_evaluation | 0.95 | fail | import:pandas | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_007 | rag_architecture | 0.93 | fail | import:unknown | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_008 | rag_architecture | 0.90 | fail | import:langchain_openai | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_arch_009 | rag_architecture | 0.94 | fail | import:ollama | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_001 | python_torch | 0.90 | fail | cuda_unavailable | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_014 | python_torch | 0.92 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_torch_018 | python_torch | 0.95 | fail | cuda_unavailable | C:\Users\jerem\JCoder\.venv\Lib\site-packages\torch\profiler |
| py_async_001 | python_async | 1.00 | fail | import:tenacity | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_008 | python_async | 1.00 | fail | import:aiofiles | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_009 | python_async | 0.91 | fail | import:aiohttp | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_async_010 | python_async | 1.00 | fail | import:aiofiles | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_adv_008 | python_advanced | 1.00 | fail | import:unknown | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_test_012 | python_testing | 0.90 | fail | import:hypothesis | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| py_test_013 | python_testing | 0.97 | fail | cuda_unavailable | .INFO:__main__:OOM on GPU with batch_size=4. Halving batch s |
| rl_001 | rl_training | 0.90 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_002 | rl_training | 1.00 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_003 | rl_training | 0.92 | fail | import:trl | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_005 | rl_training | 0.84 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_008 | rl_training | 0.90 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_011 | rl_training | 0.96 | fail | import:datasets | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_014 | rl_training | 0.90 | fail | import:peft | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rl_015 | rl_training | 0.80 | fail | cuda_unavailable | C:\Users\jerem\AppData\Local\Temp\tmpsthmkvbl.py:128: Future |
| ac_003 | agentic_coding | 0.87 | fail | import:langgraph | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_005 | agentic_coding | 0.87 | fail | import:langchain | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_009 | agentic_coding | 0.94 | fail | import:resource | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_011 | agentic_coding | 0.93 | fail | import:langchain_core | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ac_019 | agentic_coding | 0.95 | fail | import:langchain_core | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_001 | ai_frontier | 0.96 | fail | import:llama_cpp | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_004 | ai_frontier | 0.71 | fail | import:vllm | C:\Users\jerem\AppData\Local\Programs\Python\Python312\pytho |
| af_006 | ai_frontier | 0.87 | fail | import:tabulate | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| af_014 | ai_frontier | 0.97 | fail | import:pandas | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| rag_ret_002 | rag_retrieval | 0.81 | pass |  |  |
| rag_ret_003 | rag_retrieval | 0.87 | pass |  |  |
| rag_ret_004 | rag_retrieval | 0.86 | pass |  |  |
| rag_ret_005 | rag_retrieval | 0.90 | pass |  |  |
| rag_ret_006 | rag_retrieval | 0.90 | pass |  |  |
| rag_ret_007 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_009 | rag_retrieval | 0.91 | pass |  |  |
| rag_ret_010 | rag_retrieval | 0.95 | pass |  |  |
| rag_ret_011 | rag_retrieval | 0.91 | pass |  |  |
| rag_ret_012 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_013 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_017 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_018 | rag_retrieval | 0.82 | pass |  |  |
| rag_ret_019 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_020 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_021 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_023 | rag_retrieval | 0.86 | pass |  |  |
| rag_ret_024 | rag_retrieval | 0.86 | pass |  |  |
| rag_ret_026 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_028 | rag_retrieval | 0.96 | pass |  |  |
| rag_ret_029 | rag_retrieval | 1.00 | pass |  |  |
| rag_ret_030 | rag_retrieval | 0.90 | pass |  |  |
| rag_emb_001 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_002 | rag_embedding | 0.86 | pass |  |  |
| rag_emb_003 | rag_embedding | 0.93 | pass |  |  |
| rag_emb_005 | rag_embedding | 0.91 | pass |  |  |
| rag_emb_006 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_007 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_008 | rag_embedding | 0.95 | pass |  |  |
| rag_emb_009 | rag_embedding | 0.91 | pass |  |  |
| rag_emb_010 | rag_embedding | 0.96 | pass |  |  |
| rag_emb_011 | rag_embedding | 0.76 | pass |  |  |
| rag_emb_013 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_014 | rag_embedding | 0.91 | pass |  |  |
| rag_emb_015 | rag_embedding | 0.97 | pass |  |  |
| rag_emb_016 | rag_embedding | 0.93 | pass |  |  |
| rag_emb_017 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_019 | rag_embedding | 1.00 | pass |  |  |
| rag_emb_020 | rag_embedding | 0.97 | pass |  |  |
| rag_chunk_001 | rag_chunking | 1.00 | pass |  |  |
| rag_chunk_002 | rag_chunking | 0.97 | pass |  |  |
| rag_chunk_003 | rag_chunking | 0.96 | pass |  |  |
| rag_chunk_005 | rag_chunking | 1.00 | pass |  |  |
| rag_chunk_006 | rag_chunking | 0.91 | pass |  |  |
| rag_chunk_007 | rag_chunking | 0.96 | pass |  |  |
| rag_chunk_008 | rag_chunking | 0.86 | pass |  |  |
| rag_chunk_010 | rag_chunking | 0.87 | pass |  |  |
| rag_chunk_014 | rag_chunking | 1.00 | pass |  |  |
| rag_chunk_015 | rag_chunking | 0.96 | pass |  |  |
| rag_eval_001 | rag_evaluation | 0.91 | pass |  |  |
| rag_eval_002 | rag_evaluation | 0.86 | pass |  |  |
| rag_eval_003 | rag_evaluation | 0.93 | pass |  |  |
| rag_eval_004 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_006 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_008 | rag_evaluation | 0.96 | pass |  |  |
| rag_eval_009 | rag_evaluation | 0.97 | pass |  |  |
| rag_eval_010 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_011 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_012 | rag_evaluation | 0.93 | pass |  |  |
| rag_eval_013 | rag_evaluation | 1.00 | pass |  |  |
| rag_eval_014 | rag_evaluation | 0.90 | pass |  |  |
| rag_eval_015 | rag_evaluation | 0.97 | pass |  |  |
| rag_ing_002 | rag_ingestion | 0.91 | pass |  |  |
| rag_ing_003 | rag_ingestion | 0.96 | pass |  |  |
| rag_ing_004 | rag_ingestion | 0.91 | pass |  |  |
| rag_ing_007 | rag_ingestion | 0.94 | pass |  |  |
| rag_ing_008 | rag_ingestion | 0.91 | pass |  |  |
| rag_ing_010 | rag_ingestion | 0.95 | pass |  |  |
| rag_ing_011 | rag_ingestion | 0.90 | pass |  |  |
| rag_ing_012 | rag_ingestion | 0.94 | pass |  |  |
| rag_ing_013 | rag_ingestion | 0.95 | pass |  |  |
| rag_ing_014 | rag_ingestion | 0.95 | pass |  |  |
| rag_ing_016 | rag_ingestion | 0.91 | pass |  |  |
| rag_ing_017 | rag_ingestion | 0.97 | pass |  |  |
| rag_ing_020 | rag_ingestion | 0.96 | pass |  |  |
| rag_arch_001 | rag_architecture | 0.96 | pass |  |  |
| rag_arch_002 | rag_architecture | 0.86 | pass |  |  |
| rag_arch_003 | rag_architecture | 0.95 | pass |  |  |
| rag_arch_005 | rag_architecture | 0.96 | pass |  |  |
| rag_arch_006 | rag_architecture | 0.93 | pass |  |  |
| rag_arch_011 | rag_architecture | 0.90 | pass |  |  |
| rag_arch_012 | rag_architecture | 1.00 | pass |  |  |
| rag_arch_013 | rag_architecture | 0.97 | pass |  |  |
| py_torch_002 | python_torch | 0.96 | pass |  |  |
| py_torch_003 | python_torch | 0.96 | pass |  |  |
| py_torch_004 | python_torch | 0.82 | pass |  |  |
| py_torch_006 | python_torch | 0.91 | pass |  |  |
| py_torch_007 | python_torch | 0.91 | pass |  |  |
| py_torch_008 | python_torch | 0.96 | pass |  |  |
| py_torch_009 | python_torch | 0.96 | pass |  |  |
| py_torch_011 | python_torch | 0.90 | pass |  |  |
| py_torch_012 | python_torch | 0.96 | pass |  |  |
| py_torch_015 | python_torch | 0.94 | pass |  |  |
| py_torch_016 | python_torch | 1.00 | pass |  |  |
| py_torch_017 | python_torch | 0.95 | pass |  |  |
| py_torch_019 | python_torch | 0.95 | pass |  |  |
| py_torch_020 | python_torch | 1.00 | pass |  |  |
| py_async_003 | python_async | 0.95 | pass |  |  |
| py_async_004 | python_async | 0.97 | pass |  |  |
| py_async_005 | python_async | 0.93 | pass |  |  |
| py_async_006 | python_async | 1.00 | pass |  |  |
| py_async_007 | python_async | 0.91 | pass |  |  |
| py_async_011 | python_async | 1.00 | pass |  |  |
| py_async_014 | python_async | 0.95 | pass |  |  |
| py_data_001 | python_data | 1.00 | pass |  |  |
| py_data_003 | python_data | 0.91 | pass |  |  |
| py_data_005 | python_data | 1.00 | pass |  |  |
| py_data_007 | python_data | 0.92 | pass |  |  |
| py_data_008 | python_data | 0.96 | pass |  |  |
| py_data_009 | python_data | 0.91 | pass |  |  |
| py_data_010 | python_data | 1.00 | pass |  |  |
| py_data_011 | python_data | 0.93 | pass |  |  |
| py_data_013 | python_data | 0.95 | pass |  |  |
| py_data_014 | python_data | 0.95 | pass |  |  |
| py_data_015 | python_data | 0.96 | pass |  |  |
| py_adv_001 | python_advanced | 1.00 | pass |  |  |
| py_adv_002 | python_advanced | 0.91 | pass |  |  |
| py_adv_003 | python_advanced | 0.96 | pass |  |  |
| py_adv_004 | python_advanced | 0.97 | pass |  |  |
| py_adv_006 | python_advanced | 1.00 | pass |  |  |
| py_adv_007 | python_advanced | 0.97 | pass |  |  |
| py_adv_009 | python_advanced | 0.96 | pass |  |  |
| py_adv_012 | python_advanced | 0.91 | pass |  |  |
| py_adv_013 | python_advanced | 0.94 | pass |  |  |
| py_adv_014 | python_advanced | 0.91 | pass |  |  |
| py_adv_015 | python_advanced | 0.90 | pass |  |  |
| py_adv_018 | python_advanced | 1.00 | pass |  |  |
| py_test_003 | python_testing | 1.00 | pass |  |  |
| py_test_004 | python_testing | 0.80 | pass |  |  |
| py_test_005 | python_testing | 0.93 | pass |  |  |
| py_test_006 | python_testing | 1.00 | pass |  |  |
| py_test_007 | python_testing | 1.00 | pass |  |  |
| py_test_009 | python_testing | 0.93 | pass |  |  |
| py_test_010 | python_testing | 0.93 | pass |  |  |
| py_test_011 | python_testing | 0.93 | pass |  |  |
| rl_006 | rl_training | 1.00 | pass |  |  |
| ac_002 | agentic_coding | 0.90 | pass |  |  |
| ac_004 | agentic_coding | 0.88 | pass |  |  |
| ac_006 | agentic_coding | 0.97 | pass |  |  |
| ac_007 | agentic_coding | 0.97 | pass |  |  |
| ac_008 | agentic_coding | 0.94 | pass |  |  |
| ac_010 | agentic_coding | 0.97 | pass |  |  |
| ac_012 | agentic_coding | 0.97 | pass |  |  |
| ac_013 | agentic_coding | 0.85 | pass |  |  |
| ac_014 | agentic_coding | 0.62 | pass |  |  |
| ac_015 | agentic_coding | 0.88 | pass |  |  |
| ac_016 | agentic_coding | 0.77 | pass |  |  |
| ac_020 | agentic_coding | 0.94 | pass |  |  |
| af_002 | ai_frontier | 1.00 | pass |  |  |
| af_003 | ai_frontier | 0.96 | pass |  |  |
| af_009 | ai_frontier | 0.87 | pass |  |  |
| af_010 | ai_frontier | 0.97 | pass |  |  |
| af_011 | ai_frontier | 0.91 | pass |  |  |
| af_012 | ai_frontier | 0.95 | pass |  |  |
| af_015 | ai_frontier | 0.80 | pass |  |  |
