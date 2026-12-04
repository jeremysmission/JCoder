# Pass@1 Execution Test: results_codex_advantage_test

| Metric | Value |
|:---|:---:|
| Clean pass | 2/14 (14.3%) |
| Env-blocked (partial) | 2/14 |
| Real failure | 10/14 |
| No code | 0/14 |
| Keyword avg | 0.8918 |
| Execution avg | 0.2429 |

## Per-Question

| ID | Category | KW Score | Exec | Error | Detail |
|:---|:---|:---:|:---:|:---|:---|
| debug_multi_001 | multi_file_debug | 0.91 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| debug_multi_003 | multi_file_debug | 0.88 | syntax_error | syntax | SyntaxError line 5: expected ':' |
| debug_multi_004 | multi_file_debug | 0.87 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| debug_multi_005 | multi_file_debug | 0.87 | fail | runtime_error |   File "C:\Users\jerem\AppData\Local\Temp\tmp85l88o2q.py", l |
| review_001 | code_review | 0.90 | syntax_error | syntax | SyntaxError line 13: invalid syntax |
| review_002 | code_review | 0.90 | fail | runtime_error |   File "C:\Users\jerem\AppData\Local\Temp\tmpvwybf1u0.py", l |
| ambig_001 | ambiguous_requirements | 0.85 | syntax_error | syntax | SyntaxError line 69: invalid syntax |
| arch_002 | architecture_decision | 0.91 | syntax_error | syntax | SyntaxError line 1: invalid syntax |
| reason_001 | multi_step_reasoning | 0.88 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| reason_002 | multi_step_reasoning | 0.92 | fail | name_error | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| debug_multi_002 | multi_file_debug | 0.91 | fail | import:chunker | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| arch_001 | architecture_decision | 1.00 | fail | import:cachetools | Traceback (most recent call last):
  File "C:\Users\jerem\Ap |
| ambig_002 | ambiguous_requirements | 0.85 | pass |  |  |
| reason_003 | multi_step_reasoning | 0.84 | pass |  |  |
