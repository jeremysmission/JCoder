# Codex Neutral Audit Report

Date: 2026-05-08 MDT

Scope audited:

- `scripts/run_judge_rescore.py`
- `scripts/run_eval_execution.py`
- `scripts/run_blind_head2head.py`
- `scripts/run_eval_local.py`
- `scripts/run_eval_claude_max.py`
- `scripts/run_eval_codex.py`
- `evaluation/agent_eval_runner.py`
- `evaluation/hard_reasoning_eval.json`
- `evaluation/code_execution_challenge.json`
- `evaluation/agent_eval_set_250_rag.json`

## Executive Summary

The eval setup is useful for quick smoke testing, but it is not neutral enough to support strong claims about Qwen versus Claude.

The largest bias risks are:

1. Claude is used as the semantic judge, including in the Claude-vs-Qwen head-to-head. Even when answer labels are hidden, the judge is a contestant-family model and may prefer its own explanatory style.
2. The judge rubrics reward explanation-oriented dimensions such as "insight", "practical utility", and "strategic answer" quality. That can favor verbose analytical answers over compact correct code.
3. The deterministic keyword scorer is brittle. It rewards exact vocabulary and substring matches, not correctness.
4. The execution runner is not a true Pass@1 correctness test. It checks syntax and process exit, but does not run task-specific assertions. It also gives partial credit to answers with no code block.
5. The hard reasoning eval is mostly legitimate coding/debugging material, but its weights shift toward keywords and citations and away from runnable code. The last three questions are more diagnosis/prose oriented and include one question naming Qwen directly.

Verdict: the scripts and datasets are not obviously rigged, but they are materially biased toward prose-rich, rubric-aware answers. The reported numbers should be treated as exploratory, not as a fair benchmark.

## Findings

### High: Claude-as-judge is not neutral

`scripts/run_judge_rescore.py` uses Claude CLI as the semantic judge. The system prompt says answers are scored on technical merit, but it also says a "strategic answer with correct reasoning scores well even without code" and contrasts that with "code-heavy" answers (`run_judge_rescore.py:30-34`).

The scoring dimensions also give neutral-looking but explanation-friendly credit:

- `code_quality`: 5 if no code but good explanation.
- `would_execute`: 5 if no code but approach is sound.
- Overall score is the simple average of correctness, completeness, code quality, practical utility, and would_execute.

This means an answer can score materially above zero without executable code. That is acceptable for a prose review eval, but not for a coding benchmark claiming execution competence.

### High: The blind head-to-head is prompt-blind, not fully bias-resistant

The judge prompt in `run_blind_head2head.py` does not include Qwen or Claude names in the actual judge system/template text (`run_blind_head2head.py:39-65`). The model names appear in function names, console output, output JSON, and report generation, but those strings are not passed to the judge subprocess.

However, the blind setup has three fairness issues:

1. It uses Claude as the judge (`run_blind_head2head.py:101`), so the judge may prefer Claude-like response structure.
2. It scores "insight" explicitly: "Does it show deep understanding of WHY, not just WHAT?" (`run_blind_head2head.py:60`). This favors explanatory style unless balanced by execution tests.
3. The fixed seed assignment for 14 questions is 5 where Qwen is A and 9 where Claude is A. That is random, but not counterbalanced. If the judge has an A/B position bias, it can move the result.

Assignment check with seed 42:

```text
Q1: A=qwen, B=claude
Q2: A=claude, B=qwen
Q3: A=claude, B=qwen
Q4: A=claude, B=qwen
Q5: A=qwen, B=claude
Q6: A=qwen, B=claude
Q7: A=qwen, B=claude
Q8: A=claude, B=qwen
Q9: A=claude, B=qwen
Q10: A=claude, B=qwen
Q11: A=claude, B=qwen
Q12: A=qwen, B=claude
Q13: A=claude, B=qwen
Q14: A=claude, B=qwen
```

Recommendation: judge each pair twice with A/B swapped, or use deterministic alternating assignment with exactly balanced positions.

### High: Keyword scoring is vocabulary-biased

`evaluation/agent_eval_runner.py` scores keywords by lowercase substring inclusion (`_token_ratio`, `agent_eval_runner.py:60-64`). There is no semantic matching, alias list, AST analysis, output validation, or task-specific unit test.

Examples of scorer behavior:

- A wrong answer can score well by mentioning the expected terms.
- A correct answer can lose credit for using different names, equivalent APIs, or no markdown fence.
- `has_imports` is also substring based, so exact import spelling matters.
- `cites_source` gives credit for any URL or path-like token (`agent_eval_runner.py:86-88`), which is weak evidence of quality and can reward irrelevant source-looking text.

This does not favor a specific model by name, but it favors models that produce broad checklist prose containing many rubric terms. It is therefore style-biased.

### Medium: Hard reasoning set is partly neutral but tilted toward prose/rubric scoring

The 14-question hard set contains real coding tasks. The debugging and code review questions are generally answerable by a coding-focused model and are not obviously Claude-only.

The keyword lists are mostly technical. Examples:

- `debug_multi_001`: `sorted`, `reverse`, `descending`, `key`, `lambda`, `scores`.
- `review_001`: `SQL`, `injection`, `eval`, `except`, `connection`, `path`, `traversal`.
- `arch_002`: `MinHash`, `jaccard`, `shingle`, `LSH`.

But the last three reasoning questions are more prose-heavy:

- `reason_001`: embedding/BM25/RRF contamination diagnosis.
- `reason_002`: eval distribution shift and overfitting diagnosis.
- `reason_003`: QLoRA fine-tune regression diagnosis, explicitly naming Qwen.

Weight comparison:

```text
hard_reasoning_eval average weights:
has_code        0.279
has_correct_api 0.386
has_imports     0.029
is_runnable     0.143
cites_source    0.164

agent_eval_set_250_rag weights:
has_code        0.300
has_correct_api 0.300
has_imports     0.100
is_runnable     0.200
cites_source    0.100

code_execution_challenge weights:
has_code        0.200
has_correct_api 0.200
has_imports     0.100
is_runnable     0.400
cites_source    0.100
```

The hard set shifts weight toward exact keywords and citations and away from runnable code compared with the main 250-question set. For a hard coding eval, that is the wrong direction.

### Medium: Execution runner is not a correctness benchmark

`scripts/run_eval_execution.py` extracts fenced Python code blocks with a case-sensitive regex (`run_eval_execution.py:38`), parses the concatenated code with `ast.parse`, then runs it as a temp Python script.

Fairness and quality issues:

- It only recognizes fenced code blocks matching lowercase `python` or `py`, or no language tag.
- It concatenates all code blocks. If a model provides alternatives, excerpts, or separate snippets, the combined script can fail.
- A process exit code of 0 is treated as a clean pass, even if the code computes the wrong answer.
- `no_code` gets `exec_score = 0.5` (`run_eval_execution.py:173-174`), which is too generous for Pass@1 execution.
- import, network, CUDA, and file errors get partial scores from 0.6 to 0.7 (`run_eval_execution.py:203-212`). That is useful for diagnostics, but it should not be reported as execution correctness.
- It runs generated code from a temp directory, but not in a true sandbox. The code can still access the filesystem and environment.

Recommendation: each question should provide deterministic unit tests and expected outputs. No-code answers should receive 0 on execution tasks.

### Medium: Model runners are not fully comparable

The runners use similar prompts but not identical execution conditions:

- Qwen local runner defaults to timeout 120s (`run_eval_local.py:87`).
- Claude and Codex runners default to timeout 300s (`run_eval_claude_max.py:90`, `run_eval_codex.py:80`).
- Qwen uses `think=False` (`run_eval_local.py:51`, `run_blind_head2head.py:73`). That may be reasonable for speed, but it is a model-specific behavior toggle and should be reported.
- Qwen uses a fixed Ollama model string in blind H2H (`qwen3.6:27b-q4_K_M`), which is quantized. Claude is a cloud model. That is a valid product comparison only if labeled as such.

Recommendation: use the same prompt wrapper, timeout, output token cap, temperature, and retry policy where possible. Report model quantization and reasoning toggles.

### Medium: Main 250-question set is domain-heavy and keyword-heavy

`agent_eval_set_250_rag.json` is not a general Python/AI coding benchmark. It is heavily RAG-oriented:

- 30 `rag_retrieval`
- 20 `rag_embedding`
- 20 `rag_ingestion`
- 15 each for chunking/evaluation/architecture
- remaining categories cover Python, testing, RL, and frontier AI

The set has no code fences in the questions, and 237 of 250 questions start with "write" or "implement". That is good for code generation, but the scoring still relies on exact keyword/import mentions.

The file contains model/provider mentions, mostly OpenAI and a few Qwen references. This is not necessarily unfair, but those questions should be excluded from direct model-vs-model identity-sensitive comparisons unless the provider-specific task is intentional.

### Low: Reports can overstate certainty

The generated reports say "Judge does not know which model produced which answer" and "Answers anonymized" (`run_blind_head2head.py:263-266`). That is true at the prompt-label level, but not enough to claim full blindness because answer style, formatting, and self-referential phrasing can still reveal identity.

Recommendation: use "label-blind" or "A/B anonymized" wording, and include the judge model and limitations in the report.

## Audit Checklist Answers

- Do judge prompts favor verbose/strategic answers over code-heavy answers?
  - Yes, materially. `run_judge_rescore.py` explicitly rewards strategic answers without code, and `run_blind_head2head.py` includes an "insight" dimension.

- Do keyword lists favor one model's vocabulary?
  - Not one model by name, but they favor broad checklist vocabulary. Correct code using different variable names or APIs can be under-scored.

- Is blind scoring in `run_blind_head2head.py` actually blind?
  - The prompt sent to the judge is label-blind. It does not include model names. It is not fully bias-resistant because the judge is Claude, answer style can reveal identity, and A/B positions are not balanced.

- Are the hard reasoning questions neutral or designed for Claude to win?
  - Mixed. Most are legitimate coding/debugging/review tasks. The final reasoning/eval questions and the scoring weights tilt toward prose diagnosis. I would not call the set deliberately rigged, but it is not neutral enough for a decisive benchmark.

- Does `run_eval_execution.py` fairly handle both models' code output styles?
  - No. It requires markdown code fences, uses a case-sensitive extraction regex, concatenates blocks, and does not run task-specific assertions. It may penalize models that emit plain code or differently labeled fences and over-reward code that merely exits cleanly.

- Are scoring weights reasonable?
  - For smoke tests, sometimes. For a hard coding benchmark, no. The hard set gives only 14.3 percent average weight to `is_runnable` and 16.4 percent to citations, which is too low/high respectively.

## Recommended Benchmark Fixes

1. Make execution tests primary. Each question should define one or more functions/classes and include deterministic unit tests.
2. Give no execution credit for no-code answers on execution tasks.
3. Keep LLM judge scores separate from execution scores. Do not merge them into a single headline number.
4. Use at least one non-contestant judge, or multiple judges, and report inter-judge disagreement.
5. Counterbalance A/B order exactly, or judge every pair in both orders.
6. Remove `cites_source` from code-generation tasks unless citations are genuinely required.
7. Replace substring keyword matching with task-specific tests, AST checks, or accepted-alias rubrics.
8. Align prompt wrappers, timeout, temperature, output caps, and reasoning-mode toggles across model runners.
9. Remove model names from neutral questions unless the question is explicitly provider-specific.
10. Label current results as exploratory until the above controls are in place.

## Conclusion

Claude's eval materials are not worthless and not obviously malicious. They do contain real coding tasks. But the combination of Claude-as-judge, prose-friendly judge dimensions, keyword scoring, and weak execution validation creates a benchmark that can overstate Claude-style strengths and under-measure compact executable coding ability.

The neutral eval set saved as `evaluation/codex_neutral_hard_eval.json` is designed to address this by making every task executable with deterministic Python unit tests.
