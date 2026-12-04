# Round 2 Qwen QLoRA Stack Handoff - 2026-05-10

This note explains the current JCoder QLoRA setup in plain English for a new person taking over the work.

## Goal

Fine-tune Qwen3.6-27B into a stronger offline Python/RAG coding assistant for JCoder. This round is targeted behavior tuning, not broad knowledge training. The model is being tuned on weak areas found in JCoder coding evaluations:

- Preserve counters, statistics, timings, and public schemas during refactors.
- Update stale `WHY`, `TRADEOFF`, `RISK`, and `ALGORITHM` comments after code structure changes.
- Suggest targeted regression tests when changing code.
- Avoid overcorrecting into tiny/no-op edits when a real refactor is needed.
- Handle context pressure by asking for smaller diffs or producing bounded patches instead of hallucinating missing code.
- Be explicit when evidence is missing instead of inventing files, APIs, or facts.

Hallucination control is still mainly a JCoder runtime/RAG guardrail problem. QLoRA can teach caution and better coding habits, but factual grounding should be enforced by retrieval, citations, tool checks, package/API validation, and post-answer verification.

## Hardware Layout

The workstation has two RTX 3090 GPUs.

- GPU0 is dedicated to QLoRA training for this run.
- GPU1 is intentionally left available for HybridRAG_V2 or other work.
- The training script sets `CUDA_VISIBLE_DEVICES=0`, so the process only sees GPU0.

Current round 2 training uses about 20 GB of GPU0 VRAM. This is tight but expected for a 27B QLoRA run on a 24 GB card.

## Software Stack

Training runs from:

```powershell
C:\Users\jerem\JCoder
```

Python environment:

```powershell
C:\QLoRA_Training\.venv\Scripts\python.exe
```

Core packages observed in the active run:

- PyTorch `2.7.1+cu128`
- CUDA runtime/toolkit path around CUDA 12.8
- Unsloth `2026.5.2`
- Transformers `5.5.0`
- TRL `SFTTrainer`
- bitsandbytes for 4-bit model loading and 8-bit optimizer
- xFormers attention fallback
- Hugging Face `datasets`
- Ollama for final local serving
- GGUF export through Unsloth / llama.cpp tooling

Flash Attention 2 is not working in this Windows environment. Unsloth falls back to xFormers. That is acceptable; it affects speed more than correctness.

## Data

The May 10 targeted dataset has:

- 300 total question/answer records
- 258 training records
- 42 holdout/eval records

Input files:

```text
evaluation/training_questions_targeted_round1.jsonl
evaluation/training_answers_codex_batch_A.json
evaluation/training_answers_codex_batch_B.json
evaluation/training_answers_codex_batch_C.json
evaluation/training_answers_codex_batch_D.json
evaluation/training_answers_codex_batch_E.json
```

Prepared files:

```text
data/training_targeted_round1_corpus_full.json
data/training_targeted_round1_chatml.json
data/training_targeted_round1_train_chatml.json
data/training_targeted_round1_eval_chatml.json
```

Preparation script:

```powershell
python scripts\prepare_targeted_round1_training_data.py
```

The training file is ChatML-style conversational JSON. Each row has exactly:

```text
system -> user -> assistant
```

The system prompt identifies the model as JCoder and emphasizes behavior preservation, counter correctness, stale-comment cleanup, and targeted tests.

## Active Training Command

The current round 2 process was started with:

```powershell
C:\QLoRA_Training\.venv\Scripts\python.exe -u scripts\full_training_qlora.py `
  --training-data data\training_targeted_round1_train_chatml.json `
  --output-dir models\jcoder_qlora_round2_targeted `
  --ollama-name jcoder-qwen27b-r2 `
  --gpu 0
```

Log files:

```text
logs/qlora_round2/round2_targeted_20260510_160353.out.log
logs/qlora_round2/round2_targeted_20260510_160353.err.log
```

## Training Configuration

The training script loads:

```text
unsloth/Qwen3.6-27B
```

The model is loaded in 4-bit mode. LoRA adapters are attached to the common Qwen projection modules:

```text
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

Current settings:

- Epochs: 2
- Max sequence length: 2048
- Per-device batch size: 1
- Gradient accumulation: 8
- Effective batch size: 8
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Learning rate: 1e-4
- Optimizer: adamw_8bit
- Scheduler: cosine
- Trainable parameters: about 79.7M of 27.4B, around 0.29%

This is adapter training. The whole 27B model is not being rewritten.

## Start-To-Finish Flow

1. Weakness probes identify model behavior gaps.
2. Targeted questions are generated for those gaps.
3. Codex provides high-quality reference answers.
4. `prepare_targeted_round1_training_data.py` validates the 300 records and creates ChatML files.
5. `full_training_qlora.py` selects or pins a GPU and verifies VRAM is free enough.
6. The script sets `CUDA_VISIBLE_DEVICES` before importing Torch/Unsloth.
7. Qwen3.6-27B loads in 4-bit mode.
8. LoRA adapters are attached.
9. TRL `SFTTrainer` trains on the 258 training rows.
10. The script exports the result to GGUF `Q4_K_M`.
11. The script writes an Ollama Modelfile.
12. Ollama imports the model as `jcoder-qwen27b-r2`.
13. A smoke test calls Ollama with `/api/chat` and `think:false`.
14. Holdout evals are run on the 42 held-out questions.
15. The result is compared against the prior May 8 model and base Qwen.

## Qwen Thinking Mode

Thinking mode is an inference/eval setting, not a QLoRA training setting.

For normal JCoder use and most evals, use thinking off:

```json
"think": false
```

For deep weakness probing, thinking can be turned on deliberately.

Important Ollama/Qwen3.6 details:

- Use `/api/chat`, not `/api/generate`, when controlling thinking.
- `think:false` must be a top-level API field.
- The Modelfile must include:

```text
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
```

Do not rely on `/no_think`, `/nothink`, or `PARAMETER think false` for this custom GGUF path.

See:

```text
docs/QWEN36_THINKING_MODE_FIX.md
```

## Timeout Policy

The first round had some model misses that were really timeout artifacts. For weakness testing and training-data generation, timeouts should be long enough that failures mean model weakness, not premature cutoff.

Current local/Codex/Claude eval harness defaults were raised to 1800 seconds per question where relevant. Normal fast canaries can still use smaller explicit `--timeout` values.

## Smoke Test Policy

Future long runs should do a short canary first:

```powershell
C:\QLoRA_Training\.venv\Scripts\python.exe scripts\full_training_qlora.py `
  --training-data data\training_targeted_round1_train_chatml.json `
  --output-dir models\jcoder_qlora_smoke `
  --gpu 0 `
  --smoke-test
```

`--smoke-test` is intended to run two examples for one step and skip GGUF/Ollama export. It checks that model loading, dataset formatting, LoRA attachment, tokenization, and the first optimizer step work before committing to a long run.

For the active round 2 run, a separate smoke train was not run before launch. The live run has already passed equivalent early failure points: data loaded, tokenization succeeded, Qwen loaded in 4-bit, LoRA attached, training started, and loss is decreasing.

## Common Failure Points To Watch

- VRAM pressure: 27B QLoRA is close to the limit on a 24 GB 3090. Keep batch size at 1 and avoid running Ollama/JCoder on the training GPU.
- Chat template mismatch: if the model trains fine but behaves badly after export, verify the training and inference templates.
- Thinking mode mismatch: `/api/generate` can ignore `think:false`; use `/api/chat`.
- GGUF export failure: training can succeed even if export fails. Keep checkpoints/adapters; fallback to manual llama.cpp conversion/quantization if needed.
- Empty Ollama responses: usually thinking tokens consumed the budget or the client read only `content` while the model emitted `thinking`.
- Stale or low-quality training data: validate all rows before training. This round has validated 300 unique IDs and a clean 258/42 split.

## Current Live Health Checks

Use these commands from `C:\Users\jerem\JCoder`:

```powershell
Get-Content logs\qlora_round2\round2_targeted_20260510_160353.out.log -Tail 120
Get-Content logs\qlora_round2\round2_targeted_20260510_160353.err.log -Tail 80
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'full_training_qlora.py' } | Select-Object ProcessId,Name,CommandLine | Format-List
```

Healthy signs:

- Progress continues toward 66 steps.
- Loss reports every 5 steps.
- GPU0 stays around 20 GB VRAM.
- GPU1 stays mostly free.
- No CUDA OOM in stderr.

## Post-Training Checklist

After training completes:

1. DONE: final train loss was 1.0976 after 66 steps; peak VRAM was about 20.2 GB.
2. DONE: checkpoints/adapters exist under `models/jcoder_qlora_round2_targeted\checkpoints`.
3. DONE: GGUF export was completed via the May 8 manual conversion path after Unsloth's auto-export failed.
4. DONE: Modelfile includes `TEMPLATE`, `RENDERER qwen3.5`, and `PARSER qwen3.5`.
5. DONE: `ollama create jcoder-qwen27b-r2` succeeded.
6. DONE: short `/api/chat` smoke test with `think:false` passed with no `<think>` tags.
7. DONE: 5-case holdout canary from `data/training_targeted_round1_eval_chatml.json` passed with no errors/timeouts and no `<think>` tags.
8. DONE: broader 42-case holdout comparison against the May 8 model completed. See `evaluation\ROUND2_QWEN_BEFORE_AFTER_COMPARISON_2026-05-10.md`.
9. DONE: JCoder defaults in `config\agent.yaml`, `config\models.yaml`, and native Ollama backend fallback now point at `jcoder-qwen27b-r2`.

## Disk Cleanup Checklist

Do not delete large intermediates until the round 2 Q4_K_M model is imported into Ollama and passes smoke/canary testing.

Cleanup candidates after validation:

- DONE 2026-05-10: `models\jcoder_qlora_round2_targeted\jcoder-qwen27b-r2-f16.gguf` (~50.1 GiB): deleted after round 2 Q4 import, smoke, and 5-case holdout canary passed.
- DONE 2026-05-10: `models\jcoder_qlora_round2_targeted\gguf` (~51.8 GiB): deleted after round 2 Q4 import, smoke, and 5-case holdout canary passed.
- DONE 2026-05-10: `models\jcoder_qlora\jcoder-qwen27b-f16.gguf` (~50.1 GiB): deleted after initial validation.
- DONE 2026-05-10: `models\jcoder_qlora\gguf` (~51.8 GiB): deleted after initial validation.
- DONE 2026-05-10: obsolete May 8 Ollama model `jcoder-qwen27b` removed after round-2 comparison confirmed `jcoder-qwen27b-r2` as the current tuned default.
- DONE 2026-05-10: obsolete local May 8 artifact folder `models\jcoder_qlora` (~15.9 GiB remaining after f16/HF cleanup) deleted.
- Failed or duplicate Unsloth/llama.cpp clone data under `C:\Users\jerem\.unsloth\`, if present.
- Temporary WinGet installer payloads after confirming CMake/Build Tools/OpenSSL installs are no longer active.

Keep:

- final round 2 Q4_K_M GGUF (~16.5 GB)
- round 2 Modelfile
- round 2 checkpoints/adapters until the model proves stable
- training/evaluation JSON and logs
- comparison results for May 8 vs round 2 under `evaluation\results_targeted_holdout_compare_np2048`

If the user wants a backup instead of deletion, move large f16/intermediate artifacts to the external 5 TB USB SSD rather than keeping them on the NVMe.
