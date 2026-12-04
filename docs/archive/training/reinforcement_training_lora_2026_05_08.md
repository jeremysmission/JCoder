# JCoder QLoRA Reinforcement Training — Step-by-Step Manual
**Date:** 2026-05-08
**Author:** Jeremy Randall / CoPilot+
**Hardware:** Beast — Dual RTX 3090 (24GB each), 128GB RAM, NVMe C: drive

---

## WHAT THIS DOES

Fine-tunes Qwen3.6-27B using QLoRA (4-bit quantized LoRA) on 100-150 expert
coding Q&A pairs to create a domain-specialized "JCoder" model. The trained
model gets exported to GGUF and imported into Ollama for local inference.

---

## PREREQUISITES

- [x] Ollama installed and working
- [x] CUDA 12.8 driver installed (nvidia-smi works)
- [x] Python 3.12 installed
- [x] QLoRA venv created at `C:\QLoRA_Training\.venv`
- [x] Unsloth 2026.5.2 + torch 2.7.1+cu128 + bitsandbytes + TRL installed
- [x] HuggingFace cache at `C:\hybridrag_cache\huggingface`
- [ ] Qwen3.6-27B weights downloaded from HuggingFace (~15GB for 4-bit)

---

## STEP 0: KILL OLLAMA (Free GPU VRAM)

Ollama splits the loaded model across both GPUs (~13GB each). Must be stopped
to free VRAM for training. Your HybridRAG V2 imports are CPU/IO only — not affected.

```powershell
taskkill /IM "ollama.exe" /F
```

Verify GPUs are free:
```powershell
nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv,noheader
```
Expected: both GPUs under 1000 MiB.

---

## STEP 1: SET ENVIRONMENT VARIABLES

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:HF_HOME = "C:\hybridrag_cache\huggingface"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
```

---

## STEP 2: DOWNLOAD THE MODEL (First Time Only, ~15GB)

This downloads `unsloth/Qwen3.6-27B` in 4-bit quantization. Takes 5-15 min
depending on internet speed. Only needed once — cached after first download.

```powershell
C:\QLoRA_Training\.venv\Scripts\python.exe -c "
import truststore; truststore.inject_into_ssl()
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='unsloth/Qwen3.6-27B',
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)
print('Model loaded successfully')
print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
"
```

If SSL errors occur, run this first:
```powershell
C:\QLoRA_Training\.venv\Scripts\pip.exe install truststore pip-system-certs
```

**Expected output:** Model downloads, prints parameter count, no errors.
**Expected VRAM:** ~14-16GB on the selected GPU after load.

---

## STEP 3: VERIFY TRAINING STACK (Quick Sanity Check)

```powershell
C:\QLoRA_Training\.venv\Scripts\python.exe -c "
import truststore; truststore.inject_into_ssl()
import torch
print(f'torch {torch.__version__}, CUDA {torch.version.cuda}, GPUs={torch.cuda.device_count()}')
from unsloth import FastLanguageModel
print(f'Unsloth loaded')
import bitsandbytes; print(f'bnb {bitsandbytes.__version__}')
import trl; print(f'TRL {trl.__version__}')
print('ALL DEPS OK')
"
```

**Expected:** All imports succeed, "ALL DEPS OK" printed.

---

## STEP 4: SMOKE TEST — 5 Examples, 10 Steps (~20 min)

This proves the entire pipeline works before committing to a full training run.

```powershell
cd C:\Users\jerem\JCoder
C:\QLoRA_Training\.venv\Scripts\python.exe scripts\smoke_test_qlora.py
```

**What it does:**
1. Picks the GPU with lowest VRAM / coolest temp
2. Loads Qwen3.6-27B in 4-bit (~14GB VRAM)
3. Configures LoRA (rank 8, minimal)
4. Trains 10 steps on 5 hardcoded examples
5. Exports to GGUF Q4_K_M
6. Imports into Ollama as `jcoder-smoke-test`
7. Runs a canary prompt comparing base vs fine-tuned

**Expected output:**
- Training loss: should decrease over 10 steps
- Peak VRAM: ~20-23 GB
- GGUF file: ~15-16 GB
- Ollama import: OK
- Canary test: both models produce output, outputs differ

**If it fails at model load:** The model hasn't downloaded yet. Go back to Step 2.
**If it OOMs:** Increase to the other GPU or check that Ollama is fully stopped.

---

## STEP 5: MERGE TRAINING DATA (100 Marathon + 50 New)

```powershell
cd C:\Users\jerem\JCoder
$env:PYTHONUTF8 = "1"
C:\QLoRA_Training\.venv\Scripts\python.exe -c "
import json
from pathlib import Path

all_answers = []
for d in ['results_codex_marathon_A', 'results_codex_marathon_B',
          'results_codex_marathon_C', 'results_codex_marathon_D']:
    p = Path(f'evaluation/{d}/marathon_results.json')
    if p.exists():
        all_answers.extend(json.loads(p.read_text(encoding='utf-8')))

# Add the 50 new training answers (batches 1-5) if they exist
for batch_file in sorted(Path('evaluation').glob('training_batch_*.json')):
    all_answers.extend(json.loads(batch_file.read_text(encoding='utf-8')))

all_answers.sort(key=lambda x: x.get('id', ''))

# Remove timeouts
clean = [a for a in all_answers if a.get('answer', '') != '[TIMEOUT]']

Path('data').mkdir(exist_ok=True)
Path('data/training_corpus_full.json').write_text(
    json.dumps(clean, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'Merged: {len(clean)} training answers -> data/training_corpus_full.json')
print(f'Removed {len(all_answers) - len(clean)} timeouts')
"
```

---

## STEP 6: CONVERT TO CHATML FORMAT

Qwen3.6 requires ChatML format with `<|im_start|>`/`<|im_end|>` tokens.

```powershell
C:\QLoRA_Training\.venv\Scripts\python.exe -c "
import json
from pathlib import Path

raw = json.loads(Path('data/training_corpus_full.json').read_text(encoding='utf-8'))
chatml = []
for item in raw:
    chatml.append({
        'messages': [
            {'role': 'system', 'content': 'You are JCoder, a Python coding assistant specialized in RAG systems.'},
            {'role': 'user', 'content': item['question']},
            {'role': 'assistant', 'content': item['answer']},
        ]
    })

Path('data/training_chatml.json').write_text(
    json.dumps(chatml, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'Converted {len(chatml)} examples to ChatML -> data/training_chatml.json')
"
```

---

## STEP 7: FULL TRAINING RUN (~6-8 hours overnight)

**Before running:** Verify Ollama is stopped and GPU has <1GB VRAM used.

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:HF_HOME = "C:\hybridrag_cache\huggingface"
cd C:\Users\jerem\JCoder

C:\QLoRA_Training\.venv\Scripts\python.exe -u -c "
import os, json, time, truststore
truststore.inject_into_ssl()

from pathlib import Path
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments

# Load model
print('Loading Qwen3.6-27B in 4-bit...')
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='unsloth/Qwen3.6-27B',
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

# Configure LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    bias='none',
    use_gradient_checkpointing='unsloth',
)

# Load training data
data = json.loads(Path('data/training_chatml.json').read_text(encoding='utf-8'))
print(f'Training on {len(data)} examples')

# Train
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=data,
    args=TrainingArguments(
        output_dir='models/jcoder_qlora/checkpoints',
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=1e-4,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        logging_steps=5,
        optim='adamw_8bit',
        seed=42,
        report_to='none',
        save_strategy='epoch',
        warmup_ratio=0.05,
        weight_decay=0.01,
        lr_scheduler_type='cosine',
    ),
)

t0 = time.time()
stats = trainer.train()
elapsed = time.time() - t0
print(f'Training complete in {elapsed/3600:.1f} hours')
print(f'Final loss: {stats.training_loss:.4f}')

# Export to GGUF
print('Exporting to GGUF Q4_K_M...')
model.save_pretrained_gguf(
    'models/jcoder_qlora/gguf',
    tokenizer,
    quantization_method='q4_k_m',
)
print('GGUF export complete')
"
```

---

## STEP 8: IMPORT INTO OLLAMA

After training completes and GGUF is exported:

```powershell
# Find the GGUF file
$gguf = Get-ChildItem "C:\Users\jerem\JCoder\models\jcoder_qlora\gguf\*.gguf" | Select-Object -First 1

# Create Modelfile
@"
FROM $($gguf.FullName)
PARAMETER num_ctx 8192
PARAMETER temperature 0
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
SYSTEM "You are JCoder, a Python coding assistant specialized in RAG systems."
"@ | Set-Content "C:\Users\jerem\JCoder\models\jcoder_qlora\Modelfile" -Encoding utf8

# Import into Ollama
ollama create jcoder-qwen27b -f "C:\Users\jerem\JCoder\models\jcoder_qlora\Modelfile"
```

---

## STEP 9: TEST THE TRAINED MODEL

### Canary test (quick):
```powershell
ollama run jcoder-qwen27b "Write a Python function to deduplicate text chunks using content hashing."
ollama run qwen3.6:27b-q4_K_M "Write a Python function to deduplicate text chunks using content hashing."
```
Compare outputs — trained model should show domain knowledge.

### Retest the 60 Qwen failures:
```powershell
cd C:\Users\jerem\JCoder
.venv\Scripts\python.exe scripts\run_eval_local.py --model jcoder-qwen27b --eval-set evaluation\qwen_failure_retest.json --output-dir evaluation\results_jcoder_post_training --temperature 0
```

### Compare before/after:
```powershell
.venv\Scripts\python.exe scripts\eval_compare.py --baseline evaluation\results_qwen_retest_baseline\eval_results.json --candidate evaluation\results_jcoder_post_training\eval_results.json
```

---

## STEP 10: RESTART OLLAMA

After all testing is done:
```powershell
ollama serve
```

Or just restart the Ollama app. It will reload all models.

---

## HYPERPARAMETERS REFERENCE

| Param | Smoke Test | Full Training |
|:---|:---|:---|
| LoRA rank | 8 | 16 |
| LoRA alpha | 16 | 32 |
| Dropout | 0.05 | 0.05 |
| Learning rate | 2e-4 | 1e-4 |
| Batch size | 1 | 1 |
| Grad accumulation | 1 | 8 |
| Epochs/steps | 10 steps | 2 epochs |
| Max seq length | 2048 | 2048 |
| Optimizer | adamw_8bit | adamw_8bit |
| Grad checkpointing | Yes | Yes |

---

## TROUBLESHOOTING

| Problem | Fix |
|:---|:---|
| SSL errors downloading model | `pip install truststore pip-system-certs` in QLoRA venv |
| OOM during training | Verify Ollama is stopped. Check nvidia-smi. |
| CUDA not available | Reinstall: `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps` |
| Unsloth import error | Set `$env:PYTHONUTF8 = "1"` before running |
| GGUF export fails | Check disk space (needs ~16GB free) |
| Ollama create fails | Verify GGUF file exists and path in Modelfile is absolute |
| Exit code 5 silent crash | Model not downloaded. Run Step 2 first. |

---

## KEY FILE LOCATIONS

| File | Purpose |
|:---|:---|
| `C:\QLoRA_Training\.venv\` | Training-only Python venv |
| `C:\hybridrag_cache\huggingface\` | HuggingFace model cache |
| `data\training_corpus_full.json` | Merged training data (all batches) |
| `data\training_chatml.json` | ChatML-formatted training data |
| `models\jcoder_qlora\checkpoints\` | Training checkpoints |
| `models\jcoder_qlora\gguf\` | Exported GGUF model |
| `models\smoke_test\` | Smoke test artifacts |
| `evaluation\qwen_failure_retest.json` | 60 Qwen failures (post-training exam) |
| `scripts\smoke_test_qlora.py` | Automated smoke test script |

---

## ESTIMATED TIMELINE

| Step | Time |
|:---|:---|
| Kill Ollama + set env vars | 1 min |
| Download model (first time) | 5-15 min |
| Smoke test (5 examples, 10 steps) | ~20 min |
| Merge + convert training data | 1 min |
| Full training (100-150 examples, 2 epochs) | 6-8 hours |
| GGUF export | ~5 min |
| Ollama import + test | 5 min |
| **Total (first run including download)** | **~7-9 hours** |
| **Total (subsequent, model cached)** | **~6-8 hours** |
