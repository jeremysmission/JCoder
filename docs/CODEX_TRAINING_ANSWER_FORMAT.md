# Codex Training Answer Format — Quick Reference

## Input Format (send to Codex as markdown)

Give Codex a markdown file with these instructions + JSON question array:
1. Return a JSON array of objects with keys: `id`, `category`, `question`, `answer`
2. Answer must be a single Python code block — production quality, all imports, edge cases
3. Do NOT wrap code in markdown fences inside the JSON — raw code string with `\n`
4. Every function/class must be self-contained and runnable
5. Target 80-200 lines per answer

## File Locations

- Batch files: `JCoder/evaluation/training_round2_batch1.md` through `batch3.md` (30 questions each)
- Marathon generator: `JCoder/scripts/generate_training_marathon.py`
- Codex results: `evaluation/results_codex_marathon_*/`

## QLoRA Training Process (proven, working on Beast)

1. Codex generates answers -> save as JSON in `evaluation/results_codex_marathon_*/`
2. Merge into ChatML: `python scripts/prepare_training_data.py` -> `data/training_data_chatml.json`
3. Run training: `C:\QLoRA_Training\.venv\Scripts\python.exe scripts/full_training_qlora.py`
4. GGUF export via llama.cpp (NOT Unsloth — broken on Windows):
   - `convert_hf_to_gguf.py` -> F16 GGUF
   - `C:\QLoRA_Training\llama-cpp\llama-quantize.exe` -> Q4_K_M GGUF
5. Ollama import: `ollama create jcoder-qwen27b -f Modelfile`
6. Modelfile MUST have `RENDERER qwen3.5` and `PARSER qwen3.5`

Full guide: `JCoder/QLORA_TRAINING_GUIDE_2026_05_08.md`
