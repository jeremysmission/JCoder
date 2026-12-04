# Retest Qwen3.6-27B (trained) against the 60 failure questions
# Loads the trained merged model directly, no Ollama needed

from __future__ import annotations
import os
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Keep an HF_HOME that is already set; otherwise use this box's shared cache
# only when it exists, and fall back to the Hugging Face default elsewhere.
if "HF_HOME" not in os.environ and os.path.isdir(os.environ.get("JCODER_HF_CACHE", r"C:\hybridrag_cache\huggingface")):
    os.environ["HF_HOME"] = os.environ.get("JCODER_HF_CACHE", r"C:\hybridrag_cache\huggingface")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import datasets, torch, triton, bitsandbytes, xformers

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.llm_text import strip_reasoning

_FENCE = re.compile(
    r"^```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
    re.DOTALL | re.MULTILINE,
)


def extract_code(response: str) -> str:
    """Code to execute from a model reply: the fenced Python blocks, else the reply.

    Reasoning (<think>...</think>) is dropped first, and a fence only counts
    at the start of a line, so a stray ``` inside prose or a string cannot
    pair up with the wrong closing fence.
    """
    text = strip_reasoning(response or "").strip()
    blocks = [body.strip() for lang, body in _FENCE.findall(text)
              if lang.lower() in ("python", "py", "")]
    return "\n\n".join(blocks) if blocks else text


def run_candidate(full_code: str, timeout_s: int = 30) -> tuple[bool, str]:
    """Run model-written code in a separate, isolated interpreter.

    The code used to be exec()'d inside this process, which holds the loaded
    model: a sys.exit(), an infinite loop or a stray os.remove() in generated
    code killed, hung or damaged the whole retest.  Now it runs with -I
    (no user site, no PYTHON* variables, cwd not on sys.path) in a throwaway
    directory, with a timeout and a minimal environment.
    """
    with tempfile.TemporaryDirectory(prefix="jcoder_retest_") as wd:
        script = Path(wd) / "candidate.py"
        script.write_text(full_code, encoding="utf-8")
        env = {k: v for k, v in os.environ.items()
               if k.upper() in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT")}
        env.update({"TEMP": wd, "TMP": wd, "TMPDIR": wd, "PYTHONIOENCODING": "utf-8"})
        try:
            p = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=wd, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout_s}s"
    if p.returncode == 0:
        return True, ""
    tail = (p.stderr or p.stdout or "").strip().splitlines()
    return False, (tail[-1] if tail else f"exit {p.returncode}")[:200]


def pick_best_gpu() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
        gpus = []
        for line in lines:
            parts = line.split(",")
            gpus.append((int(parts[0].strip()), int(parts[1].strip()), int(parts[2].strip())))
        best = min(gpus, key=lambda g: (g[1], g[2]))
        print(f"Using GPU {best[0]} ({best[1]} MiB used, {best[2]}C)")
        return best[0]
    except Exception:
        return 0

TRAINING_GPU = pick_best_gpu()
os.environ["CUDA_VISIBLE_DEVICES"] = str(TRAINING_GPU)

# Defaults are relative to the repo, not the current directory; override with
# JCODER_RETEST_MODEL / JCODER_RETEST_SET / JCODER_RETEST_REPORT.
MERGED_MODEL = Path(os.environ.get("JCODER_RETEST_MODEL", _ROOT / "models" / "jcoder_qlora" / "gguf"))
FAILURE_SET = Path(os.environ.get("JCODER_RETEST_SET", _ROOT / "evaluation" / "qwen_failure_retest.json"))
REPORT_PATH = Path(os.environ.get("JCODER_RETEST_REPORT", _ROOT / "evaluation" / "trained_model_retest.json"))

def main():
    with open(FAILURE_SET, "r", encoding="utf-8") as f:
        failures = json.load(f)
    print(f"Loaded {len(failures)} failure questions")

    print("Loading trained model...", flush=True)
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(MERGED_MODEL),
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")
    FastLanguageModel.for_inference(model)
    print("Model loaded.", flush=True)

    results = []
    passed = 0
    failed = 0

    for i, q in enumerate(failures):
        qid = q["id"]
        category = q.get("category", "unknown")
        question = q["question"]

        messages = [
            {"role": "system", "content": "You are JCoder, a Python coding assistant specialized in RAG systems. Return only the code block, no explanation."},
            {"role": "user", "content": question},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.0,
                do_sample=False,
                use_cache=True,
            )

        response = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Run execution test if available
        exec_test = q.get("execution_tests", {})
        test_passed = False
        error_msg = ""

        if exec_test.get("test_code"):
            full_code = extract_code(response) + "\n\n" + exec_test["test_code"]
            test_passed, error_msg = run_candidate(
                full_code, timeout_s=int(exec_test.get("timeout_s") or 30))
            if test_passed:
                passed += 1
            else:
                failed += 1
        else:
            # Keyword scoring fallback
            keywords = q.get("expected_keywords", [])
            visible = strip_reasoning(response).lower()
            hits = sum(1 for kw in keywords if kw.lower() in visible)
            score = hits / len(keywords) if keywords else 0
            test_passed = score >= 0.7
            if test_passed:
                passed += 1
            else:
                failed += 1
            error_msg = f"keyword score: {score:.0%}"

        status = "PASS" if test_passed else "FAIL"
        print(f"  [{i+1:2d}/{len(failures)}] {status} {qid} ({category}) {error_msg}", flush=True)

        results.append({
            "id": qid,
            "category": category,
            "passed": test_passed,
            "error": error_msg,
            "response_length": len(response),
        })

    print(f"\n{'='*60}")
    print(f"RESULTS: {passed}/{len(failures)} passed ({100*passed/len(failures):.1f}%)")
    print(f"Failed: {failed}")
    print(f"{'='*60}")

    # Category breakdown
    from collections import Counter
    cat_pass = Counter()
    cat_total = Counter()
    for r in results:
        cat_total[r["category"]] += 1
        if r["passed"]:
            cat_pass[r["category"]] += 1

    print("\nBy category:")
    for cat in sorted(cat_total, key=lambda c: cat_pass[c]/cat_total[c]):
        p = cat_pass[cat]
        t = cat_total[cat]
        print(f"  {cat}: {p}/{t} ({100*p/t:.0f}%)")

    report_path = REPORT_PATH
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"passed": passed, "total": len(failures), "results": results}, f, indent=2)
    print(f"\nReport saved: {report_path}")

if __name__ == "__main__":
    main()
