"""Merge all marathon training data and convert to ChatML format for QLoRA."""
import ast
import json
import os
import re
from pathlib import Path
from collections import Counter

# Repo-relative (not cwd-relative) so the script works from any directory.
# JCODER_DATA is the same data-root override the index scripts use.
_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(os.environ.get("JCODER_EVAL_DIR", _ROOT / "evaluation"))
DATA_DIR = Path(os.environ.get("JCODER_DATA", _ROOT / "data"))

ERROR_PREFIXES = ("[ERROR", "[TIMEOUT")

SYSTEM_PROMPT = "You are JCoder, a Python coding assistant specialized in RAG systems, AI pipelines, and production Python development."

def clean_answer(answer):
    """Strip markdown code fences, leaving just the code."""
    answer = answer.strip()
    if answer.startswith("```python"):
        answer = answer[len("```python"):].strip()
    elif answer.startswith("```"):
        answer = answer[3:].strip()
    if answer.endswith("```"):
        answer = answer[:-3].strip()
    return answer

def unusable_reason(item) -> str:
    """Why a marathon answer must not become a training target ("" = usable).

    Length alone let through CLI error text and answers that were cut off
    mid-function (the generator used to truncate at 8000 characters); a
    model trained on those learns to emit truncated code.
    """
    answer = item.get("answer")
    if not isinstance(answer, str) or len(answer) <= 100:
        return "too short"
    if answer.lstrip().startswith(ERROR_PREFIXES):
        return "error placeholder"
    try:
        ast.parse(clean_answer(answer))
    except (SyntaxError, ValueError) as exc:
        return f"not valid Python ({type(exc).__name__}: likely truncated)"
    return ""


def load_marathon_data():
    all_data = []
    for batch_dir in sorted(EVAL_DIR.glob("results_codex_marathon*")):
        results_file = batch_dir / "marathon_results.json"
        if not results_file.exists():
            continue
        with open(results_file, "r", encoding="utf-8") as f:
            batch = json.load(f)
        reasons = Counter()
        good = []
        for x in batch:
            why = unusable_reason(x)
            if why:
                reasons[why.split(" (")[0]] += 1
            else:
                good.append(x)
        all_data.extend(good)
        rejected = ", ".join(f"{n} {why}" for why, n in reasons.most_common())
        print(f"  {batch_dir.name}: {len(good)}/{len(batch)} usable"
              + (f" (rejected: {rejected})" if rejected else ""))
    return all_data

def deduplicate(data):
    seen = set()
    unique = []
    for item in data:
        item_id = item["id"]
        if item_id not in seen:
            seen.add(item_id)
            unique.append(item)
    return unique

def to_chatml(data):
    chatml = []
    for item in data:
        answer = clean_answer(item["answer"])
        chatml.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["question"]},
                {"role": "assistant", "content": answer},
            ]
        })
    return chatml

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading marathon training data...")
    data = load_marathon_data()
    print(f"\nTotal loaded: {len(data)}")

    data = deduplicate(data)
    print(f"After dedup: {len(data)}")

    cats = Counter(x.get("category", "unknown") for x in data)
    print(f"\nCategories ({len(cats)}):")
    for cat, count in cats.most_common():
        print(f"  {cat}: {count}")

    corpus_path = DATA_DIR / "training_corpus_full.json"
    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nSaved corpus: {corpus_path} ({len(data)} examples)")

    chatml = to_chatml(data)
    chatml_path = DATA_DIR / "training_chatml.json"
    with open(chatml_path, "w", encoding="utf-8") as f:
        json.dump(chatml, f, indent=2, ensure_ascii=False)
    print(f"Saved ChatML: {chatml_path} ({len(chatml)} examples)")

    if chatml:
        avg_len = sum(len(m["messages"][2]["content"]) for m in chatml) / len(chatml)
        print(f"Average answer length: {avg_len:.0f} chars")

if __name__ == "__main__":
    main()
