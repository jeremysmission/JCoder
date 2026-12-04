"""Prepare the May 10 targeted Qwen weakness dataset for QLoRA.

Inputs:
  - evaluation/training_questions_targeted_round1.jsonl
  - evaluation/training_answers_codex_batch_*.json

Outputs:
  - data/training_targeted_round1_corpus_full.json
  - data/training_targeted_round1_chatml.json
  - data/training_targeted_round1_train_chatml.json
  - data/training_targeted_round1_eval_chatml.json
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation"
DATA_DIR = ROOT / "data"
QUESTION_PATH = EVAL_DIR / "training_questions_targeted_round1.jsonl"
ANSWER_GLOB = "training_answers_codex_batch_*.json"

SYSTEM_PROMPT = (
    "You are JCoder, a Python coding assistant specialized in RAG systems, "
    "AI pipelines, and production Python development. Preserve behavior during "
    "refactors, keep counters/statistics correct, update stale commentary, and "
    "recommend targeted tests when code changes are involved."
)


def load_questions() -> dict[int, dict]:
    questions: dict[int, dict] = {}
    with QUESTION_PATH.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            item_id = int(item["id"])
            if item_id in questions:
                raise ValueError(f"Duplicate question id {item_id} at {QUESTION_PATH}:{line_no}")
            questions[item_id] = item
    return questions


def load_answer_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("answers", "items", "data", "responses"):
            rows = data.get(key)
            if isinstance(rows, list):
                return rows
    raise ValueError(f"{path} must be a JSON array or object with answers/items/data/responses")


def normalize_answer(answer: str) -> str:
    answer = answer.strip()
    if answer.startswith("```python"):
        answer = answer[len("```python"):].strip()
    elif answer.startswith("```"):
        answer = answer[3:].strip()
    if answer.endswith("```"):
        answer = answer[:-3].strip()
    return answer


def build_corpus() -> list[dict]:
    questions = load_questions()
    batch_files = sorted(EVAL_DIR.glob(ANSWER_GLOB))
    if not batch_files:
        raise FileNotFoundError(f"No answer batches matched {EVAL_DIR / ANSWER_GLOB}")

    rows: list[dict] = []
    for batch_path in batch_files:
        batch = load_answer_rows(batch_path)
        usable = 0
        for item in batch:
            item_id = int(item["id"])
            question_meta = questions.get(item_id)
            if question_meta is None:
                raise ValueError(f"{batch_path.name} has id {item_id}, but no matching question exists")

            question = (item.get("question") or item.get("instruction") or "").strip()
            expected_question = question_meta["instruction"].strip()
            if question and question != expected_question:
                raise ValueError(f"{batch_path.name} question mismatch for id {item_id}")

            answer = normalize_answer(item.get("answer", ""))
            if len(answer) <= 100:
                raise ValueError(f"{batch_path.name} answer for id {item_id} is too short or empty")

            rows.append(
                {
                    "id": item_id,
                    "question": expected_question,
                    "answer": answer,
                    "category": item.get("category") or question_meta.get("category", "unknown"),
                    "difficulty": question_meta.get("difficulty", ""),
                    "eval_holdout": bool(question_meta.get("eval_holdout", False)),
                    "source_failure": question_meta.get("source_failure", ""),
                    "source_batch": batch_path.name,
                }
            )
            usable += 1
        print(f"{batch_path.name}: {usable}/{len(batch)} usable")

    rows.sort(key=lambda row: row["id"])
    return rows


def validate_corpus(rows: list[dict]) -> None:
    ids = [row["id"] for row in rows]
    expected_ids = set(range(1, 301))
    actual_ids = set(ids)
    missing = sorted(expected_ids - actual_ids)
    extra = sorted(actual_ids - expected_ids)
    duplicates = sorted(item_id for item_id, count in Counter(ids).items() if count > 1)
    if missing or extra or duplicates:
        raise ValueError(
            f"Coverage failed: missing={missing[:20]} extra={extra[:20]} duplicates={duplicates[:20]}"
        )

    categories = Counter(row["category"] for row in rows)
    expected_categories = {
        "testing_awareness": 89,
        "commentary_coherence": 70,
        "counter_preservation": 62,
        "behavioral_preservation": 34,
        "overcorrection": 24,
        "context_pressure": 21,
    }
    if dict(categories) != expected_categories:
        raise ValueError(f"Unexpected category counts: {dict(categories)}")

    split = Counter(bool(row["eval_holdout"]) for row in rows)
    if split[False] != 258 or split[True] != 42:
        raise ValueError(f"Unexpected train/eval split: {dict(split)}")


def to_chatml(rows: list[dict]) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["answer"]},
            ]
        }
        for row in rows
    ]


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    rows = build_corpus()
    validate_corpus(rows)

    train_rows = [row for row in rows if not row["eval_holdout"]]
    eval_rows = [row for row in rows if row["eval_holdout"]]

    corpus_path = DATA_DIR / "training_targeted_round1_corpus_full.json"
    chatml_path = DATA_DIR / "training_targeted_round1_chatml.json"
    train_path = DATA_DIR / "training_targeted_round1_train_chatml.json"
    eval_path = DATA_DIR / "training_targeted_round1_eval_chatml.json"

    write_json(corpus_path, rows)
    write_json(chatml_path, to_chatml(rows))
    write_json(train_path, to_chatml(train_rows))
    write_json(eval_path, to_chatml(eval_rows))

    categories = Counter(row["category"] for row in rows)
    answer_lengths = [len(row["answer"]) for row in rows]
    print()
    print(f"Saved corpus: {corpus_path} ({len(rows)} examples)")
    print(f"Saved ChatML: {chatml_path} ({len(rows)} examples)")
    print(f"Saved train split: {train_path} ({len(train_rows)} examples)")
    print(f"Saved eval split: {eval_path} ({len(eval_rows)} examples)")
    print(f"Answer chars: min={min(answer_lengths)} avg={sum(answer_lengths) // len(answer_lengths)} max={max(answer_lengths)}")
    print("Categories:")
    for category, count in categories.most_common():
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()
