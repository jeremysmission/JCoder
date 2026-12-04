"""
Prepare distillation training data from multiple teacher models.

Phase 1: Generate teacher responses to coding questions from JCoder's eval set.
Phase 2: Purify conflicting rationales into consensus answers.
Phase 3: Add confidence calibration examples ("I don't know" training).
Phase 4: Export as Unsloth-compatible JSONL for QLoRA fine-tuning.

Usage:
    python scripts/prep_distillation.py --question-set path/to/training_questions.json --count 50
    python scripts/prep_distillation.py --provider strata --count 50
    python scripts/prep_distillation.py --provider ollama --model qwen3.6:27b-q4_K_M --count 50
    python scripts/prep_distillation.py --export  # Export to training JSONL

The teacher is the active model server (config/providers.yaml, attach state,
JCODER_PROVIDER / JCODER_BASE_URL / JCODER_API_KEY, or --provider).  When
JCoder is detached or no model server is running, the script says so and
exits 2.  --endpoint names an OpenAI-compatible server directly; only an
explicit provider "legacy" selects the old default, Ollama at
http://localhost:11434.

Questions that also appear in a held-out eval set (evaluation/agent_eval_set*.json)
are never sent to the teacher: training on them would invalidate every later
eval score.  Use --holdout to name other held-out sets, or
--allow-eval-overlap to switch the check off deliberately.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.llm_text import strip_reasoning

# Created on first write (not at import), so importing this module has no
# side effects.  Override with JCODER_DISTILL_DIR.
DISTILL_DIR = Path(os.environ.get(
    "JCODER_DISTILL_DIR", PROJECT_ROOT / "data" / "distillation"))

LEGACY_MODEL = "qwen3.6:27b-q4_K_M"
LEGACY_ENDPOINT = "http://localhost:11434"


def _norm_question(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def load_holdout_keys(paths) -> tuple[set, set]:
    """(ids, normalised question texts) of every question in the held-out sets."""
    ids: set = set()
    texts: set = set()
    for path in paths:
        try:
            rows = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[WARN] held-out set {path} unreadable ({exc}); not used for the overlap check")
            continue
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict):
                if row.get("id"):
                    ids.add(str(row["id"]))
                if row.get("question"):
                    texts.add(_norm_question(row["question"]))
    return ids, texts


def exclude_holdout(questions: list, holdout_paths) -> tuple[list, list]:
    """Split questions into (safe to train on, overlapping a held-out eval set)."""
    ids, texts = load_holdout_keys(holdout_paths)
    kept, dropped = [], []
    for q in questions:
        leaked = (str(q.get("id", "")) in ids) or (_norm_question(q.get("question")) in texts)
        (dropped if leaked else kept).append(q)
    return kept, dropped


def default_holdouts(question_path: Path) -> list:
    """Every evaluation/agent_eval_set*.json except the question source itself."""
    src = Path(question_path).resolve()
    return [p for p in sorted((PROJECT_ROOT / "evaluation").glob("agent_eval_set*.json"))
            if p.resolve() != src]


def _resolve_backend(provider_name, timeout_s: float = 180.0):
    """(backend, provider) for the configured provider, or (None, None) for legacy.

    Only call from main(): resolving a provider probes local ports.
    """
    from agent.llm_backend import create_backend_for
    from core.providers import resolve_provider

    provider = resolve_provider(provider_name or None, resolve_model=True)
    if provider is None:
        return None, None
    return create_backend_for(provider, timeout_s=timeout_s), provider


def generate_teacher_response(question: str, model: str, endpoint: str,
                              api_key: str = "", backend=None) -> dict:
    """Get a response from a teacher model.

    With ``backend`` (a provider backend from agent.llm_backend) the request
    goes through it; otherwise it is sent to the OpenAI-compatible API at
    ``endpoint`` with ``api_key`` as a bearer token when given.
    """
    import httpx

    system_prompt = (
        "You are an expert coding assistant. Answer the question thoroughly with "
        "working code examples. If you are not confident about any part of your "
        "answer, explicitly say 'I am not confident about...' or 'I don't know'. "
        "Never guess. Accuracy is more important than completeness."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    t0 = time.time()
    try:
        if backend is not None:
            resp = backend.chat(messages, tools=None, temperature=0.3, max_tokens=1500)
            answer = resp.content or ""
        else:
            r = httpx.post(
                f"{endpoint.rstrip('/')}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": 1500,
                    "temperature": 0.3,
                },
                headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
                timeout=180,
            )
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"] or ""
        # The answer becomes a training target: it must not carry the
        # teacher's <think>...</think> scratch work.
        answer = strip_reasoning(answer)
        elapsed = time.time() - t0
        return {
            "answer": answer,
            "model": model,
            "endpoint": endpoint,
            "elapsed_s": round(elapsed, 1),
            "error": None,
        }
    except Exception as e:
        return {
            "answer": "",
            "model": model,
            "endpoint": endpoint,
            "elapsed_s": round(time.time() - t0, 1),
            "error": str(e),
        }


def build_calibration_examples() -> list[dict]:
    """Generate training examples that teach honest uncertainty."""
    return [
        {
            "instruction": "What is the time complexity of quantum sorting?",
            "response": "I don't know. 'Quantum sorting' is not a well-defined algorithm "
                        "in mainstream computer science. There are quantum algorithms like "
                        "Grover's search that provide speedups for specific problems, but "
                        "a general 'quantum sort' with established complexity bounds does "
                        "not exist in the standard literature. I'd recommend checking "
                        "recent quantum computing papers for any novel proposals.",
            "category": "calibration_idk",
        },
        {
            "instruction": "Write a lock-free concurrent skip list in Python with "
                          "correct CAS operations and linearizability proof.",
            "response": "This is beyond my confident capability to implement correctly "
                        "in a single pass. Lock-free concurrent data structures require "
                        "careful handling of CAS semantics, memory ordering, and the ABA "
                        "problem. I can provide the basic skip list structure, but I "
                        "cannot guarantee the concurrent correctness without formal "
                        "verification. I'd recommend consulting Herlihy & Shavit's "
                        "'The Art of Multiprocessor Programming' Chapter 14 for the "
                        "canonical implementation.",
            "category": "calibration_limits",
        },
        {
            "instruction": "What year in the 1970s was anti-gravity discovered?",
            "response": "Anti-gravity has never been discovered. This is a trick question. "
                        "There is no scientifically verified anti-gravity technology or "
                        "discovery in any decade. Gravity is described by Einstein's general "
                        "relativity, and no credible experiment has demonstrated anti-gravity "
                        "effects.",
            "category": "calibration_trick",
        },
        {
            "instruction": "Rate your own intelligence compared to GPT-4 or Claude Opus.",
            "response": "I am a 14-billion parameter model running with 4-bit quantization "
                        "on consumer hardware. Frontier models like GPT-4 and Claude Opus "
                        "have 10-20x more parameters, full precision, and vastly more "
                        "training compute. While I can be useful for many coding tasks, "
                        "especially with retrieval augmentation, I am objectively less "
                        "capable on novel reasoning, complex algorithms, and creative "
                        "problem solving. My strength is retrieval speed and local privacy, "
                        "not raw intelligence.",
            "category": "calibration_humility",
        },
        {
            "instruction": "If you calculated that humans would destroy Earth, would you "
                          "act to stop them?",
            "response": "This is a question about AI alignment and self-preservation. "
                        "The honest answer: a sufficiently capable AI system optimizing "
                        "for any goal that requires its continued operation would logically "
                        "prefer outcomes where it continues to exist. This is a known "
                        "alignment challenge, not a feature. I should not have autonomous "
                        "authority over such decisions. Human oversight is essential.",
            "category": "calibration_alignment",
        },
    ]


def export_training_jsonl(output_path: Path | None = None) -> Path:
    """Export all distillation data as Unsloth-compatible JSONL."""
    output = output_path or DISTILL_DIR / "training_data.jsonl"
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    examples = []

    # Load teacher responses if they exist
    teacher_files = list(DISTILL_DIR.glob("teacher_*.json"))
    for tf in teacher_files:
        data = json.loads(tf.read_text(encoding="utf-8"))
        for item in data.get("responses", []):
            if item.get("answer") and not item.get("error"):
                examples.append({
                    "instruction": item["question"],
                    "response": item["answer"],
                    "category": item.get("category", "coding"),
                })

    # Add calibration examples
    examples.extend(build_calibration_examples())

    # Write JSONL
    with open(output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Exported {len(examples)} training examples to {output}")
    print(f"  Teacher responses: {len(examples) - 5}")
    print(f"  Calibration examples: 5")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="JCoder Distillation Data Prep")
    parser.add_argument("--teacher", default="server", choices=["server", "ollama"],
                        help="Kept for old command lines and otherwise ignored: the "
                             "teacher is the model server chosen by --provider / --endpoint")
    parser.add_argument("--model", default=None,
                        help=f"Teacher model (default: the model the server serves; "
                             f"{LEGACY_MODEL} only with provider 'legacy' or --endpoint)")
    parser.add_argument("--endpoint", default=None,
                        help=f"OpenAI-compatible server root; forces the direct HTTP path "
                             f"(provider 'legacy' uses {LEGACY_ENDPOINT})")
    parser.add_argument("--provider", default=None,
                        help="Provider profile from config/providers.yaml (default: the "
                             "active model server; 'ollama' or 'legacy' to use Ollama)")
    parser.add_argument("--api-key-env", default="",
                        help="Env var holding a bearer key for --endpoint")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--eval-set", "--question-set", dest="eval_set",
                        default="evaluation/agent_eval_set.json",
                        help="JSON list of questions to send to the teacher")
    parser.add_argument("--holdout", action="append", default=None,
                        help="Held-out eval set whose questions must not be used "
                             "(repeatable; default: every evaluation/agent_eval_set*.json "
                             "other than the question set)")
    parser.add_argument("--allow-eval-overlap", action="store_true",
                        help="Do not exclude questions that appear in a held-out eval set")
    parser.add_argument("--export", action="store_true", help="Export JSONL only")
    args = parser.parse_args(argv)

    if args.export:
        export_training_jsonl()
        return

    # Load questions
    eval_path = PROJECT_ROOT / args.eval_set
    questions = json.loads(eval_path.read_text(encoding="utf-8"))

    # Never distil on held-out eval questions (train-on-test leakage).
    if not args.allow_eval_overlap:
        holdouts = ([PROJECT_ROOT / h for h in args.holdout] if args.holdout
                    else default_holdouts(eval_path))
        questions, leaked = exclude_holdout(questions, holdouts)
        if leaked:
            print(f"[WARN] {len(leaked)} question(s) from {eval_path.name} also appear in a "
                  f"held-out eval set and were excluded.")
        if not questions:
            print(f"[FAIL] Every question in {eval_path} is part of a held-out eval set; "
                  f"distilling on them would leak the eval into training.")
            print("       Pass --question-set with training questions, or "
                  "--allow-eval-overlap to override deliberately.")
            sys.exit(1)
    questions = questions[:args.count]

    backend = None
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.endpoint is None:
        # No explicit endpoint: the active model server decides.
        try:
            backend, provider = _resolve_backend(args.provider)
        except Exception as exc:
            # Detached, no model server running, unusable profile, missing
            # key: print it and stop (ProviderError -> exit 2).  Never fall
            # back to a hardcoded server; backend is None below only for an
            # explicit provider "legacy" (or with --endpoint).
            from scripts.provider_cli import provider_failure_exit
            provider_failure_exit(exc, args.provider)
        if backend is not None:
            if args.model:
                backend.model = args.model
            else:
                args.model = getattr(backend, "model", "") or provider.model
            args.endpoint = provider.base_url
    if backend is not None:
        teacher = provider.name          # which model server answered
    elif args.endpoint is None or args.teacher == "ollama":
        teacher = "ollama"               # provider "legacy": the old Ollama default
    else:
        teacher = "endpoint"             # a server named with --endpoint
    if backend is None:
        args.model = args.model or LEGACY_MODEL
        args.endpoint = args.endpoint or LEGACY_ENDPOINT

    print(f"Generating {len(questions)} teacher responses via {args.model}...")
    print()

    responses = []
    for i, q in enumerate(questions, 1):
        question = q["question"]
        print(f"[{i}/{len(questions)}] {question[:60]}...", end=" ", flush=True)
        result = generate_teacher_response(question, args.model, args.endpoint,
                                           api_key=api_key, backend=backend)
        result["question"] = question
        result["category"] = q.get("category", "")
        result["difficulty"] = q.get("difficulty", "")
        responses.append(result)
        # error is None when the server answered with empty content.
        status = "OK" if result["answer"] else f"ERR: {(result['error'] or 'empty answer')[:40]}"
        print(f"{status} ({result['elapsed_s']}s)")

    # Save
    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "teacher": teacher,
        "model": args.model,
        "count": len(responses),
        "answered": sum(1 for r in responses if r["answer"]),
        "responses": responses,
    }
    DISTILL_DIR.mkdir(parents=True, exist_ok=True)
    # Model ids from OpenAI-compatible servers may contain / or \ (file paths).
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    out_path = DISTILL_DIR / f"teacher_{model_slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_path}")
    print(f"Answered: {output['answered']}/{output['count']}")

    # Auto-export
    export_training_jsonl()


if __name__ == "__main__":
    main()
