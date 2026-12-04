r"""Training marathon batch 2: questions 51-100.

Usage (Codex):
    python scripts\generate_training_marathon_batch2.py --model codex --output-dir evaluation\results_codex_marathon_b2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SYSTEM_PROMPT = (
    "You are an expert Python/AI/RAG engineer. Return a single Python code block "
    "with the requested implementation. Include all necessary imports. "
    "Handle edge cases. Write production-quality code."
)

MARATHON_QUESTIONS = [
    # === BLOCK 12: Advanced RAG architecture ===
    {"id": "train_051", "category": "rag_advanced", "question": "Write a HybridRetriever class that runs vector search and BM25 keyword search in parallel using concurrent.futures, then fuses results with RRF. __init__(vector_index, bm25_index), search(query, top_k=10). Return ranked results within timeout_ms."},
    {"id": "train_052", "category": "rag_advanced", "question": "Write a QueryExpander class that takes a query and generates 3 reformulations: synonym expansion, hypernym generalization, and hypothetical document (HyDE-style). Use only string manipulation and a provided synonym_dict, no LLM calls. Return list of expanded queries."},
    {"id": "train_053", "category": "rag_advanced", "question": "Write a ContextWindowPacker that takes a list of retrieved chunks and packs them into a context window of max_tokens. Prioritize by relevance score. If a chunk doesn't fit, try the next. Track which chunks were included. Return (packed_text, included_chunk_ids, tokens_used)."},
    {"id": "train_054", "category": "rag_advanced", "question": "Write a SourceTracker class for RAG citations. As chunks flow through the pipeline, track: source_file, chunk_id, retrieval_score, rerank_score. When generating the final answer, attach inline citations [1][2] and a references section. Return (answer_with_citations, references_list)."},
    {"id": "train_055", "category": "rag_advanced", "question": "Write evaluate_faithfulness(answer, source_chunks) that checks if claims in the answer are supported by the source chunks. Tokenize answer into sentences, check each against chunks using token overlap ratio. Return (score_0_to_1, unsupported_sentences). No LLM — pure text matching."},

    # === BLOCK 13: Graph and knowledge structures ===
    {"id": "train_056", "category": "graph", "question": "Write a KnowledgeGraph class with add_entity(name, type, properties), add_relation(source, target, relation_type), query_neighbors(entity, max_hops=2), and find_path(source, target). Store as adjacency dict. Return paths as lists of (entity, relation, entity) tuples."},
    {"id": "train_057", "category": "graph", "question": "Write a DependencyResolver that takes a dict of {package: [dependencies]} and returns an install order (topological sort). Detect circular dependencies and raise ValueError with the cycle path. Handle packages with no dependencies."},
    {"id": "train_058", "category": "graph", "question": "Write extract_entity_relations(text) that uses regex patterns to find entity-relation-entity triples in semi-structured text. Patterns: 'X is a Y', 'X contains Y', 'X failed at Y', 'X replaced Y', 'X located at Y'. Return list of (subject, predicate, object) tuples."},
    {"id": "train_059", "category": "graph", "question": "Write a CodeDependencyGraph class that parses Python import statements from a directory of .py files and builds a dependency graph. Methods: build(directory), get_import_tree(module), find_circular(), topological_order(). Use ast.parse for import extraction."},

    # === BLOCK 14: Reinforcement learning and training ===
    {"id": "train_060", "category": "rl_training", "question": "Write a DPOTrainer class that implements Direct Preference Optimization loss computation. __init__(model, ref_model, beta=0.1). compute_loss(chosen_logprobs, rejected_logprobs, ref_chosen_logprobs, ref_rejected_logprobs) returning scalar loss. Assume torch imported."},
    {"id": "train_061", "category": "rl_training", "question": "Write a RewardModel class that scores text quality. Simple 2-layer MLP that takes a fixed-size embedding vector and outputs a scalar reward. Include train_step(better_embedding, worse_embedding) using Bradley-Terry pairwise loss. Assume torch imported."},
    {"id": "train_062", "category": "rl_training", "question": "Write a PPOBuffer class for Proximal Policy Optimization. Store: states, actions, rewards, log_probs, values, advantages. Methods: add(state, action, reward, log_prob, value), compute_advantages(gamma=0.99, lam=0.95) using GAE, sample_batch(batch_size). Assume torch imported."},
    {"id": "train_063", "category": "rl_training", "question": "Write compute_grpo_loss(policy_logprobs, ref_logprobs, rewards, group_size=4, beta=0.1) implementing Group Relative Policy Optimization. For each group, normalize rewards to advantages, compute clipped ratio, apply KL penalty. Return scalar loss. Assume torch imported."},
    {"id": "train_064", "category": "rl_training", "question": "Write a CurriculumScheduler that manages training difficulty. __init__(difficulty_levels, score_threshold=0.7). update(score) advances to next level when score exceeds threshold. current_level() returns current difficulty. Support: regression (drop back if score drops below 0.4), and plateau detection."},

    # === BLOCK 15: Model serving and inference ===
    {"id": "train_065", "category": "serving", "question": "Write a ModelCascade class with add_model(name, model_fn, confidence_threshold). route(input) tries models in order — if confidence >= threshold, return result. Otherwise escalate to next model. Log routing decisions. Return (result, model_used, confidence)."},
    {"id": "train_066", "category": "serving", "question": "Write a TokenBudgetBatcher that groups text inputs into batches respecting a max_tokens budget. Estimate tokens as len(text)//4. If a single text exceeds budget, it gets its own batch. Return list of batches (lists of texts). Minimize number of batches while respecting budget."},
    {"id": "train_067", "category": "serving", "question": "Write an OOMBackoff wrapper: def embed_with_backoff(texts, embed_fn, initial_batch=512). Try embedding in batch. On RuntimeError containing 'out of memory', halve batch size, clear CUDA cache, retry. Minimum batch size 1. Collect all results. Assume torch imported."},
    {"id": "train_068", "category": "serving", "question": "Write a ResponseStreamer class for streaming LLM output. Implements async iterator that yields tokens as they arrive. Buffer partial JSON for structured output. Support: cancel(), elapsed_time(), token_count(), and tokens_per_second(). Use asyncio.Queue internally."},

    # === BLOCK 16: Security and compliance ===
    {"id": "train_069", "category": "security", "question": "Write sanitize_for_llm(text) that removes potential prompt injection patterns from user text before sending to an LLM. Detect: system prompt overrides, role switching attempts, ignore-previous-instruction patterns, base64 encoded payloads, and markdown/HTML injection. Return (clean_text, threats_found)."},
    {"id": "train_070", "category": "security", "question": "Write a PIIScanner class with scan(text) that detects: SSNs, email addresses, phone numbers (US formats), credit card numbers (Luhn validation), IP addresses, and dates of birth patterns. Return list of (pii_type, value, start_pos, end_pos) tuples. Use compiled regex for performance."},
    {"id": "train_071", "category": "security", "question": "Write validate_file_upload(file_path, allowed_extensions, max_size_mb=100) that checks: extension whitelist, actual file magic bytes vs claimed extension, file size, and path traversal attempts (no ../ or absolute paths). Return (is_valid, rejection_reasons). Use only stdlib."},
    {"id": "train_072", "category": "security", "question": "Write an AuditLogger class that logs all RAG queries with: timestamp, user_id, query_text, retrieved_doc_ids, response_text, classification_level. Write to append-only JSONL. Support: rotation (new file daily), tamper detection (SHA-256 chain), and query(user_id, date_range) for audit."},

    # === BLOCK 17: Performance optimization ===
    {"id": "train_073", "category": "performance", "question": "Write a ConnectionPool class for SQLite. Manage N connections with thread affinity. Methods: acquire() -> connection, release(conn), with support for context manager usage. Handle: pool exhaustion (block with timeout), dead connections, and proper shutdown."},
    {"id": "train_074", "category": "performance", "question": "Write a LRUDiskCache class that caches large objects to disk with memory LRU index. __init__(cache_dir, max_size_gb=10). get(key), put(key, data), evict oldest when size exceeded. Use pickle for serialization. Track access times for LRU ordering. Thread-safe."},
    {"id": "train_075", "category": "performance", "question": "Write profile_gpu_memory(func, *args) that wraps a function call and tracks GPU memory usage over time using nvidia-smi subprocess calls at 100ms intervals in a background thread. Return (func_result, memory_timeline) where timeline is list of (timestamp_ms, gpu_memory_mb)."},
    {"id": "train_076", "category": "performance", "question": "Write an InvertedIndex class with add_document(doc_id, text), search(query, top_k=10), and remove_document(doc_id). Use TF-IDF scoring. Support incremental updates without full rebuild. Tokenize with regex word boundaries, lowercase, remove stopwords from a provided set."},

    # === BLOCK 18: CLI and tooling ===
    {"id": "train_077", "category": "tooling", "question": "Write a CLI argument parser using only argparse that supports subcommands: 'ingest' (with --source, --output, --format choices), 'query' (with --text, --top-k, --format choices), 'eval' (with --eval-set, --model, --output-dir). Include help text and validation."},
    {"id": "train_078", "category": "tooling", "question": "Write a ProgressTracker class for long-running pipelines. Supports: start(total), update(n=1), set_status(msg), eta() returning estimated time remaining, rate() returning items/sec, and render() returning a formatted progress string like '[=====>    ] 45% | 123/456 | 12.3/s | ETA: 2m 15s'."},
    {"id": "train_079", "category": "tooling", "question": "Write a ConfigValidator class that validates YAML configs against a schema. Schema defines: required fields, types (str/int/float/bool/list/dict), ranges (min/max for numbers), allowed values (enum), and nested schemas. Return list of (field_path, error_message) tuples for violations."},
    {"id": "train_080", "category": "tooling", "question": "Write a DiffReporter that compares two eval result JSON files and generates a markdown report. Show: overall delta, per-category deltas, biggest improvements (top 10), biggest regressions (top 10), and new/removed questions. Highlight changes > 0.1 as significant."},

    # === BLOCK 19: Advanced chunking and parsing ===
    {"id": "train_081", "category": "chunking", "question": "Write a SemanticChunker that splits text at topic boundaries rather than fixed sizes. Use sentence-level TF-IDF vectors and detect breakpoints where cosine similarity between adjacent windows drops below a threshold. Return chunks with estimated topic labels (top 3 TF-IDF terms)."},
    {"id": "train_082", "category": "chunking", "question": "Write a TableAwareChunker that detects tables in text and keeps them intact. Non-table text uses standard overlapping chunking. Tables get their own chunks with header row prepended. Support: CSV-style tables, markdown tables, and fixed-width tables. Return list of (chunk_text, chunk_type) tuples."},
    {"id": "train_083", "category": "chunking", "question": "Write a HierarchicalChunker that creates chunks at multiple granularities: document, section, paragraph, sentence. Store parent-child relationships. Return a tree structure where each node has: text, level, children, and char_range. Support reconstruction of any level from leaves."},
    {"id": "train_084", "category": "parsing", "question": "Write extract_tables_from_text(text) that detects and parses tabular data from unstructured text. Handle: pipe-delimited, comma-separated, tab-separated, and fixed-width column formats. Return list of tables, each as list of dicts (header row becomes keys). Handle merged cells and empty cells."},
    {"id": "train_085", "category": "parsing", "question": "Write a MarkdownParser class that parses markdown into a structured AST. Support: headings (1-6), bold, italic, code blocks (with language), links, lists (ordered and unordered), and blockquotes. Return list of Node objects with type, content, children, and metadata fields."},

    # === BLOCK 20: Evaluation and metrics ===
    {"id": "train_086", "category": "evaluation", "question": "Write a RAGASEvaluator class implementing 4 RAGAS metrics from scratch: faithfulness (answer supported by context), answer_relevancy (answer addresses question), context_precision (relevant chunks ranked higher), context_recall (all needed info retrieved). Use TF-IDF for similarity. Return dict of scores."},
    {"id": "train_087", "category": "evaluation", "question": "Write compute_mrr(queries, retrieved, relevant) implementing Mean Reciprocal Rank. Also compute MAP (Mean Average Precision) and NDCG@k. queries is list of query IDs, retrieved and relevant are dicts mapping query_id to ranked doc_id lists. Return dict of all three metrics."},
    {"id": "train_088", "category": "evaluation", "question": "Write a BlindEvaluator class that compares two models fairly. anonymize(model_a_answer, model_b_answer) randomly assigns to Response A/B. score(question, response_a, response_b, judge_fn) calls judge with anonymous responses. reveal() maps scores back to models. Track per-question assignments for reproducibility."},
    {"id": "train_089", "category": "evaluation", "question": "Write generate_eval_set(code_repo_path, num_questions=50) that auto-generates coding eval questions from a Python repo. Parse functions with ast, extract signature + docstring as question. The actual function body becomes the expected answer. Filter for non-trivial functions (>5 lines). Return list of question dicts."},
    {"id": "train_090", "category": "evaluation", "question": "Write a RegressionDetector that compares two eval runs and flags statistically significant regressions. Use bootstrapped confidence intervals (1000 resamples) on per-question score deltas. Flag categories where the lower CI bound of the delta is below -0.05. Return (significant_regressions, all_deltas)."},

    # === BLOCK 21: Self-learning pipeline ===
    {"id": "train_091", "category": "self_learning", "question": "Write an ActiveLearner class that selects the most valuable examples for training. Methods: score_uncertainty(model_output) using entropy of token probabilities, select_batch(candidates, batch_size) picking highest uncertainty, and update(selected, labels). Track selection history."},
    {"id": "train_092", "category": "self_learning", "question": "Write a WeakTopicDistiller that identifies weak topics from eval results and generates study material. analyze(eval_results) groups failures by category, distill(weak_topics, teacher_fn) generates expert explanations for each failure, package(explanations) formats as training JSONL. Return stats."},
    {"id": "train_093", "category": "self_learning", "question": "Write an ExperienceReplayBuffer for continual learning. Store (input, output, reward, timestamp) tuples. Support: prioritized sampling (higher reward = higher probability), capacity management (evict oldest low-reward items), and decay (reduce priority of old experiences). Thread-safe."},
    {"id": "train_094", "category": "self_learning", "question": "Write a LearningCycleOrchestrator that runs: 1) eval on current model, 2) identify weak topics, 3) generate teacher data for weaknesses, 4) format as training JSONL, 5) log improvement. Each phase returns a report. The full cycle takes an eval_fn, teacher_fn, and output_dir."},
    {"id": "train_095", "category": "self_learning", "question": "Write a PromptEvolver that improves system prompts through evolutionary search. Maintain a population of prompt variants. Mutate (swap words, add/remove instructions), crossover (combine sections from two prompts), and select (keep top-k by eval score). Support: elitism, diversity preservation."},

    # === BLOCK 22: Agent architecture ===
    {"id": "train_096", "category": "agent", "question": "Write a ToolRegistry class for an AI agent. register(name, fn, description, parameters_schema). call(name, **kwargs) with parameter validation against schema. list_tools() returns tool descriptions for LLM function calling. Support: required/optional params, type checking, and error wrapping."},
    {"id": "train_097", "category": "agent", "question": "Write a GoalDecomposer that breaks high-level goals into subtasks. decompose(goal, context) returns a DAG of subtasks with dependencies. Each subtask has: description, tool_hint, estimated_complexity, and depends_on. Support: parallel subtasks (no mutual dependencies) and sequential chains."},
    {"id": "train_098", "category": "agent", "question": "Write a ConversationMemory class with add(role, content), search(query, top_k=5) using TF-IDF similarity, summarize(max_tokens) that compresses old messages, and get_context(max_tokens) that returns recent messages plus relevant older ones. Track token counts."},
    {"id": "train_099", "category": "agent", "question": "Write a SafeCodeExecutor that runs Python code in a restricted environment. Timeout after max_seconds. Block: file writes outside temp dir, network access (mock socket), dangerous imports (os.system, subprocess, eval). Capture stdout/stderr. Return (output, error, timed_out)."},
    {"id": "train_100", "category": "agent", "question": "Write a MultiAgentDispatcher that routes tasks to specialized agents. register_agent(name, capabilities, model_fn). dispatch(task) matches task to best agent by capability overlap. Support: parallel dispatch to multiple agents, result aggregation, and fallback chains if primary agent fails."},
]


ERROR_PREFIXES = ("[ERROR", "[TIMEOUT")


def is_error_answer(answer) -> bool:
    """True for a placeholder written when the CLI call failed or timed out."""
    return not isinstance(answer, str) or not answer.strip() or answer.startswith(ERROR_PREFIXES)


def load_completed(results_path) -> dict:
    """Finished answers by id; failed ones are left out so a re-run retries them."""
    if not results_path.exists():
        return {}
    with open(results_path, "r", encoding="utf-8") as f:
        return {r["id"]: r for r in json.load(f) if not is_error_answer(r.get("answer"))}


def _query_codex(prompt, timeout_s=1800):
    import shutil
    codex_cmd = shutil.which("codex.cmd") or shutil.which("codex.exe") or shutil.which("codex")
    if not codex_cmd:
        return "[ERROR: codex CLI not found]", 0.0
    full = f"{SYSTEM_PROMPT}\n\nTask: {prompt}\n\nReturn a single Python code block with the complete implementation."
    t0 = time.time()
    try:
        p = subprocess.run(
            [codex_cmd, "exec", "-"],
            input=full, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout_s,
        )
        # Full output: this text becomes a training target, and cutting it at
        # 8000 characters produced targets that end in the middle of a function.
        return (p.stdout if p.stdout else f"[ERROR: {p.stderr[:200]}]"), time.time() - t0
    except subprocess.TimeoutExpired:
        return "[TIMEOUT]", time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="codex", choices=["codex", "claude"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--start", type=int, default=0, help="Zero-based question offset to start from")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args(argv)
    if args.start < 0:
        ap.error("--start must be >= 0")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "marathon_results.json"

    completed = load_completed(results_path)

    questions = MARATHON_QUESTIONS[args.start:]
    if args.max > 0:
        questions = questions[:args.max]
    todo = [q for q in questions if q["id"] not in completed]

    print(f"[START] Marathon B2: {args.model} | {len(todo)} questions ({len(completed)} done)")

    if args.model != "codex":
        # query_fn used to be None here, so --model claude died with
        # "'NoneType' object is not callable" on the first question.
        ap.error("batch 2 only implements --model codex "
                 "(use scripts/generate_training_marathon.py for --model claude)")
    query_fn = _query_codex

    for i, q in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {q['id']} ({q['category']}): ", end="", flush=True)
        answer, elapsed = query_fn(q["question"], args.timeout)
        print(f"{len(answer)} chars, {elapsed:.0f}s")

        completed[q["id"]] = {
            "id": q["id"], "category": q["category"],
            "question": q["question"], "answer": answer,
            "elapsed_s": round(elapsed, 1), "model": args.model,
        }

        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2, ensure_ascii=False)
        tmp.replace(results_path)

    print(f"\nMARATHON B2 COMPLETE: {len(completed)} answers")
    print(f"Results: {results_path}")


if __name__ == "__main__":
    main()
