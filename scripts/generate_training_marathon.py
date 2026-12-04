r"""Generate and run a 100-question training data marathon.

Reads all Qwen failures from tonight's evals, generates correct answers
via the model being tested, and saves as distillation training pairs.
Also includes 50 NEW hard questions covering JCoder's target skill areas.

Usage (Codex):
    python scripts\generate_training_marathon.py --output-dir evaluation\results_codex_marathon

Usage (Claude):
    python scripts\generate_training_marathon.py --model claude --output-dir evaluation\results_claude_marathon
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
    # === BLOCK 1: Qwen failure remediation (from tonight's failures) ===
    {"id": "train_001", "category": "edge_case", "question": "Write normalize_records(records) that takes dicts with id/score/tags fields. Return (clean_records, errors). IDs: strip+lowercase+str. Score: float. Tags: sorted unique lowercase strings. Skip invalid records with error message. Handle: int IDs, string scores, mixed tag types including non-strings."},
    {"id": "train_002", "category": "data_structure", "question": "Write an LRUCache class with __init__(capacity), get(key), put(key, value), items(). get returns None for missing. Both update recency. items() returns LRU to MRU order. Raise ValueError for capacity <= 0."},
    {"id": "train_003", "category": "parsing", "question": "Write parse_json_objects(text) that extracts every valid top-level JSON object from arbitrary text including inside markdown code fences. Return list of dicts. Ignore arrays, strings, numbers — only objects. Handle nested objects correctly."},
    {"id": "train_004", "category": "algorithms", "question": "Write find_leak_candidates(samples, min_growth=3). samples is list of dict snapshots with numeric counters. Return counter names whose values increase monotonically for at least min_growth consecutive samples. Ignore non-numeric values."},
    {"id": "train_005", "category": "reinforcement_learning", "question": "Write a PolicyGradientAgent class with __init__(state_dim, action_dim, lr=0.01), select_action(state), update(rewards, log_probs). Use REINFORCE with baseline (mean reward subtraction). 2-layer MLP hidden_dim=64, softmax output. Assume torch is imported."},
    {"id": "train_006", "category": "distillation", "question": "Write prepare_distillation_dataset(questions, teacher_answers, student_answers, scores). scores is list of (teacher_score, student_score) tuples. Return list of DPO training dicts with instruction/chosen/rejected/score_delta. Filter out delta < 0.1. Sort by delta descending."},

    # === BLOCK 2: PyTorch and ML fundamentals ===
    {"id": "train_007", "category": "pytorch", "question": "Write a custom PyTorch Dataset class TextChunkDataset that takes a list of text chunks and a tokenizer function. __getitem__ returns tokenized tensor. Include collate_fn for padding batches to max length. Assume torch imported."},
    {"id": "train_008", "category": "pytorch", "question": "Write a learning rate scheduler: CosineWarmupScheduler(optimizer, warmup_steps, total_steps). Linear warmup for warmup_steps, then cosine decay to 0. Implement as a torch.optim.lr_scheduler._LRScheduler subclass. Assume torch imported."},
    {"id": "train_009", "category": "pytorch", "question": "Write compute_attention(query, key, value, mask=None) implementing scaled dot-product attention. query/key/value are tensors of shape (batch, heads, seq_len, d_k). Apply mask before softmax if provided. Return (attention_output, attention_weights). Assume torch imported."},
    {"id": "train_010", "category": "pytorch", "question": "Write a GradientAccumulator context manager that accumulates gradients over N steps before calling optimizer.step(). Usage: with GradientAccumulator(optimizer, accumulation_steps=4) as acc: for batch in loader: loss = model(batch); acc.step(loss). Assume torch imported."},
    {"id": "train_011", "category": "ml_ops", "question": "Write estimate_training_time(param_count_b, dataset_tokens, gpu_tflops, batch_size, seq_len, efficiency=0.4) that estimates training time in hours using the Chinchilla scaling approximation: FLOPs ≈ 6 * params * tokens. Return dict with flops, gpu_hours, wall_hours."},
    {"id": "train_012", "category": "ml_ops", "question": "Write quantize_model_estimate(param_count_b, original_dtype_bytes=2) that returns a dict showing model size in GB for fp32, fp16, int8, int4, and the quality loss estimate (0%, 0%, ~0.5%, ~1-2%) for each quantization level."},

    # === BLOCK 3: RAG pipeline components ===
    {"id": "train_013", "category": "rag", "question": "Write a BM25 scorer from scratch: class BM25 with fit(documents) and score(query) methods. Use standard BM25 formula with k1=1.5, b=0.75. Tokenize by splitting on whitespace and lowercasing. Return sorted list of (doc_index, score) tuples."},
    {"id": "train_014", "category": "rag", "question": "Write chunk_text_smart(text, target_size=1200, overlap=200) that splits text at paragraph boundaries first, then sentence boundaries, then hard cuts. Prepend section headings to each chunk if detected (lines starting with # or all-caps lines). Return list of chunk strings."},
    {"id": "train_015", "category": "rag", "question": "Write reciprocal_rank_fusion(result_lists, k=60) that merges multiple ranked result lists using RRF scoring. Each list is [(doc_id, score), ...]. Handle docs appearing in only some lists. Return [(doc_id, rrf_score)] sorted descending. Stable sort by doc_id on ties."},
    {"id": "train_016", "category": "rag", "question": "Write classify_query(query) that returns one of: SEMANTIC, ENTITY, AGGREGATE, TABULAR. Use regex patterns: AGGREGATE if contains 'how many/count/total/average/sum'. ENTITY if contains part numbers (P/N pattern), serial numbers, or specific names. TABULAR if asks for table/list/rows. Default SEMANTIC."},
    {"id": "train_017", "category": "rag", "question": "Write deduplicate_chunks(chunks, threshold=0.85) using MinHash with 128 hash functions. Each chunk is a dict with 'text' and 'chunk_id'. Group near-duplicates, keep the longest in each group. Return (unique_chunks, duplicate_pairs). Use only hashlib, no external libs."},
    {"id": "train_018", "category": "rag", "question": "Write evaluate_retrieval(queries, retrieved_docs, relevant_docs) computing precision@k, recall@k, MRR, and NDCG@k for k=5. queries is list of query strings, retrieved_docs and relevant_docs are lists of lists of doc_ids. Return dict of metric averages."},

    # === BLOCK 4: Async and concurrency ===
    {"id": "train_019", "category": "async", "question": "Write async def rate_limited_fetch(urls, max_per_second=10, max_concurrent=50) using asyncio and aiohttp. Respect rate limit with token bucket. Return list of (url, status_code, body_text) tuples. Handle timeouts and connection errors gracefully."},
    {"id": "train_020", "category": "async", "question": "Write a ThreadSafeCounter class using threading.Lock with increment(), decrement(), get(), and wait_until(target, timeout=None) methods. wait_until blocks until counter reaches target value using threading.Condition."},
    {"id": "train_021", "category": "async", "question": "Write async def pipeline(source, *stages) where source is an async iterator and each stage is an async function. Chain stages so output of one feeds input of next. Support backpressure with bounded asyncio.Queue(maxsize=100) between stages. Return async iterator of final results."},
    {"id": "train_022", "category": "concurrency", "question": "Write a WorkerPool class that manages N worker threads processing items from a queue. Support: submit(item), shutdown(wait=True), results() iterator. Workers call a process_fn(item) and collect results. Handle worker exceptions by logging and continuing."},

    # === BLOCK 5: Testing and debugging ===
    {"id": "train_023", "category": "testing", "question": "Write a parameterized test decorator: @parametrize(cases) where cases is a list of dicts. Each dict's keys become kwargs to the test function. Generate a separate test for each case with descriptive names. Compatible with pytest discovery."},
    {"id": "train_024", "category": "testing", "question": "Write a MockHTTPServer context manager for testing. Supports registering responses: server.when('GET', '/api/data').respond(200, json={'key': 'value'}). Runs on localhost with a random free port. Returns server.url for client use."},
    {"id": "train_025", "category": "debugging", "question": "Write a profiling decorator @profile_function that measures: wall time, CPU time, peak memory delta, and number of function calls. Stores results in a global PROFILE_RESULTS dict keyed by function name. Supports nested profiling."},
    {"id": "train_026", "category": "debugging", "question": "Write diagnose_memory_growth(func, *args, iterations=10) that calls func(*args) repeatedly and tracks memory usage via tracemalloc. Return dict with: peak_mb, growth_per_call_mb, top_5_allocations (file, line, size_mb), and is_leaking (bool, True if growth > 1MB/call)."},

    # === BLOCK 6: Data processing ===
    {"id": "train_027", "category": "data", "question": "Write parse_log_file(text) that extracts structured data from log lines in mixed formats: syslog ('Jan 1 12:00:00 host service: message'), Apache combined log, and JSON log lines. Return list of dicts with timestamp, level, source, message fields. Handle malformed lines gracefully."},
    {"id": "train_028", "category": "data", "question": "Write flatten_nested_json(data, separator='.') that flattens arbitrarily nested JSON into flat key-value pairs. Handle: nested dicts, lists (use index as key), None values, mixed types. Return flat dict."},
    {"id": "train_029", "category": "data", "question": "Write detect_encoding(file_bytes) that guesses the encoding of a byte string. Check for BOM markers first (UTF-8 BOM, UTF-16 LE/BE, UTF-32). Then use heuristics: high-byte frequency analysis for UTF-8 vs Latin-1 vs Windows-1252. Return encoding name string."},
    {"id": "train_030", "category": "data", "question": "Write csv_to_jsonl(csv_text, output_path) that converts CSV text to JSONL format. Handle: quoted fields with commas, newlines inside quoted fields, header row as keys, empty fields as None. Write one JSON object per line to output_path. Return row count."},

    # === BLOCK 7: System design patterns ===
    {"id": "train_031", "category": "design", "question": "Write a plugin registry: class PluginRegistry with register(name)(cls) decorator, get(name), list_plugins(). Plugins must implement a base Protocol with process(data) method. Include validation that registered classes implement the protocol."},
    {"id": "train_032", "category": "design", "question": "Write a config cascade loader: load_config(*sources) where sources can be file paths (YAML/JSON), dicts, or env var prefixes. Later sources override earlier ones. Deep merge nested dicts. Support ${VAR} interpolation from environment. Return frozen config dict."},
    {"id": "train_033", "category": "design", "question": "Write a retry decorator with exponential backoff, jitter, and circuit breaker: @retry(max_attempts=3, base_delay=1.0, max_delay=30.0, circuit_threshold=5). Track failures per function. Open circuit after threshold consecutive failures across all calls."},
    {"id": "train_034", "category": "design", "question": "Write an event bus: class EventBus with subscribe(event_type, handler), publish(event_type, **data), and unsubscribe(event_type, handler). Support async handlers. Support wildcard subscriptions with '*'. Handle handler exceptions without breaking other handlers."},

    # === BLOCK 8: Advanced Python ===
    {"id": "train_035", "category": "python_advanced", "question": "Write a descriptor class ValidatedField(type_check, validator=None, default=MISSING) that enforces type checking and custom validation on class attributes. Support: required fields (no default), type coercion (str->int if type_check=int), and custom validator functions."},
    {"id": "train_036", "category": "python_advanced", "question": "Write a metaclass SingletonMeta that makes any class using it a singleton. Support: reset() class method to clear the instance, thread-safe creation with threading.Lock, and __init_subclass__ to propagate singleton behavior to subclasses."},
    {"id": "train_037", "category": "python_advanced", "question": "Write a context-aware generator: def chunked_reader(file_path, chunk_size=8192) that yields chunks from a file, tracks bytes read, and supports seeking. Implement as a class with __iter__, __next__, tell(), seek(pos), and progress() (returns 0.0-1.0)."},
    {"id": "train_038", "category": "python_advanced", "question": "Write a memoization decorator @memoize(maxsize=128, ttl=None) that caches function results with optional TTL expiration. Support: unhashable arguments (serialize to JSON), cache stats (hits, misses, size), and cache.clear() method. Thread-safe."},

    # === BLOCK 9: Domain-specific (defense/logistics RAG) ===
    {"id": "train_039", "category": "domain_rag", "question": "Write extract_part_numbers(text) that finds military/industrial part numbers in text using regex. Patterns: NSN (4 digits-2 digits-3 digits-4 digits like 5961-01-234-5678), CAGE codes (5 alphanumeric), standard P/N: prefix patterns, MIL-STD references. Return list of (part_number, type, position) tuples."},
    {"id": "train_040", "category": "domain_rag", "question": "Write classify_document_type(text, filename) that classifies defense/logistics documents into: TECHNICAL_MANUAL, MAINTENANCE_LOG, PARTS_LIST, CORRESPONDENCE, CONTRACT, SAFETY_REPORT, UNKNOWN. Use keyword patterns and structural cues (tables, headers, dates, distribution statements)."},
    {"id": "train_041", "category": "domain_rag", "question": "Write parse_failure_event(text) that extracts structured failure data from maintenance log entries. Return dict with: part_number, serial_number, failure_mode, site, date, action_taken, replaced_with. Handle missing fields gracefully (None). Use regex for military date formats (DDMMMYYYY, YYYY-MM-DD)."},
    {"id": "train_042", "category": "domain_rag", "question": "Write redact_cui(text, replacement='[CUI REDACTED]') that identifies and redacts Controlled Unclassified Information markers and the content they protect. Detect CUI banners, distribution statements (DISTRIBUTION A through F), FOUO markings, and ITAR/EAR notices. Return (redacted_text, redaction_count)."},

    # === BLOCK 10: Embedding and vector operations ===
    {"id": "train_043", "category": "embedding", "question": "Write batch_embed_with_backoff(texts, embed_fn, batch_size=256, max_batch_tokens=8192) that batches texts for embedding with token-budget packing. If a batch causes OOM (RuntimeError with 'out of memory'), halve the batch size and retry. Return numpy array of all embeddings."},
    {"id": "train_044", "category": "embedding", "question": "Write build_faiss_index(embeddings, index_type='IVF', nlist=256) that builds a FAISS index from a numpy array. Support IVF (with training), Flat, and HNSW index types. Return the trained index. Handle: empty arrays, dimension mismatches. Assume faiss is imported."},
    {"id": "train_045", "category": "embedding", "question": "Write semantic_cache(embed_fn, similarity_threshold=0.95) decorator that caches function results keyed by semantic similarity of the input. If a new input is >threshold similar to a cached input, return cached result. Use cosine similarity on embeddings. Include cache.stats() and cache.clear()."},

    # === BLOCK 11: File processing and ingestion ===
    {"id": "train_046", "category": "ingestion", "question": "Write extract_text_from_docx(file_path) using python-docx. Extract: paragraphs, table contents (row by row with | separators), headers/footers, and image alt text. Preserve heading structure with markdown # prefixes. Return structured text."},
    {"id": "train_047", "category": "ingestion", "question": "Write hash_dedup_pipeline(file_paths) that processes files in two passes: Pass 1 computes SHA-256 of each file. Pass 2 groups by hash and keeps only the first occurrence. Return (unique_files, duplicate_groups) where duplicate_groups maps hash to list of duplicate paths."},
    {"id": "train_048", "category": "ingestion", "question": "Write quality_score_chunk(text) returning a float 0.0-1.0 indicating parse quality. Check: printable ratio, alpha ratio, average word length, repetition ratio (repeated 3-grams), boilerplate detection (copyright/disclaimer patterns), and encoding artifact detection (replacement chars)."},
    {"id": "train_049", "category": "ingestion", "question": "Write crash_safe_checkpoint(output_path) context manager that implements append-only JSONL checkpointing. Usage: with crash_safe_checkpoint('output.jsonl') as cp: for item in items: cp.write(item). On restart, cp.completed returns set of already-written item IDs. Use atomic rename for integrity."},
    {"id": "train_050", "category": "ingestion", "question": "Write detect_table_in_text(text) that identifies tabular data in plain text. Detect: CSV-like rows, TSV rows, fixed-width columns (aligned spaces), and markdown tables. Return list of (start_line, end_line, table_type, parsed_rows) tuples. Handle mixed content (text paragraphs between tables)."},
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


def _query_claude(prompt, timeout_s=1800):
    cmd = ["claude", "-p", "--output-format", "json", "--system-prompt", SYSTEM_PROMPT]
    full = f"Task: {prompt}\n\nReturn a single Python code block with the complete implementation."
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd, input=full.replace("\x00", " "),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_s,
            env={**os.environ, "ANTHROPIC_API_KEY": ""},
        )
        if p.returncode != 0:
            return f"[ERROR: {p.stderr[:200]}]", time.time() - t0
        try:
            return json.loads(p.stdout).get("result", ""), time.time() - t0
        except json.JSONDecodeError:
            return f"[ERROR: unparseable CLI output: {p.stdout[:200]}]", time.time() - t0
    except subprocess.TimeoutExpired:
        return "[TIMEOUT]", time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="codex", choices=["codex", "claude"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--start", type=int, default=0, help="Start from question index")
    ap.add_argument("--max", type=int, default=0, help="Max questions (0=all)")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "marathon_results.json"

    completed = {}
    if results_path.exists():
        completed = load_completed(results_path)
        print(f"[RESUME] {len(completed)} already done")

    questions = MARATHON_QUESTIONS[args.start:]
    if args.max > 0:
        questions = questions[:args.max]
    todo = [q for q in questions if q["id"] not in completed]

    print(f"[START] Marathon: {args.model} | {len(todo)} questions ({len(completed)} done)")
    print(f"[OUTPUT] {out_dir}")

    query_fn = _query_codex if args.model == "codex" else _query_claude

    for i, q in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {q['id']} ({q['category']}): ", end="", flush=True)
        answer, elapsed = query_fn(q["question"], args.timeout)

        print(f"{len(answer)} chars, {elapsed:.0f}s")

        entry = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "answer": answer,
            "elapsed_s": round(elapsed, 1),
            "model": args.model,
        }
        completed[q["id"]] = entry

        tmp = results_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed.values()), f, indent=2, ensure_ascii=False)
        tmp.replace(results_path)

    print(f"\n{'='*60}")
    print(f"MARATHON COMPLETE: {len(completed)} answers from {args.model}")
    print(f"Results: {results_path}")
    print(f"{'='*60}")

    cats = {}
    for r in completed.values():
        cat = r["category"]
        cats[cat] = cats.get(cat, 0) + 1
    print("\nPer category:")
    for cat, count in sorted(cats.items()):
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
