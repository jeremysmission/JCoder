# JCoder Operational Runbook

Updated 2026-12-02. Commands are run from the checkout; `python main.py` and
the installed `jcoder` command are interchangeable.

## Quick start

```bash
# 1. Which model server will be used, and is it up?
python main.py provider list
python main.py provider test

# 2. Full environment check
python main.py doctor check

# 3. Demo without any model server
python scripts/demo.py
python main.py --mock ask "How do I read a file in Python?" --index-name jcoder_demo

# 4. Live question against an index
python main.py ask "How do I parse JSON in Python?" --index-name all_sources

# 5. Agent on a project, one task or a conversation
python main.py agent run "explain the retry logic in client.py" --working-dir C:\path\to\project
python main.py interactive --working-dir C:\path\to\project
```

## Choosing the model server

One setting, `active:` in `config/providers.yaml`. `auto` uses the first
running server out of Strata, llama.cpp, LM Studio, vLLM and Ollama, in that
order; if none is running, the command says so and stops.

```bash
python main.py attach strata              # use Strata until `detach`
python main.py status --check             # what is in use, and is it answering
set JCODER_PROVIDER=llamacpp              # this shell only
python main.py agent run "..." --provider lmstudio  # this command only
```

Full reference: [PROVIDERS.md](PROVIDERS.md).

What each kind of machine typically runs:

| Machine | Chat model | Retrieval |
|---|---|---|
| CPU-only laptop | A small model in LM Studio or llama.cpp, or a remote provider | FTS5 keyword search; embeddings on CPU |
| Single mid-size GPU | A quantised model in Strata or llama.cpp | FAISS + FTS5; embeddings on CPU or a second process |
| Dual RTX 3090 | The chat model on one GPU | FAISS + FTS5; embeddings on the other GPU |

The embedder picks a GPU only if it has at least 2 GB free
(`JCODER_EMBED_MIN_FREE_MB`), so it does not push a loaded chat model out of
memory. Force a choice with `JCODER_EMBED_DEVICE=cuda:1`, `cpu` or `http`.

## Daily operations

### Tests

```bash
python -m pytest tests -q -m "not slow"                 # full suite
python -m pytest tests -x -q -m "not slow"              # stop at first failure
python -m pytest tests/test_federated_search.py -v      # one file
```

The suite needs no model server, GPU or network.

### Ingest a repository

```bash
python main.py ingest C:\path\to\repo --index-name my_project
python main.py --mock ingest C:\path\to\repo --index-name my_project   # no embedding server
```

### Evaluation

```bash
# Validate the eval set structure (no model)
python evaluation/agent_eval_runner.py --validate-only --eval-set evaluation/agent_eval_set_200.json

# Mock-mode eval (no model server)
python main.py --mock eval --benchmark evaluation/agent_eval_set_200.json

# Live eval
python main.py eval --benchmark evaluation/agent_eval_set.json

# After deliberately editing a benchmark file
python main.py seal-benchmarks
```

`eval` refuses to run if a benchmark file no longer matches its sealed hash.

### Agent

```bash
python main.py agent run "Explain how async/await works in Python"
python main.py agent study "design patterns"       # TOPIC is positional
python main.py agent goals                         # list queued goals
python main.py agent autopilot                     # work through them
python main.py agent sessions                      # list sessions (full ids)
python main.py agent resume <session_id>           # a unique prefix is enough
python main.py agent telemetry --failed            # recent weak answers
python main.py agent feedback <query_id> --good    # or --bad
```

`agent run` prints the session id at the end and exits non-zero when the task
failed. `--mock` is refused for commands that run the agent, because the agent
would still use the real model and real tools.

### Downloads

```bash
python scripts/run_download_queue.py --list
python scripts/run_download_queue.py
python scripts/run_download_queue.py --status
python scripts/run_download_queue.py --only learn_rust
```

New acquisition work goes through `core/download_manager.py`
([INCLUSIVE_DOWNLOADER.md](INCLUSIVE_DOWNLOADER.md)). A queue run continues
past individual failures.

### Search latency

```bash
python main.py bench-search --queries 10 --top-k 10
python main.py bench-search --index-dir C:\path\to\indexes
```

## Index management

```bash
python main.py ingest-corpus status     # every index, its type and size
python main.py doctor check             # includes the index inventory
python scripts/build_se_indexes.py      # Stack Exchange; safe to interrupt and resume
python scripts/download_code_corpora.py # CodeSearchNet, codeparrot, commitpack, ...
```

| Location | Contents |
|------|----------|
| `<checkout>\data\indexes` | Indexes, when `JCODER_DATA` is unset |
| `%JCODER_DATA%\indexes` | Indexes, when the data folder has been moved to another drive |

Paths in the config are resolved against the checkout (or `JCODER_HOME`), not
the directory a command is run from.

## Configuration

| File | Purpose |
|------|---------|
| `config/providers.yaml` | Active model server and per-server overrides |
| `config/agent.yaml` | Agent limits, safety, self-learning and reasoning switches |
| `config/models.yaml`, `config/ports.yaml` | Embedder and reranker; legacy LLM fields |
| `config/default.yaml` | Storage, retrieval, chunking, network policy |
| `config/policies.yaml` | Caps, timeouts, eval settings |
| `config/memory.yaml` | Agent memory and federated search (index list and weights) |
| `config/profiles.yaml` | Agent profiles |

A misspelt key in `default.yaml` is reported by name when any command starts.

## Troubleshooting

```bash
python main.py doctor check       # environment, config, model server, indexes
python main.py doctor services    # endpoints and GPUs only
python main.py doctor fix         # create missing data folders
```

| Symptom | Cause | What to do |
|---------|-------|-----|
| `provider test` fails: no provider resolved | `active: auto` and no local server is running | Start one, or `provider use <name>` |
| 401 or "key rejected" | Key variable unset; for Strata, the app is not running | Set the variable named in `provider list`; start Strata |
| `NetworkGate blocked request to ...` | The server is not on this machine and `network.mode` is `localhost`, or `mode` is `allowlist` and the host is not listed | Set `mode: allowlist` and list the host in `config/default.yaml`; add `localhost` to keep local servers reachable |
| `No model server is running` | `active: auto` and nothing in `auto_order` answered | Start Strata and load a model, then rerun; `python main.py status --check` confirms |
| `JCoder is detached from its model server` | `python main.py detach` was run (or `active: none`) | `python main.py attach`, or `--provider NAME` for one command |
| `attach` says `Could not reach strata` | No model is loaded in Strata, or it is still starting | Load the model in Strata, wait for it to finish loading, run `attach` again; nothing was changed |
| Agent reports `Not run: '<program>' is not on the allowed-program list` | The command is outside the developer tools the agent may start unasked, and there is no terminal to ask on | Run from a terminal to approve it, or add the program to `safety.extra_allowed_programs` in `config/agent.yaml` |
| Agent reports `Protected path ...` | It tried to write into `.git/` or JCoder's own code or config | Give it a different `--working-dir`; set `safety.allow_self_edit: true` only if you mean it |
| Agent reports `... is a credentials file` | It tried to read or write `.env`, a key or a certificate | Intended; `safety.allow_secret_files: true` lifts it |
| "LLM request rejected ... (not retried)" | The server refused the request; the message that follows is the server's | Usually a wrong model name or a context override larger than the real context |
| Agent ends with "Model returned an empty answer N times" | A thinking model used its whole budget on reasoning | `JCODER_THINK=false`, or raise the answer budget |
| `Index 'x' not found` | No index of that name in the index folder | `ingest ... --index-name x`, or check `JCODER_DATA` |
| Embedding fails: "incomplete in the local Hugging Face cache" | The cached embedding model is missing files and the hub cannot be reached | Once, online: `hf download nomic-ai/nomic-embed-text-v1.5` and `hf download nomic-ai/nomic-bert-2048`; or run an embedding server and set `JCODER_EMBED_DEVICE=http` |
| `ModuleNotFoundError: faiss` | FAISS not installed | `pip install faiss-cpu`; keyword search still works without it |
| Slow first query (over 10 s) | FTS5 connections open lazily | Normal once per index |
| `PermissionError` on an index file | Another process has it open | Close the other JCoder instance |
| GUI does not open from the `.bat` | A start-up error | Read `logs\gui_startup_error.log`; an error dialog is also shown |
| `test_prisma_concurrent_chaos` fails once | SQLite write contention under load | Rerun |

## Current numbers

These change; read them from the tools rather than from a document.

| What | How to get it |
|---|---|
| Test count | `python -m pytest tests -q -m "not slow" --collect-only` (last line) |
| Indexes and their sizes | `python main.py ingest-corpus status` |
| Search latency | `python main.py bench-search` |
| Eval set | 200 questions in `evaluation/agent_eval_set_200.json` |
