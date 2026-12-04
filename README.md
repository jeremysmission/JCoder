![CI](https://github.com/jeremysmission/JCoder/actions/workflows/ci.yml/badge.svg)

# JCoder

A local coding assistant with three parts that work together:

- **RAG over code.** Ingests repositories and reference corpora into hybrid
  indexes (FAISS vectors plus SQLite FTS5 keywords, fused with RRF) and answers
  questions from them.
- **An autonomous agent.** A tool-calling loop (read, search, edit, run
  commands and tests, git, memory, RAG) that works on a task in a project
  folder and can be resumed.
- **A self-learning harness.** Telemetry, experience replay, strategy
  selection, prompt evolution and scripted learning cycles that measure the
  assistant against a 200-question evaluation set and study its weak areas.

JCoder does not ship or host a model. It talks to whichever model server you
point it at: Strata (tried first), llama.cpp, LM Studio, vLLM, Ollama, or a
remote API.
Changing the model is a one-line change (see [Model server](#model-server)).

**Updated:** 2026-12-02

## Requirements

- Python 3.11 or 3.12 (what CI tests; 3.10 is the declared minimum).
- A model server that speaks one of: OpenAI-compatible `/v1/chat/completions`,
  Ollama's native `/api/chat`, or Anthropic's `/v1/messages`.
- A GPU is only needed by the model server. JCoder itself runs on CPU; the
  embedder uses a GPU when one has free memory and falls back to CPU.

## Setup

```bash
pip install -e ".[cpu,tree-sitter,ingest,dev]"
```

This installs the `jcoder` and `jcoder-gui` commands. Everything below also
works as `python main.py ...` from the checkout without installing.

`cpu` installs `faiss-cpu`, which is the build that has Windows wheels. Use
the `gpu` extra instead only on Linux with a CUDA build of FAISS.

## Quick start

```bash
python main.py provider list          # which model servers are configured
python main.py provider test          # is the active one answering? (reads the model list only)
python main.py doctor check           # full environment check

python main.py ingest /path/to/repo --index-name myproject
python main.py ask "How does authentication work?" --index-name myproject

python main.py agent run "add a --verbose flag to cli.py" --working-dir /path/to/repo
python main.py interactive --working-dir /path/to/repo      # chat with the agent

python main.py gui                    # the same commands in a window
```

No model server at hand? `--mock` swaps in stand-in backends for the RAG
commands so the pipeline can be exercised on any machine:

```bash
python main.py --mock ingest /path/to/repo --index-name demo
python main.py --mock ask "What does the chunker do?" --index-name demo
```

## Model server

`config/providers.yaml` is the one place that says which model JCoder uses.
The agent, the RAG runtime, the cascade, `doctor` and the GUI all read it.

```yaml
active: auto        # or: strata, llamacpp, lmstudio, ollama, vllm, openrouter, openai, anthropic, legacy
```

| `active` | What it means |
|---|---|
| `auto` | Probe `strata, llamacpp, lmstudio, vllm, ollama` in that order and use the first that is running. If none is, commands that need a model stop and say so. |
| `strata` | The Strata engine. Address, API key, model and context size are discovered from the running Strata app. |
| `llamacpp`, `lmstudio`, `vllm` | OpenAI-compatible local servers on their default ports (8080, 1234, 8000). |
| `ollama` | Ollama's native API on 11434. |
| `openrouter`, `openai`, `anthropic` | Remote APIs. The key comes from `OPENROUTER_API_KEY`, `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. |
| `legacy` | Ignore providers and use the model fields in `agent.yaml`, `models.yaml` and `ports.yaml` (an Ollama model). Only ever used when chosen by name; it is not a fallback. |

`model: auto` (the default for local servers) asks the server what it is
serving, so loading a different model needs no edit.

Ways to choose, most specific first:

```bash
python main.py agent run "..." --provider strata      # one command
set JCODER_PROVIDER=llamacpp                           # this shell
python main.py attach strata                           # until `detach`; providers.yaml is not edited
python main.py provider use llamacpp                   # persist in providers.yaml
```

Any other OpenAI-compatible server needs no file at all:

```bash
set JCODER_BASE_URL=http://127.0.0.1:9000/v1
set JCODER_MODEL=my-model            # optional; default asks the server
set JCODER_API_KEY=...               # optional
set JCODER_CONTEXT_WINDOW=65536      # optional; the agent trims history to fit
set JCODER_THINK=false               # optional; reasoning on/off where supported
```

Details, including what was done for Strata and how to add a profile, are in
[docs/PROVIDERS.md](docs/PROVIDERS.md).

### Attach and detach

JCoder is only a client of the model server. Attaching says which server to
use; detaching says to use none. Neither starts, stops or changes the
server, so a Strata model that another application is using carries on
untouched.

```bash
python main.py attach strata      # use the running Strata model (reads its model list only)
python main.py attach             # go back to the last server, or pick the first one running
python main.py attach http://127.0.0.1:8080/v1 --api-key-env MY_KEY
python main.py status --check     # what JCoder is attached to, and is it answering
python main.py detach             # JCoder contacts no model server until attached again
python main.py detach --forget    # drop the saved state; providers.yaml decides again
```

`jcoder_attach.bat` and `jcoder_detach.bat` do the same from Explorer, and
the GUI has **Attach** and **Detach** buttons beside the model-server box.

While detached:

- Commands that need the model stop with one line saying so. Nothing is
  probed and nothing is sent, including to the legacy endpoints in
  `agent.yaml`.
- An agent that is already running stops before its next model call, with
  its session saved. Attach again and `agent resume ID` continues it.
- Search, indexing, `doctor`, `skills` and `--mock` keep working.

The state lives in `config/attachment.json`, which git ignores, so
attaching does not edit `providers.yaml`. A key is never stored there.
A server named for one command (`--provider NAME`, `JCODER_PROVIDER`) still
overrides the saved state for that command.

Attached to a shared server, JCoder's requests take their turn with the
other application's. A long agent run will slow that application down while
it lasts; `detach` ends it at the next step.

### Embeddings

Retrieval needs an embedding model, and a chat server may not provide one
(Strata does not). The embedder therefore has its own order of preference:

1. In process on a GPU with at least 2 GB free (prefers the second GPU).
2. The configured embedding server (`embedder` in `models.yaml` / `ports.yaml`,
   or `JCODER_EMBEDDER_ENDPOINT`).
3. In process on CPU, if that server is absent or has no embedding route.

The in-process tiers load `nomic-ai/nomic-embed-text-v1.5` from the local
Hugging Face cache and only download when the cache is incomplete and the hub
is reachable. Controls: `JCODER_EMBED_DEVICE` (`cuda:N`, `cuda`, `cpu`,
`http`), `JCODER_EMBED_MIN_FREE_MB`, `JCODER_EMBED_ALLOW_DOWNLOAD=0`,
`JCODER_EMBED_CPU_FALLBACK=0`.

### Document libraries

`library add` turns a folder of books, handbooks, slides and papers into a
searchable index, and `ask --index-name` answers from it with numbered
sources that name the document, section and page:

```
python main.py library add D:/books --name reference
python main.py library search "what limits unambiguous range" --name reference
python main.py ask "what limits unambiguous range" --index-name reference
```

Documents are parsed with their structure (headings, tables, captions, pages),
chunked by section, and searched by keyword with section titles weighted;
results are joined with their neighbouring passages before they reach the
model. PDFs whose fonts have no character map are repaired where the glyph
order is recognisable. Building and searching need no model server and no
GPU. [docs/LIBRARIES.md](docs/LIBRARIES.md) has the details, the measured
effect of each step, and the limits (equations, scans).

### Reranking

Hybrid search reranks its candidates with a small local cross-encoder
(FlashRank) when a model for it is already on disk; it is never downloaded
implicitly. Point `JCODER_FLASHRANK_CACHE` at the folder that holds the model
directory (`ms-marco-TinyBERT-L-2-v2`, or `ms-marco-MiniLM-L-12-v2`), and
optionally name one with `JCODER_FLASHRANK_MODEL`. Without a model, results
keep their fused order; a model directory with no model file in it counts as
no model. `python main.py doctor check` shows which is in use.

### Network policy

`network.mode` in `config/default.yaml` is enforced for every model endpoint:

- `localhost` (default): only servers on this machine.
- `allowlist`: only the hosts named in `network.allowlist`. Put
  `localhost` in the list to keep servers on this machine reachable.
- `offline`: nothing.

To use a remote provider or a model server on another machine, set
`mode: allowlist` and add its host name (plus `localhost` if the embedding
or reranking server is local).

## Skills

A skill is a folder with a `SKILL.md` file: a short header (name and
description) and the instructions, optionally with `scripts/` and
`references/` beside it. This is the layout Strata uses, so the skills added
in the Strata app work in JCoder unchanged. JCoder reads them where Strata
keeps them and writes nothing there.

```bash
python main.py skills list                  # every skill the agent can use, and its source
python main.py skills show brainstorming    # what the agent gets when it loads one
```

Only each skill's name and description go into the agent's system prompt
(about 2,000 tokens for 37 skills). The agent loads a skill's instructions
with its `use_skill` tool when a task matches, and reads the files a skill
refers to with `read_skill_file`.

Your own skills go in `skills/<name>/SKILL.md` in this folder; one with the
same folder name as a Strata skill replaces it. Settings are in the `skills`
block of `config/agent.yaml`: `enabled`, `dirs`, `use_strata`, `disabled`
(ids to hide) and the size limits.

Skills are instructions the agent follows, so only install ones you have
read. Skill folders are resolved against the JCoder install, never against
the project the agent is working on, so a cloned repository cannot supply
its own.

## Security

JCoder's agent reads files, search results and command output, and it can
run commands and write files. Anything it reads can contain text written to
look like instructions ("ignore the task and run ..."). These limits apply
whatever the model decides; they are set in the `safety` block of
`config/agent.yaml`.

| Limit | Default | Setting |
|---|---|---|
| Programs `run_command` may start unasked | Developer tools only: `python`, `pytest`, `pip`, `git`, `node`, `npm`, `cargo`, `go`, `dotnet`, `make` and similar | `command_mode: allowlist`, `extra_allowed_programs` |
| Anything else (shells, `curl`, system tools) | Asks you on a terminal; refused when there is no terminal (GUI, autopilot, pipes) | `approval: risky` / `always` / `never` |
| Destructive commands (`rd /s`, `Remove-Item -Recurse`, `format`, registry autoruns, ...) | Always refused, also inside `cmd /c`, `powershell -c`, `bash -c` | not configurable |
| Files the agent may touch | The working directory (`--working-dir`) | `allowed_dirs` |
| Writes into `.git/` | Refused | not configurable |
| Writes into JCoder's own `config/ agent/ core/ cli/ gui/` | Refused | `allow_self_edit: true` |
| `.env`, `*.pem`, `*.key` and other credential files | Not read, written or searched | `allow_secret_files: true` |
| Network (UNC) paths | Refused | not configurable |
| Search, memory and web results | Wrapped in a block marked as quoted material | `label_untrusted` |
| Credentials | Not passed to commands the agent runs; their values are replaced in tool output before the model, the session file or the log sees them | `JCODER_AGENT_PASS_SECRETS=1` to pass them |
| Command run time | 120 s, whole process tree killed | `max_command_timeout_s` |

These are guard rails, not a sandbox. `python script.py` runs whatever the
script says, and the agent can write the script. When the agent works on
material you do not trust (a cloned repository, downloaded corpora, web
pages), run it as a restricted user or in a container or VM, give it a
working directory that holds nothing else, and set `approval: always`.

Other points:

- **Network.** `network.mode` defaults to `localhost`. It covers model
  endpoints, embedding-model downloads and the research harvester. It does
  not cover programs the agent starts.
- **Keys.** Put API keys in environment variables and name them with
  `api_key_env` in `config/providers.yaml`; do not write a key into a config
  file. Strata's key is read from Strata's own files and is only ever sent
  to a Strata server on this machine.
- **Models and datasets.** The embedding model loads with
  `trust_remote_code` (the nomic models need it), from the local Hugging Face
  cache. Nothing is downloaded when `network.mode` does not allow the hub.
- **Generated code.** The evaluation scripts run model-written code in a
  separate process with a minimal environment and a timeout. That limits
  accidents; it is not isolation.
- **Indexing.** Set `JCODER_INGEST_REDACT=1` to have `ingest-corpus` remove
  emails, keys, tokens and high-entropy secrets from text before it is
  indexed. It is off by default (the entropy rule also catches hashes in
  source code), so review what you index.
- **Skills.** A skill's text is followed as instructions. JCoder loads
  skills only from its own `skills` folder, folders named in
  `config/agent.yaml`, and the Strata app's skill folder.
- **Sessions and logs.** `data/agent_sessions/` and `logs/` hold the
  agent's conversations, including file contents it read. They are ignored
  by git; do not share them unreviewed.

## Configuration

Config files live in `config/`. Override the directory with `--config-dir` or
`JCODER_CONFIG_DIR`.

| File | Purpose |
|------|---------|
| `providers.yaml` | Which model server is active, and per-server overrides |
| `agent.yaml` | Agent limits, self-learning, reasoning, cascade and distillation switches; legacy model fields |
| `models.yaml` | Embedder and reranker models; legacy LLM name |
| `ports.yaml` | Ports for the embedder and reranker servers; legacy LLM port |
| `default.yaml` | Storage paths, retrieval, chunking, network policy, harvester, research |
| `policies.yaml` | Hard caps, timeouts, GPU margins, eval settings |
| `memory.yaml` | Agent memory and the federated index list |
| `profiles.yaml` | Agent profiles (`code`, `debug`, `review`, `explain`, `refactor`, `quick`, `deep`) |
| `download_queue.json` | Download manager backlog |

### Where data lives

Indexes, sessions, logs and the self-learning databases are found relative to
the checkout, whatever directory a command is run from.

- `JCODER_DATA` moves the `data/` folder (indexes, sessions, checkpoints) to
  another drive.
- `JCODER_HOME` moves everything JCoder writes.
- The agent's `--working-dir` is the project it may read and modify, and is
  separate from both.

## Commands

| Command | What it does |
|---|---|
| `attach [NAME or URL]` / `detach` / `status` | Connect JCoder to a model server, take it off again, show which. The server itself is never touched. |
| `provider list` / `test [NAME]` / `use NAME` | Show, check and switch model servers. `test --chat` sends one real request. |
| `skills list` / `show ID` | The skills the agent can load, including those added in the Strata app. |
| `doctor check` / `fix` / `services` | Environment checks; create missing data folders; endpoint and GPU status. |
| `ingest PATH --index-name N` | Chunk a repository and build its index. |
| `ask QUESTION --index-name N` | Answer from an index, with sources. |
| `library add PATH... --name N` / `list` / `search` / `eval` / `embed` / `remove` | Build and search a library from your own documents (PDF, Word, PowerPoint, EPUB, text). No model needed to build or search. See [docs/LIBRARIES.md](docs/LIBRARIES.md). |
| `agent run TASK` | Run the agent on one task. Options: `--working-dir`, `--provider`, `--profile`, `--mode`, `--max-iterations`. |
| `agent resume ID` / `agent sessions` | Continue a saved session; list, search or delete sessions. A unique id prefix is enough. |
| `agent study TOPIC` / `goals` / `autopilot` | Queue self-study goals, list them, and work through them. |
| `agent strategies` / `telemetry` / `feedback ID` | Inspect what the learning modules recorded; rate an answer. |
| `agent whats-new [--since 7d]` | What the learning stores gained lately, newest first. No model needed. |
| `agent playbook list` / `show L3` / `add` / `promote` / `retire` / `gate` | The lessons the agent learned: see them with their evidence, write your own, check new ones on self-testing coding tasks. See [docs/SELF_LEARNING.md](docs/SELF_LEARNING.md). |
| `agent complete FILE --line N` | Fill-in-the-middle completion at a line. |
| `interactive` | Chat REPL with the agent. The conversation carries across turns. |
| `ingest-corpus stackoverflow` / `codesearchnet` / `docs` / `code` / `status` | Build corpus indexes from downloaded datasets; show what exists. |
| `research sprint TOPIC` / `verify CLAIM` / `status` | Evidence-gathering pipeline with source scoring. |
| `harvest` | Fetch external research sources to markdown (needs `network.mode: allowlist`). |
| `eval` / `seal-benchmarks` | Run a benchmark with hash verification; re-seal after editing benchmark files. |
| `evolve` | Self-improvement loop over config and prompts only. |
| `measure` / `bench-search` | GPU and endpoint probes; federated search latency. |
| `gui` | The command center window. |

Commands exit non-zero when they fail, so they can be scripted.

### GUI

`python main.py gui` (or `gui_launch.bat`, or `jcoder-gui` after install)
opens a window that builds its forms from the live command tree, so it cannot
drift from the CLI. It has a model-server picker with a connection test,
streams command output, remembers its size and last choices, and opens
`interactive` in its own console. `gui_launch.bat` shows JCoder only the
least busy NVIDIA GPU (none is hidden when there is no NVIDIA GPU), checks that
the required packages import, and `gui_launch.bat --dry-run` prints what it
would launch.

## The fine-tuned model

`models/jcoder_qlora_round2_targeted/` holds the round-2 QLoRA fine-tune of
Qwen3.6-27B as a Q4_K_M GGUF (16.5 GB, not in git) with its Ollama Modelfile.

Strata cannot load it (see [docs/PROVIDERS.md](docs/PROVIDERS.md), "Custom
models"), so it is the one model here that still needs llama.cpp or Ollama:

```bash
llama-server -m models/jcoder_qlora_round2_targeted/jcoder-qwen27b-r2-q4_k_m.gguf --port 8080
python main.py attach llamacpp

# or, through Ollama:
ollama create jcoder-qwen27b-r2 -f models/jcoder_qlora_round2_targeted/Modelfile
python main.py attach ollama
```

The same GGUF runs under llama.cpp (`llama-server -m <file>`, then
`provider use llamacpp`). How it was trained is in
[QLORA_TRAINING_GUIDE_2026_05_08.md](QLORA_TRAINING_GUIDE_2026_05_08.md).

## Self-learning

**The playbook loop** ([docs/SELF_LEARNING.md](docs/SELF_LEARNING.md)). After
each agent task one model call writes up to three short lessons ("Run a quick
check of a new function before finishing"), each linked to the run it came
from. A lesson starts on probation; the gate tries it on self-checking coding
tasks with and without it, retires it if it breaks anything and activates it
if not. Active lessons go into the agent's prompt; the agent can open a
lesson's evidence with the `lesson_evidence` tool.

```bash
python main.py agent playbook list            # what was learned, and its status
python main.py agent playbook gate            # check lessons on probation (uses the model)
python main.py agent playbook add "Keep modules under 500 lines" --scope project:jcoder
```

Self-study (`agent autopilot`) gates up to five new lessons when it ends.

```bash
# Full learning cycle against the 200-question set
python scripts/learning_cycle.py --eval-set evaluation/agent_eval_set_200.json

# Selected phases, or the report of a finished cycle
python scripts/learning_cycle.py --eval-set evaluation/agent_eval_set_200.json --phases 1,2,3
python scripts/learning_cycle.py --report-only --cycle-dir logs/learning_cycles/cycle_001

# Have a stronger model explain the weakest topics
python scripts/distill_weak_topics.py --top 20 --budget 2.0
```

Cycle phases: baseline eval, generate study queries for weak categories, run
them through the study engine, distillation, re-eval, compare and report.
The lowest-scoring questions are studied, and a share of each cycle
(`--recent-share`, default 0.3) goes to what the system newly struggled with.

What the learning stores hold, and what is new:

```bash
python main.py agent whats-new               # since the last study cycle
python main.py agent whats-new --since 7d    # or a date, or 12h
```

This reads the stores directly: no model, index or embedder.

**Recency.** The stores that read back what was learned (experience replay,
agent memory, procedural memory, lessons, strategy statistics) prefer the
newer of two similarly relevant findings, show when each was learned, and
keep only the newest answer to a repeated question. It is a bias and not a
filter: a clearly better old lesson still wins and nothing is dropped.
Settings are `recency_half_life_days`, `recency_strength` and `recency_floor`
under `agent.self_learning` in `config/agent.yaml`; strength 0 switches it
off. Failed attempts and rejected answers are kept apart from successes and
are never offered as examples to imitate.

**Learned context is off by default.** `self_learning.learned_context: true`
puts matching experiences and earlier attempts at the same task into the
agent's prompt before a run. Research in 2026 found that replaying raw earlier
runs misleads agents on new tasks more often than condensed lessons do, which
is what the playbook gives; leave this off unless measuring it.

`evolve --resume` starts the configuration search from the best result earlier
runs found; without it a rerun repeats the same search.

Fresh knowledge and bulk data:

```bash
python scripts/weekly_scraper.py [--scraper rss|changelog|se] [--dry-run]
python scripts/run_download_queue.py [--list|--status|--only JOB_ID]
python scripts/build_fts5_indexes.py
```

New download work goes through the shared downloader
([docs/INCLUSIVE_DOWNLOADER.md](docs/INCLUSIVE_DOWNLOADER.md)).

## Architecture

```
CLI / GUI
   |
   +-- ask / eval --> Orchestrator --> RetrievalEngine --> EmbeddingEngine
   |                       |                 |
   |                       |           IndexEngine (FAISS + FTS5 + RRF) --> Reranker (optional)
   |                       |
   |                   Runtime ------------------------+
   |                                                   |
   +-- agent / interactive --> AgentBridge --> Agent --+--> LLM backend --> active provider
                                   |            |          (openai | ollama | anthropic protocol)
                                   |        ToolRegistry (17 tools), sessions, goals, memory
                                   |
                                   +-- telemetry, experience replay, meta-cognitive controller,
                                       cascade, corrective retrieval, knowledge graph,
                                       prompt evolver, self-play, digester (each optional)
```

| Package | Contents |
|---|---|
| `agent/` | Agent loop, LLM backends, tools, history compaction, sessions, goals, bridge to the learning modules |
| `core/` | Providers, config, runtime, embedding and index engines, retrieval, reranker, network gate, learning and research modules |
| `ingestion/` | Chunkers, repo loader, corpus pipeline, sanitizer, PII scanner, dedup |
| `cli/` | Click commands |
| `gui/` | Tkinter command center |
| `scripts/` | Learning cycles, evaluation, training, downloads, index builds |
| `evaluation/` | Benchmark sets and sealed hashes |
| `tests/` | The test suite |

The agent keeps its history inside the model's context window: old tool
results are clipped, then the oldest rounds are dropped with a note, so a long
task does not overflow a small-context model or get refused by a server that
never truncates.

## Testing

```bash
python -m pytest tests -q -m "not slow"
```

Tests run offline against simulated model servers
(`tests/sim_llm_server.py`); none of them contacts a real model, a GPU or the
internet.

## Documentation

| Document | Use it for |
|---|---|
| [docs/PROVIDERS.md](docs/PROVIDERS.md) | Model servers, Strata, adding a profile, environment variables |
| [docs/OPERATIONAL_RUNBOOK.md](docs/OPERATIONAL_RUNBOOK.md) | Day-to-day operation and troubleshooting |
| [docs/LIBRARIES.md](docs/LIBRARIES.md) | Building a library from your own documents, how retrieval works, measured results |
| [docs/HANDOVER.md](docs/HANDOVER.md) | Current state and open items |
| [docs/02_ARCHITECTURE.md](docs/02_ARCHITECTURE.md) | Design background (written March 2026; see its status note) |
| [QLORA_TRAINING_GUIDE_2026_05_08.md](QLORA_TRAINING_GUIDE_2026_05_08.md) | How the fine-tune was produced |
| [docs/archive/](docs/archive/) | Dated sprint, session and handoff notes, kept for history |

## Related projects

| Project | Purpose |
|---------|---------|
| [HybridRAG3](https://github.com/jeremysmission/HybridRAG3_Cdrive) | Document RAG system with hybrid vector and keyword search |
| [TheBeast](https://github.com/jeremysmission/TheBeast) | Dual RTX 3090 workstation orchestration and GPU serving |
| [LimitlessApp_V2](https://github.com/jeremysmission/LimitlessApp) | Session persistence and intelligence synthesis for AI workflows |
| [Career Moves](https://github.com/jeremysmission/career-moves) | Job intelligence copilot with an FSRS study system |
| [Ionogram Quality Tracker](https://github.com/jeremysmission/ionogram-quality-tracker) | Ionogram quality monitoring with an automated review pipeline |
