# JCoder handover

Updated 2026-12-02, after the QA pass that followed a six-month pause. The
March 2026 handover this replaces is in
[archive/handoffs/HANDOVER_2026-03-17.md](archive/handoffs/HANDOVER_2026-03-17.md); sprint boards, checkpoints and
research briefs from that period are under [archive/](archive/README.md).

## What JCoder is

A local coding assistant: it ingests code and documentation into hybrid
indexes (FAISS vectors plus SQLite FTS5 keywords), answers questions over
them, and runs a tool-using agent with a self-learning loop on top. It does
not contain a model; it talks to whichever model server is running.

Start with the [README](../README.md), then
[PROVIDERS.md](PROVIDERS.md) and the
[runbook](OPERATIONAL_RUNBOOK.md).

## State of the code

- **Model backend is swappable.** `config/providers.yaml` selects the server
  (`active: auto` probes Strata, llama.cpp, LM Studio, Ollama, vLLM). The
  agent, the RAG runtime, `doctor` and the GUI all resolve it the same way.
  Swapping the model means starting a different server or running
  `python main.py provider use <name>`.
- **Tests need nothing external.** The suite runs with no model server, GPU
  or network; model servers are simulated by `tests/sim_llm_server.py`.
- **Paths are checkout-relative.** Data paths resolve against the checkout
  (or `JCODER_HOME`), and the `data/` folder can live elsewhere via
  `JCODER_DATA`.
- **Attach and detach.** `python main.py attach strata` / `detach` (or the
  two `.bat` files, or the GUI buttons) connect JCoder to a model server and
  take it off again without touching the server. Detached, JCoder contacts
  nothing and a running agent stops at its next step.
- **Skills.** The agent can load `SKILL.md` skills on demand, including the
  ones added in the Strata app (`python main.py skills list`).
- **The agent runs under a tool policy.** `safety` in `config/agent.yaml`
  limits which programs it starts unasked, asks on a terminal for the rest,
  and refuses writes to `.git/`, to JCoder's own code and to credential
  files. See the Security section of the README. These are guard rails, not
  a sandbox.
- **Document libraries.** `python main.py library add <folders> --name N`
  builds a searchable index from PDFs, Word and PowerPoint files, and
  `ask --index-name N` answers from it with numbered sources (document,
  section, pages). Parsing keeps document structure, repairs PDF fonts that
  have no character map, and reports scans and unreadable documents. Building
  and searching need no model. [LIBRARIES.md](LIBRARIES.md) has the pipeline,
  the measured effect of each retrieval step and the limits.
- **Retrieval is measured, not assumed.** `library eval --questions FILE
  --ablation` scores a question set with each retrieval step switched off in
  turn. The defaults in `config/default.yaml` follow the December 2026
  measurement recorded in LIBRARIES.md.
- **Recency bias.** Indexes whose content ages (agent memory, lessons,
  research feeds) prefer the newer of two similarly relevant passages
  (`federated_search.recency` in `config/memory.yaml`); the learning stores
  do the same (`self_learning.recency_*` in `config/agent.yaml`). Reference
  and code indexes are not aged.
- **Self-learning is a playbook loop.** After each agent task one model call
  writes up to three short lessons with their evidence; they start on
  probation, `agent playbook gate` (and the end of `autopilot`) tries each on
  self-checking coding tasks and activates those that break nothing; active
  lessons go into the agent's prompt and the agent can read a lesson's
  evidence (`lesson_evidence` tool). Built and tested end to end against the
  simulated model server; not yet measured with the real model.
  [SELF_LEARNING.md](SELF_LEARNING.md).
- **Autopilot learns from its goals.** Each study goal the agent runs is fed
  to the learning stores under its own name (before 2026-12-03 nothing
  self-study did was recorded), and its summary counts completed goals
  correctly.

## Things on this machine that need a decision

| Item | Why it matters | What to do |
|---|---|---|
| Fine-tuned model | The QLoRA round-2 GGUF is in `models/jcoder_qlora_round2_targeted/`. Ollama's model store is empty, and Strata 0.1.70 does not load that model family | Serve it with llama.cpp, or re-create it in Ollama from the Modelfile next to it; for Strata, train on a base Strata supports |
| Embedding model cache | The Hugging Face cache is missing files for `nomic-ai/nomic-bert-2048`, so in-process embedding cannot load offline | Once, online: `hf download nomic-ai/nomic-embed-text-v1.5` and `hf download nomic-ai/nomic-bert-2048`; or run an embedding server and set `JCODER_EMBED_DEVICE=http` |
| Reranker model | FlashRank finds its model only under the cache folder it is pointed at. The `ms-marco-MiniLM-L-12-v2` folder under the default cache is empty (an interrupted download), so no reranker is in use and its effect on document libraries has not been measured | Download the model once, set `JCODER_FLASHRANK_CACHE` to the folder holding it, then compare `library eval` with `retrieval.local_rerank` on and off |
| Library vectors | `library embed` has only been exercised with the test embedder; hybrid (keyword plus vector) search of a library is unmeasured | Needs the embedding model cache above; then run `library embed` and `library eval` |
| Benchmark seal | `evaluation/` holds benchmark files added after the last seal, so `eval` refuses to run | Review them, then `python main.py seal-benchmarks` |
| Contentless indexes | `corpusforge_full`, `hybridrag_v2_full`, `jcoder_forge_docs`, `jcoder_knowledge` were built without stored text and can never return content | Rebuild them with the corrected ingest scripts |
| Normalised-text indexes | Most FTS5 indexes store only lowercased, punctuation-stripped text, which is what the keyword-only path hands to the model | Rebuild when convenient; a schema change is needed to keep the original text |
| `rare_format_documents` index | It was embedded with `nomic-embed-text-v2-moe`; `scripts/run_document_ingest.py` now uses the configured embedder, and resuming would mix two models' vectors in one index | Rebuild it from scratch, do not resume |
| Training data | `prepare_training_data.py` now drops answers that were cut at 8000 characters (32 of the 148 marathon answers); `prep_distillation.py` refuses its default question set because all 50 questions are in a held-out eval set | Regenerate the dropped answers; pass `--question-set`, or `--allow-eval-overlap` if training on eval questions is intended |
| Old eval results | `scripts/run_eval_local.py` writes to a per-model folder and will not resume `evaluation/results_local` (no record of which model produced it) | Keep the old folder as history; new runs start clean |
| Modelfiles | Existing `models/*/Modelfile` files have an absolute `FROM` path | Edit `FROM` to `./gguf/<file>` or regenerate; the generators now write relative paths |
| GitHub | The remote is well behind the working tree | Review `git status`, then commit and push |
| Playbook measurement | The playbook loop has only run against the simulated server | When the GPUs are free: run a few agent tasks, `agent playbook gate`, then compare the flywheel score with `playbook_in_prompt` on and off |
| Library reranker | Measured 2026-12-03 on the onboard Radeon (DirectML, in a separate environment, `C:\Users\jerem\JCoder_igpu`): reranking the top 30 keyword passages with their breadcrumb raised passage-level first place from 0.36 to 0.60 (rerank-mini-32m) and 0.57 (MiniLM-L12, top 10 0.90); ettin-reranker-32m scored near zero (its input format was not worked out) | Decide whether to wire an ONNX reranker on the onboard GPU into library retrieval, then measure it together with neighbours |

## Known gaps

- Document libraries: equations from PDFs are approximate text; scanned
  pages need `--ocr` and the `tesseract` program; headings in PDFs without
  bookmarks are inferred and occasionally wrong. See LIBRARIES.md, "Limits".
- Learning modules that exist and are tested but that nothing in the agent
  or CLI calls: `recursive_meta_learner`, `tournament_runner`, `island_model`,
  `surrogate_scorer`, `concentration_rotation`. The self-learning pipeline
  (`SelfLearningPipeline`: reflection, STaR, best-of-n, corrective retrieval,
  smart orchestrator, cascade, prompt evolver, adversarial self-play) is
  built when the agent starts, but no command calls its `answer`; `ask`
  records nothing in the learning stores. `ContinualLearner` is built
  with a placeholder evaluator that always returns 1.0, so its regression
  check is inert. The quality-diversity archive is written on every task but
  its read path (`AgentBridge.select_strategy`) has no caller.
- `evolve` uses a fixed seed: a rerun without `--resume` repeats the same
  search. `--resume` starts from the best configuration earlier runs found.
- `research sprint` has no paper source wired in, so it processes nothing.
- `gui/tk_app.py` and `gui/cli_bridge.py` are an older second GUI that
  nothing launches.
- Web tools are not offered to the agent: no search provider is wired in.
- Experience replay never keeps failures: `ExperienceStore.store` rejects
  confidence below 0.6, answers under 50 characters and answers without
  code-like text.
- Eight scripts still speak only Ollama's native API (`flywheel_experiment`,
  `procedural_challenges`, `learning_cycle`, `run_neutral_eval`,
  `run_blind_head2head`, `rag_canary_eval`, the refactor probe,
  `bootstrap_beast`). Model and endpoint are overridable by environment
  variable, but they cannot use an OpenAI-compatible-only server such as
  Strata.
- `evaluation/agent_eval_runner.py`: the keyword scorer can pass an empty
  answer and does not remove reasoning text before scoring.
- `scripts/adversarial_training.py` loads sample code from the wrong folder
  and column, so it always uses its two built-in samples.
- The chunker advances one character at a time on long unbroken text and
  splits tables mid-row; fixing either changes chunk boundaries for every
  index.
- `evaluation/code_comprehension/query_router_stripped.py` is not valid
  Python (a deliberately stripped exercise file, not importable).

## Where to look

| Area | Entry point |
|---|---|
| CLI | `main.py` -> `cli/commands.py` |
| Provider selection | `core/providers.py`, `agent/config_loader.py` |
| Model clients | `agent/llm_backend.py` (agent), `core/runtime.py` (RAG) |
| Agent loop and tools | `agent/core.py`, `agent/tools*.py` |
| Retrieval | `core/retrieval_engine.py`, `core/federated_search.py`, `core/index_engine.py` |
| Ingestion | `ingestion/corpus_pipeline.py`, `cli/ingest_cmd.py` |
| Document libraries | `cli/library_cmd.py`, `ingestion/library.py`, `ingestion/pdf_parser.py`, `ingestion/pdf_text_repair.py`, `ingestion/book_chunker.py`, `core/doc_index.py`, `core/doc_search.py` |
| Query building and context | `core/query_processing.py`, `core/context_builder.py` |
| Retrieval measurement | `evaluation/retrieval_metrics.py` |
| Recency | `core/recency.py`, `core/learning_recency.py` |
| Self-learning | `core/self_learning_pipeline.py`, `agent/bridge_factory.py` |
| GUI | `gui/app.py`, launched by `gui_launch.bat` |
