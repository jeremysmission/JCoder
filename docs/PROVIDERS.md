# Model providers

JCoder does not contain a model. A *provider* is a named profile that says
where a model server is, which protocol it speaks, which model to ask for and
how to authenticate. Everything that talks to an LLM (the agent, the RAG
runtime, the cascade, `doctor`, the GUI) resolves the active provider from
`config/providers.yaml`.

Written 2026-12-02 for the provider layer in `core/providers.py`.

## Swapping the model

| You want to | Do this |
|---|---|
| Use whatever local server is running | Leave `active: auto` (Strata is tried first, Ollama last) |
| Use Strata and nothing else | `python main.py attach strata` |
| Pin one server in the tracked config | `python main.py provider use strata` (or `llamacpp`, `lmstudio`, ...) |
| Try another server for one command | `python main.py agent run "..." --provider llamacpp` |
| Try another server for one shell | `set JCODER_PROVIDER=lmstudio` |
| Point at a server with no profile | `set JCODER_BASE_URL=http://host:port/v1` |
| Load a different model on the same server | Nothing. `model: auto` asks the server. |
| Go back to the pre-provider settings | `python main.py provider use legacy` |

Check the result with:

```bash
python main.py provider list        # profiles, protocol, address, key status, auto order
python main.py provider test        # resolves the active one and reads its model list
python main.py provider test strata --chat    # also sends one short request
```

`provider test` without `--chat` never runs the model, so it is safe while the
GPUs are busy.

## Selection order

First match wins:

1. `--backend` / `--endpoint` flags on a command (they describe a server directly)
2. `--provider NAME`
3. `JCODER_PROVIDER`
4. `JCODER_BASE_URL`
5. The saved attach/detach state (`python main.py attach` / `detach`, kept in
   `config/attachment.json`)
6. `active:` in `config/providers.yaml`
7. `legacy`: the model fields in `agent.yaml`, `models.yaml`, `ports.yaml`
   (an Ollama model). Used only when `legacy` is named at one of the levels
   above, or `providers.yaml` is missing.

When `auto` finds no running server, the command stops with "No model server
is running". It does not fall back to `legacy`: that used to produce an
Ollama error about a model that was never pulled when the real cause was
that Strata was not running.

`none` (also `detached` or `off`) in place of a name, at any of levels 2, 3
or 6, means detached: JCoder contacts no model server.

If `providers.yaml` is missing, JCoder behaves as `legacy`.

## Built-in profiles

| Name | Protocol | Default address | Model | Key |
|---|---|---|---|---|
| `strata` | openai | discovered | discovered | discovered, or `STRATA_API_KEY` |
| `llamacpp` | openai | `http://127.0.0.1:8080/v1` | auto | none |
| `lmstudio` | openai | `http://127.0.0.1:1234/v1` | auto | none |
| `vllm` | openai | `http://127.0.0.1:8000/v1` | auto | none |
| `ollama` | ollama | `http://127.0.0.1:11434` | auto | none |
| `openrouter` | openai | `https://openrouter.ai/api/v1` | set it | `OPENROUTER_API_KEY` |
| `openai` | openai | `https://api.openai.com/v1` | set it | `OPENAI_API_KEY` |
| `anthropic` | anthropic | `https://api.anthropic.com` | `claude-fable-5-2` | `ANTHROPIC_API_KEY` |

`config/providers.yaml` only needs to state what differs from these. To add a
server, copy the template at the bottom of that file:

```yaml
providers:
  my_server:
    kind: openai                      # openai | ollama | anthropic
    base_url: "http://127.0.0.1:9000/v1"
    model: auto
    api_key_env: "MY_SERVER_API_KEY"  # optional; the variable's name, never the key
    context_window: 65536             # optional
    think: false                      # optional; omit to keep the server default
    extra_body: {}                    # optional; merged into every request
```

Keys never go in the file. Name the environment variable that holds the key.
A key is only ever sent to the address it was resolved for.

## Environment variables

| Variable | Effect |
|---|---|
| `JCODER_PROVIDER` | Profile name, `auto` or `legacy` |
| `JCODER_BASE_URL` | Use this OpenAI-compatible server (no profile needed) |
| `JCODER_PROVIDER_KIND` | Protocol for `JCODER_BASE_URL`: `openai` (default), `ollama`, `anthropic` |
| `JCODER_MODEL` | Model id; default asks the server |
| `JCODER_API_KEY` | Key for the chosen server |
| `JCODER_CONTEXT_WINDOW` | Context size in tokens when the server does not report one |
| `JCODER_THINK` | `true` / `false`: reasoning mode where the server supports it |
| `STRATA_URL`, `STRATA_API_KEY`, `STRATA_MODEL` | Override what Strata discovery finds |
| `JCODER_LLM_ENDPOINT`, `JCODER_EMBEDDER_ENDPOINT`, `JCODER_RERANKER_ENDPOINT` | Per-role endpoint for the RAG pipeline in `legacy` mode, and for the embedder and reranker always |
| `JCODER_KEEP_LOCALHOST=1` | Do not dial `localhost` as `127.0.0.1` (see below) |

## What the backends handle for you

The three backends in `agent/llm_backend.py` hide the differences between
servers, so the agent loop is the same for all of them:

- **Model name.** `auto` reads the server's model list, skipping aliases,
  unloaded models and non-chat models.
- **Context window.** Read from the server when it reports one. The answer
  budget is clamped to fit, and the agent compacts its history before a
  request would overflow.
- **Servers that refuse instead of truncating.** If a server answers "request
  exceeds the context window" and says how much room is left, the request is
  retried once with that room; otherwise the history is compacted and retried.
- **Unsupported request fields.** When a server rejects `max_tokens`,
  `max_completion_tokens`, `tool_choice`, `temperature` or the thinking
  switch, the field is dropped or swapped and remembered for later calls.
- **Reasoning text.** `<think>` blocks and separate reasoning fields are
  split from the answer, so they never reach parsers, summaries or memory.
- **Tool calls.** Malformed argument JSON is repaired when it safely can be,
  and otherwise reported back to the model as a failed call it can correct.
  Tool calls written as text are recovered. Ollama's message shape is
  converted both ways.
- **Errors.** A rejected request (bad key, unknown model) stops at once with
  the server's message instead of being retried and reported as "unreachable".
- **Connection speed.** `localhost` is dialled as `127.0.0.1`. On Windows the
  name resolves to IPv6 first, local model servers listen on IPv4, and each
  new connection waited about two seconds for that to fail.

## Strata

Strata serves an OpenAI-compatible API, so it uses the `openai` protocol. What
is specific to it:

- **Discovery.** With the Strata app running, JCoder reads the address, API
  key, model id and context size from the files Strata itself writes, then
  confirms them against the live server. Nothing about Strata is hardcoded in
  this repo, and the key is never written to it.
- **Authentication.** Strata requires its API key on every request.
- **No truncation.** Strata rejects a request whose prompt plus answer budget
  exceeds the context. The clamp, the exact-room retry and history compaction
  above exist for this.
- **Thinking.** Off by default for agent work (`think: false` in the profile),
  because tool-calling loops are faster without it. Turn it on with
  `think: true` or `JCODER_THINK=true`.
- **Strict model names.** Handled by `model: auto`.
- **No embeddings endpoint.** Retrieval embeds in process (GPU when there is
  free memory, otherwise CPU) or through a separate embedding server. See
  "Embeddings" in the README.
- **Custom models.** `strata launch --model-path FILE.gguf` loads a GGUF, but
  only for model families Strata's engine supports. The Qwen3.6-27B QLoRA
  fine-tune in `models/` is not in a supported family as of Strata 0.1.70, so
  it runs under llama.cpp or Ollama. To use a fine-tune on Strata, train the
  adapter on a base Strata supports.

To use it:

```bash
python main.py attach strata      # reads Strata's model list; generates nothing
python main.py status --check
python main.py detach             # stop using it; Strata itself is not touched
```

JCoder never starts, stops or reconfigures Strata. If another application is
using the same Strata model, JCoder's requests queue with that application's,
and `detach` (from any window) stops a running JCoder agent before its next
request.

The skills added in the Strata app are available to JCoder's agent as well:
see "Skills" in the README.

## Remote servers and the network policy

`network.mode` in `config/default.yaml` defaults to `localhost` and is
enforced for model endpoints. A remote provider or a server on another
machine needs:

```yaml
network:
  mode: "allowlist"
  allowlist: ["openrouter.ai", "localhost"]   # the remote host, plus this machine
```

Without that, the command stops with `NetworkGate blocked request to <url>`
and the same instructions.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `No model server is running` | `active: auto` and none of the servers in `auto_order` answered. Start Strata and load a model |
| `provider test` says legacy configuration in use | `legacy` was chosen (`active:`, `JCODER_PROVIDER` or `--provider`) |
| 401 / "key rejected" | The variable named by `api_key_env` is unset; for Strata, the app is not running so its key cannot be read |
| "exceeds the context window" on every call | `context_window` is larger than the server's real context; remove the override |
| Empty answers | A thinking model spent its budget reasoning. The agent retries with a larger budget; set `think: false` |
| `NetworkGate blocked request to ...` | See the network policy above |
| Slow first request to a local server | Something set `JCODER_KEEP_LOCALHOST=1`, or the endpoint is not loopback |
