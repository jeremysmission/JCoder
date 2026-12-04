"""
End-to-end tests of the three LLM backends against the simulated server.

No GPU, no model and no outside network: ``tests/sim_llm_server.py`` plays
the model server over real loopback HTTP, with scripted replies standing in
for the model.  These tests pin the behaviours that break when the model or
the server behind JCoder is swapped.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.llm_backend import (
    AnthropicBackend,
    ContextOverflowError,
    LLMHTTPError,
    OllamaBackend,
    OpenAIBackend,
    _decode_tool_arguments,
    create_backend,
    create_backend_for,
)
from core.providers import Provider
from tests.sim_llm_server import SimServer

TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"}},
                       "required": ["path"]},
    },
}]

USER = [{"role": "user", "content": "hello"}]


def _history_with_tool_round(call_id="call_0"):
    """Agent history after one tool round, in the OpenAI format the loop keeps."""
    return [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Read a.py"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "read_file",
                         "arguments": json.dumps({"path": "a.py"})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": "print('hi')"},
    ]


# ---------------------------------------------------------------------------
# OpenAI-compatible (Strata, llama.cpp, LM Studio, vLLM, OpenRouter, OpenAI)
# ---------------------------------------------------------------------------

class TestOpenAIBackend:
    def test_plain_answer_and_usage(self):
        with SimServer([{"content": "Hi there"}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER)
        assert resp.content == "Hi there"
        assert resp.finish_reason == "stop"
        assert (resp.input_tokens, resp.output_tokens) == (11, 7)
        assert not resp.has_tool_calls

    def test_api_key_is_sent_as_bearer(self):
        with SimServer(api_key="sk-sim") as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model", api_key="sk-sim") as be:
                assert be.chat(USER).content == "ok"
            auth = sim.requests[-1]["headers"]["authorization"]
        assert auth == "Bearer sk-sim"

    def test_wrong_key_is_not_retryable_and_names_the_cause(self):
        with SimServer(api_key="sk-sim") as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model", api_key="nope") as be:
                with pytest.raises(LLMHTTPError) as err:
                    be.chat(USER)
        assert err.value.status_code == 401
        assert err.value.retryable is False
        assert "API key" in str(err.value)

    def test_server_error_is_retryable(self):
        with SimServer([{"status": 503, "error": "loading model"}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                with pytest.raises(LLMHTTPError) as err:
                    be.chat(USER)
        assert err.value.retryable is True
        assert "loading model" in str(err.value)

    def test_model_auto_is_resolved_from_the_server(self):
        with SimServer(models=["nomic-embed-text", "qwen-flash"]) as sim:
            with OpenAIBackend(sim.v1, "auto") as be:
                be.chat(USER)
                assert be.model == "qwen-flash"       # embedder skipped
            assert sim.last_body("/chat/completions")["model"] == "qwen-flash"

    def test_strict_model_refusal_is_reported_not_retried(self):
        with SimServer(strict_model=True) as sim:
            with OpenAIBackend(sim.v1, "some-old-model-name") as be:
                with pytest.raises(LLMHTTPError) as err:
                    be.chat(USER)
            assert len(sim.bodies("/chat/completions")) == 1
        assert err.value.status_code == 404
        assert err.value.retryable is False
        assert "does not exist" in str(err.value)

    def test_structured_tool_call(self):
        script = [{"tool_calls": [{"name": "read_file",
                                   "arguments": {"path": "a.py"}}]}]
        with SimServer(script) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER, tools=TOOLS)
            body = sim.last_body("/chat/completions")
        assert body["tool_choice"] == "auto"
        assert resp.tool_calls[0].name == "read_file"
        assert resp.tool_calls[0].arguments == {"path": "a.py"}
        assert resp.tool_calls[0].error == ""

    def test_second_turn_with_tool_history_is_accepted(self):
        with SimServer([{"content": "It prints hi."}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(_history_with_tool_round(), tools=TOOLS)
        assert resp.content == "It prints hi."

    def test_malformed_tool_arguments_become_a_reportable_error(self):
        script = [{"tool_calls": [{"name": "read_file",
                                   "arguments": "{not json"}]}]
        with SimServer(script) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER, tools=TOOLS)
        call = resp.tool_calls[0]
        assert call.arguments == {}
        assert "Malformed tool arguments" in call.error
        assert "{not json" in call.error

    def test_almost_json_tool_arguments_are_repaired(self):
        script = [{"tool_calls": [
            {"name": "read_file", "arguments": "{'path': 'a.py', 'all': True}"},
            {"name": "read_file", "arguments": '{"path": "b.py",}'},
        ]}]
        with SimServer(script) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER, tools=TOOLS)
        assert resp.tool_calls[0].arguments == {"path": "a.py", "all": True}
        assert resp.tool_calls[1].arguments == {"path": "b.py"}

    def test_reasoning_field_is_separated(self):
        with SimServer([{"content": "42", "reasoning": "let me think"}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER)
        assert resp.content == "42"
        assert resp.reasoning == "let me think"

    def test_inline_think_block_is_separated(self):
        script = [{"content": "42", "reasoning": "hmm", "think_inline": True}]
        with SimServer(script) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER)
        assert resp.content == "42"
        assert resp.reasoning == "hmm"

    def test_text_tool_call_is_recovered(self):
        text = ('I will read it.\n<tool_call>\n{"name": "read_file", '
                '"arguments": {"path": "a.py"}}\n</tool_call>')
        with SimServer([{"content": text}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER, tools=TOOLS)
        assert resp.tool_calls[0].name == "read_file"
        assert resp.tool_calls[0].arguments == {"path": "a.py"}
        assert resp.tool_calls[0].id
        assert "<tool_call>" not in resp.content

    def test_text_tool_call_for_unknown_tool_is_left_alone(self):
        text = '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>'
        with SimServer([{"content": text}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER, tools=TOOLS)
        assert not resp.has_tool_calls
        assert "rm_rf" in resp.content

    def test_think_switch_is_sent_and_dropped_when_rejected(self):
        with SimServer(reject_fields=["chat_template_kwargs"]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model", think=False) as be:
                assert be.chat(USER).content == "ok"
                assert be.chat(USER).content == "ok"
            bodies = sim.bodies("/chat/completions")
        # 1st call: rejected then retried without; 2nd call: remembered.
        assert len(bodies) == 3
        assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "chat_template_kwargs" not in bodies[1]
        assert "chat_template_kwargs" not in bodies[2]

    def test_think_none_sends_no_extra_field(self):
        with SimServer() as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                be.chat(USER)
            assert "chat_template_kwargs" not in sim.last_body("/chat/completions")

    def test_max_completion_tokens_swap(self):
        with SimServer(require_max_completion_tokens=True) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                assert be.chat(USER, max_tokens=99).content == "ok"
                be.chat(USER, max_tokens=50)
            bodies = sim.bodies("/chat/completions")
        assert "max_tokens" in bodies[0]
        assert bodies[1]["max_completion_tokens"] == 99
        assert bodies[2]["max_completion_tokens"] == 50 and len(bodies) == 3

    def test_extra_body_is_merged(self):
        with SimServer() as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model", think=False,
                               extra_body={"reasoning_effort": "low",
                                           "chat_template_kwargs": {"x": 1}}) as be:
                be.chat(USER)
            body = sim.last_body("/chat/completions")
        assert body["reasoning_effort"] == "low"
        assert body["chat_template_kwargs"] == {"enable_thinking": False, "x": 1}

    def test_missing_usage_is_estimated(self):
        with SimServer([{"content": "x" * 400, "omit_usage": True}]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER)
        assert resp.input_tokens > 0
        assert resp.output_tokens >= 90

    def test_overflow_with_room_shrinks_max_tokens_once(self):
        """Strata never truncates: it says how much output still fits."""
        def refuse_then_answer(body):
            if body["max_tokens"] > 1000:
                return {"status": 400, "error":
                        "request exceeds the context window: prompt (7000 tokens) "
                        "+ max tokens (4096) exceeds the context (8192); requests "
                        "are never truncated. Send a smaller max_tokens "
                        "(at most 1000 here)"}
            return {"content": "fits now"}
        with SimServer([refuse_then_answer, refuse_then_answer]) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                resp = be.chat(USER, max_tokens=4096)
            bodies = sim.bodies("/chat/completions")
        assert resp.content == "fits now"
        assert [b["max_tokens"] for b in bodies] == [4096, 1000]

    def test_overflow_without_room_raises_typed_error(self):
        with SimServer(context_window=200) as sim:
            with OpenAIBackend(sim.v1, "sim-chat-model") as be:
                with pytest.raises(ContextOverflowError) as err:
                    be.chat([{"role": "user", "content": "x" * 4000}],
                            max_tokens=64)
            assert len(sim.bodies("/chat/completions")) == 1
        assert err.value.retryable is False
        assert "context window" in str(err.value)

    def test_localhost_endpoint_works(self):
        with SimServer() as sim:
            url = f"http://localhost:{sim.port}/v1"
            with OpenAIBackend(url, "sim-chat-model") as be:
                assert be.chat(USER).content == "ok"
                assert be.endpoint == url        # configured name is kept


# ---------------------------------------------------------------------------
# Ollama native
# ---------------------------------------------------------------------------

class TestOllamaBackend:
    def test_plain_answer(self):
        with SimServer(models=["qwen:27b"]) as sim:
            with OllamaBackend(sim.origin, "qwen:27b") as be:
                resp = be.chat(USER)
            body = sim.last_body("/api/chat")
        assert resp.content == "ok"
        assert body["think"] is False
        assert body["stream"] is False
        assert body["options"]["num_ctx"] == 32768

    def test_context_window_sets_num_ctx(self):
        with SimServer(models=["m"]) as sim:
            with OllamaBackend(sim.origin, "m", context_window=8192) as be:
                be.chat(USER)
            assert sim.last_body("/api/chat")["options"]["num_ctx"] == 8192

    def test_v1_suffix_is_tolerated(self):
        with SimServer(models=["m"]) as sim:
            with OllamaBackend(sim.v1, "m") as be:
                assert be.chat(USER).content == "ok"

    def test_tool_history_arguments_are_sent_as_objects(self):
        """Regression: JSON-string arguments made turn two fail with HTTP 400."""
        with SimServer([{"content": "done"}], models=["m"]) as sim:
            with OllamaBackend(sim.origin, "m") as be:
                resp = be.chat(_history_with_tool_round(), tools=TOOLS)
            sent = sim.last_body("/api/chat")["messages"]
        assert resp.content == "done"
        assert sent[2]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
        assert sent[3]["tool_name"] == "read_file"

    def test_history_is_not_mutated(self):
        history = _history_with_tool_round()
        before = json.dumps(history)
        with SimServer(models=["m"]) as sim:
            with OllamaBackend(sim.origin, "m") as be:
                be.chat(history, tools=TOOLS)
        assert json.dumps(history) == before

    def test_tool_call_gets_an_id(self):
        script = [{"tool_calls": [{"name": "read_file",
                                   "arguments": {"path": "a.py"}}]}]
        with SimServer(script, models=["m"]) as sim:
            with OllamaBackend(sim.origin, "m") as be:
                resp = be.chat(USER, tools=TOOLS)
        assert resp.tool_calls[0].arguments == {"path": "a.py"}
        assert resp.tool_calls[0].id.startswith("call_")

    def test_thinking_field_becomes_reasoning(self):
        with SimServer([{"content": "4", "reasoning": "2+2"}], models=["m"]) as sim:
            with OllamaBackend(sim.origin, "m", think=True) as be:
                resp = be.chat(USER)
        assert (resp.content, resp.reasoning) == ("4", "2+2")

    def test_think_rejected_is_dropped_and_remembered(self):
        def no_think(body):
            if "think" in body:
                return {"status": 400,
                        "error": '"m" does not support thinking (think)'}
            return {"content": "fine"}
        with SimServer([no_think, no_think, no_think], models=["m"]) as sim:
            with OllamaBackend(sim.origin, "m", think=False) as be:
                assert be.chat(USER).content == "fine"
                assert be.chat(USER).content == "fine"
            assert len(sim.bodies("/api/chat")) == 3

    def test_model_auto_and_missing_model(self):
        with SimServer(models=["nomic-embed-text:latest", "qwen:27b"]) as sim:
            with OllamaBackend(sim.origin, "auto") as be:
                be.chat(USER)
                assert be.model == "qwen:27b"
            with OllamaBackend(sim.origin, "gone:1b") as be:
                with pytest.raises(LLMHTTPError) as err:
                    be.chat(USER)
        assert err.value.status_code == 404
        assert err.value.retryable is False
        assert "not found" in str(err.value)

    def test_empty_model_store_explains_itself(self):
        with SimServer(models=[]) as sim:
            with OllamaBackend(sim.origin, "auto") as be:
                with pytest.raises(RuntimeError, match="has no models"):
                    be.chat(USER)


# ---------------------------------------------------------------------------
# Anthropic Messages protocol
# ---------------------------------------------------------------------------

class TestAnthropicBackend:
    def test_plain_answer_and_headers(self):
        with SimServer([{"content": "Hello"}], api_key="sk-ant-sim") as sim:
            with AnthropicBackend(model="claude-sim", api_key="sk-ant-sim",
                                  base_url=sim.origin) as be:
                resp = be.chat([{"role": "system", "content": "A"},
                                {"role": "system", "content": "B"}] + USER)
            req = sim.requests[-1]
        assert resp.content == "Hello"
        assert resp.finish_reason == "end_turn"
        assert req["headers"]["x-api-key"] == "sk-ant-sim"
        assert req["headers"]["anthropic-version"]
        assert req["body"]["system"] == "A\n\nB"

    def test_base_url_forms_are_normalised(self):
        with SimServer() as sim:
            for url in (sim.origin, sim.v1, sim.v1 + "/messages"):
                with AnthropicBackend(model="m", api_key="k", base_url=url) as be:
                    assert be.API_URL == sim.origin + "/v1/messages"

    def test_default_url_is_the_public_api(self):
        with AnthropicBackend(model="m", api_key="k") as be:
            assert be.API_URL == "https://api.anthropic.com/v1/messages"

    def test_tool_round_trip_merges_parallel_results(self):
        history = [
            {"role": "user", "content": "Read both"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "toolu_a", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path": "a.py"}'}},
                {"id": "toolu_b", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path": "b.py"}'}},
            ]},
            {"role": "tool", "tool_call_id": "toolu_a", "content": "A"},
            {"role": "tool", "tool_call_id": "toolu_b", "content": "B"},
            {"role": "user", "content": "Use the session notes too."},
        ]
        with SimServer([{"content": "done"}]) as sim:
            with AnthropicBackend(model="m", api_key="k", base_url=sim.origin) as be:
                resp = be.chat(history, tools=TOOLS)
            sent = sim.last_body("/v1/messages")
        assert resp.content == "done"
        assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
        last = sent["messages"][2]["content"]
        assert [b["type"] for b in last] == ["tool_result", "tool_result", "text"]
        assert sent["tools"][0]["input_schema"]["type"] == "object"

    def test_tool_use_and_thinking_blocks(self):
        script = [{"reasoning": "plan", "content": "Reading.",
                   "tool_calls": [{"name": "read_file",
                                   "arguments": {"path": "a.py"}}]}]
        with SimServer(script) as sim:
            with AnthropicBackend(model="m", api_key="k", base_url=sim.origin) as be:
                resp = be.chat(USER, tools=TOOLS)
        assert resp.reasoning == "plan"
        assert resp.content == "Reading."
        assert resp.tool_calls[0].arguments == {"path": "a.py"}
        assert resp.finish_reason == "tool_use"

    def test_rejected_temperature_is_dropped_and_remembered(self):
        with SimServer(reject_fields=["temperature"]) as sim:
            with AnthropicBackend(model="m", api_key="k", base_url=sim.origin) as be:
                assert be.chat(USER).content == "ok"
                assert be.chat(USER).content == "ok"
            assert len(sim.bodies("/v1/messages")) == 3

    def test_empty_user_content_is_not_sent_empty(self):
        with SimServer() as sim:
            with AnthropicBackend(model="m", api_key="k", base_url=sim.origin) as be:
                be.chat([{"role": "user", "content": ""}])
            assert sim.last_body("/v1/messages")["messages"][0]["content"]


# ---------------------------------------------------------------------------
# Factories and argument decoding
# ---------------------------------------------------------------------------

class TestFactories:
    def test_create_backend_kinds(self):
        for kind, cls in (("openai", OpenAIBackend), ("ollama", OllamaBackend),
                          ("anthropic", AnthropicBackend)):
            be = create_backend(kind, model="m", api_key="k")
            try:
                assert isinstance(be, cls)
            finally:
                be.close()

    def test_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            create_backend("carrier-pigeon")

    def test_create_backend_openai_legacy_think_default_sends_nothing(self):
        with SimServer() as sim:
            with create_backend("openai", endpoint=sim.v1, model="m") as be:
                be.chat(USER)
            assert "chat_template_kwargs" not in sim.last_body("/chat/completions")

    def test_create_backend_for_provider(self):
        with SimServer(api_key="sk-sim", context_window=4096) as sim:
            provider = Provider(name="strata-sim", kind="openai", base_url=sim.v1,
                                model="sim-chat-model", api_key="sk-sim",
                                context_window=4096, think=False)
            with create_backend_for(provider) as be:
                assert be.chat(USER).content == "ok"
                assert be.context_window == 4096
            body = sim.last_body("/chat/completions")
        assert body["chat_template_kwargs"] == {"enable_thinking": False}

    def test_create_backend_for_ollama_and_anthropic(self):
        with SimServer(models=["m"]) as sim:
            with create_backend_for(Provider(name="o", kind="ollama",
                                             base_url=sim.origin, model="m")) as be:
                assert isinstance(be, OllamaBackend)
                assert be.chat(USER).content == "ok"
            with create_backend_for(Provider(name="a", kind="anthropic",
                                             base_url=sim.origin, model="m",
                                             api_key="k")) as be:
                assert isinstance(be, AnthropicBackend)
                assert be.chat(USER).content == "ok"


class TestDecodeToolArguments:
    @pytest.mark.parametrize("raw,expected", [
        (None, {}),
        ("", {}),
        ({"a": 1}, {"a": 1}),
        ('{"a": 1}', {"a": 1}),
        ('{"a": 1,}', {"a": 1}),
        ("{'a': None, 'b': True}", {"a": None, "b": True}),
    ])
    def test_accepts(self, raw, expected):
        assert _decode_tool_arguments(raw, tool_name="t") == expected

    @pytest.mark.parametrize("raw", ["{not json", "[1, 2]", '"text"', "42",
                                     "__import__('os').system('x')"])
    def test_rejects(self, raw):
        with pytest.raises(ValueError):
            _decode_tool_arguments(raw, tool_name="t")
