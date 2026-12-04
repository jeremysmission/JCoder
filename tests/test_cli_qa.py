"""
CLI regression tests from the QA pass: readable errors instead of
tracebacks, real exit codes, global options that are honoured, data paths
that do not depend on the current directory, and a REPL that remembers.

Everything runs with mock backends or fakes; no model server is contacted.
"""

import os
import sys
import types
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli.commands import cli
from core.config import load_config


@pytest.fixture
def cfg_dir(tmp_path):
    """A config directory whose data lives under tmp_path."""
    config = tmp_path / "config"
    config.mkdir()
    data = tmp_path / "data"
    (config / "default.yaml").write_text(
        "storage:\n"
        f"  data_dir: \"{data.as_posix()}\"\n"
        f"  index_dir: \"{(data / 'indexes').as_posix()}\"\n",
        encoding="utf-8",
    )
    return config


def _run(args, **kwargs):
    return CliRunner().invoke(cli, args, **kwargs)


# ---------------------------------------------------------------------------
# Errors a user can cause are messages, not tracebacks
# ---------------------------------------------------------------------------

class TestReadableErrors:
    def test_missing_index_names_the_fix(self, cfg_dir):
        result = _run(["--config-dir", str(cfg_dir), "--mock", "ask", "what is x",
                       "--index-name", "nope"])
        assert result.exit_code == 1
        assert "Index 'nope' not found" in result.output
        assert "jcoder ingest" in result.output
        assert "Traceback" not in result.output
        assert isinstance(result.exception, SystemExit)

    def test_config_typo_names_the_key(self, tmp_path):
        config = tmp_path / "config"
        config.mkdir()
        (config / "default.yaml").write_text("storage:\n  indexes_dir: x\n", encoding="utf-8")
        result = _run(["--config-dir", str(config), "ask", "q"])
        assert result.exit_code == 1
        assert "Invalid config" in result.output
        assert "indexes_dir" in result.output and "index_dir" in result.output
        assert isinstance(result.exception, SystemExit)

    def test_broken_yaml_is_reported(self, tmp_path):
        config = tmp_path / "config"
        config.mkdir()
        (config / "default.yaml").write_text("storage: [unclosed\n", encoding="utf-8")
        result = _run(["--config-dir", str(config), "ask", "q"])
        assert result.exit_code == 1
        assert "Invalid config" in result.output

    def test_nonexistent_config_dir_is_rejected(self, tmp_path):
        result = _run(["--config-dir", str(tmp_path / "missing"), "ask", "q"])
        assert result.exit_code == 2
        assert "does not exist" in result.output

    def test_unknown_backend_is_rejected_up_front(self):
        result = _run(["agent", "run", "x", "--backend", "olama"])
        assert result.exit_code == 2
        assert "olama" in result.output and "ollama" in result.output

    def test_unknown_profile_is_a_usage_error(self, cfg_dir, monkeypatch):
        monkeypatch.setenv("JCODER_PROVIDER", "legacy")
        result = _run(["--config-dir", str(cfg_dir), "agent", "run", "x", "--profile", "bogus"])
        assert result.exit_code == 2
        assert "bogus" in result.output and "--profile" in result.output
        assert "Traceback" not in result.output

    def test_unknown_fim_format_is_rejected(self, tmp_path):
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        result = _run(["agent", "complete", str(target), "--line", "1",
                       "--model-format", "devstrall"])
        assert result.exit_code == 2


# ---------------------------------------------------------------------------
# Exit codes
# ---------------------------------------------------------------------------

class TestExitCodes:
    def test_ingest_with_no_chunks_fails(self, cfg_dir, tmp_path):
        empty = tmp_path / "empty_repo"
        empty.mkdir()
        result = _run(["--config-dir", str(cfg_dir), "--mock", "ingest", str(empty),
                       "--index-name", "e"])
        assert "No chunks produced" in result.output
        assert result.exit_code == 1

    def test_bench_search_without_indexes_fails(self, tmp_path):
        result = _run(["bench-search", "--index-dir", str(tmp_path)])
        assert "No FTS5 indexes found" in result.output
        assert result.exit_code == 1

    @pytest.mark.parametrize("value", ["0", "-3", "5000"])
    def test_bench_search_query_count_is_validated(self, tmp_path, value):
        result = _run(["bench-search", "--queries", value, "--index-dir", str(tmp_path)])
        assert result.exit_code == 2
        assert "--queries" in result.output

    def test_eval_on_empty_benchmark_is_an_error_not_a_division(self, cfg_dir, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "m.py").write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
        ingest = _run(["--config-dir", str(cfg_dir), "--mock", "ingest", str(repo),
                       "--index-name", "bench"])
        assert ingest.exit_code == 0, ingest.output
        bench_dir = tmp_path / "bench"
        bench_dir.mkdir()
        benchmark = bench_dir / "empty.json"
        benchmark.write_text("[]", encoding="utf-8")
        (cfg_dir / "policies.yaml").write_text(
            "eval:\n  benchmark_hash_verify: false\nbenchmark_hash_verify: false\n",
            encoding="utf-8")
        result = _run(["--config-dir", str(cfg_dir), "--mock", "eval",
                       "--benchmark", str(benchmark), "--index-name", "bench"])
        assert not isinstance(result.exception, ZeroDivisionError), result.output
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# Global options
# ---------------------------------------------------------------------------

class TestGlobalOptions:
    @pytest.mark.parametrize("args", [
        ["agent", "run", "do something"],
        ["agent", "study", "a topic"],
        ["agent", "resume", "abc"],
        ["interactive"],
    ])
    def test_mock_is_refused_where_it_would_be_ignored(self, args):
        result = _run(["--mock", *args])
        assert result.exit_code == 2
        assert "--mock is not supported" in result.output

    def test_mock_still_allowed_for_read_only_agent_commands(self, cfg_dir):
        result = _run(["--config-dir", str(cfg_dir), "--mock", "agent", "--help"])
        assert result.exit_code == 0

    def test_config_dir_reaches_commands_that_load_their_own_config(self, cfg_dir, monkeypatch):
        seen = {}

        import agent.config_yaml_helpers as helpers

        real = helpers._find_config_dir

        def spy(*args, **kwargs):
            found = real(*args, **kwargs)
            seen["dir"] = str(found)
            return found

        monkeypatch.setattr(helpers, "_find_config_dir", spy)
        monkeypatch.delenv("JCODER_CONFIG_DIR", raising=False)
        _run(["--config-dir", str(cfg_dir), "agent", "goals"])
        assert os.environ.get("JCODER_CONFIG_DIR") is None      # restored afterwards
        if "dir" in seen:                                        # command loaded a config
            assert Path(seen["dir"]).resolve() == cfg_dir.resolve()

    def test_config_dir_env_is_restored_to_its_previous_value(self, cfg_dir, monkeypatch, tmp_path):
        monkeypatch.setenv("JCODER_CONFIG_DIR", str(tmp_path))
        _run(["--config-dir", str(cfg_dir), "--mock", "ask", "q", "--index-name", "nope"])
        assert os.environ["JCODER_CONFIG_DIR"] == str(tmp_path)


# ---------------------------------------------------------------------------
# Data paths and endpoints
# ---------------------------------------------------------------------------

class TestPathsAndEndpoints:
    def test_default_storage_does_not_follow_the_cwd(self, tmp_path, monkeypatch):
        from core.paths import REPO_ROOT

        empty_config = tmp_path / "config"
        empty_config.mkdir()
        monkeypatch.delenv("JCODER_HOME", raising=False)
        monkeypatch.delenv("JCODER_DATA", raising=False)
        monkeypatch.delenv("JCODER_DATA_DIR", raising=False)
        monkeypatch.chdir(tmp_path)
        config = load_config(str(empty_config), resolve_provider=False)
        assert Path(config.storage.index_dir) == REPO_ROOT / "data" / "indexes"
        assert Path(config.storage.data_dir) == REPO_ROOT / "data"
        assert Path(config.research.output_dir).is_absolute()
        assert not (tmp_path / "data").exists()

    def test_jcoder_data_relocates_the_data_folder(self, tmp_path, monkeypatch):
        from core.paths import resolve_data_path

        monkeypatch.delenv("JCODER_HOME", raising=False)
        monkeypatch.delenv("JCODER_DATA_DIR", raising=False)
        monkeypatch.setenv("JCODER_DATA", str(tmp_path / "big_drive"))
        assert Path(resolve_data_path("data/indexes")) == tmp_path / "big_drive" / "indexes"
        assert Path(resolve_data_path("${JCODER_DATA}/indexes")) == tmp_path / "big_drive" / "indexes"
        # Only data/ follows it; other state stays with the checkout.
        from core.paths import REPO_ROOT
        assert Path(resolve_data_path("_telemetry/x.db")) == REPO_ROOT / "_telemetry" / "x.db"

    def test_jcoder_home_moves_everything_relative(self, tmp_path, monkeypatch):
        from core.paths import resolve_data_path

        monkeypatch.delenv("JCODER_DATA", raising=False)
        monkeypatch.delenv("JCODER_DATA_DIR", raising=False)
        monkeypatch.setenv("JCODER_HOME", str(tmp_path))
        assert Path(resolve_data_path("data/indexes")) == tmp_path / "data" / "indexes"
        assert Path(resolve_data_path("_telemetry/x.db")) == tmp_path / "_telemetry" / "x.db"

    def test_absolute_paths_are_left_alone(self, tmp_path):
        from core.paths import resolve_data_path

        absolute = str(tmp_path / "somewhere")
        assert resolve_data_path(absolute) == absolute
        assert resolve_data_path("/my/custom/sessions") == "/my/custom/sessions"
        assert resolve_data_path("") == ""

    def test_endpoint_can_be_set_per_model(self, tmp_path, monkeypatch):
        config = tmp_path / "config"
        config.mkdir()
        (config / "models.yaml").write_text(
            "llm:\n  name: m\n  endpoint: https://gpu-box.lan:8443/prefix/v1\n"
            "embedder:\n  name: e\n  dimension: 8\n",
            encoding="utf-8")
        (config / "ports.yaml").write_text("llm: 8000\nembedder: 8001\n", encoding="utf-8")
        monkeypatch.delenv("JCODER_LLM_ENDPOINT", raising=False)
        monkeypatch.delenv("JCODER_EMBEDDER_ENDPOINT", raising=False)
        loaded = load_config(str(config), resolve_provider=False)
        assert loaded.llm.endpoint == "https://gpu-box.lan:8443/prefix/v1"
        assert loaded.embedder.endpoint == "http://localhost:8001/v1"

        monkeypatch.setenv("JCODER_EMBEDDER_ENDPOINT", "http://10.0.0.5:9000/v1")
        loaded = load_config(str(config), resolve_provider=False)
        assert loaded.embedder.endpoint == "http://10.0.0.5:9000/v1"


# ---------------------------------------------------------------------------
# ingest-corpus status
# ---------------------------------------------------------------------------

def test_status_does_not_merge_indexes_sharing_a_prefix(cfg_dir, tmp_path):
    index_dir = tmp_path / "data" / "indexes"
    index_dir.mkdir(parents=True)
    (index_dir / "stack_c.fts5.db").write_bytes(b"x" * 1024 * 1024)
    (index_dir / "stack_cpp.fts5.db").write_bytes(b"x" * 3 * 1024 * 1024)
    (index_dir / "stack_cpp.faiss").write_bytes(b"x" * 1024 * 1024)
    (index_dir / "a_folder").mkdir()
    result = _run(["--config-dir", str(cfg_dir), "ingest-corpus", "status"])
    assert result.exit_code == 0, result.output
    rows = {line.split()[1]: line for line in result.output.splitlines()
            if "stack_c" in line and "MB" in line}
    assert "1.0 MB" in rows["stack_c"] and "FTS5" in rows["stack_c"]
    assert "4.0 MB" in rows["stack_cpp"] and "hybrid" in rows["stack_cpp"]
    assert "a_folder" not in result.output


# ---------------------------------------------------------------------------
# Fill-in-middle format choice
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model,expected", [
    ("devstral-small-2", "devstral"),
    ("Codestral-22B", "devstral"),
    ("codellama:13b", "codellama"),
    ("starcoder2-15b", "starcoder"),
    ("deepseek-coder-v2", "deepseek"),
    ("qwen3.8-flash-next-iq3_s", "chat"),
    ("", "chat"),
])
def test_fim_format_follows_the_model(model, expected):
    from cli.agent_cmd import _fim_format_for

    assert _fim_format_for(model) == expected


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------

class _FakeStore:
    def __init__(self):
        self.saved = []

    def save(self, **kwargs):
        self.saved.append(kwargs)


class _FakeAgent:
    def __init__(self, fail_on=None):
        self._history, self._steps = [], []
        self._total_input_tokens = self._total_output_tokens = 0
        self._session_id = "agent-own-id"
        self.chats, self.runs = [], []
        self._fail_on = fail_on or {}

    def chat(self, message):
        self.chats.append(message)
        if message in self._fail_on:
            raise self._fail_on[message]
        self._history.append({"role": "user", "content": message})
        return types.SimpleNamespace(summary=f"answer to {message}", success=True,
                                     iterations=1, tokens=10)

    def run(self, message):          # must not be used by the REPL any more
        self.runs.append(message)
        return self.chat(message)


def _repl(monkeypatch, lines, agent=None):
    import cli.repl_cmd as repl

    agent = agent or _FakeAgent()
    store = _FakeStore()
    feed = iter(lines)

    def fake_input(_prompt=""):
        try:
            item = next(feed)
        except StopIteration:
            raise EOFError
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(repl.console, "input", fake_input)
    stack = {
        "session_store": store,
        "backend": types.SimpleNamespace(model="fake-model"),
        "tools": types.SimpleNamespace(_dispatch={}),
        "config": types.SimpleNamespace(working_dir="."),
    }
    repl._repl_loop(agent, stack, "sess01")
    return agent, store


class TestRepl:
    def test_turns_continue_one_conversation(self, monkeypatch):
        agent, _ = _repl(monkeypatch, ["read utils.py", "now fix it", "/quit"])
        assert agent.chats == ["read utils.py", "now fix it"]
        assert agent.runs == []
        assert [m["content"] for m in agent._history] == ["read utils.py", "now fix it"]

    def test_multiline_block_is_one_message(self, monkeypatch):
        fence = '"' * 3
        agent, _ = _repl(monkeypatch, [fence, "Traceback (most recent call last):",
                                       "  File x", "ValueError: boom", fence, "/quit"])
        assert agent.chats == ["Traceback (most recent call last):\n  File x\nValueError: boom"]

    def test_single_quote_fence_also_works(self, monkeypatch):
        fence = "'" * 3
        agent, _ = _repl(monkeypatch, [fence, "a", "b", fence, "/quit"])
        assert agent.chats == ["a\nb"]

    def test_ctrl_c_during_a_turn_keeps_the_session(self, monkeypatch):
        agent = _FakeAgent(fail_on={"slow task": KeyboardInterrupt()})
        agent, store = _repl(monkeypatch, ["slow task", "next task", "/quit"], agent)
        assert agent.chats == ["slow task", "next task"]     # REPL carried on
        assert len(store.saved) >= 2                          # saved on interrupt and on quit
        assert all(s["session_id"] == "sess01" for s in store.saved)

    def test_agent_error_does_not_end_the_repl(self, monkeypatch):
        agent = _FakeAgent(fail_on={"bad": RuntimeError("server went away")})
        agent, _ = _repl(monkeypatch, ["bad", "good", "/quit"], agent)
        assert agent.chats == ["bad", "good"]

    def test_end_of_input_saves_and_exits(self, monkeypatch):
        _, store = _repl(monkeypatch, ["hello"])
        assert store.saved and store.saved[-1]["session_id"] == "sess01"

    def test_agent_adopts_the_repl_session_id(self):
        import cli.repl_cmd as repl

        agent = _FakeAgent()
        repl._adopt_session_id(agent, "sess01")
        assert getattr(agent, "session_id", None) == "sess01" or agent._session_id == "sess01"


# ---------------------------------------------------------------------------
# doctor: the embedding check must not take GPU memory
# ---------------------------------------------------------------------------

class TestDoctorEmbeddingCheck:
    def _run_check(self, monkeypatch, device_env, fail=False):
        import numpy as np
        import core.embedding_engine as engine_mod
        from cli import doctor_cmd

        seen = {}

        class FakeEngine:
            _free_vram_mb = staticmethod(lambda: {0: 900, 1: 21000})

            def __init__(self, config, timeout=120, gate=None):
                seen["device"] = os.environ.get("JCODER_EMBED_DEVICE")
                self.endpoint = "http://127.0.0.1:1/v1"
                self._use_direct_cuda = False
                self._use_onnx_cpu = seen["device"] == "cpu"

            def embed_single(self, text):
                if fail:
                    raise RuntimeError("model is incomplete in the local cache\nsecond line")
                return np.zeros(768, dtype=np.float32)

            def close(self):
                seen["closed"] = True

        monkeypatch.setattr(engine_mod, "EmbeddingEngine", FakeEngine)
        if device_env is None:
            monkeypatch.delenv("JCODER_EMBED_DEVICE", raising=False)
        else:
            monkeypatch.setenv("JCODER_EMBED_DEVICE", device_env)
        result = doctor_cmd._CheckResult()
        doctor_cmd._check_hybrid_pipeline(result)
        return seen, result

    def test_default_run_embeds_on_cpu_and_restores_the_setting(self, monkeypatch):
        seen, result = self._run_check(monkeypatch, None)
        assert seen["device"] == "cpu" and seen["closed"]
        assert "JCODER_EMBED_DEVICE" not in os.environ
        tag, _name, detail = result.rows[-1]
        assert tag == "OK" and "in-process CPU" in detail and "GPU 1: 21000 MB free" in detail

    def test_explicit_gpu_choice_is_not_exercised_by_the_check(self, monkeypatch):
        seen, _ = self._run_check(monkeypatch, "cuda:1")
        assert seen["device"] == "cpu"
        assert os.environ["JCODER_EMBED_DEVICE"] == "cuda:1"

    def test_http_only_setting_is_respected(self, monkeypatch):
        seen, result = self._run_check(monkeypatch, "http")
        assert seen["device"] == "http"
        assert "server http://127.0.0.1:1/v1" in result.rows[-1][2]

    def test_failure_is_a_one_line_warning(self, monkeypatch):
        _, result = self._run_check(monkeypatch, None, fail=True)
        tag, _name, detail = result.rows[-1]
        assert tag == "WARN" and "incomplete in the local cache" in detail
        assert "second line" not in detail
