"""
`jcoder attach` / `jcoder detach`: connecting JCoder to a model server and
taking it off again without touching the server.

Servers are `tests.sim_llm_server.SimServer` instances on loopback; Strata is
simulated by the files its app writes.  Nothing here reads the real Strata
install, a real key, or this checkout's own config/attachment.json.
"""

import json
import os
import socket
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.providers as providers
from core.providers import (
    Attachment, ProviderDetached, ProviderError, attach, attach_checked,
    attachment_summary, clear_attachment, detach, is_detached, load_attachment,
    probe, resolve_provider, select_provider,
)
from tests.sim_llm_server import SimServer

_ENV = (
    "JCODER_PROVIDER", "JCODER_BASE_URL", "JCODER_MODEL", "JCODER_API_KEY",
    "JCODER_CONTEXT_WINDOW", "JCODER_THINK", "JCODER_OLLAMA_THINK",
    "JCODER_PROVIDER_KIND", "STRATA_URL", "STRATA_BASE_URL", "STRATA_API_KEY",
    "STRATA_MODEL", "JCODER_CONFIG_DIR", "JCODER_AGENT_BACKEND",
    "JCODER_AGENT_MODEL", "JCODER_AGENT_ENDPOINT",
)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No ambient provider settings, and no access to a real Strata install."""
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("STRATA_RUNTIME_DIR", str(tmp_path / "no_runtime"))
    monkeypatch.setenv("STRATA_DATA_DIR", str(tmp_path / "no_data"))
    providers.reset_discovery_cache()
    yield
    providers.reset_discovery_cache()


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _config(tmp_path, port, active="auto", extra=""):
    cfg = tmp_path / "config"
    cfg.mkdir(exist_ok=True)
    (cfg / "providers.yaml").write_text(
        f"active: {active}\n"
        "auto_order: [mine]\n"
        "providers:\n"
        f"  mine:\n    kind: openai\n    base_url: \"http://127.0.0.1:{port}/v1\"\n"
        "    model: auto\n" + extra,
        encoding="utf-8")
    return cfg


def _strata_files(tmp_path, monkeypatch, port, key):
    runtime = tmp_path / "strata_runtime"
    data = tmp_path / "strata_data"
    (data / "native-instances").mkdir(parents=True, exist_ok=True)
    runtime.mkdir(exist_ok=True)
    (runtime / "engine.ready.json").write_text(json.dumps({
        "api_state": "ready", "bound_host": "127.0.0.1", "bound_port": port,
        "model_id": "qwen-flash-test"}), encoding="utf-8")
    (data / "native-instances" / "inst.json").write_text(json.dumps({
        "port": port, "api_key": key,
        "args": ["--model", "x", "--max-context", "131072"]}), encoding="utf-8")
    monkeypatch.setenv("STRATA_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("STRATA_DATA_DIR", str(data))
    providers.reset_discovery_cache()


# ---------------------------------------------------------------------------
# The saved state
# ---------------------------------------------------------------------------

class TestState:
    def test_nothing_saved_means_providers_yaml_decides(self, tmp_path):
        cfg = _config(tmp_path, _closed_port(), active="mine")
        assert load_attachment(cfg) == Attachment()
        assert not is_detached(cfg)
        assert select_provider(None, cfg).name == "mine"
        assert attachment_summary(cfg) == {
            "state": "attached", "target": "mine", "decided_by": "providers.yaml", "since": ""}

    def test_attach_to_a_profile_overrides_the_file_and_is_remembered(self, tmp_path):
        cfg = _config(tmp_path, _closed_port(), active="legacy")
        assert select_provider(None, cfg) is None
        saved = attach("mine", cfg)
        assert saved.state == "attached" and saved.provider == "mine" and saved.since
        chosen = select_provider(None, cfg)
        assert chosen.name == "mine" and "attached" in chosen.source
        assert load_attachment(cfg) == saved
        assert attachment_summary(cfg)["decided_by"] == "attachment.json"
        # providers.yaml itself is not edited
        assert "active: legacy" in (cfg / "providers.yaml").read_text(encoding="utf-8")

    def test_attach_to_an_address_needs_no_profile_and_stores_no_key(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, _closed_port())
        monkeypatch.setenv("MY_SERVER_KEY", "sk-do-not-store-me")
        attach("http://127.0.0.1:9000", cfg, model="my-model", api_key_env="MY_SERVER_KEY")
        text = (cfg / "attachment.json").read_text(encoding="utf-8")
        assert "sk-do-not-store-me" not in text and "MY_SERVER_KEY" in text
        chosen = select_provider(None, cfg)
        assert chosen.base_url == "http://127.0.0.1:9000/v1"
        assert chosen.model == "my-model" and chosen.api_key == "sk-do-not-store-me"

    def test_attach_with_a_model_pins_it(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        attach("mine", cfg, model="pinned-model")
        assert select_provider(None, cfg).model == "pinned-model"

    @pytest.mark.parametrize("target", ["nosuch", "", "none", "legacy", "detached"])
    def test_attach_refuses_what_is_not_a_server(self, tmp_path, target):
        cfg = _config(tmp_path, _closed_port())
        with pytest.raises(ProviderError):
            attach(target, cfg)
        assert not (cfg / "attachment.json").exists()

    def test_profile_options_belong_in_the_profile(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        with pytest.raises(ProviderError, match="server address"):
            attach("mine", cfg, api_key_env="SOME_KEY")

    def test_detach_then_forget(self, tmp_path):
        cfg = _config(tmp_path, _closed_port(), active="mine")
        attach("mine", cfg)
        saved = detach(cfg)
        assert saved.state == "detached" and saved.provider == "mine"   # remembered
        assert is_detached(cfg)
        assert clear_attachment(cfg) is True
        assert clear_attachment(cfg) is False
        assert not is_detached(cfg) and select_provider(None, cfg).name == "mine"

    def test_a_damaged_state_file_is_ignored(self, tmp_path):
        cfg = _config(tmp_path, _closed_port(), active="mine")
        for junk in ("{not json", "[]", '{"state": "sideways"}', '{"state": "attached"}'):
            (cfg / "attachment.json").write_text(junk, encoding="utf-8")
            assert load_attachment(cfg) == Attachment()
            assert select_provider(None, cfg).name == "mine"

    def test_attachment_to_a_profile_that_was_removed_says_so(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        (cfg / "attachment.json").write_text(
            json.dumps({"state": "attached", "provider": "gone"}), encoding="utf-8")
        with pytest.raises(ProviderError, match="no longer a profile"):
            select_provider(None, cfg)


# ---------------------------------------------------------------------------
# Detached means nothing is contacted
# ---------------------------------------------------------------------------

class TestDetached:
    @pytest.fixture
    def no_network(self, monkeypatch):
        """Fail the test if anything opens a connection or reads Strata's files."""
        def boom(*args, **kwargs):
            raise AssertionError("a detached JCoder contacted a server")

        for name in ("_tcp_open", "_url_reachable", "_http_get_json",
                     "discover_strata", "auto_detect", "list_model_info"):
            monkeypatch.setattr(providers, name, boom)

    def test_resolution_stops_without_any_io(self, tmp_path, no_network):
        cfg = _config(tmp_path, _closed_port())
        detach(cfg)
        with pytest.raises(ProviderDetached, match="detached"):
            resolve_provider(None, cfg)
        result = probe(None, cfg)
        assert result.ok is False and result.detached is True
        assert result.summary.startswith("detached")

    @pytest.mark.parametrize("word", ["none", "detached", "off", "NONE"])
    def test_the_file_and_the_environment_can_say_detached_too(self, tmp_path, monkeypatch, word):
        cfg = _config(tmp_path, _closed_port(), active=word)
        with pytest.raises(ProviderDetached):
            select_provider(None, cfg)
        cfg2 = _config(tmp_path, _closed_port(), active="mine")
        monkeypatch.setenv("JCODER_PROVIDER", word)
        with pytest.raises(ProviderDetached):
            select_provider(None, cfg2)
        assert attachment_summary(cfg2)["state"] == "detached"

    def test_a_server_named_for_one_command_still_works(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, _closed_port())
        detach(cfg)
        assert select_provider("mine", cfg).name == "mine"            # --provider
        monkeypatch.setenv("JCODER_PROVIDER", "mine")
        assert select_provider(None, cfg).name == "mine"              # environment
        assert attachment_summary(cfg)["decided_by"] == "$JCODER_PROVIDER"

    def test_rag_and_agent_config_do_not_fall_back_to_legacy_servers(self, tmp_path, no_network):
        from agent.config_loader import AgentConfig, apply_provider as agent_apply
        from core.config import apply_provider, load_config

        cfg = _config(tmp_path, _closed_port())
        detach(cfg)
        config = load_config(resolve_provider=False)
        before = config.llm
        with pytest.raises(ProviderDetached):
            apply_provider(config, config_dir=str(cfg))
        assert config.llm == before and config.provider_resolved is False
        with pytest.raises(ProviderDetached):
            agent_apply(AgentConfig(), config_dir=str(cfg))


# ---------------------------------------------------------------------------
# attach_checked: confirm the server, or change nothing
# ---------------------------------------------------------------------------

class TestAttachChecked:
    def test_running_server_is_attached_from_its_model_list_only(self, tmp_path):
        with SimServer(models=["qwen-test-model"]) as sim:
            cfg = _config(tmp_path, sim.port, active="legacy")
            result = attach_checked("mine", cfg)
            assert result.ok and result.provider.model == "qwen-test-model"
            assert load_attachment(cfg).provider == "mine"
            paths = [r.get("path", "") for r in getattr(sim, "requests", [])]
            assert not any("completions" in p or "chat" in p for p in paths)

    def test_dead_server_leaves_the_previous_state(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        result = attach_checked("mine", cfg)
        assert result.ok is False
        assert not (cfg / "attachment.json").exists()          # there was none

        detach(cfg)
        before = load_attachment(cfg)
        assert attach_checked("http://127.0.0.1:%d/v1" % _closed_port(), cfg).ok is False
        assert load_attachment(cfg) == before and is_detached(cfg)

    def test_strata_is_attached_with_its_own_key_and_context(self, tmp_path, monkeypatch):
        with SimServer(models=["qwen-flash-test"], api_key="sk-strata-right") as sim:
            _strata_files(tmp_path, monkeypatch, sim.port, "sk-strata-right")
            cfg = _config(tmp_path, _closed_port())
            result = attach_checked("strata", cfg)
            assert result.ok, result.error
            p = result.provider
            assert p.name == "strata" and p.model == "qwen-flash-test"
            assert p.api_key == "sk-strata-right" and p.context_window == 131072
            assert p.base_url == f"http://127.0.0.1:{sim.port}/v1"
            # The key is used, never written down.
            assert "sk-strata-right" not in (cfg / "attachment.json").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _no_strata(tmp_path, monkeypatch):
    """A machine where the Strata app is installed but no engine is running."""
    for name in ("STRATA_RUNTIME_DIR", "STRATA_DATA_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir(exist_ok=True)
        monkeypatch.setenv(name, str(folder))
    monkeypatch.delenv("JCODER_PROVIDER", raising=False)
    providers.reset_discovery_cache()


def _run(cfg, *args):
    from cli.commands import cli

    return CliRunner().invoke(cli, ["--config-dir", str(cfg), *args])


class TestCommands:
    def test_attach_status_detach_round_trip(self, tmp_path):
        with SimServer(models=["qwen-test-model"]) as sim:
            cfg = _config(tmp_path, sim.port, active="legacy")
            out = _run(cfg, "attach", "mine")
            assert out.exit_code == 0, out.output
            assert "Attached to mine" in out.output and "qwen-test-model" in out.output
            assert "no text was generated" in out.output

            out = _run(cfg, "status", "--check")
            assert out.exit_code == 0 and "Attached" in out.output and "up" in out.output

            out = _run(cfg, "detach")
            assert out.exit_code == 0 and "Detached" in out.output
            assert "goes back to mine" in out.output
            assert "Detached" in _run(cfg, "status").output

            out = _run(cfg, "attach")                 # no name: back to the last one
            assert out.exit_code == 0 and "Attached to mine" in out.output

    def test_attach_without_a_name_finds_the_running_server(self, tmp_path):
        with SimServer(models=["qwen-test-model"]) as sim:
            cfg = _config(tmp_path, sim.port)
            out = _run(cfg, "attach")
            assert out.exit_code == 0, out.output
            assert load_attachment(cfg).provider == "mine"

    def test_attach_to_a_dead_server_changes_nothing(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        out = _run(cfg, "attach", "mine")
        assert out.exit_code != 0 and "Nothing was changed" in out.output
        assert not (cfg / "attachment.json").exists()
        out = _run(cfg, "attach")
        assert out.exit_code != 0 and "No running model server" in out.output

    def test_no_verify_records_without_contact(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        out = _run(cfg, "attach", "mine", "--no-verify")
        assert out.exit_code == 0 and "not checked" in out.output
        assert load_attachment(cfg).provider == "mine"

    def test_detached_commands_stop_with_one_message(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        assert _run(cfg, "detach").exit_code == 0
        for args in (["ask", "what is a list?"], ["agent", "run", "say hi"],
                     ["provider", "test"]):
            out = _run(cfg, *args)
            assert out.exit_code != 0, args
            assert "detached" in out.output.lower(), (args, out.output)
            assert "Traceback" not in out.output

    def test_model_free_commands_still_work_while_detached(self, tmp_path):
        cfg = _config(tmp_path, _closed_port())
        _run(cfg, "detach")
        out = _run(cfg, "provider", "list")
        assert out.exit_code == 0 and "Detached" in out.output
        assert _run(cfg, "status").exit_code == 0

    def test_detach_forget_and_provider_use_clear_the_state(self, tmp_path):
        cfg = _config(tmp_path, _closed_port(), active="mine")
        _run(cfg, "detach")
        out = _run(cfg, "detach", "--forget")
        assert out.exit_code == 0 and "providers.yaml decides: mine" in out.output
        assert not (cfg / "attachment.json").exists()

        _run(cfg, "detach")
        out = _run(cfg, "provider", "use", "mine")
        assert out.exit_code == 0 and "cleared" in out.output
        assert select_provider(None, cfg).name == "mine"

    def test_doctor_reports_detached_and_checks_no_server(self, tmp_path, monkeypatch):
        import cli.doctor_cmd as doctor

        cfg = _config(tmp_path, _closed_port())
        detach(cfg)
        monkeypatch.setenv("JCODER_CONFIG_DIR", str(cfg))
        cr = doctor._CheckResult()
        served = doctor._check_model_server(cr)
        assert served is not None and served.detached is True
        assert cr.fail_count == 0


# ---------------------------------------------------------------------------
# A running agent stops at its next step
# ---------------------------------------------------------------------------

class TestRunningAgentStops:
    def test_detach_ends_the_run_before_the_next_model_call(self, tmp_path):
        from agent.core import Agent
        from agent.llm_backend import ChatResponse, ToolCall
        from agent.session import SessionStore
        from agent.tools import ToolRegistry
        from cli.attach_cmd import detached_stop_check

        cfg = _config(tmp_path, _closed_port())
        calls = []

        class Backend:
            model = "sim"
            context_window = 0

            def chat(self, messages, tools=None, **kwargs):
                calls.append(len(messages))
                detach(cfg)                     # someone runs `jcoder detach` now
                return ChatResponse(content="", tool_calls=[
                    ToolCall(id="c1", name="list_dir", arguments={"path": "."})])

        store = SessionStore(str(tmp_path / "sessions"))
        agent = Agent(Backend(), ToolRegistry(working_dir=str(tmp_path)),
                      session_store=store, max_iterations=10)
        agent.stop_check = detached_stop_check(str(cfg))
        result = agent.run("look around")

        assert len(calls) == 1                  # no second request was sent
        assert result.success is False and "detached" in result.summary
        saved = store.load(agent.session_id)
        assert saved["status"] == "active"      # resumable after attaching again

    def test_a_broken_hook_does_not_end_a_run(self, tmp_path):
        from agent.core import Agent
        from agent.llm_backend import ChatResponse, ToolCall
        from agent.tools import ToolRegistry

        class Backend:
            model = "sim"
            context_window = 0

            def chat(self, messages, tools=None, **kwargs):
                return ChatResponse(content="", tool_calls=[ToolCall(
                    id="c1", name="task_complete", arguments={"summary": "done"})])

        agent = Agent(Backend(), ToolRegistry(working_dir=str(tmp_path)))
        agent.stop_check = lambda: 1 / 0
        assert agent.run("finish").success is True


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class TestGuiBar:
    def test_detached_bar_passes_no_server_to_child_commands(self):
        from gui.provider_bar import ProviderBar, describe_probe, describe_state

        state = {"state": "attached", "target": "strata"}
        bar = ProviderBar.__new__(ProviderBar)
        bar._state_fn = lambda _d: dict(state)
        bar._get_config_dir = lambda: ""
        bar.choice_var = type("V", (), {"get": lambda self: "strata"})()
        assert bar.env() == {"JCODER_PROVIDER": "strata"}
        state["state"] = "detached"
        assert bar.env() == {}
        assert describe_state(state).startswith("Detached")
        assert describe_state({"state": "attached", "target": "strata"}) == "Attached: strata"
        detached = type("R", (), {"ok": False, "detached": True, "error": "x"})()
        assert describe_probe(detached).startswith("Detached")


# ---------------------------------------------------------------------------
# End to end against a simulated Strata: attach, work with a skill, detach
# ---------------------------------------------------------------------------

class TestEndToEndWithSimulatedStrata:
    KEY = "sk-sim-strata-key-0123456789"

    def _setup(self, tmp_path, monkeypatch, sim):
        _strata_files(tmp_path, monkeypatch, sim.port, self.KEY)
        skills = tmp_path / "strata_skills"
        (skills / "house-style").mkdir(parents=True)
        (skills / "house-style" / "SKILL.md").write_text(
            "---\nname: house-style\n"
            "description: \"How files are written here. Use before creating any file.\"\n"
            "---\n\n# House style\n\nEvery new Python file starts with a docstring.\n",
            encoding="utf-8")
        monkeypatch.setenv("STRATA_SKILLS_DIR", str(skills))

        cfg = tmp_path / "config"
        cfg.mkdir()
        (cfg / "providers.yaml").write_text(
            "active: auto\nauto_order: [strata]\nproviders:\n  strata:\n    think: false\n",
            encoding="utf-8")
        (cfg / "agent.yaml").write_text(
            "agent:\n"
            f"  session_dir: \"{(tmp_path / 'sessions').as_posix()}\"\n"
            "  skills:\n    dirs: []\n    use_strata: true\n",
            encoding="utf-8")
        (cfg / "memory.yaml").write_text(
            "memory:\n"
            f"  index_dir: \"{(tmp_path / 'mem_idx').as_posix()}\"\n"
            f"  knowledge_dir: \"{(tmp_path / 'mem_kb').as_posix()}\"\n",
            encoding="utf-8")
        work = tmp_path / "project"
        work.mkdir()
        return cfg, work

    def test_attach_use_a_skill_do_the_task_then_detach(self, tmp_path, monkeypatch):
        from agent.config_loader import build_agent_from_config, load_agent_config

        script = [
            {"tool_calls": [{"name": "use_skill", "arguments": {"skill_id": "house-style"}}]},
            {"tool_calls": [{"name": "write_file", "arguments": {
                "path": "hello.py", "content": '"""Say hello."""\nprint("hi")\n'}}]},
            {"tool_calls": [{"name": "task_complete",
                             "arguments": {"summary": "wrote hello.py"}}]},
        ]
        with SimServer(script, models=["qwen-flash-test"], api_key=self.KEY,
                       context_window=131072) as sim:
            cfg_dir, work = self._setup(tmp_path, monkeypatch, sim)

            out = _run(cfg_dir, "attach", "strata")
            assert out.exit_code == 0, out.output
            assert "qwen-flash-test" in out.output and "131072" in out.output
            assert self.KEY not in out.output
            assert not sim.bodies("/chat/completions")      # attaching generated nothing

            cfg = load_agent_config(str(cfg_dir))
            assert cfg.provider == "strata" and cfg.context_window == 131072
            cfg.working_dir = str(work)
            stack = build_agent_from_config(cfg)
            result = stack["agent"].run("Create hello.py that prints hi.")

            assert result.success and result.summary == "wrote hello.py"
            assert (work / "hello.py").read_text(encoding="utf-8").startswith('"""Say hello."""')

            chats = [r for r in sim.requests if r["path"].endswith("/chat/completions")]
            assert len(chats) == 3
            for request in chats:                            # Strata's key on every call
                headers = {k.lower(): v for k, v in request["headers"].items()}
                assert headers["authorization"] == f"Bearer {self.KEY}"
            first = chats[0]["body"]
            assert first["model"] == "qwen-flash-test"
            system = first["messages"][0]["content"]
            assert "## Skills" in system and "- house-style: " in system
            assert "starts with a docstring" not in system   # body loads on demand
            offered = {t["function"]["name"] for t in first["tools"]}
            assert {"use_skill", "read_skill_file", "write_file"} <= offered
            assert first.get("chat_template_kwargs", {}).get("enable_thinking") is False
            tool_results = [m["content"] for m in chats[1]["body"]["messages"]
                            if m.get("role") == "tool"]
            assert any("Every new Python file starts with a docstring." in t
                       for t in tool_results)

            # Detach: the next start is refused and the server hears nothing.
            seen = len(sim.requests)
            assert _run(cfg_dir, "detach").exit_code == 0
            with pytest.raises(ProviderDetached):
                load_agent_config(str(cfg_dir))
            assert len(sim.requests) == seen


# ---------------------------------------------------------------------------
# A server that cannot be used is reported, never replaced by agent.yaml
# ---------------------------------------------------------------------------

class TestNoSilentFallback:
    def _cfg(self, tmp_path, active):
        cfg = tmp_path / "config"
        cfg.mkdir()
        (cfg / "providers.yaml").write_text(
            f"active: {active}\nauto_order: [strata]\n", encoding="utf-8")
        (cfg / "agent.yaml").write_text(
            "agent:\n  backend: ollama\n  model: \"old-ollama-model\"\n"
            "  endpoint: \"http://localhost:11434/v1\"\n", encoding="utf-8")
        return cfg

    @pytest.mark.parametrize("active", ["auto", "strata", "nosuch"])
    def test_agent_loader_raises_instead_of_using_agent_yaml(
            self, tmp_path, monkeypatch, active):
        from agent.config_loader import load_agent_config
        from core.providers import ProviderError

        _no_strata(tmp_path, monkeypatch)
        cfg = self._cfg(tmp_path, active)
        with pytest.raises(ProviderError):
            load_agent_config(str(cfg))
        # Asked for by name, the old settings are still there.
        legacy = load_agent_config(str(cfg), provider="legacy")
        assert legacy.model == "old-ollama-model"

    def test_command_ends_with_one_line_not_a_traceback(self, tmp_path, monkeypatch):
        _no_strata(tmp_path, monkeypatch)
        cfg = self._cfg(tmp_path, "strata")
        out = _run(cfg, "agent", "run", "do something")
        assert out.exit_code != 0 and "Traceback" not in out.output
        assert "Strata" in out.output and "old-ollama-model" not in out.output

    def test_services_check_still_runs_and_names_the_reason(self, tmp_path, monkeypatch):
        import cli.doctor as doctor

        _no_strata(tmp_path, monkeypatch)
        probed = []
        monkeypatch.setattr(doctor, "_check_endpoint",
                            lambda name, url, **kw: (probed.append(name) or (name, True, "ok")))
        monkeypatch.setattr(doctor, "_check_gpu", lambda: [])
        cfg = self._cfg(tmp_path, "strata")
        out = _run(cfg, "doctor", "services")
        assert "[FAIL] LLM:" in out.output and "Strata" in out.output
        assert "LLM" not in probed and "Embedder" in probed      # legacy LLM not dialled
        assert "=== Storage ===" in out.output                   # the rest still ran

        assert _run(cfg, "detach").exit_code == 0
        out = _run(cfg, "doctor", "services")
        assert "[OK] LLM: detached" in out.output

    def test_cascade_level_does_not_default_to_ollama(self):
        from agent.bridge_factory import _cascade_model_config
        from agent.config_loader import AgentConfig

        strata = AgentConfig(backend="openai", endpoint="http://127.0.0.1:18500/v1",
                             model="qwen-flash", think=False)
        level = _cascade_model_config(strata, None, None)
        assert level.endpoint == "http://127.0.0.1:18500/v1" and level.name == "qwen-flash"

        claude = AgentConfig(backend="anthropic", endpoint="https://api.anthropic.com",
                             model="m")
        with pytest.raises(ValueError, match="endpoint"):
            _cascade_model_config(claude, None, None)
        with pytest.raises(ValueError):
            _cascade_model_config(None, None, None)
        named = _cascade_model_config(claude, "small", "http://127.0.0.1:9000/v1")
        assert named.endpoint == "http://127.0.0.1:9000/v1" and named.name == "small"
