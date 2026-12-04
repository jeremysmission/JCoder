"""
The provider layer: choosing a model server, reading facts from it, finding
a running Strata without configuration, keeping keys bound to their server,
the network policy, and the `jcoder provider` commands.

Servers are `tests.sim_llm_server.SimServer` instances on loopback.  Strata
is simulated by the two kinds of file its app writes plus a SimServer that
requires a key; nothing here reads the real Strata install or any real key.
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
    Provider, ProviderError, available_profiles, discover_strata, mask_secret,
    normalize_base_url, probe, resolve_provider, select_provider, set_active,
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


def _config(tmp_path, text):
    cfg = tmp_path / "config"
    cfg.mkdir(exist_ok=True)
    (cfg / "providers.yaml").write_text(text, encoding="utf-8")
    return cfg


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ---------------------------------------------------------------------------
# Selection (no network)
# ---------------------------------------------------------------------------

class TestSelection:
    def test_no_file_means_legacy(self, tmp_path):
        empty = tmp_path / "config"
        empty.mkdir()
        assert select_provider(None, empty) is None
        assert resolve_provider(None, empty) is None

    def test_active_entry_is_used(self, tmp_path):
        cfg = _config(tmp_path, "active: llamacpp\n")
        chosen = select_provider(None, cfg)
        assert (chosen.name, chosen.kind) == ("llamacpp", "openai")
        assert chosen.base_url == "http://127.0.0.1:8080/v1"
        assert chosen.model == "auto"

    def test_order_of_precedence(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, "active: llamacpp\n")
        monkeypatch.setenv("JCODER_PROVIDER", "lmstudio")
        assert select_provider(None, cfg).name == "lmstudio"          # env beats file
        assert select_provider("vllm", cfg).name == "vllm"            # explicit beats env
        monkeypatch.setenv("JCODER_PROVIDER", "legacy")
        assert select_provider(None, cfg) is None

    def test_unknown_name_lists_what_exists(self, tmp_path):
        cfg = _config(tmp_path, "active: auto\n")
        with pytest.raises(ProviderError) as err:
            select_provider("stratta", cfg)
        assert "stratta" in str(err.value) and "strata" in str(err.value)

    def test_file_entries_merge_over_the_presets(self, tmp_path):
        cfg = _config(tmp_path, (
            "active: ollama\n"
            "providers:\n"
            "  ollama:\n"
            "    model: my-finetune\n"
            "    context_window: 32768\n"
            "  box2:\n"
            "    kind: openai\n"
            "    base_url: \"http://10.0.0.5:9000\"\n"
            "    think: true\n"
        ))
        ollama = select_provider(None, cfg)
        assert ollama.kind == "ollama" and ollama.base_url == "http://127.0.0.1:11434"
        assert ollama.model == "my-finetune" and ollama.context_window == 32768
        box = select_provider("box2", cfg)
        assert box.think is True and box.model == "auto" and not box.is_local
        assert "box2" in available_profiles(cfg)

    def test_base_url_alone_is_enough(self, tmp_path, monkeypatch):
        empty = tmp_path / "config"
        empty.mkdir()
        monkeypatch.setenv("JCODER_BASE_URL", "http://localhost:9000")
        monkeypatch.setenv("JCODER_MODEL", "my-model")
        monkeypatch.setenv("JCODER_API_KEY", "sk-from-env")
        monkeypatch.setenv("JCODER_CONTEXT_WINDOW", "65536")
        monkeypatch.setenv("JCODER_THINK", "false")
        chosen = select_provider(None, empty)
        assert chosen.kind == "openai"
        assert chosen.base_url == "http://127.0.0.1:9000/v1"
        assert (chosen.model, chosen.api_key, chosen.context_window, chosen.think) == (
            "my-model", "sk-from-env", 65536, False)

    def test_base_url_can_name_another_protocol(self, tmp_path, monkeypatch):
        empty = tmp_path / "config"
        empty.mkdir()
        monkeypatch.setenv("JCODER_BASE_URL", "http://localhost:11434/v1")
        monkeypatch.setenv("JCODER_PROVIDER_KIND", "ollama")
        chosen = select_provider(None, empty)
        assert chosen.kind == "ollama" and chosen.base_url == "http://127.0.0.1:11434"

    def test_env_overrides_layer_onto_a_named_profile(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, "active: llamacpp\n")
        monkeypatch.setenv("JCODER_MODEL", "other")
        monkeypatch.setenv("JCODER_THINK", "true")
        chosen = select_provider(None, cfg)
        assert chosen.model == "other" and chosen.think is True
        assert chosen.base_url == "http://127.0.0.1:8080/v1"

    def test_broken_yaml_is_a_provider_error(self, tmp_path):
        cfg = _config(tmp_path, "active: [unclosed\n")
        with pytest.raises(ProviderError):
            select_provider(None, cfg)


class TestSecrets:
    def test_key_comes_from_the_named_variable(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, (
            "active: mine\nproviders:\n  mine:\n    base_url: \"http://127.0.0.1:9/v1\"\n"
            "    api_key_env: MY_TEST_KEY\n    api_key: inline-fallback\n"
        ))
        assert select_provider(None, cfg).api_key == "inline-fallback"
        monkeypatch.setenv("MY_TEST_KEY", "sk-env-wins-000000")
        assert select_provider(None, cfg).api_key == "sk-env-wins-000000"

    def test_key_never_appears_in_repr_or_describe(self):
        secret = "sk-supersecret-123456"
        p = Provider(name="x", kind="openai", base_url="http://127.0.0.1:1/v1",
                     model="m", api_key=secret)
        assert secret not in repr(p)
        assert secret not in json.dumps(p.describe())
        assert p.auth_headers() == {"Authorization": f"Bearer {secret}"}

    def test_mask(self):
        assert mask_secret("") == ""
        assert mask_secret("abc") == "****"
        masked = mask_secret("sk-abcdefghijklmnop")
        assert masked.startswith("sk-a") and "bcdefghijklmn" not in masked

    @pytest.mark.parametrize("kind,url,expected", [
        ("openai", "http://127.0.0.1:9000", "http://127.0.0.1:9000/v1"),
        ("openai", "http://localhost:9000/v1/", "http://127.0.0.1:9000/v1"),
        ("ollama", "http://localhost:11434/v1", "http://127.0.0.1:11434"),
        ("anthropic", "https://api.anthropic.com/v1/messages", "https://api.anthropic.com"),
        ("openai", "", ""),
    ])
    def test_addresses_are_normalised(self, kind, url, expected):
        assert normalize_base_url(kind, url) == expected


# ---------------------------------------------------------------------------
# Facts read from the server
# ---------------------------------------------------------------------------

class TestServerFacts:
    def _one(self, tmp_path, sim, extra=""):
        return _config(tmp_path, (
            f"active: box\nproviders:\n  box:\n    base_url: \"{sim.v1}\"\n{extra}"
        ))

    def test_model_and_context_come_from_the_server(self, tmp_path):
        with SimServer(models=["loaded-model"], context_window=4096) as sim:
            p = resolve_provider(None, self._one(tmp_path, sim), resolve_model=True)
        assert p.model == "loaded-model"
        assert p.context_window == 4096

    def test_configured_context_is_not_overwritten(self, tmp_path):
        with SimServer(models=["loaded-model"], context_window=4096) as sim:
            cfg = self._one(tmp_path, sim, "    context_window: 2048\n")
            p = resolve_provider(None, cfg, resolve_model=True)
        assert p.context_window == 2048

    def test_aliases_and_embedding_models_are_not_picked(self, tmp_path):
        with SimServer(models=["nomic-embed-text", "real-chat-model"],
                       aliases={"short": "real-chat-model"}) as sim:
            p = resolve_provider(None, self._one(tmp_path, sim), resolve_model=True)
        assert p.model == "real-chat-model"

    def test_named_model_is_kept(self, tmp_path):
        with SimServer(models=["a", "b"]) as sim:
            cfg = self._one(tmp_path, sim, "    model: b\n")
            p = resolve_provider(None, cfg, resolve_model=True)
        assert p.model == "b"

    def test_probe_reports_and_never_raises(self, tmp_path):
        with SimServer(models=["m1", "m2"], context_window=8192) as sim:
            ok = probe(None, self._one(tmp_path, sim))
            gets = [r for r in sim.requests if r["method"] == "GET"]
            posts = [r for r in sim.requests if r["method"] == "POST"]
        assert ok.ok and ok.models == ["m1", "m2"] and ok.provider.context_window == 8192
        assert gets and not posts                      # the model was not run

        cfg = _config(tmp_path, (
            f"active: box\nproviders:\n  box:\n    base_url: \"http://127.0.0.1:{_closed_port()}/v1\"\n"
        ))
        down = probe(None, cfg, timeout=1.0)
        assert down.ok is False and down.error

    def test_probe_with_a_rejected_key_fails_clearly(self, tmp_path):
        with SimServer(api_key="sk-right") as sim:
            cfg = self._one(tmp_path, sim, "    api_key: sk-wrong\n")
            result = probe(None, cfg)
        assert result.ok is False
        assert "sk-wrong" not in result.error

    def test_probe_legacy_says_so(self, tmp_path):
        empty = tmp_path / "config"
        empty.mkdir()
        result = probe(None, empty)
        assert result.ok is False and "legacy" in result.error


class TestAutoDetect:
    def test_first_running_server_wins(self, tmp_path):
        with SimServer(models=["second-model"]) as sim:
            cfg = _config(tmp_path, (
                "active: auto\nauto_order: [first, second]\nproviders:\n"
                f"  first:\n    base_url: \"http://127.0.0.1:{_closed_port()}/v1\"\n"
                f"  second:\n    base_url: \"{sim.v1}\"\n"
            ))
            p = resolve_provider(None, cfg)
        assert p.name == "second" and p.model == "second-model"
        assert "auto-detect" in p.source

    def test_server_with_only_embedding_models_is_skipped(self, tmp_path):
        with SimServer(models=["nomic-embed-text"]) as embed_only, \
                SimServer(models=["chat"]) as chat:
            cfg = _config(tmp_path, (
                "active: auto\nauto_order: [a, b]\nproviders:\n"
                f"  a:\n    base_url: \"{embed_only.v1}\"\n"
                f"  b:\n    base_url: \"{chat.v1}\"\n"
            ))
            assert resolve_provider(None, cfg).name == "b"

    def test_nothing_running_is_an_error_not_a_fallback(self, tmp_path):
        """No silent switch to the Ollama settings in agent.yaml."""
        from agent.config_loader import load_agent_config
        from core.config import ensure_provider, load_config
        from core.providers import NoModelServer, probe

        cfg = _config(tmp_path, (
            "active: auto\nauto_order: [a]\nproviders:\n"
            f"  a:\n    base_url: \"http://127.0.0.1:{_closed_port()}/v1\"\n"
        ))
        with pytest.raises(NoModelServer, match="No model server is running"):
            resolve_provider(None, cfg)
        with pytest.raises(NoModelServer):
            load_agent_config(str(cfg))
        with pytest.raises(NoModelServer):
            ensure_provider(load_config(str(cfg), resolve_provider=False))
        result = probe(None, cfg)
        assert not result.ok and "No model server is running" in result.error

        # Legacy remains available when asked for by name.
        assert resolve_provider("legacy", cfg) is None
        assert not load_agent_config(str(cfg), provider="legacy").provider

    def test_default_order_tries_ollama_last(self):
        from core.providers import DEFAULT_AUTO_ORDER

        assert DEFAULT_AUTO_ORDER[0] == "strata" and DEFAULT_AUTO_ORDER[-1] == "ollama"


# ---------------------------------------------------------------------------
# Strata discovery
# ---------------------------------------------------------------------------

def _strata_files(tmp_path, monkeypatch, port, instances, ready=None):
    runtime = tmp_path / "strata_runtime"
    data = tmp_path / "strata_data"
    (data / "native-instances").mkdir(parents=True, exist_ok=True)
    runtime.mkdir(exist_ok=True)
    ready_doc = {"api_state": "ready", "bound_host": "127.0.0.1", "bound_port": port,
                 "model_id": "qwen-test-model"}
    ready_doc.update(ready or {})
    (runtime / "engine.ready.json").write_text(json.dumps(ready_doc), encoding="utf-8")
    for i, doc in enumerate(instances):
        path = data / "native-instances" / f"inst{i}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))
    monkeypatch.setenv("STRATA_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("STRATA_DATA_DIR", str(data))
    providers.reset_discovery_cache()


class TestStrataDiscovery:
    def test_finds_address_key_model_and_context(self, tmp_path, monkeypatch):
        with SimServer(models=["qwen-test-model"], api_key="sk-right") as sim:
            _strata_files(tmp_path, monkeypatch, sim.port, [
                {"port": sim.port, "api_key": "sk-stale"},
                {"port": sim.port, "api_key": "sk-right",
                 "args": ["--model", "x", "--max-context", "65536"]},
                {"port": sim.port + 1, "api_key": "sk-other-port"},
            ])
            found = discover_strata(use_cache=False)
            sent = {r["headers"].get("authorization", "") for r in sim.requests}
        assert found is not None and found.auth_ok
        assert found.base_url == sim.v1
        assert found.api_key == "sk-right"
        assert found.context_window == 65536
        assert found.model == "qwen-test-model"
        assert "sk-right" not in repr(found)
        assert "Bearer sk-other-port" not in sent        # a key for another port is never tried

    def test_resolves_as_a_provider(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, "active: strata\n")
        with SimServer(models=["qwen-test-model"], api_key="sk-right",
                       context_window=131072) as sim:
            _strata_files(tmp_path, monkeypatch, sim.port,
                          [{"port": sim.port, "api_key": "sk-right"}])
            p = resolve_provider(None, cfg, resolve_model=True)
        assert (p.name, p.kind, p.base_url) == ("strata", "openai", sim.v1)
        assert p.api_key == "sk-right" and p.think is False
        assert p.model == "qwen-test-model" and p.context_window == 131072

    def test_ready_file_of_a_dead_server_is_ignored(self, tmp_path, monkeypatch):
        _strata_files(tmp_path, monkeypatch, _closed_port(), [])
        assert discover_strata(use_cache=False) is None
        cfg = _config(tmp_path, "active: strata\n")
        with pytest.raises(ProviderError, match="No running Strata"):
            resolve_provider(None, cfg)

    def test_not_ready_state_is_ignored(self, tmp_path, monkeypatch):
        with SimServer() as sim:
            _strata_files(tmp_path, monkeypatch, sim.port, [], ready={"api_state": "loading"})
            assert discover_strata(use_cache=False) is None

    def test_no_accepted_key_is_explained(self, tmp_path, monkeypatch):
        cfg = _config(tmp_path, "active: strata\n")
        with SimServer(api_key="sk-right") as sim:
            _strata_files(tmp_path, monkeypatch, sim.port,
                          [{"port": sim.port, "api_key": "sk-wrong"}])
            found = discover_strata(use_cache=False)
            assert found is not None and found.auth_ok is False and found.api_key == ""
            with pytest.raises(ProviderError, match="STRATA_API_KEY"):
                resolve_provider(None, cfg)

    def test_environment_key_is_tried_first(self, tmp_path, monkeypatch):
        with SimServer(api_key="sk-env") as sim:
            _strata_files(tmp_path, monkeypatch, sim.port,
                          [{"port": sim.port, "api_key": "sk-file"}])
            monkeypatch.setenv("STRATA_API_KEY", "sk-env")
            found = discover_strata(use_cache=False)
        assert found.api_key == "sk-env" and found.auth_ok

    def test_explicit_url_skips_discovery(self, monkeypatch):
        monkeypatch.setenv("STRATA_URL", "http://localhost:18500")
        monkeypatch.setenv("STRATA_API_KEY", "sk-explicit")
        monkeypatch.setenv("STRATA_MODEL", "pinned")
        found = discover_strata(use_cache=False)
        assert found.base_url == "http://127.0.0.1:18500/v1"
        assert (found.api_key, found.model) == ("sk-explicit", "pinned")

    def test_auto_prefers_strata_when_it_is_up(self, tmp_path, monkeypatch):
        with SimServer(models=["strata-model"], api_key="sk-right") as strata, \
                SimServer(models=["other"]) as other:
            _strata_files(tmp_path, monkeypatch, strata.port,
                          [{"port": strata.port, "api_key": "sk-right"}],
                          ready={"model_id": "strata-model"})
            cfg = _config(tmp_path, (
                "active: auto\nauto_order: [strata, other]\nproviders:\n"
                f"  other:\n    base_url: \"{other.v1}\"\n"
            ))
            p = resolve_provider(None, cfg)
        assert p.name == "strata" and p.model == "strata-model"


# ---------------------------------------------------------------------------
# set_active
# ---------------------------------------------------------------------------

class TestSetActive:
    def test_rewrites_only_the_active_line(self, tmp_path):
        cfg = _config(tmp_path, "# my notes\nactive: auto\n\nproviders:\n  # keep me\n  ollama:\n    model: x\n")
        set_active("ollama", cfg)
        text = (cfg / "providers.yaml").read_text(encoding="utf-8")
        assert "active: ollama" in text and "active: auto" not in text
        assert "# my notes" in text and "# keep me" in text and "model: x" in text
        assert not list(cfg.glob("*.tmp"))

    def test_unknown_name_is_refused_and_file_untouched(self, tmp_path):
        cfg = _config(tmp_path, "active: auto\n")
        with pytest.raises(ProviderError):
            set_active("nope", cfg)
        assert (cfg / "providers.yaml").read_text(encoding="utf-8") == "active: auto\n"

    def test_creates_the_file_when_absent(self, tmp_path):
        cfg = tmp_path / "config"
        cfg.mkdir()
        set_active("llamacpp", cfg)
        assert select_provider(None, cfg).name == "llamacpp"


# ---------------------------------------------------------------------------
# Agent configuration
# ---------------------------------------------------------------------------

class TestAgentConfig:
    def _cfg(self, tmp_path, sim, key=""):
        extra = f"    api_key: {key}\n" if key else ""
        return _config(tmp_path, (
            f"active: box\nproviders:\n  box:\n    base_url: \"{sim.v1}\"\n"
            f"    context_window: 16384\n    think: false\n{extra}"
        ))

    def test_provider_fills_the_agent_config(self, tmp_path):
        from agent.config_loader import load_agent_config

        with SimServer(models=["served"]) as sim:
            cfg = load_agent_config(str(self._cfg(tmp_path, sim, "sk-box")))
            assert (cfg.provider, cfg.backend, cfg.endpoint) == ("box", "openai", sim.v1)
            assert cfg.context_window == 16384 and cfg.think is False
            assert cfg.api_key == "sk-box"
            assert "sk-box" not in repr(cfg)

    def test_provider_that_fails_is_an_error_named_or_not(self, tmp_path):
        """The agent.yaml (Ollama) settings are never a stand-in."""
        from agent.config_loader import load_agent_config

        cfg_dir = _config(tmp_path, "active: strata\n")
        with pytest.raises(ProviderError, match="No running Strata server"):
            load_agent_config(str(cfg_dir))                 # chosen by the file
        with pytest.raises(ProviderError):
            load_agent_config(str(cfg_dir), provider="strata")
        assert not load_agent_config(str(cfg_dir), provider="legacy").provider

    def test_key_is_not_sent_to_a_different_endpoint(self, tmp_path, monkeypatch):
        from agent.config_loader import load_agent_config, override_backend, resolve_api_key

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with SimServer() as sim:
            cfg = load_agent_config(str(self._cfg(tmp_path, sim, "sk-box")))
            assert resolve_api_key(cfg) == "sk-box"
            override_backend(cfg, endpoint="http://127.0.0.1:1/v1")
            assert resolve_api_key(cfg) != "sk-box"

    def test_override_backend_drops_facts_about_the_old_server(self, tmp_path):
        from agent.config_loader import load_agent_config, override_backend

        with SimServer() as sim:
            cfg = load_agent_config(str(self._cfg(tmp_path, sim)))
            override_backend(cfg, backend="ollama", endpoint="http://127.0.0.1:11434")
        assert cfg.backend == "ollama" and cfg.endpoint == "http://127.0.0.1:11434"
        assert cfg.context_window in (0, None)

    def test_network_policy_applies_to_the_agent(self, tmp_path):
        from agent.config_loader import AgentConfig, _guard_endpoint

        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text(
            "network:\n  mode: localhost\n  allowlist: []\n", encoding="utf-8")
        remote = AgentConfig(backend="openai", endpoint="https://api.example.com/v1",
                             config_dir=str(cfg_dir))
        with pytest.raises(PermissionError, match="api.example.com"):
            _guard_endpoint(remote)
        _guard_endpoint(AgentConfig(backend="openai", endpoint="http://127.0.0.1:8080/v1",
                                    config_dir=str(cfg_dir)))
        _guard_endpoint(AgentConfig(backend="ollama", endpoint="http://localhost:11434",
                                    config_dir=str(cfg_dir)))

        (cfg_dir / "default.yaml").write_text(
            "network:\n  mode: allowlist\n  allowlist: [\"api.example.com\"]\n",
            encoding="utf-8")
        _guard_endpoint(remote)                               # now permitted
        other = AgentConfig(backend="openai", endpoint="https://elsewhere.example.org/v1",
                            config_dir=str(cfg_dir))
        with pytest.raises(PermissionError):
            _guard_endpoint(other)

    def test_anthropic_default_address_is_also_policed(self, tmp_path):
        from agent.config_loader import AgentConfig, _guard_endpoint

        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text("network:\n  mode: localhost\n", encoding="utf-8")
        with pytest.raises(PermissionError, match="anthropic"):
            _guard_endpoint(AgentConfig(backend="anthropic", endpoint="",
                                        config_dir=str(cfg_dir)))


# ---------------------------------------------------------------------------
# `jcoder provider ...`
# ---------------------------------------------------------------------------

class TestProviderCommands:
    def _invoke(self, cfg, *args):
        from cli.commands import cli

        return CliRunner().invoke(cli, ["--config-dir", str(cfg), "provider", *args])

    def test_list_shows_profiles_and_never_a_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("COLUMNS", "200")
        cfg = _config(tmp_path, (
            "active: box\nproviders:\n  box:\n    base_url: \"http://127.0.0.1:9/v1\"\n"
            "    api_key: sk-inline-secret-000\n"
        ))
        result = self._invoke(cfg, "list")
        assert result.exit_code == 0, result.output
        for name in ("box", "strata", "ollama", "llamacpp", "anthropic"):
            assert name in result.output
        assert "sk-inline-secret-000" not in result.output
        assert "Active:" in result.output and "box" in result.output

    def test_test_succeeds_against_a_running_server(self, tmp_path):
        with SimServer(models=["served-model"], context_window=8192) as sim:
            cfg = _config(tmp_path, f"active: box\nproviders:\n  box:\n    base_url: \"{sim.v1}\"\n")
            result = self._invoke(cfg, "test")
            posts = [r for r in sim.requests if r["method"] == "POST"]
        assert result.exit_code == 0, result.output
        assert "[OK]" in result.output and "served-model" in result.output
        assert "8192" in result.output
        assert not posts

    def test_test_chat_sends_one_request(self, tmp_path):
        with SimServer(models=["served-model"], default_reply={"content": "ready"}) as sim:
            cfg = _config(tmp_path, f"active: box\nproviders:\n  box:\n    base_url: \"{sim.v1}\"\n")
            result = self._invoke(cfg, "test", "--chat")
            posts = [r for r in sim.requests if r["method"] == "POST"]
        assert result.exit_code == 0, result.output
        assert "chat:" in result.output and "ready" in result.output
        assert len(posts) == 1

    def test_test_fails_with_exit_code_when_down(self, tmp_path):
        cfg = _config(tmp_path, (
            f"active: box\nproviders:\n  box:\n    base_url: \"http://127.0.0.1:{_closed_port()}/v1\"\n"
        ))
        result = self._invoke(cfg, "test")
        assert result.exit_code == 1 and "[FAIL]" in result.output

    def test_use_persists_and_rejects_unknown(self, tmp_path):
        cfg = _config(tmp_path, "active: auto\n")
        ok = self._invoke(cfg, "use", "lmstudio")
        assert ok.exit_code == 0, ok.output
        assert "active: lmstudio" in (cfg / "providers.yaml").read_text(encoding="utf-8")
        bad = self._invoke(cfg, "use", "nope")
        assert bad.exit_code == 1 and "nope" in bad.output
        assert "active: lmstudio" in (cfg / "providers.yaml").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

class TestHttpFactory:
    def test_loopback_detection(self):
        from core.http_factory import is_loopback_url

        assert is_loopback_url("http://localhost:1/v1")
        assert is_loopback_url("http://127.0.0.1:1")
        assert is_loopback_url("http://127.5.5.5:1")
        assert is_loopback_url("http://[::1]:1/")
        assert not is_loopback_url("http://localhost.evil.example:1")
        assert not is_loopback_url("https://api.example.com")
        assert not is_loopback_url("")

    def test_fast_local_url(self, monkeypatch):
        from core.http_factory import fast_local_url

        assert fast_local_url("http://localhost:11434/v1") == "http://127.0.0.1:11434/v1"
        assert fast_local_url("http://user:pw@localhost:8080/x") == "http://user:pw@127.0.0.1:8080/x"
        assert fast_local_url("https://api.example.com/v1") == "https://api.example.com/v1"
        assert fast_local_url("") == ""
        monkeypatch.setenv("JCODER_KEEP_LOCALHOST", "1")
        assert fast_local_url("http://localhost:11434/v1") == "http://localhost:11434/v1"

    def test_localhost_requests_reach_an_ipv4_server(self):
        from core.http_factory import make_client

        with SimServer(models=["m"]) as sim:
            with make_client(timeout_s=5) as client:
                response = client.get(f"http://localhost:{sim.port}/v1/models")
            host = sim.requests[-1]["headers"].get("host", "")
        assert response.status_code == 200
        assert host.startswith("localhost")            # the name is kept in the request

    def test_loopback_client_skips_tls_proxies_and_redirects(self):
        from core.http_factory import make_client

        with make_client(for_url="http://127.0.0.1:8080/v1") as local:
            assert local.follow_redirects is False
            assert local.trust_env is False
        with make_client(for_url="https://api.example.com/v1") as remote:
            assert remote.follow_redirects is True
            assert remote.trust_env is True


class TestNetworkGate:
    def test_modes(self):
        from core.network_gate import NetworkGate

        local = NetworkGate(mode="localhost")
        local.guard("http://127.0.0.1:8080/v1")
        local.guard("http://localhost:11434")
        with pytest.raises(PermissionError, match="allowlist"):
            local.guard("https://api.example.com/v1")

        listed = NetworkGate(mode="allowlist", allowlist=["api.example.com"])
        listed.guard("https://api.example.com/v1")
        with pytest.raises(PermissionError):
            listed.guard("http://127.0.0.1:1")          # not listed, not allowed
        with pytest.raises(PermissionError):
            listed.guard("https://api.example.com.evil.org/v1")

        both = NetworkGate(mode="allowlist", allowlist=["API.Example.com", "localhost"])
        both.guard("https://api.example.com/v1")
        both.guard("http://127.0.0.1:1")                # "localhost" covers loopback
        both.guard("http://[::1]:8080/v1")

        # An address is parsed, never prefix-matched.
        with pytest.raises(PermissionError):
            local.guard("http://127.0.0.1.attacker.example/v1")

        with pytest.raises(PermissionError):
            NetworkGate(mode="offline").guard("http://127.0.0.1:8080/v1")


class TestReasoningText:
    @pytest.mark.parametrize("raw,answer", [
        ("<think>plan</think>answer", "answer"),
        ("no tags", "no tags"),
        ("<think>cut off while reasoning", ""),
        ("pre-opened reasoning</think>tail", "tail"),
        ("a<think>x</think>b<think>y</think>c", "abc"),
        ("", ""),
    ])
    def test_strip(self, raw, answer):
        from core.llm_text import strip_reasoning

        assert strip_reasoning(raw) == answer

    def test_a_quoted_tag_is_text_not_reasoning(self):
        from core.llm_text import strip_reasoning

        text = "Qwen wraps its reasoning in `<think>` and `</think>` tags."
        assert strip_reasoning(text) == text

    def test_split_returns_both_parts(self):
        from core.llm_text import split_reasoning

        assert split_reasoning("<think>step 1</think>42") == ("42", "step 1")
