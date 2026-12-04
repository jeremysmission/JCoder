"""
Embedding engine behaviour that depends on the machine it runs on: which
device is chosen, what happens without a server or without a cached model,
and that one model is never loaded twice.  No model is loaded here.
"""

import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import ModelConfig
from core.embedding_engine import DualEmbeddingEngine, EmbeddingEngine
from tests.sim_llm_server import SimServer


def _cfg(endpoint, **kw):
    return ModelConfig(name="nomic-embed-text", endpoint=endpoint, dimension=8, **kw)


@pytest.fixture(autouse=True)
def _http_only(monkeypatch):
    monkeypatch.setenv("JCODER_FORCE_OLLAMA_EMBED", "1")
    monkeypatch.delenv("JCODER_EMBED_DEVICE", raising=False)
    EmbeddingEngine._unloadable.clear()


class TestHttpTier:
    def test_embeds_over_http_with_api_key(self):
        with SimServer(api_key="sk-embed") as sim:
            with EmbeddingEngine(_cfg(sim.v1, api_key="sk-embed")) as eng:
                vecs = eng.embed(["alpha", "beta"])
            req = sim.requests[-1]
        assert vecs.shape == (2, 8)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
        assert req["headers"]["authorization"] == "Bearer sk-embed"
        assert req["body"] == {"model": "nomic-embed-text", "input": ["alpha", "beta"]}

    def test_no_key_sends_no_auth_header(self):
        with SimServer() as sim:
            with EmbeddingEngine(_cfg(sim.v1)) as eng:
                eng.embed(["x"])
            assert "authorization" not in sim.requests[-1]["headers"]

    def test_localhost_endpoint(self):
        with SimServer() as sim:
            with EmbeddingEngine(_cfg(f"http://localhost:{sim.port}/v1")) as eng:
                assert eng.embed_single("x").shape == (8,)

    def test_empty_input(self):
        with EmbeddingEngine(_cfg("http://127.0.0.1:9/v1")) as eng:
            assert eng.embed([]).shape == (0, 8)

    def test_forced_http_never_falls_back_to_cpu(self, monkeypatch):
        called = []
        monkeypatch.setattr(EmbeddingEngine, "_try_init_direct_cpu",
                            lambda self: called.append(1) or True)
        with EmbeddingEngine(_cfg("http://127.0.0.1:9/v1")) as eng:
            with pytest.raises(Exception):
                eng.embed(["x"])
        assert called == []


class TestCpuFallback:
    """No usable embedding server -> in-process CPU, tried exactly once."""

    @pytest.fixture(autouse=True)
    def _allow_local(self, monkeypatch):
        monkeypatch.delenv("JCODER_FORCE_OLLAMA_EMBED", raising=False)
        # Keep the constructor off the GPU and off the model loader.
        monkeypatch.setattr(EmbeddingEngine, "_try_init_direct_cuda", lambda self: None)

    def _fake_cpu(self, monkeypatch, ok=True):
        calls = []

        def fake_init(engine):
            calls.append(1)
            if ok:
                engine._use_onnx_cpu = True
                engine._direct_model = types.SimpleNamespace(
                    encode=lambda texts, **_k: np.ones((len(texts), 8), dtype=np.float32))
            return ok
        monkeypatch.setattr(EmbeddingEngine, "_try_init_direct_cpu", fake_init)
        return calls

    def test_route_missing_like_strata_falls_back(self, monkeypatch):
        calls = self._fake_cpu(monkeypatch)
        with SimServer() as sim:
            # The simulator has /v1/embeddings; an origin without /v1 has no
            # such route (404), which is what a chat-only server answers.
            with EmbeddingEngine(_cfg(sim.origin + "/nope")) as eng:
                assert eng.embed(["a", "b"]).shape == (2, 8)
                assert eng.embed(["c"]).shape == (1, 8)
                posts = [r for r in sim.requests if r["method"] == "POST"]
        assert calls == [1]
        assert len(posts) == 1          # the server is not asked again

    def test_nothing_listening_falls_back(self, monkeypatch):
        calls = self._fake_cpu(monkeypatch)
        with EmbeddingEngine(_cfg("http://127.0.0.1:9/v1")) as eng:
            assert eng.embed(["a"]).shape == (1, 8)
        assert calls == [1]

    def test_fallback_unavailable_reraises_and_is_not_retried(self, monkeypatch):
        calls = self._fake_cpu(monkeypatch, ok=False)
        with EmbeddingEngine(_cfg("http://127.0.0.1:9/v1")) as eng:
            for _ in range(3):
                with pytest.raises(Exception):
                    eng.embed(["a"])
        assert calls == [1]

    def test_fallback_can_be_switched_off(self, monkeypatch):
        calls = self._fake_cpu(monkeypatch)
        monkeypatch.setenv("JCODER_EMBED_CPU_FALLBACK", "0")
        with EmbeddingEngine(_cfg("http://127.0.0.1:9/v1")) as eng:
            with pytest.raises(Exception):
                eng.embed(["a"])
        assert calls == []

    def test_explicit_cpu_device_loads_in_process(self, monkeypatch):
        calls = self._fake_cpu(monkeypatch)
        monkeypatch.setenv("JCODER_EMBED_DEVICE", "cpu")
        with EmbeddingEngine(_cfg("http://127.0.0.1:9/v1")) as eng:
            assert eng.embed(["a"]).shape == (1, 8)
        assert calls == [1]


class TestDevicePick:
    def _torch(self, count):
        return types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: count))

    def _pick(self, monkeypatch, count, free, env=None, visible=None):
        monkeypatch.setattr(EmbeddingEngine, "_free_vram_mb", staticmethod(lambda: free))
        if visible is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        if env:
            monkeypatch.setenv("JCODER_EMBED_DEVICE", env)
        eng = EmbeddingEngine(_cfg("http://127.0.0.1:9/v1"))
        try:
            return eng._pick_cuda_device(self._torch(count))
        finally:
            eng.close()

    def test_visible_devices_remaps_physical_indexes(self, monkeypatch):
        # Physical card 1 is the only one visible, so torch calls it cuda:0.
        free = {0: 300, 1: 20000}
        assert self._pick(monkeypatch, 1, free, visible="1") == "cuda:0"
        # ...and when the visible card is the full one, stay off the GPU.
        assert self._pick(monkeypatch, 1, free, visible="0") is None
        assert self._pick(monkeypatch, 1, free, env="cuda:0", visible="0") is None

    def test_uuid_visible_devices_skips_the_check(self, monkeypatch):
        assert self._pick(monkeypatch, 1, {0: 300}, visible="GPU-8f1c2a") == "cuda:0"

    def test_two_gpus_prefers_second(self, monkeypatch):
        assert self._pick(monkeypatch, 2, {0: 20000, 1: 20000}) == "cuda:1"

    def test_single_gpu_machine_uses_cuda0(self, monkeypatch):
        assert self._pick(monkeypatch, 1, {0: 20000}) == "cuda:0"

    def test_full_second_gpu_uses_first(self, monkeypatch):
        assert self._pick(monkeypatch, 2, {0: 9000, 1: 300}) == "cuda:0"

    def test_all_gpus_full_stays_off_gpu(self, monkeypatch):
        assert self._pick(monkeypatch, 2, {0: 400, 1: 300}) is None

    def test_explicit_device_is_honoured(self, monkeypatch):
        assert self._pick(monkeypatch, 2, {0: 20000, 1: 20000}, "cuda:0") == "cuda:0"

    def test_explicit_full_device_is_not_silently_swapped(self, monkeypatch):
        assert self._pick(monkeypatch, 2, {0: 300, 1: 20000}, "cuda:0") is None

    def test_explicit_missing_device_picks_automatically(self, monkeypatch):
        assert self._pick(monkeypatch, 1, {0: 20000}, "cuda:1") == "cuda:0"

    def test_unknown_free_memory_does_not_block(self, monkeypatch):
        assert self._pick(monkeypatch, 2, {}) == "cuda:1"

    def test_no_gpu(self, monkeypatch):
        assert self._pick(monkeypatch, 0, {}) is None


class TestModelLoading:
    def test_cache_miss_offline_fails_fast_and_is_remembered(self, monkeypatch):
        attempts = []

        class FakeST:
            def __init__(self, name, **kwargs):
                attempts.append(kwargs.get("local_files_only", False))
                raise OSError("couldn't find them in the cached files.")

        monkeypatch.setitem(sys.modules, "sentence_transformers",
                            types.SimpleNamespace(SentenceTransformer=FakeST))
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        eng = EmbeddingEngine(_cfg("http://127.0.0.1:9/v1"))
        try:
            for _ in range(2):
                with pytest.raises(RuntimeError, match="hf download"):
                    eng._load_sentence_transformer("org/model", device="cpu")
        finally:
            eng.close()
        assert attempts == [True]       # cache only, never the network; once

    def test_cached_model_loads_without_network(self, monkeypatch):
        seen = {}

        class FakeST:
            def __init__(self, name, **kwargs):
                seen.update(kwargs, name=name)

        monkeypatch.setitem(sys.modules, "sentence_transformers",
                            types.SimpleNamespace(SentenceTransformer=FakeST))
        eng = EmbeddingEngine(_cfg("http://127.0.0.1:9/v1"))
        try:
            eng._load_sentence_transformer("org/model", device="cpu")
        finally:
            eng.close()
        assert seen["local_files_only"] is True and seen["device"] == "cpu"

    def test_unreachable_hub_is_not_retried_for_minutes(self, monkeypatch):
        class FakeST:
            def __init__(self, name, **kwargs):
                if not kwargs.get("local_files_only"):
                    raise AssertionError("download must not be attempted")
                raise OSError("not cached")

        monkeypatch.setitem(sys.modules, "sentence_transformers",
                            types.SimpleNamespace(SentenceTransformer=FakeST))
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setattr(EmbeddingEngine, "_hf_reachable", staticmethod(lambda: False))
        eng = EmbeddingEngine(_cfg("http://127.0.0.1:9/v1"))
        try:
            with pytest.raises(RuntimeError, match="cannot be reached"):
                eng._load_sentence_transformer("org/model2", device="cpu")
        finally:
            eng.close()


class TestDualEngineSharing:
    def test_same_model_for_code_and_text_is_one_engine(self):
        with SimServer() as sim:
            with DualEmbeddingEngine(_cfg(sim.v1)) as dual:
                assert dual._text_engine is dual._code_engine
                assert dual._code_ok and dual._text_ok
                out = dual.embed(["def f(): pass", "plain prose about cats"])
            probes = [r for r in sim.requests if r["method"] == "POST"
                      and r["body"]["input"] == ["probe"]]
        assert out.shape == (2, 8)
        assert len(probes) == 1          # probed once, not once per role

    def test_different_models_get_separate_engines(self):
        with SimServer() as sim:
            cfg = _cfg(sim.v1, code_model="code-embed", text_model="text-embed")
            with DualEmbeddingEngine(cfg) as dual:
                assert dual._text_engine is not dual._code_engine
                dual.embed(["x"], content_type="code")
                assert sim.requests[-1]["body"]["model"] == "code-embed"
                dual.embed(["x"], content_type="text")
                assert sim.requests[-1]["body"]["model"] == "text-embed"
