"""
Regression tests for cross-module fixes found during the December 2026 QA
pass: short judge calls and thinking models, the mock LLM's signature, the
local reranker model lookup, `ingest-corpus --rebuild`, and the doctor's
reranker report.
"""

import inspect
import os
import sys

import pytest
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import ModelConfig
from tests.sim_llm_server import SimServer


def _thinking_switch(request):
    return (request["body"].get("chat_template_kwargs") or {}).get("enable_thinking")


class TestVerdictCallsAndThinking:
    """A max_tokens=8 judge call must not let the model spend it reasoning."""

    def _runtime(self, sim, think):
        from core.runtime import Runtime

        cfg = ModelConfig(name="sim-chat-model", endpoint=sim.v1)
        cfg.think = think
        return Runtime(cfg, timeout=10)

    def test_short_call_turns_thinking_off_on_a_local_server(self):
        with SimServer(default_reply={"content": "0.8"}) as sim:
            runtime = self._runtime(sim, None)
            assert runtime.generate("score this", [], max_tokens=8) == "0.8"
            posts = [r for r in sim.requests if r["method"] == "POST"]
            runtime.close()
        assert _thinking_switch(posts[-1]) is False

    def test_short_call_overrides_an_explicit_thinking_on(self):
        with SimServer(default_reply={"content": "YES"}) as sim:
            runtime = self._runtime(sim, True)
            runtime.generate("judge", [], max_tokens=4)
            runtime.generate("explain at length", [], max_tokens=2048)
            posts = [r for r in sim.requests if r["method"] == "POST"]
            runtime.close()
        assert _thinking_switch(posts[0]) is False
        assert _thinking_switch(posts[1]) is True

    def test_long_call_leaves_the_server_default_alone(self):
        with SimServer() as sim:
            runtime = self._runtime(sim, None)
            runtime.generate("explain", [], max_tokens=1024)
            posts = [r for r in sim.requests if r["method"] == "POST"]
            runtime.close()
        assert "chat_template_kwargs" not in posts[-1]["body"]

    def test_hosted_api_is_not_sent_the_switch_unless_configured(self):
        from core.runtime import Runtime

        cfg = ModelConfig(name="m", endpoint="https://api.example.com/v1")
        runtime = Runtime(cfg, timeout=5)
        try:
            assert runtime._local is False
        finally:
            runtime.close()

    def test_server_that_rejects_the_switch_still_answers(self):
        with SimServer(default_reply={"content": "0.5"},
                       reject_fields=["chat_template_kwargs"]) as sim:
            runtime = self._runtime(sim, None)
            assert runtime.generate("score", [], max_tokens=8) == "0.5"
            assert runtime.generate("score", [], max_tokens=8) == "0.5"
            posts = [r for r in sim.requests if r["method"] == "POST"]
            runtime.close()
        assert len(posts) == 3          # one rejected attempt, remembered afterwards


class TestMockLLM:
    def test_accepts_everything_runtime_generate_accepts(self):
        from core.mock_backend import MockLLM
        from core.runtime import Runtime

        real = inspect.signature(Runtime.generate).parameters
        mock = inspect.signature(MockLLM.generate).parameters
        assert set(real) <= set(mock)
        out = MockLLM().generate("q", ["chunk one"], system_prompt="s",
                                 temperature=0.0, max_tokens=8)
        assert "chunk one" in out


class TestFlashRankLookup:
    def _fusion(self):
        import core.fusion as fusion

        if not fusion.HAS_FLASHRANK:
            pytest.skip("flashrank not installed")
        return fusion

    @staticmethod
    def _model(root, name):
        (root / name).mkdir()
        (root / name / "model.onnx").write_bytes(b"")

    def test_default_model_is_preferred(self, tmp_path, monkeypatch):
        fusion = self._fusion()
        monkeypatch.delenv("JCODER_FLASHRANK_MODEL", raising=False)
        monkeypatch.setenv("JCODER_FLASHRANK_CACHE", str(tmp_path))
        self._model(tmp_path, fusion._FLASHRANK_MODEL)
        self._model(tmp_path, "ms-marco-MiniLM-L-12-v2")
        assert fusion.flashrank_model_location() == (fusion._FLASHRANK_MODEL, str(tmp_path))

    def test_a_cached_alternative_is_used(self, tmp_path, monkeypatch):
        fusion = self._fusion()
        monkeypatch.delenv("JCODER_FLASHRANK_MODEL", raising=False)
        monkeypatch.setenv("JCODER_FLASHRANK_CACHE", str(tmp_path))
        self._model(tmp_path, "ms-marco-MiniLM-L-12-v2")
        assert fusion.flashrank_model_location()[0] == "ms-marco-MiniLM-L-12-v2"

    def test_an_empty_model_folder_is_not_a_model(self, tmp_path, monkeypatch):
        fusion = self._fusion()
        monkeypatch.delenv("JCODER_FLASHRANK_MODEL", raising=False)
        monkeypatch.setenv("JCODER_FLASHRANK_CACHE", str(tmp_path))
        (tmp_path / fusion._FLASHRANK_MODEL).mkdir()          # interrupted download
        assert fusion.flashrank_model_location()[0] == ""
        self._model(tmp_path, "ms-marco-MiniLM-L-12-v2")
        assert fusion.flashrank_model_location()[0] == "ms-marco-MiniLM-L-12-v2"

    def test_named_model_must_exist_and_nothing_is_downloaded(self, tmp_path, monkeypatch):
        fusion = self._fusion()
        monkeypatch.setenv("JCODER_FLASHRANK_CACHE", str(tmp_path))
        monkeypatch.setenv("JCODER_FLASHRANK_MODEL", "not-on-disk")
        self._model(tmp_path, "ms-marco-MiniLM-L-12-v2")
        assert fusion.flashrank_model_location()[0] == ""

        built = []
        monkeypatch.setattr(fusion, "Ranker", lambda **kw: built.append(kw) or object())
        monkeypatch.setattr(fusion, "_FLASHRANK_RANKER", None)
        monkeypatch.setattr(fusion, "_FLASHRANK_UNAVAILABLE", False)
        assert fusion._get_flashrank() is None
        assert built == []

    def test_loader_builds_the_model_it_found(self, tmp_path, monkeypatch):
        fusion = self._fusion()
        monkeypatch.delenv("JCODER_FLASHRANK_MODEL", raising=False)
        monkeypatch.setenv("JCODER_FLASHRANK_CACHE", str(tmp_path))
        self._model(tmp_path, "ms-marco-MiniLM-L-12-v2")
        built = []
        sentinel = object()
        monkeypatch.setattr(fusion, "Ranker", lambda **kw: built.append(kw) or sentinel)
        monkeypatch.setattr(fusion, "_FLASHRANK_RANKER", None)
        monkeypatch.setattr(fusion, "_FLASHRANK_UNAVAILABLE", False)
        monkeypatch.setattr(fusion, "_FLASHRANK_LOADED", "")
        assert fusion._get_flashrank() is sentinel
        assert built == [{"model_name": "ms-marco-MiniLM-L-12-v2", "cache_dir": str(tmp_path)}]


class TestIngestRebuildFlag:
    @pytest.mark.parametrize("command,method", [
        ("docs", "ingest_markdown_docs"), ("code", "ingest_code_files"),
    ])
    @pytest.mark.parametrize("flag,expected", [
        ([], True), (["--resume"], True), (["--rebuild"], False),
    ])
    def test_flag_reaches_the_pipeline(self, tmp_path, monkeypatch, command, method,
                                       flag, expected):
        import cli.ingest_cmd as ingest_cmd
        from cli.commands import cli

        calls = {}

        class FakePipeline:
            def _record(self, *args, **kwargs):
                calls.update(kwargs)
                raise RuntimeError("stop after recording")

            ingest_markdown_docs = _record
            ingest_code_files = _record

        monkeypatch.setattr(ingest_cmd, "_make_pipeline",
                            lambda *a, **k: (FakePipeline(), None))
        src = tmp_path / "src"
        src.mkdir()
        result = CliRunner().invoke(
            cli, ["ingest-corpus", command, str(src), "--fts5-only", *flag])
        assert calls.get("resume") is expected, result.output


class TestEntropySecretsAreRedacted:
    def test_secret_found_only_by_entropy_is_removed_from_the_text(self):
        from ingestion.pii_scanner import PIIScanner

        secret = "qZ8vT1xL0pW3nR7yKd5HsJ2mU9cB4eGfA6"
        text = 'config = {\n  "blob": "%s",\n  "name": "ok"\n}\n' % secret
        result = PIIScanner(redact=True).scan(text)
        assert [f.pattern_name for f in result.findings] == ["high_entropy"]
        assert secret not in result.clean_text
        assert '"name": "ok"' in result.clean_text       # the rest is untouched
        assert secret not in repr(result.findings)

    def test_scan_only_mode_leaves_text_alone(self):
        from ingestion.pii_scanner import PIIScanner

        text = 'k = "qZ8vT1xL0pW3nR7yKd5HsJ2mU9cB4eGfA6"\n'
        assert PIIScanner(redact=False).scan(text).clean_text == text


class TestIndexSaveIsAtomic:
    def _engine(self, tmp_path):
        from core.config import StorageConfig
        from core.index_engine import IndexEngine

        storage = StorageConfig(data_dir=str(tmp_path), index_dir=str(tmp_path / "idx"))
        return IndexEngine(8, storage, sparse_only=True)

    def test_failed_save_keeps_the_previous_metadata(self, tmp_path, monkeypatch):
        import json as json_mod

        import core.index_engine as index_engine

        engine = self._engine(tmp_path)
        engine.metadata = [{"id": "a", "content": "alpha", "source_path": "a.py"}]
        engine.save("demo")
        meta = tmp_path / "idx" / "demo.meta.json"
        before = meta.read_text(encoding="utf-8")

        engine.metadata = [{"id": "b", "content": "beta", "source_path": "b.py"}]

        def boom(obj, fh):
            fh.write('[{"id": "b", "cont')            # a partial write, then failure
            raise OSError("disk full")

        monkeypatch.setattr(index_engine.json, "dump", boom)
        with pytest.raises(OSError):
            engine.save("demo")
        monkeypatch.undo()
        assert meta.read_text(encoding="utf-8") == before
        assert json_mod.loads(before)[0]["id"] == "a"
        assert not list((tmp_path / "idx").glob("*.tmp"))
        engine.close()


# ---------------------------------------------------------------------------
# Late owner fixes reported by the reviewers
# ---------------------------------------------------------------------------

class TestReasoningTagFollowedByCodeFence:
    FENCE = "`" * 3

    def test_answer_that_starts_with_a_code_fence_is_kept(self):
        from core.llm_text import split_reasoning

        raw = f"<think>plan</think>{self.FENCE}python\ndef f(): ...\n{self.FENCE}"
        answer, reasoning = split_reasoning(raw)
        assert answer == f"{self.FENCE}python\ndef f(): ...\n{self.FENCE}"
        assert reasoning == "plan"

    def test_pre_opened_reasoning_followed_by_a_fence(self):
        from core.llm_text import split_reasoning

        raw = f"plan first</think>{self.FENCE}py\nx = 1\n{self.FENCE}"
        assert split_reasoning(raw) == (f"{self.FENCE}py\nx = 1\n{self.FENCE}", "plan first")

    def test_a_quoted_tag_is_still_text(self):
        from core.llm_text import strip_reasoning

        for text in ("Qwen wraps reasoning in `<think>` and `</think>` tags.",
                     'the tag "</think>" ends it'):
            assert strip_reasoning(text) == text


class TestFederatedScoresAreNotRelevance:
    def _orchestrator(self, chunks):
        from unittest.mock import MagicMock

        from core.smart_orchestrator import SmartOrchestrator

        retriever = MagicMock()
        retriever.retrieve.return_value = chunks
        runtime = MagicMock()
        runtime.generate.return_value = "grounded answer"
        return SmartOrchestrator(retriever=retriever, runtime=runtime,
                                 open_knowledge_fallback=True), runtime

    def test_rank_fusion_hits_are_used_not_discarded(self):
        # 1/61 is the best score federated search can give one index's top hit.
        chunks = [{"content": "def sort(xs): return sorted(xs)", "source_path": "s.py",
                   "federated_score": 1 / 61, "score_kind": "rank_fusion"}]
        orch, runtime = self._orchestrator(chunks)
        result = orch.answer("How do I sort a list?")
        assert result.retrieval_strategy != "open_knowledge_fallback"
        assert "Open Knowledge Mode" not in result.answer
        # chunks reach the model numbered and labelled with their source
        assert runtime.generate.call_args[0][1] == [
            "[1] s.py\ndef sort(xs): return sorted(xs)"]

    def test_a_real_relevance_score_still_triggers_the_fallback(self):
        orch, _runtime = self._orchestrator(
            [{"content": "noise", "source_path": "n.py", "score": 0.05}])
        assert orch.answer("q").retrieval_strategy == "open_knowledge_fallback"

    def test_both_federated_adapters_label_their_scores(self, tmp_path):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from agent.bridge import _FederatedRetrieverAdapter
        from core.retrieval_engine import RetrievalEngine

        hit = SimpleNamespace(content="c", source="s.py", index_name="idx",
                              score=1 / 61, metadata={"id": "a"}, chunk_id="a")
        federated = MagicMock()
        federated.search.return_value = [hit]

        engine = RetrievalEngine.__new__(RetrievalEngine)
        engine.federated, engine.top_k, engine.reranker = federated, 5, None
        engine.rerank_top_n = 5
        assert engine._retrieve_federated("q")[0]["score_kind"] == "rank_fusion"

        adapter = _FederatedRetrieverAdapter.__new__(_FederatedRetrieverAdapter)
        adapter._federated, adapter._top_k = federated, 5
        assert adapter.retrieve("q")[0]["score_kind"] == "rank_fusion"
