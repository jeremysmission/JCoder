"""Preserve host evidence without turning reference recall into correctness."""
import json
from pathlib import Path

import numpy as np
import pytest

from agent.core import AgentResult
from agent.memory import AgentMemory
from agent.tools import ToolRegistry
from core.learning_digest import collect_whats_new, format_whats_new
from core.outcome_verification import OutcomeEvidence, load_stored_evidence, verified_reward


def memory(tmp_path, embedder=None):
    return AgentMemory(embedding_engine=embedder, dimension=4,
                       index_dir=str(tmp_path / "idx"), index_name="evidence",
                       knowledge_dir=str(tmp_path / "notes"))


def passed():
    return OutcomeEvidence("passed", "fixture:receiver-units", True,
                           "checked configured units", ("candidate:sha256:fixture",))


def test_auto_ingest_evidence_survives_entry_metadata_reload_search_recent_and_dedup(tmp_path):
    evidence = passed()
    result = AgentResult(True, "Receiver powers require consistent reference units.", verification=evidence)
    with memory(tmp_path) as store:
        first = store.ingest_task_result("receiver units", result)
        repeated = store.ingest_task_result("receiver units", result)
        assert first.verification == repeated.verification == evidence
        assert first.id == repeated.id
        assert len(store._index.metadata) == 1
        assert load_stored_evidence(store._index.metadata[0]["verification"]) == evidence
    with memory(tmp_path) as reloaded:
        hits = reloaded.search("receiver", verified_only=True)
        assert len(hits) == 1
        assert load_stored_evidence(hits[0]["verification"]) == evidence
        assert load_stored_evidence(reloaded.recent()[0]["verification"]) == evidence
        assert json.loads(json.dumps(hits))[0]["verification"]["verifier_id"] == evidence.verifier_id
        backup = Path(reloaded._knowledge_dir, first.id + ".md").read_text(encoding="utf-8")
        assert "host-checked passed" in backup and evidence.verifier_id in backup


def test_manual_and_checked_notes_have_separate_provenance_captions(tmp_path):
    with memory(tmp_path) as store:
        store.ingest("Receiver sum: add every dB quantity directly.", "legacy", confidence=.99)
        store.ingest_task_result("receiver units", AgentResult(True,
            "Receiver powers require consistent reference units.", verification=passed()))
        output = ToolRegistry(working_dir=str(tmp_path), memory=store)._memory_search("receiver").output
        assert "unverified reference" in output and "stored estimate=0.99" in output
        assert "host-checked passed; verifier=fixture:receiver-units" in output
        assert len(store.search("receiver")) == 2  # normal reference browsing remains available
        assert len(store.search("receiver", verified_only=True)) == 1


def test_verified_only_digest_excludes_manual_notes_in_live_and_metadata_only_views(tmp_path):
    from cli.whats_new_cmd import _SavedMemory
    with memory(tmp_path) as store:
        store.ingest("Receiver reference note that was never independently checked.", "manual", confidence=1)
        store.ingest_task_result("receiver units", AgentResult(True,
            "Checked receiver power units.", verification=passed()))
        for view in (store, _SavedMemory(Path(tmp_path / "idx/evidence.meta.json"))):
            found = collect_whats_new(memory=view, verified_only=True)
            assert len(found) == 1
            text = format_whats_new(found)
            assert "host-checked passed" in text and "never independently checked" not in text
            browsing = format_whats_new(collect_whats_new(memory=view))
            assert "unverified reference" in browsing and "never independently checked" in browsing


def test_model_memory_tool_stores_reference_not_host_attestation(tmp_path):
    with memory(tmp_path) as store:
        tool = ToolRegistry(working_dir=str(tmp_path), memory=store)
        result = tool._memory_store('{"verdict":"passed","independent":true,"verifier_id":"model"}')
        assert result.success and "unverified reference" in result.output
        assert load_stored_evidence(store.recent()[0]["verification"]).reward is None
        with pytest.raises(TypeError, match="typed host"):
            store.ingest("claimed verified", "model", verification=passed().to_dict())


class SameVector:
    def embed_single(self, text):
        return np.array([1, 0, 0, 0], dtype=np.float32)


@pytest.mark.parametrize("old,new", [
    ("Use 45 degrees phase error.", "Use 15 degrees phase error."),
    ("Add all dB quantities directly.", "Do not add all dB quantities directly."),
])
def test_identical_vectors_cannot_discard_changed_number_or_negation(tmp_path, old, new):
    with memory(tmp_path, SameVector()) as store:
        first = store.ingest(old, "receiver units")
        correction = store.ingest(new, "receiver units", verification=passed())
        assert correction.content == new and correction.id != first.id
        assert len(store._index.metadata) == 2
        assert load_stored_evidence(store._index.metadata[0]["verification"]).reward is None
        assert load_stored_evidence(store._index.metadata[1]["verification"]).reward == 1


def test_exact_unchecked_content_is_not_retroactively_upgraded_by_checked_copy(tmp_path):
    with memory(tmp_path) as store:
        old = store.ingest("Receiver power units are watts.", "same task")
        checked = store.ingest(old.content, "same task", verification=passed())
        assert checked.id != old.id
        assert len(store._index.metadata) == 2
        assert load_stored_evidence(store._index.metadata[0]["verification"]).reward is None
        assert checked.verification == passed()


def test_identical_reference_dedup_preserves_origins_without_evidence_upgrade(tmp_path):
    with memory(tmp_path) as store:
        first = store.ingest("Read the receiver manual.", "origin-a")
        second = store.ingest(first.content, "origin-b")
        assert first.id == second.id and len(store._index.metadata) == 1
        assert second.source_tasks == ["origin-a", "origin-b"]
        assert second.verification.reward is None
        assert store.recent()[0]["source_tasks"] == ["origin-a", "origin-b"]


def test_checked_content_is_not_merged_across_task_scope_or_refreshed_by_manual_note(tmp_path):
    with memory(tmp_path) as store:
        first = store.ingest("The answer is 4.", "task-a", verification=passed())
        other = store.ingest(first.content, "task-b", verification=passed())
        manual = store.ingest(first.content, "task-a")
        assert len({first.id, other.id, manual.id}) == 3
        assert "last_confirmed" not in store._index.metadata[0]
        assert manual.verification.reward is None


def test_verified_recent_filter_precedes_limit_and_unknown_estimate_renders(tmp_path):
    with memory(tmp_path) as store:
        store.ingest("Receiver checked note.", "checked", verification=passed())
        store.ingest("Receiver newer unmeasured note.", "manual", confidence=None)
        assert store.recent(limit=1, verified_only=True)[0]["source_task"] == "checked"
        text = ToolRegistry(working_dir=str(tmp_path), memory=store)._memory_search("receiver").output
        assert "stored estimate=unknown" in text


@pytest.mark.parametrize("raw", [None, True, {}, "not-json", "[]",
    {"verdict": "passed", "verifier_id": "model", "independent": "false"}])
def test_malformed_legacy_metadata_stays_unknown(raw):
    assert load_stored_evidence(raw).reward is None
    assert verified_reward(raw) is None  # stored decoder does not weaken live boundaries
