"""Completion, self-confidence, missing evidence and checked failure differ."""
import pytest

from core.outcome_verification import OutcomeEvidence, evaluate_outcome, load_stored_evidence, verified_reward


def test_only_identified_independent_determinate_evidence_has_a_reward():
    assert verified_reward(OutcomeEvidence("passed", "heldout-v1", True)) == 1.0
    assert verified_reward(OutcomeEvidence("failed", "heldout-v1", True)) == 0.0
    for evidence in [None, True, {"verdict": "passed"}, OutcomeEvidence(),
                     OutcomeEvidence("passed", "self-reflection"),
                     OutcomeEvidence("passed", "", True),
                     OutcomeEvidence("unknown", "unavailable-test", True)]:
        assert verified_reward(evidence) is None


def test_broken_or_untyped_verification_stays_unknown():
    assert evaluate_outcome(None).reward is None
    assert evaluate_outcome(lambda: True).reward is None
    def unavailable():
        raise RuntimeError("private payload must not become a stored lesson")
    result = evaluate_outcome(unavailable)
    assert result.reward is None and "private payload" not in result.details


def test_verifier_receives_task_artifacts_and_preserves_evidence():
    def verifier(task, artifact):
        assert task == "calculate" and artifact == 4
        return OutcomeEvidence("passed", "independent-equation-v2", True,
                               "checked forward and inverse", ["derivation.json"])
    result = evaluate_outcome(verifier, "calculate", 4)
    assert result.reward == 1 and result.artifacts == ("derivation.json",)
    assert result.to_dict()["verifier_id"] == "independent-equation-v2"


def test_malformed_evidence_cannot_implicitly_become_trusted():
    with pytest.raises(ValueError):
        OutcomeEvidence("mostly right")
    with pytest.raises(TypeError):
        OutcomeEvidence("passed", "test", "false")
    with pytest.raises(TypeError):
        OutcomeEvidence(artifacts="not-a-sequence-of-paths")


@pytest.mark.parametrize("verdict,reward", [("passed", 1.0), ("failed", 0.0)])
def test_stored_decoder_roundtrips_only_recorded_evidence_without_changing_live_boundary(verdict, reward):
    import json
    evidence = OutcomeEvidence(verdict, "persisted-host-check", True, "configured scope", ("artifact-hash",))
    for raw in (evidence, evidence.to_dict(), json.dumps(evidence.to_dict())):
        assert load_stored_evidence(raw) == evidence
        assert load_stored_evidence(raw).reward == reward
    assert verified_reward(evidence.to_dict()) is None
