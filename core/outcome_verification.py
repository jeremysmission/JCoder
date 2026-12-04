"""Host-supplied outcome evidence, separate from model confidence/completion.

This protocol records an explicit trust decision by the caller. An ``independent``
flag is an attestation, not a mathematical or cryptographic proof. A model's own
reflection, fluent answer, tool-call success, or bare boolean is not such evidence.
Verifiers should check the actual task artifacts against protected expectations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from typing import Callable, Literal

log = logging.getLogger(__name__)
Verdict = Literal["passed", "failed", "unknown"]


@dataclass(frozen=True)
class OutcomeEvidence:
    verdict: Verdict = "unknown"
    verifier_id: str = ""
    independent: bool = False
    details: str = ""
    artifacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.verdict not in ("passed", "failed", "unknown"):
            raise ValueError("Unsupported outcome verdict")
        if type(self.independent) is not bool:
            raise TypeError("independent must be a boolean attestation")
        if not isinstance(self.verifier_id, str) or not isinstance(self.details, str):
            raise TypeError("Verifier identity and details must be strings")
        if isinstance(self.artifacts, (str, bytes)) or any(
            not isinstance(path, str) for path in self.artifacts
        ):
            raise TypeError("Artifacts must be a sequence of path/identity strings")
        object.__setattr__(self, "artifacts", tuple(self.artifacts))

    @property
    def reward(self) -> float | None:
        """Determinate correctness reward; unknown is neither success nor failure."""
        if not self.independent or not self.verifier_id.strip():
            return None
        if self.verdict == "passed":
            return 1.0
        if self.verdict == "failed":
            return 0.0
        return None

    def to_dict(self) -> dict:
        return asdict(self)


OutcomeVerifier = Callable[..., OutcomeEvidence]


def verified_reward(evidence: object) -> float | None:
    """Ignore untyped dictionaries, mock attributes and model-produced booleans."""
    return evidence.reward if isinstance(evidence, OutcomeEvidence) else None


def load_stored_evidence(raw: object) -> OutcomeEvidence:
    """Decode trusted persistence only; this is not a live verifier boundary.

    Missing/legacy/malformed metadata remains unknown. Callers must never use
    this decoder to turn model-produced dictionaries into host attestations.
    Live callbacks and reward consumers continue to require OutcomeEvidence.
    """
    if isinstance(raw, OutcomeEvidence):
        return raw
    if raw is None:
        return OutcomeEvidence()
    try:
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, dict):
            return OutcomeEvidence(**raw)
    except (TypeError, ValueError):
        pass
    return OutcomeEvidence(details="Unusable stored verification")


def evaluate_outcome(
    verifier: OutcomeVerifier | None, *args, **kwargs
) -> OutcomeEvidence:
    """Run an optional host verifier; unavailable/broken verification is unknown."""
    if verifier is None:
        return OutcomeEvidence(details="No independent outcome verifier configured")
    try:
        evidence = verifier(*args, **kwargs)
    except Exception as error:
        # Do not copy arbitrary exception payloads (possibly source/secrets) into
        # durable learning stores. The host can log diagnostics separately.
        log.warning("Outcome verifier raised %s", type(error).__name__)
        return OutcomeEvidence(details=f"Verifier raised {type(error).__name__}")
    if not isinstance(evidence, OutcomeEvidence):
        return OutcomeEvidence(details="Verifier did not return typed outcome evidence")
    return evidence
