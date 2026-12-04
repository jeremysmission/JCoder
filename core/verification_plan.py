"""Optional host-owned checks for one task; no model judge or shell parsing.

This is an auditable execution contract for trusted local checks, not a hostile
code sandbox. A passing check only establishes the expectations that it tests.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from core.outcome_verification import OutcomeEvidence


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class VerificationPlan:
    """Load before an agent run; detect changed plan/check files before credit."""
    def __init__(self, path: str | Path, *, task: str, workspace: str | Path):
        self.path = Path(path).expanduser().resolve()
        raw = self.path.read_bytes()
        if len(raw) > 100_000:
            raise ValueError("Verification plan exceeds 100 KB")
        data = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Expected verification plan version 1")
        if not task.strip() or data.get("task") != task:
            raise ValueError("Verification plan must name this exact task")
        self.task = task
        self.workspace = Path(workspace).expanduser().resolve()
        if not self.workspace.is_dir():
            raise ValueError("Verification workspace must already be a directory")
        self.verifier_id = data.get("verifier_id")
        if not isinstance(self.verifier_id, str) or not self.verifier_id.strip():
            raise ValueError("Verification plan requires verifier_id")
        command = data.get("command")
        if not isinstance(command, list) or not command or any(not isinstance(s, str) or not s for s in command):
            raise ValueError("Verification command must be a nonempty argv list")
        self.command = tuple(sys.executable if s == "{python}" else
                             str(self.workspace) if s == "{workspace}" else
                             s.replace("{plan_dir}", str(self.path.parent)) for s in command)
        self.timeout = data.get("timeout_seconds", 60)
        if type(self.timeout) not in (float, int) or not math.isfinite(self.timeout) or not 0 < self.timeout <= 300:
            raise ValueError("Verification timeout must be finite, in (0, 300]")
        protected = data.get("protected_files")
        if not isinstance(protected, list) or not protected:
            raise ValueError("Verification plan requires protected check files")
        self.identities: list[tuple[Path, Path, str]] = []
        self.plan_digest = hashlib.sha256(raw).hexdigest()
        self.identities.append((self.path, self.path, self.plan_digest))
        for entry in protected:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"]:
                raise ValueError("Invalid protected check file")
            digest = entry.get("sha256", "")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
                raise ValueError("Protected checks need full SHA256 hashes")
            logical = (self.path.parent / entry["path"]).absolute()
            physical = logical.resolve()
            if physical == self.path:
                raise ValueError("The plan itself is not an executable check file")
            self.identities.append((logical, physical, digest.lower()))
        if not self._intact():
            raise ValueError("Verification plan/check hash mismatch or unreadable file")

    def _intact(self) -> bool:
        try:
            return all(logical.resolve() == physical and _digest(logical) == digest
                       for logical, physical, digest in self.identities)
        except (OSError, RuntimeError):
            return False

    def __call__(self, task: str, result: object) -> OutcomeEvidence:
        artifacts = tuple(f"sha256:{digest}:{logical.name}" for logical, _, digest in self.identities)
        def evidence(verdict="unknown", detail=""):
            return OutcomeEvidence(verdict, self.verifier_id, True, detail, artifacts)
        if task != self.task or not self._intact():
            return evidence(detail="Task mismatch or verification plan/check changed")
        try:
            # Output strings never determine the verdict. The trusted checker
            # owns the documented 0=pass, 1=fail, other=unknown exit contract.
            completed = subprocess.run(self.command, cwd=self.workspace, shell=False,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=self.timeout)
        except (OSError, subprocess.TimeoutExpired):
            return evidence(detail="Verification unavailable or timed out")
        if not self._intact():
            return evidence(detail="Verification plan/check changed during execution")
        verdict = {0: "passed", 1: "failed"}.get(completed.returncode, "unknown")
        return evidence(verdict, f"Host check exit {completed.returncode}; scoped to configured expectations")
