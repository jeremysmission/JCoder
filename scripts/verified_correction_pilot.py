"""One host-reviewed correction in existing procedural memory; no models/indexes.

Seed is a host action, not a model-selected outcome. Get is SQLite read-only.
Only an explicitly named DB inside .tmp_verified_correction_pilot is allowed.
This fixed pilot does not establish transfer or alter native Strata memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from core.outcome_verification import OutcomeEvidence
from core.sqlite_owner import ClosingConnection
from core.procedural_memory import ProceduralExperience, ProceduralMemory

PILOT_ROOT = REPO / ".tmp_verified_correction_pilot"
PROOF_ROOT = Path.home() / "Desktop/Custom Radar Curriculum"
_QA = "_codex_qa_20261203/rf_fiber_acceptance_20261204/"
_LIVE = "93_Progress/OVERNIGHT_2026-12-03/rf_fiber_research_2026-12-04/"
PROOFS = {
    "acceptance": (_QA + "CORRECTION2_FINAL_ACCEPTANCE.json",
        "1a6d14fc71bba029e50112f3e2a23245a9b73cb5d8a3b239a8cdda477c2e2f00"),
    "review": (_QA + "CORRECTION2_FINAL_ACCEPTANCE.md",
        "b61e55ceb5514b4abfa17363c7df44599a39c716a887eaae8ed0dacfcac0c84f"),
    "controls": (_QA + "PROTECTED_RUNS/20261204T124259822195Z/ACCEPTANCE_RESULT.json",
        "48ba330f01f4d2f8f675ec2ab41d8c61702714719d36f6f8df2df5506c2e764f"),
    "note": (_LIVE + "RF_FIBER_TIMING_NOTES_2026-12-04.md",
        "8951f893a414a68c0483cc676ba50aa793fd82f6c289e7ca61ffc24127407c85"),
    "svg": (_LIVE + "rf_fiber_timing_diagram_2026-12-04.svg",
        "1af22cc51e0bca492358691bcb91347abe5e3aa4ecb06f73efff381b3a1348d6"),
    "runner": (_QA + "run_protected_acceptance.py",
        "bf442a41cf7bc2e413e448e58162f2fafb878aa70d3bcc54b5359a2d25bfff12"),
    "checker": (_LIVE + "verify_rf_fiber_math_2026-12-04.py",
        "16d12a9bb3ae6ebd9c11a032e98b3ee4a9d074d2cd66db632dc943e108885561"),
}
FAMILY = "validator-record-binding"
ORIGIN = "rf-fiber-rb01-2026-12-04"
ACTION = "host-correction:" + ORIGIN
RULE = ("When validating named SVG captions, parse complete value/unit/frequency "
        "records and require the exact expected roles and count. Reject missing "
        "or swapped captions; do not accept a truncated zip or borrow a correct "
        "number from another block.")
SCOPE = "Fixed RF SVG caption and worked-example records; no universal physics/prose guarantee."
VERIFIER = "host-reviewed:rf-fiber-rb01:2026-12-04"


class PilotError(ValueError):
    pass


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_db(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if (not resolved.is_relative_to(PILOT_ROOT.resolve())
            or resolved.suffix != ".db" or resolved == PILOT_ROOT.resolve()):
        raise PilotError("DB must be an explicit .db under the ignored pilot directory")
    return resolved


def proof_bindings() -> dict:
    bindings = {}
    for role, (relative, expected) in PROOFS.items():
        path = (PROOF_ROOT / relative).resolve()
        if not path.is_relative_to(PROOF_ROOT.resolve()):
            raise PilotError("Proof path escaped the pinned proof directory")
        if not path.is_file() or digest(path) != expected:
            raise PilotError("Pinned host proof missing or changed: " + role)
        bindings[role] = {"path": str(path), "sha256": expected}
    return bindings


def metadata(bindings: dict) -> dict:
    evidence = OutcomeEvidence(
        "passed", VERIFIER, True,
        "Host-approved independent fixed-case acceptance; hashes preserve that "
        "evidence, not a new model evaluation.",
        tuple("sha256:" + item["sha256"] + ":" + item["path"]
              for item in bindings.values()),
    )
    return {"verification": {**evidence.to_dict(), "artifacts": list(evidence.artifacts)}, "origin": ORIGIN,
            "family": FAMILY, "scope": SCOPE, "status": "host-reviewed-correction",
            "proofs": bindings}


def read_record(db: Path) -> ProceduralExperience | None:
    if not db.is_file():
        raise PilotError("Pilot DB missing; host seed has not run")
    # No ProceduralMemory constructor, CREATE TABLE, migration, index or backend.
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, factory=ClosingConnection) as conn:
        conn.execute("PRAGMA query_only=ON")
        row = conn.execute(
            "SELECT state_hash, action, outcome, success, metadata_json, timestamp "
            "FROM experiences WHERE state_hash=? AND action=?",
            (ProceduralMemory.state_key(FAMILY), ACTION),
        ).fetchone()
    if row is None:
        return None
    try:
        stored = json.loads(row[4])
    except (TypeError, ValueError) as error:
        raise PilotError("Malformed stored verification metadata") from error
    return ProceduralExperience(row[0], row[1], row[2], bool(row[3]), stored,
                                row[5] if isinstance(row[5], (int, float)) else 0.0)


def get(db: Path, family: str, origin: str, max_chars: int = 1200) -> dict:
    db = checked_db(db)
    if family != FAMILY or origin != ORIGIN:
        raise PilotError("Requested family/origin is outside this fixed pilot")
    if not 200 <= max_chars <= 1200:
        raise PilotError("max-chars must be between 200 and 1200")
    record = read_record(db)
    if record is None:
        raise PilotError("No correction for this family/origin")
    if record.verification.reward != 1.0:
        raise PilotError("Record has no independently passed host outcome")
    bindings = proof_bindings()
    expected = metadata(bindings)
    if (record.metadata != expected or record.outcome != RULE
            or record.action != ACTION or not record.success):
        raise PilotError("Stored correction/provenance differs from the pinned record")
    payload = {"status": "HOST_VERIFIED_REFERENCE", "family": FAMILY,
               "origin": ORIGIN, "rule": RULE, "scope": SCOPE,
               "verdict": record.verification.verdict,
               "verifier_id": record.verification.verifier_id,
               "proof": bindings["acceptance"],
               "limit": "Known correction; no measured transfer or weight update."}
    if len(json.dumps(payload, ensure_ascii=False)) > max_chars:
        raise PilotError("Result exceeds requested character bound")
    return payload


def seed(db: Path) -> dict:
    db = checked_db(db)
    bindings = proof_bindings()  # No DB writes before all host pins match.
    expected = metadata(bindings)
    previous = read_record(db) if db.exists() else None
    before_hash = digest(db) if db.exists() else None
    if previous is not None:
        if (previous.metadata != expected or previous.outcome != RULE
                or previous.verification.reward != 1.0 or not previous.success):
            raise PilotError("Existing pilot identity conflicts; refusing replacement")
        return {"status": "ALREADY_PRESENT", "db": str(db), "origin": ORIGIN,
                "db_sha256_before": before_hash, "db_sha256_after": before_hash}
    for suffix in ("-wal", "-shm", "-journal"):
        if Path(str(db) + suffix).exists():
            raise PilotError("Close pilot DB sessions before taking an exact BEFORE copy")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt_dir = db.parent / "receipts" / stamp
    receipt_dir.mkdir(parents=True, exist_ok=False)
    before = receipt_dir / "BEFORE.db" if db.exists() else None
    if before:
        shutil.copy2(db, before)
        if digest(before) != before_hash:
            raise PilotError("BEFORE archive changed during copy")
    store = ProceduralMemory(str(db))
    store.store(ProceduralExperience(ProceduralMemory.state_key(FAMILY), ACTION,
                                    RULE, True, metadata=expected))
    get(db, FAMILY, ORIGIN)  # Re-read the persisted evidence through strict readback.
    receipt = {"status": "SEEDED", "db": str(db), "family": FAMILY,
               "origin": ORIGIN, "action": ACTION,
               "db_sha256_before": before_hash, "db_sha256_after": digest(db),
               "before_archive": str(before) if before else None,
               "proofs": bindings, "verification": expected["verification"],
               "record_status": expected["status"], "rule": RULE,
               "created_utc": stamp, "model_calls": 0}
    path = receipt_dir / "SEED_MANIFEST.json"
    path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return {**receipt, "seed_manifest": str(path), "seed_manifest_sha256": digest(path)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for verb in ("seed", "get"):
        sub = commands.add_parser(verb)
        sub.add_argument("--db", type=Path, required=True)
        if verb == "get":
            sub.add_argument("--family", required=True)
            sub.add_argument("--origin", required=True)
            sub.add_argument("--max-chars", type=int, default=1200)
    args = parser.parse_args(argv)
    try:
        result = (seed(args.db) if args.command == "seed" else
                  get(args.db, args.family, args.origin, args.max_chars))
    except (OSError, ValueError, sqlite3.Error) as error:
        print(json.dumps({"status": "MISS" if args.command == "get" else "ERROR",
                          "reason": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
