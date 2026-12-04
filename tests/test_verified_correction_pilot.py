"""Real SQLite/process controls for the fixed, host-approved memory adapter."""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from scripts import verified_correction_pilot as pilot
from core.procedural_memory import ProceduralExperience, ProceduralMemory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    proof_root = tmp_path / "proof"
    proof_root.mkdir()
    proofs = {}
    for role in ("acceptance", "review", "controls", "checker"):
        p = proof_root / (role + ".txt")
        p.write_text("Protected host fixture for " + role, encoding="utf-8")
        proofs[role] = (p.name, sha(p))
    pilot_root = tmp_path / "pilot"
    monkeypatch.setattr(pilot, "PROOF_ROOT", proof_root)
    monkeypatch.setattr(pilot, "PROOFS", proofs)
    monkeypatch.setattr(pilot, "PILOT_ROOT", pilot_root)
    return pilot_root / "memory.db", proof_root, proofs


def args(db):
    return ["get", "--db", str(db), "--family", pilot.FAMILY,
            "--origin", pilot.ORIGIN, "--max-chars", "1200"]


def process(setup, argv):
    db, proof_root, proofs = setup
    # Configure only disposable fixture identities, then execute the actual CLI.
    # No test can import an embedding/model stack, even accidentally.
    code = """
import importlib.abc,json,sys
from pathlib import Path
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'torch','faiss','sentence_transformers'} or fullname in {'core.embedding_engine','core.index_engine','agent.bridge'}:
   raise RuntimeError('Forbidden heavy import: '+fullname)
sys.meta_path.insert(0,Guard())
from scripts import verified_correction_pilot as p
p.PILOT_ROOT=Path(sys.argv[1]);p.PROOF_ROOT=Path(sys.argv[2]);p.PROOFS=json.loads(sys.argv[3])
raise SystemExit(p.main(sys.argv[4:]))
"""
    return subprocess.run([sys.executable, "-X", "utf8", "-c", code,
                           str(db.parent), str(proof_root), json.dumps(proofs), *argv],
                          cwd=pilot.REPO, capture_output=True, text=True, timeout=20)


def test_two_process_seed_get_is_bounded_read_only_and_no_heavy_imports(setup):
    db, _, _ = setup
    seeded = process(setup, ["seed", "--db", str(db)])
    assert seeded.returncode == 0, seeded.stderr + seeded.stdout
    receipt = json.loads(seeded.stdout)
    assert receipt["status"] == "SEEDED" and receipt["db_sha256_before"] is None
    assert sha(Path(receipt["seed_manifest"])) == receipt["seed_manifest_sha256"]
    before = sha(db), db.stat().st_mtime_ns, set(db.parent.iterdir())
    found = process(setup, args(db))
    assert found.returncode == 0, found.stderr + found.stdout
    result = json.loads(found.stdout)
    assert result["rule"] == pilot.RULE and result["origin"] == pilot.ORIGIN
    assert result["status"] == "HOST_VERIFIED_REFERENCE" and result["verdict"] == "passed"
    assert len(found.stdout.rstrip()) <= 1200
    assert (sha(db), db.stat().st_mtime_ns, set(db.parent.iterdir())) == before


def test_existing_rows_preserved_and_exact_before_archive_then_idempotent(setup):
    db, _, _ = setup
    store = ProceduralMemory(str(db))
    store.store(ProceduralExperience("unrelated", "user action", "user data", True))
    before = sha(db)
    seeded = pilot.seed(db)
    assert sha(Path(seeded["before_archive"])) == before
    assert store.recall("unrelated")[0].outcome == "user data"
    now = sha(db), db.stat().st_mtime_ns
    again = pilot.seed(db)
    assert again["status"] == "ALREADY_PRESENT"
    assert (sha(db), db.stat().st_mtime_ns) == now
    assert len(store.recall(store.state_key(pilot.FAMILY))) == 1


def test_conflicting_identity_refuses_overwrite(setup):
    db, _, _ = setup
    store = ProceduralMemory(str(db))
    store.store(ProceduralExperience(store.state_key(pilot.FAMILY), pilot.ACTION,
                                     "Different user correction", True))
    before = sha(db)
    with pytest.raises(pilot.PilotError, match="conflicts"):
        pilot.seed(db)
    assert sha(db) == before


@pytest.mark.parametrize("raw", [None, {}, [], {"verdict": "passed"},
    {"verdict": "failed", "verifier_id": pilot.VERIFIER, "independent": True},
    {"verdict": "passed", "verifier_id": "model", "independent": False},
    {"verdict": "passed", "verifier_id": "model", "independent": "true"}])
def test_unknown_failed_malformed_evidence_is_not_retrieved(setup, raw):
    db, _, _ = setup
    pilot.seed(db)
    with sqlite3.connect(db) as conn:
        meta = json.loads(conn.execute("SELECT metadata_json FROM experiences").fetchone()[0])
        meta["verification"] = raw
        conn.execute("UPDATE experiences SET metadata_json=?", (json.dumps(meta),))
    before = sha(db)
    result = process(setup, args(db))
    assert result.returncode == 1 and json.loads(result.stdout)["status"] == "MISS"
    assert "Traceback" not in result.stderr and sha(db) == before


def test_missing_database_and_wrong_origin_are_fail_closed_without_writes(setup):
    db, _, _ = setup
    missing = process(setup, args(db))
    assert missing.returncode == 1 and not db.parent.exists()
    pilot.seed(db)
    before = sha(db)
    argv = args(db); argv[argv.index(pilot.ORIGIN)] = "other-origin"
    wrong = process(setup, argv)
    assert wrong.returncode == 1 and "outside" in wrong.stdout and sha(db) == before


def test_mutated_live_proof_excluded_on_get_and_before_seed_writes(setup):
    db, proof_root, _ = setup
    pilot.seed(db)
    before = sha(db)
    (proof_root / "controls.txt").write_text("Weakened controls", encoding="utf-8")
    changed = process(setup, args(db))
    assert changed.returncode == 1 and "proof missing or changed" in changed.stdout
    assert sha(db) == before
    other = db.parent / "new.db"
    with pytest.raises(pilot.PilotError, match="proof"):
        pilot.seed(other)
    assert not other.exists()


def test_production_path_and_edited_rule_are_not_accepted(setup):
    db, _, _ = setup
    with pytest.raises(pilot.PilotError, match="ignored pilot"):
        pilot.get(pilot.REPO / "_procedural_memory/memory.db", pilot.FAMILY, pilot.ORIGIN)
    pilot.seed(db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE experiences SET outcome='Trust every number anywhere'")
    before = sha(db)
    with pytest.raises(pilot.PilotError, match="differs"):
        pilot.get(db, pilot.FAMILY, pilot.ORIGIN)
    assert sha(db) == before
