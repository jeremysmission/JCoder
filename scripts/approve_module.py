"""
Promote a reviewed module from unreviewed to approved index.
Only approved content should ground JCoder answers.

Usage:
    python scripts/approve_module.py CorpusForge_Dev/src/chunk/chunker.py
    python scripts/approve_module.py --list          # show all, with status
    python scripts/approve_module.py --rebuild       # rebuild approved index from all approved modules
"""
from __future__ import annotations
import json
import os
import sys
import hashlib
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from ingestion.ast_fts5_builder import ASTIndexBuilder

# Derived from this file's location; override with JCODER_INDEX_DIR / JCODER_REVIEW_DIR.
DATA_DIR = Path(os.environ.get("JCODER_INDEX_DIR", _ROOT / "data" / "indexes"))
SEEN_FILE = DATA_DIR / "commentary_seen.json"
REVIEW_DIR = Path(os.environ.get("JCODER_REVIEW_DIR", _ROOT / "evaluation" / "review_packets"))
APPROVED_FTS5 = DATA_DIR / "jcoder_approved.fts5.db"
APPROVED_FAISS = DATA_DIR / "jcoder_approved.faiss"
APPROVED_META = DATA_DIR / "jcoder_approved_meta.json"
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBED_DIM = 768
EMBED_PREFIX = "search_document: "

def _external_repo(env_var: str, dirname: str) -> Path:
    """Checkout of a sibling project: $env_var, else <drive of this repo>/<dirname>
    (where it lives on the original machine), else next to this repo."""
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(override)
    at_root = Path(_ROOT.anchor) / dirname
    if at_root.exists():
        return at_root
    return _ROOT.parent / dirname


# Repo name (the prefix of every module key) -> checkout.  Override with
# JCODER_CORPUSFORGE_DEV_REPO / JCODER_HYBRIDRAG_DEV_REPO.
REPOS = {
    "CorpusForge_Dev": _external_repo("JCODER_CORPUSFORGE_DEV_REPO", "CorpusForge_Dev"),
    "HybridRAG_V2_Dev3": _external_repo("JCODER_HYBRIDRAG_DEV_REPO", "HybridRAG_V2_Dev3"),
}


def load_seen() -> dict:
    if SEEN_FILE.exists():
        data = json.loads(SEEN_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {p: {"hash": "", "status": "unreviewed"} for p in data}
        return data
    return {}


def save_seen(seen: dict):
    tmp = SEEN_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(seen, indent=2), encoding="utf-8")
    tmp.replace(SEEN_FILE)


def content_hash(text: str) -> str:
    """Same hash the ingestion watcher stores in commentary_seen.json.

    The watcher hashes text read with universal newlines, so line endings
    are normalised here before hashing bytes read from disk.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def current_hash(rel: str) -> str:
    """Content hash of the module as it is on disk now ("" if unreadable)."""
    parts = normalize_path(rel).split("/", 1)
    repo = REPOS.get(parts[0]) if len(parts) == 2 else None
    if not repo:
        return ""
    try:
        raw = (repo / parts[1]).read_bytes()
    except OSError:
        return ""
    return content_hash(raw.decode("utf-8", errors="replace"))


def get_review_decision(module_rel: str) -> str:
    """Decision of the review packet that belongs to ``module_rel``.

    Packets are stored by bare file name (chunker.json), so two modules with
    the same file name in different repos or directories shared one packet
    and approving one approved the other.  A packet that names its module
    ("repo" + "module") is only honoured for exactly that module.
    """
    module_rel = normalize_path(module_rel)
    module_name = module_rel.split("/")[-1].replace(".py", "")
    packet = REVIEW_DIR / f"{module_name}.json"
    if not packet.exists():
        return "no_review_packet"
    data = json.loads(packet.read_text(encoding="utf-8"))
    reviewed = normalize_path(str(data.get("module", ""))).lstrip("/")
    if reviewed:
        repo = str(data.get("repo", "")).strip("/")
        reviewed_rel = f"{repo}/{reviewed}" if repo else reviewed
        matches = module_rel == reviewed_rel if repo else module_rel.endswith("/" + reviewed)
        if not matches:
            return f"review_packet_is_for:{reviewed_rel}"
    return data.get("decision", "unknown")


def chunk_for_embedding(text: str, source_id: str, max_chars: int = 2000) -> list[dict]:
    chunks = []
    lines = text.splitlines()
    current = []
    current_len = 0
    for line in lines:
        if current_len + len(line) > max_chars and current:
            content = "\n".join(current)
            cid = hashlib.sha256(f"{source_id}:{len(chunks)}".encode()).hexdigest()[:16]
            chunks.append({"content": content, "source": source_id, "chunk_id": cid})
            overlap_lines = current[-5:] if len(current) > 5 else []
            current = overlap_lines
            current_len = sum(len(l) for l in current)
        current.append(line)
        current_len += len(line)
    if current:
        content = "\n".join(current)
        cid = hashlib.sha256(f"{source_id}:{len(chunks)}".encode()).hexdigest()[:16]
        chunks.append({"content": content, "source": source_id, "chunk_id": cid})
    return chunks


def rebuild_approved():
    seen = load_seen()
    approved = {k: v for k, v in seen.items() if v.get("status") == "approved"}
    if not approved:
        print("No approved modules. Nothing to rebuild.")
        return

    print(f"Rebuilding approved index from {len(approved)} modules...")
    all_chunks = []

    tmp_fts5 = APPROVED_FTS5.with_suffix(".tmp.db")
    tmp_faiss = APPROVED_FAISS.with_suffix(".tmp.faiss")
    tmp_meta = APPROVED_META.with_suffix(".tmp.json")
    for p in [tmp_fts5, tmp_faiss, tmp_meta]:
        p.unlink(missing_ok=True)

    fts5_builder = ASTIndexBuilder(tmp_fts5)

    for rel, info in approved.items():
        rel = normalize_path(rel)
        parts = rel.split("/", 1)
        if len(parts) < 2:
            continue
        repo_name, file_path = parts
        repo = REPOS.get(repo_name)
        if not repo:
            continue
        full_path = repo / file_path
        if not full_path.exists():
            print(f"  [SKIP] {rel} — file not found")
            continue
        try:
            raw = full_path.read_bytes()
            text = raw.decode("utf-8", errors="replace")
        except Exception as e:
            print(f"  [SKIP] {rel} — read error: {e}")
            continue
        # Approval covers the content that was reviewed, not whatever the
        # file contains today.
        expected = info.get("approved_hash") or info.get("hash") or ""
        if expected and content_hash(text) != expected:
            print(f"  [STALE] {rel} — changed since it was approved; "
                  f"not indexed (review and approve it again)")
            continue
        fts5_builder.add_code(text, rel, language="python")
        chunks = chunk_for_embedding(text, rel)
        all_chunks.extend(chunks)
        print(f"  [OK] {rel} ({len(chunks)} chunks)")

    fts5_builder.finish()

    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        embedder = SentenceTransformer(EMBED_MODEL, device="cpu", trust_remote_code=True)
        index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBED_DIM))
        meta = []
        if all_chunks:
            texts = [EMBED_PREFIX + c["content"] for c in all_chunks]
            vectors = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            vectors = np.array(vectors, dtype=np.float32)
            ids = np.arange(len(vectors), dtype=np.int64)
            index.add_with_ids(vectors, ids)
            for i, c in enumerate(all_chunks):
                meta.append({"source": c["source"], "chunk_id": c["chunk_id"], "faiss_id": int(i)})
        faiss.write_index(index, str(tmp_faiss))
        tmp_meta.write_text(json.dumps(meta, indent=1), encoding="utf-8")

        for wal in APPROVED_FTS5.parent.glob(APPROVED_FTS5.name + "-*"):
            wal.unlink(missing_ok=True)
        tmp_fts5.replace(APPROVED_FTS5)
        tmp_faiss.replace(APPROVED_FAISS)
        tmp_meta.replace(APPROVED_META)

        print(f"\nApproved index: {len(approved)} modules, {len(all_chunks)} chunks, {index.ntotal} vectors")
    except ImportError as e:
        print(f"  [WARN] Could not build FAISS: {e}. FTS5 only.")


def normalize_path(p: str) -> str:
    return p.replace("\\", "/")


def approve_module(rel: str):
    rel = normalize_path(rel)
    seen = load_seen()
    seen = {normalize_path(k): v for k, v in seen.items()}
    if rel not in seen:
        print(f"Module {rel} not found in seen list.")
        return
    decision = get_review_decision(rel)
    if decision != "approved":
        print(f"Module {rel} has decision '{decision}'. Only decision='approved' can be promoted.")
        return

    seen[rel]["status"] = "approved"
    # Bind the approval to the content as it is right now (see rebuild_approved).
    file_hash = current_hash(rel)
    if file_hash:
        seen[rel]["approved_hash"] = file_hash
        seen[rel]["hash"] = file_hash
    save_seen(seen)
    print(f"Module {rel} marked as approved.")
    rebuild_approved()


def list_modules():
    seen = load_seen()
    print(f"{'Status':<12} {'Review':<16} Module")
    print("-" * 70)
    for rel in sorted(seen.keys()):
        status = seen[rel].get("status", "?")
        decision = get_review_decision(rel)
        print(f"{status:<12} {decision:<16} {rel}")
    approved = sum(1 for v in seen.values() if v.get("status") == "approved")
    unreviewed = sum(1 for v in seen.values() if v.get("status") == "unreviewed")
    print(f"\nTotal: {len(seen)} | Approved: {approved} | Unreviewed: {unreviewed}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/approve_module.py <module_rel_path> | --list | --rebuild")
        sys.exit(1)

    if sys.argv[1] == "--list":
        list_modules()
    elif sys.argv[1] == "--rebuild":
        rebuild_approved()
    else:
        approve_module(sys.argv[1])


if __name__ == "__main__":
    main()
