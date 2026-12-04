"""
Live Commentary Ingestion — full RAG (FTS5 + FAISS) on CPU.
Watches comprehension output and ingests into JCoder indexes.
No GPU needed — embedding runs on CPU alongside Qwen inference.

SEPARATED INDEXES:
  - jcoder_unreviewed.* — all Qwen commentary, ingested automatically
  - jcoder_approved.*   — only reviewed+approved modules (promoted manually)

Default JCoder retrieval should use approved. Unreviewed exists for
inspection and self-learning but should not silently ground answers.

Usage:
    python scripts/ingest_commentary_live.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import hashlib
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from ingestion.ast_fts5_builder import ASTIndexBuilder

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


# Repo name (the prefix of every module key, shared with approve_module.py)
# -> checkout.  Override with JCODER_HYBRIDRAG_DEV_REPO / JCODER_CORPUSFORGE_DEV_REPO.
REPOS = {
    "HybridRAG_V2_Dev3": _external_repo("JCODER_HYBRIDRAG_DEV_REPO", "HybridRAG_V2_Dev3"),
    "CorpusForge_Dev": _external_repo("JCODER_CORPUSFORGE_DEV_REPO", "CorpusForge_Dev"),
}
# Derived from this file's location; override with JCODER_INDEX_DIR.
DATA_DIR = Path(os.environ.get("JCODER_INDEX_DIR", _ROOT / "data" / "indexes"))

UNREVIEWED_DIR = DATA_DIR / "unreviewed"
UNREVIEWED_FTS5 = UNREVIEWED_DIR / "jcoder_unreviewed.fts5.db"
UNREVIEWED_FAISS = UNREVIEWED_DIR / "jcoder_unreviewed.faiss"
UNREVIEWED_META = UNREVIEWED_DIR / "jcoder_unreviewed_meta.json"

APPROVED_FTS5 = DATA_DIR / "jcoder_approved.fts5.db"
APPROVED_FAISS = DATA_DIR / "jcoder_approved.faiss"
APPROVED_META = DATA_DIR / "jcoder_approved_meta.json"

SEEN_FILE = DATA_DIR / "commentary_seen.json"
LOCK_FILE = DATA_DIR / "ingest.lock"
POLL_INTERVAL = 30
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBED_DIM = 768
EMBED_PREFIX = "search_document: "

SKIP_PATHS = {
    "scripts/validate_refactor.py",
    "scripts/qwen_comprehension_test.py",
    "scripts/qwen_refactor_test.py",
    "scripts/ingest_commentary_live.py",
}

_embedder = None
_lock_fd = None


def get_embedder():
    global _embedder
    if _embedder is None:
        print("Loading embedding model on CPU (one-time)...")
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(EMBED_MODEL, device="cpu", trust_remote_code=True)
            print(f"  Model loaded: {EMBED_MODEL} (CPU)")
        except Exception as e:
            print(f"  [WARN] Could not load embedder: {e}")
            print(f"  Falling back to FTS5-only mode")
    return _embedder


def acquire_lock() -> bool:
    global _lock_fd
    try:
        # On a fresh checkout the index directory does not exist yet; without
        # this the open() below failed and was reported as "already running".
        LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        _lock_fd = open(LOCK_FILE, "x")
        _lock_fd.write(str(os.getpid()))
        _lock_fd.flush()
        return True
    except FileExistsError:
        try:
            pid = int(Path(LOCK_FILE).read_text().strip())
            import psutil
            if not psutil.pid_exists(pid):
                Path(LOCK_FILE).unlink()
                _lock_fd = open(LOCK_FILE, "x")
                _lock_fd.write(str(os.getpid()))
                _lock_fd.flush()
                return True
        except Exception:
            pass
        return False
    except Exception:
        return False


def release_lock():
    global _lock_fd
    if _lock_fd:
        try:
            _lock_fd.close()
        except Exception:
            pass
        _lock_fd = None
    try:
        LOCK_FILE.unlink(missing_ok=True)
    except Exception:
        pass


def load_seen() -> dict:
    if SEEN_FILE.exists():
        data = json.loads(SEEN_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {path: {"hash": "", "status": "unreviewed"} for path in data}
        return data
    return {}


def save_seen(seen: dict):
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SEEN_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(seen, indent=2), encoding="utf-8")
    tmp.replace(SEEN_FILE)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def has_commentary(text: str) -> bool:
    markers = ["# WHY", "# TRADEOFF", "# ALGORITHM", "# PIPELINE", "# RISK", "# FLAG"]
    return any(m in text for m in markers)


def _repo_items(repos) -> list[tuple[str, Path]]:
    """(name, path) pairs from a name->path mapping or a plain list of paths."""
    if isinstance(repos, dict):
        return [(name, Path(path)) for name, path in repos.items()]
    return [(Path(r).name, Path(r)) for r in repos]


def collect_commented_files(repos) -> list[tuple[str, str]]:
    results = []
    for repo_name, repo in _repo_items(repos):
        for search_dir in [repo / "src", repo / "scripts", repo / "tests"]:
            if not search_dir.exists():
                continue
            for f in search_dir.rglob("*.py"):
                if ".venv" in str(f) or "__pycache__" in str(f):
                    continue
                if f.stat().st_size < 100:
                    continue
                repo_rel = str(f.relative_to(repo)).replace("\\", "/")
                rel = f"{repo_name}/{repo_rel}"
                if repo_rel in SKIP_PATHS:
                    continue
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    if has_commentary(text):
                        results.append((rel, text))
                except (PermissionError, OSError):
                    continue
    return results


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


def build_faiss_index(chunks: list[dict], embedder, batch_size: int = 32) -> tuple:
    import faiss
    index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBED_DIM))
    meta = []
    if not chunks or not embedder:
        return index, meta
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    next_id = 0
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(chunks))
        batch_chunks = chunks[start:end]
        texts = [EMBED_PREFIX + c["content"] for c in batch_chunks]
        vectors = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        vectors = np.array(vectors, dtype=np.float32)
        ids = np.arange(next_id, next_id + len(vectors), dtype=np.int64)
        index.add_with_ids(vectors, ids)
        for i, c in enumerate(batch_chunks):
            meta.append({"source": c["source"], "chunk_id": c["chunk_id"], "faiss_id": int(next_id + i)})
        next_id += len(vectors)
        print(f"  Embedding batch {batch_idx + 1}/{total_batches} ({end}/{len(chunks)} chunks)", flush=True)
    return index, meta


def save_index(faiss_path: Path, meta_path: Path, index, meta):
    try:
        import faiss
        faiss.write_index(index, str(faiss_path))
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        tmp.replace(meta_path)
    except Exception as e:
        print(f"  [WARN] Could not save index: {e}")


def rebuild_unreviewed(seen: dict, embedder):
    print("  [REBUILD] Building unreviewed index from current files...")
    all_chunks = []
    repos_map = dict(_repo_items(REPOS))

    # Before the FTS5 builder opens its database: on a fresh checkout the
    # directory does not exist and sqlite cannot create the file.
    UNREVIEWED_DIR.mkdir(parents=True, exist_ok=True)

    tmp_fts5 = UNREVIEWED_FTS5.with_suffix(".tmp.db")
    tmp_faiss = UNREVIEWED_FAISS.with_suffix(".tmp.faiss")
    tmp_meta = UNREVIEWED_META.with_suffix(".tmp.json")

    for p in [tmp_fts5, tmp_faiss, tmp_meta]:
        p.unlink(missing_ok=True)

    fts5_builder = ASTIndexBuilder(tmp_fts5)

    for rel, info in seen.items():
        parts = rel.split("/", 1)
        if len(parts) < 2:
            continue
        repo_name, file_path = parts
        repos_entry = repos_map.get(repo_name)
        if not repos_entry:
            continue
        full_path = repos_entry / file_path.replace("\\", "/")
        if not full_path.exists():
            continue
        try:
            raw = full_path.read_bytes()
            text = raw.decode("utf-8", errors="replace")
        except (PermissionError, OSError):
            continue
        fts5_builder.add_code(text, rel, language="python")
        chunks = chunk_for_embedding(text, rel)
        all_chunks.extend(chunks)

    fts5_builder.finish()

    for wal in UNREVIEWED_FTS5.parent.glob(UNREVIEWED_FTS5.name + "-*"):
        wal.unlink(missing_ok=True)
    tmp_fts5.replace(UNREVIEWED_FTS5)

    if embedder is None and all_chunks:
        # The embedding model could not be loaded.  build_faiss_index() would
        # return an EMPTY index; writing it would wipe the vectors of every
        # earlier run.  Keep the previous FAISS/meta pair and update FTS5 only.
        print(f"  [REBUILD] Unreviewed: {len(seen)} files, {len(all_chunks)} chunks; "
              f"no embedder, existing FAISS index left untouched (FTS5 updated)")
        return None, []

    index, meta = build_faiss_index(all_chunks, embedder)

    import faiss
    faiss.write_index(index, str(tmp_faiss))
    tmp_meta.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    tmp_faiss.replace(UNREVIEWED_FAISS)
    tmp_meta.replace(UNREVIEWED_META)

    print(f"  [REBUILD] Unreviewed: {len(seen)} files, {len(all_chunks)} chunks, {index.ntotal} vectors")
    return index, meta


def poll_once(embedder, needs_rebuild: bool) -> bool:
    """One watch cycle; returns True when the index was rebuilt.

    The seen-file is re-read every cycle.  approve_module.py (another
    process) writes "approved" into it; this loop used to keep the copy it
    loaded at start-up and write that back on the next change, silently
    reverting every approval made while the watcher was running.
    """
    seen = load_seen()
    files = collect_commented_files(REPOS)
    new_or_changed = []
    for rel, text in files:
        h = content_hash(text)
        if rel in seen and seen[rel].get("hash") == h:
            continue
        is_update = rel in seen
        new_or_changed.append((rel, text, h, is_update))

    if not (new_or_changed or needs_rebuild):
        return False

    for rel, text, h, is_update in new_or_changed:
        tag = "UPD" if is_update else "NEW"
        seen[rel] = {"hash": h, "status": "unreviewed"}
        print(f"  [{tag}] {rel}")

    if new_or_changed:
        save_seen(seen)
    rebuild_unreviewed(seen, embedder)
    return True


def main():
    if not acquire_lock():
        print("Another ingestion watcher is already running. Exiting.")
        return

    print("=" * 60)
    print("JCODER LIVE COMMENTARY INGESTION (FTS5 + FAISS)")
    print(f"Unreviewed FTS5: {UNREVIEWED_FTS5}")
    print(f"Unreviewed FAISS: {UNREVIEWED_FAISS}")
    print(f"Approved FTS5: {APPROVED_FTS5}")
    print(f"Approved FAISS: {APPROVED_FAISS}")
    print(f"Watching: {', '.join(str(p) for _name, p in _repo_items(REPOS))}")
    print(f"Embedding: {EMBED_MODEL} (CPU)")
    print(f"Poll interval: {POLL_INTERVAL}s")
    print(f"Content-hash tracking: enabled")
    print(f"Index separation: unreviewed / approved")
    print("=" * 60)

    embedder = get_embedder()

    needs_rebuild = True

    try:
        while True:
            if poll_once(embedder, needs_rebuild):
                needs_rebuild = False

            time.sleep(POLL_INTERVAL)
    finally:
        release_lock()


if __name__ == "__main__":
    main()
