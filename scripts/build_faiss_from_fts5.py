"""
Build FAISS vector indexes from existing FTS5 databases.
Embeds through the embedding server JCoder is configured for (768-dim).

Processes FTS5 databases that don't yet have a corresponding .faiss file.
Resumable — saves progress after every batch.

Usage:
    python scripts/build_faiss_from_fts5.py [--db rare_formats] [--batch 64] [--max-chunks 50000]

Embedding server and model: the embedder of config/models.yaml +
config/ports.yaml (or JCODER_EMBEDDER_ENDPOINT), the one JCoder itself uses.
This script names none of its own.  The chat provider is not involved
(Strata serves no embeddings).

Environment:
    JCODER_EMBED_URL      another embedding server (its root URL)
    JCODER_EMBED_API_KEY  bearer key for that server, if it needs one
    JCODER_EMBED_MODEL    another embedding model
    JCODER_INDEX_DIR      index directory (default data/indexes)

If the batch route (/v1/embeddings) keeps failing, single texts are retried
on /api/embeddings, which only an Ollama server has.
"""

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_EMBED_SERVER = {}  # (environment it was read under) -> (server root, model)


def _embed_server() -> tuple:
    """``(server root, model)``: scripts.provider_cli.embedding_server().

    Read once per environment (it loads the config files): this is asked
    for with every batch.
    """
    key = tuple(os.environ.get(name, "") for name in (
        "JCODER_EMBED_URL", "JCODER_EMBED_MODEL", "JCODER_EMBEDDER_ENDPOINT",
        "JCODER_CONFIG_DIR"))
    if key not in _EMBED_SERVER:
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from scripts.provider_cli import embedding_server

        base_url, model, _dimension = embedding_server()
        if base_url.endswith("/v1"):
            base_url = base_url[:-len("/v1")]
        _EMBED_SERVER[key] = (base_url, model)
    return _EMBED_SERVER[key]


def _embed_base_url() -> str:
    return _embed_server()[0]


def _embed_model() -> str:
    return _embed_server()[1]


def _embed_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("JCODER_EMBED_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def embed_batch(texts: list, model: str = "") -> np.ndarray:
    """Embed a batch of texts on /v1/embeddings with retry logic.

    Uses the OpenAI-compatible batch endpoint for much higher throughput.
    Retries up to 3 times with exponential backoff on failures.
    ``model``: default the configured embedding model.
    """
    import urllib.request
    import time as _time

    model = model or _embed_model()
    MAX_RETRIES = 3
    payload = json.dumps({
        "model": model,
        "input": [t[:2000] for t in texts],
    }).encode()

    for attempt in range(MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                f"{_embed_base_url()}/v1/embeddings",
                data=payload,
                headers=_embed_headers(),
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            vectors = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
            return np.array(vectors, dtype=np.float32)
        except Exception as exc:
            if attempt < MAX_RETRIES:
                delay = 2 ** attempt
                print(f"    Embed retry {attempt + 1}/{MAX_RETRIES} in {delay}s: {exc}")
                _time.sleep(delay)
            else:
                # Fall back to one-at-a-time on final failure
                print(f"    Batch embed failed, falling back to single-text mode")
                vectors = []
                for text in texts:
                    for retry in range(2):
                        try:
                            p = json.dumps({"model": model, "prompt": text[:2000]}).encode()
                            r = urllib.request.Request(
                                f"{_embed_base_url()}/api/embeddings",
                                data=p,
                                headers=_embed_headers(),
                            )
                            with urllib.request.urlopen(r, timeout=30) as resp:
                                d = json.loads(resp.read())
                            vectors.append(d["embedding"])
                            break
                        except Exception:
                            if retry == 0:
                                _time.sleep(1)
                            else:
                                raise
                return np.array(vectors, dtype=np.float32)


def load_fts5_chunks(db_path: str, max_chunks: int = 50000) -> list:
    """Load chunks from FTS5 database (handles different table schemas)."""
    conn = sqlite3.connect(db_path)
    # Discover table name
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    if not tables:
        conn.close()
        return []
    table = tables[0]
    # Discover columns
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    # Find content column (first text-like column)
    content_col = cols[0]
    source_col = cols[1] if len(cols) > 1 else "rowid"
    id_col = cols[2] if len(cols) > 2 else "rowid"
    cursor = conn.execute(
        f"SELECT {content_col}, {source_col}, {id_col} FROM {table} LIMIT ?",
        (max_chunks,),
    )
    chunks = [{"content": str(row[0]), "source": str(row[1]), "id": str(row[2])}
              for row in cursor.fetchall() if row[0] and len(str(row[0]).strip()) > 20]
    conn.close()
    return chunks


def build_faiss_index(db_name: str, index_dir: str, batch_size: int = 32,
                      max_chunks: int = 50000, embed_model: str = ""):
    """Build FAISS index from an FTS5 database.

    Returns True when a complete index was written (or already existed),
    False when the database was skipped or embedding failed.  A failed run
    keeps its progress files and writes NO .faiss: a truncated index on disk
    is indistinguishable from a complete one and was never rebuilt.
    """
    import faiss

    db_path = os.path.join(index_dir, f"{db_name}.fts5.db")
    faiss_path = os.path.join(index_dir, f"{db_name}.faiss")
    meta_path = os.path.join(index_dir, f"{db_name}.faiss.meta.json")
    progress_path = os.path.join(index_dir, f"{db_name}.faiss.progress.json")

    if not os.path.exists(db_path):
        print(f"  [SKIP] {db_name}: FTS5 database not found")
        return False

    # Load chunks
    print(f"  Loading {db_name}...")
    chunks = load_fts5_chunks(db_path, max_chunks)
    if not chunks:
        print(f"  [SKIP] {db_name}: No chunks found")
        return False
    print(f"  {len(chunks)} chunks loaded")

    # Resume from progress
    start_idx = 0
    all_vectors = []
    if os.path.exists(progress_path):
        try:
            with open(progress_path) as f:
                progress = json.load(f)
            start_idx = progress.get("embedded_count", 0)
            # Load partial vectors
            if os.path.exists(faiss_path + ".partial.npy"):
                all_vectors = list(np.load(faiss_path + ".partial.npy"))
            if len(all_vectors) != start_idx:
                # Progress file and saved vectors disagree: vector i would no
                # longer belong to chunk i.  Start over.
                print(f"  Progress mismatch ({len(all_vectors)} vectors, "
                      f"{start_idx} recorded); restarting {db_name}")
                start_idx, all_vectors = 0, []
            else:
                print(f"  Resuming from chunk {start_idx}")
        except Exception:
            start_idx, all_vectors = 0, []

    # Embed in batches
    t0 = time.monotonic()
    for i in range(start_idx, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["content"] for c in batch]
        try:
            vectors = embed_batch(texts, model=embed_model)
            all_vectors.extend(vectors)
        except Exception as e:
            print(f"  [ERROR] Batch {i}: {e}")
            # Keep what was embedded so the next run resumes here, and stop
            # WITHOUT writing an index (see the docstring).
            if all_vectors:
                np.save(faiss_path + ".partial.npy", np.array(all_vectors, dtype=np.float32))
            with open(progress_path, "w") as f:
                json.dump({"embedded_count": len(all_vectors), "total": len(chunks)}, f)
            print(f"  [FAIL] {db_name}: stopped at {len(all_vectors)}/{len(chunks)}; "
                  f"index not written, re-run to resume")
            return False

        embedded = i + len(batch)
        elapsed = time.monotonic() - t0
        rate = (embedded - start_idx) / elapsed if elapsed > 0 else 0

        if embedded % (batch_size * 10) == 0 or embedded >= len(chunks):
            print(f"  [{embedded}/{len(chunks)}] {rate:.1f} chunks/s")
            # Save progress
            np.save(faiss_path + ".partial.npy", np.array(all_vectors, dtype=np.float32))
            with open(progress_path, "w") as f:
                json.dump({"embedded_count": embedded, "total": len(chunks)}, f)

    if not all_vectors:
        print(f"  [SKIP] {db_name}: No vectors produced")
        return False

    # Build FAISS index
    matrix = np.array(all_vectors, dtype=np.float32)
    # L2 normalize for cosine similarity
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    dimension = matrix.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product = cosine after normalization
    index.add(matrix)
    faiss.write_index(index, faiss_path)

    # Save metadata
    meta = [{"source": c["source"], "id": c["id"]} for c in chunks[:len(all_vectors)]]
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    # Cleanup progress files
    for tmp in [faiss_path + ".partial.npy", progress_path]:
        if os.path.exists(tmp):
            os.remove(tmp)

    elapsed = time.monotonic() - t0
    print(f"  [OK] {db_name}: {index.ntotal} vectors, dim={dimension}, "
          f"{elapsed:.0f}s, saved to {faiss_path}")
    return True


def main():
    os.chdir(os.environ.get("JCODER_ROOT", str(Path(__file__).resolve().parent.parent)))
    index_dir = os.environ.get("JCODER_INDEX_DIR", "data/indexes")
    batch_size = int(os.environ.get("JCODER_FAISS_BATCH", "32"))
    max_chunks = int(os.environ.get("JCODER_FAISS_MAX_CHUNKS", "50000"))
    embed_model = _embed_model()
    target_db = None

    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--db" and i + 1 < len(args):
            target_db = args[i + 1]
        elif arg == "--batch" and i + 1 < len(args):
            batch_size = int(args[i + 1])
        elif arg == "--max-chunks" and i + 1 < len(args):
            max_chunks = int(args[i + 1])

    print(f"=== FAISS Index Builder ===")
    print(f"  Index dir: {index_dir}")
    print(f"  Batch size: {batch_size}")
    print(f"  Max chunks per DB: {max_chunks}")
    print(f"  Embed server: {_embed_base_url()}")
    print(f"  Embed model: {embed_model}")

    failed = []
    if target_db:
        if not build_faiss_index(target_db, index_dir, batch_size, max_chunks, embed_model):
            failed.append(target_db)
    else:
        # Find FTS5 databases without FAISS counterparts
        fts5_dbs = sorted(Path(index_dir).glob("*.fts5.db"))
        missing = []
        for db in fts5_dbs:
            faiss_path = db.with_suffix("").with_suffix(".faiss")
            if not faiss_path.exists():
                missing.append(db.stem.replace(".fts5", ""))

        print(f"  FTS5 databases: {len(fts5_dbs)}")
        print(f"  Missing FAISS: {len(missing)}")

        # Prioritize new databases from tonight
        priority = ["rare_formats", "research_corpus", "wayback_research",
                     "fresh_knowledge", "research_feed"]
        ordered = [m for m in priority if m in missing] + [m for m in missing if m not in priority]

        for db_name in ordered:
            print(f"\n--- {db_name} ---")
            if not build_faiss_index(db_name, index_dir, batch_size, max_chunks, embed_model):
                failed.append(db_name)

    if failed:
        print(f"\n[WARN] {len(failed)} database(s) without a complete FAISS index: "
              f"{', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
