"""Ingest docs, code, tests, and research from local repos into JCoder FTS5+FAISS indexes.

Targets: CorpusForge, HybridRAG V2, JCoder forge docs/research.
CPU for FTS5, GPU 1 for FAISS embedding.

Usage:
    python scripts/ingest_repo_knowledge.py                    FTS5 + FAISS
    python scripts/ingest_repo_knowledge.py --fts5-only        keyword index only (no model, no GPU)
    python scripts/ingest_repo_knowledge.py --faiss-only       add vectors to indexes built earlier
    python scripts/ingest_repo_knowledge.py --manifest FILE    take the source folders from FILE

Locations (all overridable, nothing machine-specific is required):
    JCODER_CORPUSFORGE_REPO   CorpusForge checkout   (default: next to this repo)
    JCODER_HYBRIDRAG_REPO     HybridRAG V2 checkout  (default: next to this repo,
                              else at the root of this repo's drive)
    JCODER_INDEX_DIR / --index-dir   where indexes are written (default: data/indexes)
    JCODER_EMBED_MODEL        embedding model name   (default: nomic-embed-text)

A manifest is a JSON object {index_name: {"paths": [...], "description": "..."}}.
Relative paths are resolved against this repository.  It replaces the built-in
source list, so private locations never have to be written into this file.

What is indexed: text files with a known extension, at most MAX_FILE_BYTES,
outside VCS/cache/virtual-env folders, that are not credential files.  Every
file is passed through the PII scanner (redaction on) before it is chunked.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.platform == "win32":
    # reconfigure() keeps the stream object; wrapping sys.stdout.buffer in a
    # new TextIOWrapper closes that buffer once either wrapper is collected.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
MAX_FILE_BYTES = 1_000_000
EXTENSIONS = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".bat", ".sh", ".toml", ".cfg", ".ini", ".rst"}
# Folder names that never hold source text worth indexing.
SKIP_DIRS = {
    "__pycache__", "node_modules", "site-packages", "venv", "env", "build",
    "dist", "htmlcov",
}


def _external_repo(env_var: str, dirname: str, prefer_drive_root: bool = False) -> Path:
    """Checkout of a sibling project: $env_var, else the first that exists of
    "next to this repo" and "at the root of this repo's drive" (in the order
    the project used on its original machine).  Missing paths are skipped by
    read_files(), so a machine without the checkout still runs."""
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(override)
    candidates = [_ROOT.parent / dirname, Path(_ROOT.anchor) / dirname]
    if prefer_drive_root:
        candidates.reverse()
    return next((c for c in candidates if c.exists()), candidates[0])


_CORPUSFORGE = _external_repo("JCODER_CORPUSFORGE_REPO", "CorpusForge_Hustle")
_HYBRIDRAG = _external_repo("JCODER_HYBRIDRAG_REPO", "HybridRAG_V2_Dev2", prefer_drive_root=True)

SOURCES = {
    "corpusforge_full": {
        "paths": [str(_CORPUSFORGE / d) for d in ("src", "docs", "config", "tests")],
        "description": "CorpusForge source, docs, config, tests",
    },
    "hybridrag_v2_full": {
        "paths": [str(_HYBRIDRAG / d) for d in ("src", "docs", "config", "tests")],
        "description": "HybridRAG V2 source, docs, config, tests",
    },
    "jcoder_forge_docs": {
        "paths": [
            str(_ROOT / "forge" / "forge_docs"),
            str(_ROOT / "forge" / "v2_docs"),
            str(_ROOT / "forge" / "v2_research"),
            str(_ROOT / "forge" / "v2_eval" / "r3_golden_set"),
        ],
        "description": "JCoder forge docs, V2 research, golden set specs",
    },
    "jcoder_knowledge": {
        "paths": [
            str(_ROOT / "data" / "agent_knowledge"),
            str(_ROOT / "docs"),
        ],
        "description": "JCoder agent knowledge files and project docs",
    },
}


def load_manifest(path: str) -> dict:
    """Read a source manifest; see the module docstring for the format."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: manifest must be a non-empty JSON object")
    sources = {}
    for name, entry in raw.items():
        paths = entry.get("paths") if isinstance(entry, dict) else None
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise ValueError(f"{path}: {name!r} needs a \"paths\" list of strings")
        resolved = [str(Path(p) if Path(p).is_absolute() else _ROOT / p) for p in paths]
        sources[name] = {"paths": resolved,
                         "description": str(entry.get("description", name))}
    return sources


def _is_secret_file(path: str) -> bool:
    """Credential files (.env, keys) are never indexed."""
    try:
        from agent.tool_policy import is_secret_file
    except Exception:  # pragma: no cover - agent package always importable in the repo
        name = os.path.basename(path).lower()
        return name.startswith(".env") or name.endswith((".pem", ".key", ".pfx", ".p12"))
    return is_secret_file(path)


def _scrub(text: str, stats: collections.Counter) -> str:
    """Redact secrets and PII; the scanner replaces them with [REDACTED_*] tags."""
    from ingestion.pii_scanner import PIIScanner

    result = PIIScanner(redact=True).scan(text)
    if result.findings:
        stats["files_with_redactions"] += 1
        stats["redactions"] += len(result.findings)
    return result.clean_text


def _decode(data: bytes) -> str:
    """Text of a file: UTF-8 (BOM allowed), else Windows-1252.

    Decoding legacy Windows files as UTF-8 with errors="replace" turned every
    dash, quote and accented letter into U+FFFD in the index.
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _iter_candidates(base_path: Path):
    """Files below base_path (or base_path itself), without VCS/cache folders."""
    if base_path.is_file():
        yield base_path
        return
    for dirpath, dirnames, filenames in os.walk(base_path):
        # Only folder names below the given base decide; the location of the
        # base itself (for example inside a dot-folder) must not hide it.
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and d.lower() not in SKIP_DIRS
            and not d.lower().endswith(".egg-info")
        )
        for filename in sorted(filenames):
            yield Path(dirpath) / filename


def read_files(paths: list[str], stats: collections.Counter | None = None,
               scrub: bool = True) -> list[dict]:
    """Collect indexable text files.  ``stats`` receives skip/redaction counts."""
    stats = stats if stats is not None else collections.Counter()
    files = []
    seen = set()
    for base in paths:
        base_path = Path(base)
        if not base_path.exists():
            print(f"  [SKIP] {base} not found")
            stats["missing_path"] += 1
            continue
        for p in _iter_candidates(base_path):
            key = os.path.normcase(os.path.abspath(p))
            if key in seen:
                continue  # listed twice through overlapping paths
            seen.add(key)
            if p.suffix.lower() not in EXTENSIONS:
                stats["skipped_extension"] += 1
                continue
            if _is_secret_file(str(p)):
                stats["skipped_secret_file"] += 1
                continue
            try:
                if p.stat().st_size > MAX_FILE_BYTES:
                    stats["skipped_too_large"] += 1
                    continue
                data = p.read_bytes()
            except OSError as exc:
                print(f"  [WARN] skipped {p}: {exc}")
                stats["skipped_unreadable"] += 1
                continue
            if b"\x00" in data[:8192]:
                stats["skipped_binary"] += 1
                continue
            text = _decode(data).replace("\r\n", "\n")
            if len(text.strip()) < 50:
                stats["skipped_too_short"] += 1
                continue
            if scrub:
                text = _scrub(text, stats)
            files.append({"path": str(p), "text": text})
    return files


def chunk_text(text: str, source_path: str) -> list[dict]:
    chunks = []
    i = 0
    idx = 0
    while i < len(text):
        end = min(i + CHUNK_SIZE, len(text))
        chunk_text = text[i:end]
        chunk_id = hashlib.sha256(f"{source_path}:{idx}".encode()).hexdigest()[:16]
        chunks.append({
            "chunk_id": chunk_id,
            "source_path": source_path,
            "text": chunk_text,
            "chunk_index": idx,
        })
        if end >= len(text):
            break  # the next window would only repeat the tail of this one
        i += CHUNK_SIZE - CHUNK_OVERLAP
        idx += 1
    return chunks


def _meta_entries(chunks: list[dict]) -> list[dict]:
    return [
        {"id": c["chunk_id"], "content": c["text"], "source_path": c["source_path"]}
        for c in chunks
    ]


def _retire_stale_vectors(index_name: str, index_dir: Path, new_meta: list[dict]) -> None:
    """Set aside <name>.faiss when it no longer matches the chunks.

    FAISS row i is looked up as meta entry i.  Vectors computed for an older
    set of chunks would be paired with unrelated new text, so they are moved
    to <name>.faiss.stale instead of being left in place.
    """
    faiss_path = index_dir / f"{index_name}.faiss"
    if not faiss_path.exists():
        return
    meta_path = index_dir / f"{index_name}.meta.json"
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            if json.load(f) == new_meta:
                return  # same chunks in the same order: vectors still valid
    except (OSError, ValueError):
        pass
    stale = index_dir / f"{index_name}.faiss.stale"
    os.replace(faiss_path, stale)
    print(f"  [WARN] {faiss_path.name} belonged to older chunks; moved to {stale.name}")


def build_fts5(chunks: list[dict], index_name: str, index_dir: Path) -> int:
    index_dir = Path(index_dir)
    db_path = index_dir / f"{index_name}.fts5.db"
    meta = _meta_entries(chunks)
    _retire_stale_vectors(index_name, index_dir, meta)

    try:
        # Same normalisation the query side applies (core.index_engine).
        from core.index_engine import _normalize_for_search as normalize
    except Exception:  # pragma: no cover - core always importable in the repo
        def normalize(text: str) -> str:
            return text

    # Built next to the final file and swapped in at the end, so a failed
    # run leaves the previous index in place rather than a partial one.
    build_path = index_dir / f"{index_name}.fts5.db.building"
    for leftover in (build_path, Path(str(build_path) + "-wal"), Path(str(build_path) + "-shm")):
        if leftover.exists():
            leftover.unlink()

    conn = sqlite3.connect(str(build_path))
    try:
        # Column layout is the repo-wide one (core.index_engine._build_fts5):
        # chunks(search_content, source_path, chunk_id).  It must NOT be a
        # contentless table (content=''): those return NULL for every column.
        #
        # The lazy loaders used for indexes whose meta.json is over 1 MB hand
        # search_content to the model as the chunk text.  Matching needs the
        # normalised form (identifiers split, lower case); reading needs the
        # original.  An external-content table gives both: the FTS index is
        # built from the normalised text inserted below, while column reads
        # come from chunks_raw, which holds the text as written.
        conn.execute(
            "CREATE TABLE chunks_raw(search_content TEXT, source_path TEXT, chunk_id TEXT)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE chunks "
            "USING fts5(search_content, source_path, chunk_id, "
            "content='chunks_raw', content_rowid='rowid')"
        )
        raw_rows = []
        fts_rows = []
        for rowid, c in enumerate(chunks, 1):
            raw_rows.append((rowid, c["text"], c["source_path"], c["chunk_id"]))
            fts_rows.append((rowid, normalize(c["text"]), c["source_path"], c["chunk_id"]))
            if len(raw_rows) >= 5000 or rowid == len(chunks):
                conn.executemany(
                    "INSERT INTO chunks_raw(rowid, search_content, source_path, chunk_id) "
                    "VALUES (?, ?, ?, ?)", raw_rows)
                conn.executemany(
                    "INSERT INTO chunks(rowid, search_content, source_path, chunk_id) "
                    "VALUES (?, ?, ?, ?)", fts_rows)
                conn.commit()
                raw_rows.clear()
                fts_rows.clear()
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()

    # IndexEngine.load() requires <name>.meta.json: one entry per chunk, in
    # the same order as the FAISS vectors written by build_faiss().
    meta_path = index_dir / f"{index_name}.meta.json"
    tmp = meta_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    tmp.replace(meta_path)
    os.replace(build_path, db_path)
    return count


def load_indexed_chunks(index_name: str, index_dir: Path) -> list[dict]:
    """Chunks of an index built earlier, in vector order (from <name>.meta.json)."""
    meta_path = Path(index_dir) / f"{index_name}.meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return [
        {"chunk_id": m["id"], "source_path": m.get("source_path", ""), "text": m["content"]}
        for m in meta
    ]


def build_faiss(chunks: list[dict], index_name: str, index_dir: Path):
    import numpy as np

    os.environ.setdefault("JCODER_EMBED_DEVICE", "cuda:1")
    from core.config import ModelConfig
    from core.embedding_engine import EmbeddingEngine

    embed_config = ModelConfig(
        name=os.environ.get("JCODER_EMBED_MODEL", "nomic-embed-text"), dimension=768)
    embedder = EmbeddingEngine(config=embed_config)
    print(f"  Embedder: direct_cuda={getattr(embedder, '_use_direct_cuda', '?')}")

    texts = [c["text"] for c in chunks]
    BATCH = 256
    all_vecs = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        vecs = embedder.embed(batch)
        all_vecs.append(vecs)
        print(f"    Embedded {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)

    vectors = np.vstack(all_vecs).astype(np.float32)
    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks")

    try:
        import faiss
        index = faiss.IndexFlatIP(768)
        faiss.normalize_L2(vectors)
        index.add(vectors)
        faiss_path = Path(index_dir) / f"{index_name}.faiss"
        tmp_path = Path(str(faiss_path) + ".tmp")
        faiss.write_index(index, str(tmp_path))
        os.replace(tmp_path, faiss_path)
        print(f"  FAISS: {index.ntotal} vectors -> {faiss_path.name}")
    except ImportError:
        npy_path = Path(index_dir) / f"{index_name}.vectors.npy"
        np.save(str(npy_path), vectors)
        print(f"  [WARN] faiss not available, saved vectors as .npy")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ingest repo knowledge into JCoder indexes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fts5-only", action="store_true", help="Skip FAISS embedding")
    mode.add_argument("--faiss-only", action="store_true",
                      help="Embed the chunks of indexes built earlier (reads "
                           "<name>.meta.json, leaves the FTS5 index untouched)")
    parser.add_argument("--sources", nargs="*", help="Specific sources to ingest")
    parser.add_argument("--manifest", default="",
                        help="JSON file {index: {paths: [...], description}} "
                             "replacing the built-in source list")
    parser.add_argument("--index-dir", default=os.environ.get("JCODER_INDEX_DIR", ""),
                        help="Index directory (default: $JCODER_INDEX_DIR, else data/indexes)")
    args = parser.parse_args(argv)

    index_dir = Path(args.index_dir) if args.index_dir else _ROOT / "data" / "indexes"
    index_dir.mkdir(parents=True, exist_ok=True)

    all_sources = load_manifest(args.manifest) if args.manifest else SOURCES
    sources = args.sources or list(all_sources.keys())
    t0_all = time.time()

    for name in sources:
        if name not in all_sources:
            print(f"[SKIP] Unknown source: {name}")
            continue

        src = all_sources[name]
        print(f"\n{'='*60}")
        print(f"Ingesting: {name} — {src['description']}")
        print(f"{'='*60}")

        if args.faiss_only:
            try:
                all_chunks = load_indexed_chunks(name, index_dir)
            except (OSError, ValueError, KeyError) as e:
                print(f"  [SKIP] no usable {name}.meta.json ({e}); build the FTS5 index first")
                continue
            print(f"  Chunks: {len(all_chunks)} (from {name}.meta.json)")
        else:
            stats = collections.Counter()
            files = read_files(src["paths"], stats)
            print(f"  Files: {len(files)}")
            if stats:
                print("  " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))

            if not files:
                print(f"  [SKIP] No files found")
                continue

            all_chunks = []
            for f in files:
                all_chunks.extend(chunk_text(f["text"], f["path"]))
            print(f"  Chunks: {len(all_chunks)}")

            count = build_fts5(all_chunks, name, index_dir)
            size_mb = (index_dir / f"{name}.fts5.db").stat().st_size / 1024 / 1024
            print(f"  FTS5: {count} chunks -> {name}.fts5.db ({size_mb:.1f} MB)")

        if not args.fts5_only and len(all_chunks) > 0:
            print(f"  Building FAISS on cuda:1...")
            try:
                build_faiss(all_chunks, name, index_dir)
            except Exception as e:
                print(f"  [WARN] FAISS failed: {e}")

    elapsed = time.time() - t0_all
    print(f"\n{'='*60}")
    print(f"Done in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
