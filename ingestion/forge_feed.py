"""Import sealed CorpusForge core exports without parsing or embedding again.

The producer owns extraction, deduplication and embeddings. This adapter preserves
source identity, checks exact bytes and row alignment, and publishes an immutable
JCoder library. It never loads a language/embedding model or moves an index to GPU.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from core.doc_index import DocIndexWriter

CORE_FILES = ("chunks.jsonl", "vectors.npy", "entities.jsonl", "manifest.json")
MODEL_ALIASES = {
    "nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5",
    "nomic-embed-text-v1.5": "nomic-ai/nomic-embed-text-v1.5",
    "nomic-embed-text:latest": "nomic-ai/nomic-embed-text-v1.5",
}


def canonical_model(name: str) -> str:
    return MODEL_ALIASES.get(name, name)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _publication_lock(directory: Path, library: str):
    path = directory / ("." + library + ".publish.lock")
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Another import is publishing this library; inspect its lock before retrying") from error
    try:
        with os.fdopen(descriptor, "w") as stream:stream.write(str(os.getpid()))
        yield
    finally:path.unlink()


def _existing_report(feed_path: Path, fingerprint: str) -> dict:
    existing = json.loads(feed_path.read_text(encoding="utf-8"))
    if existing.get("source_fingerprint") != fingerprint:
        raise ValueError("Existing publication has a different identity")
    artifacts = existing.get("output_sha256", {})
    library = existing.get("library", "")
    required = {library + ".fts5.db", library + ".forge-meta.jsonl"}
    if not existing.get("keyword_only"):required.add(library + ".faiss")
    if not required.issubset(artifacts):raise ValueError("Existing publication is missing artifact hashes")
    for name, expected in artifacts.items():
        if Path(name).name != name or sha256(_artifact(feed_path.parent, name)) != expected:
            raise ValueError("Existing publication failed its artifact hash check")
    return {**existing, "already_published": True}


def _artifact(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        raise ValueError(f"Missing or external export artifact: {name}")
    return path


def inspect_export(export_dir: str | Path) -> dict:
    """Validate a producer-sealed snapshot; this is not an extraction-quality audit."""
    root = Path(export_dir).resolve()
    ready_path = _artifact(root, "READY.json")
    ready = json.loads(ready_path.read_text(encoding="utf-8-sig"))
    if ready.get("version") != 1 or ready.get("scope") != "core_artifacts_only":
        raise ValueError("Unsupported CorpusForge publication seal")
    hashes = ready.get("sha256", {})
    if set(hashes) != set(CORE_FILES):
        raise ValueError("The seal must identify all four core artifacts")
    actual = {name: sha256(_artifact(root, name)) for name in CORE_FILES}
    if actual != hashes:
        raise ValueError("Export hash mismatch; do not import a changing or damaged bundle")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    model = canonical_model(str(manifest.get("embedding_model", "")).strip())
    if not model:
        raise ValueError("The producer must identify its embedding model")
    vectors = np.load(root / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if vectors.ndim != 2 or vectors.dtype.kind != "f" or vectors.shape[1] < 1:
        raise ValueError("Expected a two-dimensional floating-point vector array")
    chunk_only = manifest.get("embedding_status") == "not_requested"
    expected_rows = 0 if chunk_only else manifest.get("chunk_count")
    if vectors.shape != (expected_rows, manifest.get("vector_dim")):
        raise ValueError("Manifest counts/dimensions disagree with stored vectors")
    if chunk_only and manifest.get("vector_count") != 0:
        raise ValueError("A chunk-only export must explicitly declare zero vectors")
    seen = set()
    with (root / "chunks.jsonl").open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            ident = row.get("chunk_id")
            if not isinstance(ident, str) or not ident or ident in seen:
                raise ValueError(f"Missing or duplicate chunk identity at row {number}")
            seen.add(ident)
            if not re.fullmatch(r"[0-9a-fA-F]{64}", str(row.get("source_doc_hash", ""))):
                raise ValueError(f"Missing source SHA256 at row {number}")
            if not row.get("source_path") or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Missing source path or passage text at row {number}")
    if len(seen) != manifest.get("chunk_count") or (not chunk_only and len(seen) != len(vectors)):
        raise ValueError("Chunk rows do not align with vector rows")
    zeros = 0
    for start in range(0, len(vectors), 4096):
        block = np.asarray(vectors[start:start + 4096], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError("Non-finite embedding values")
        zeros += int(np.count_nonzero(np.linalg.norm(block, axis=1) == 0))
    fingerprint = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    return {"export_dir": str(root), "source_fingerprint": fingerprint,
            "sha256": actual, "seal_sha256": sha256(ready_path),
            "chunks": len(seen), "dimension": int(vectors.shape[1]),
            "vector_rows": len(vectors), "chunk_only": chunk_only,
            "embedding_model": model, "embedding_revision": manifest.get("embedding_revision", "unrecorded"),
            "zero_vectors": zeros, "publication_scope": ready["scope"],
            "limitation": "A seal establishes this core snapshot, not parser quality or corpus completeness."}


def import_export(export_dir: str | Path, index_dir: str | Path, name: str,
                  *, keyword_only: bool = False, reference_tier: str = "general_reference") -> dict:
    """Publish a versioned library; an existing library is never overwritten."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Use a simple library name without path components")
    if reference_tier not in ("general_reference", "verified_project"):
        raise ValueError("Unknown reference tier")
    report = inspect_export(export_dir)
    if report["chunk_only"] and not keyword_only:
        raise ValueError("A chunk-only export requires an explicit keyword-only import")
    if report["zero_vectors"] and not keyword_only:
        raise ValueError("Zero vectors cannot form a semantic index; use an explicit keyword-only import")
    root = Path(report["export_dir"])
    destination = Path(index_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    mode = "sparse" if keyword_only else "hybrid"
    library = name + "__" + report["source_fingerprint"][:16] + "_" + mode
    if reference_tier == "verified_project":library += "_verified"
    published = destination / (library + ".fts5.db")
    feed_path = destination / (library + ".feed.json")
    if published.exists():
        return _existing_report(feed_path, report["source_fingerprint"])

    grouped = OrderedDict()
    with (root / "chunks.jsonl").open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            grouped.setdefault(row["source_doc_hash"].lower(), []).append((index, row))
    with tempfile.TemporaryDirectory(prefix=".forge-import-", dir=destination) as directory:
        stage = Path(directory)
        db = stage / (library + ".fts5.db")
        order = []
        with DocIndexWriter(str(db)) as writer:
            for source_hash, entries in grouped.items():
                first = entries[0][1]
                chunks = []
                for seq, (original_index, row) in enumerate(entries):
                    order.append(original_index)
                    chunks.append({"id": row["chunk_id"], "content": row["text"],
                        "context": str(row.get("heading") or row.get("document_title") or ""),
                        "source_path": row["source_path"], "seq": seq,
                        "page_start": row.get("page_start", row.get("page", 0)),
                        "page_end": row.get("page_end", row.get("page", 0))})
                writer.add_document({"doc_id": "forge:" + source_hash,
                    "title": first.get("document_title") or Path(first["source_path"]).name,
                    "source_path": first["source_path"], "file_hash": source_hash,
                    "family": first.get("document_family") or source_hash,
                    "meta": {"reference_tier": reference_tier,
                        "source_aliases": sorted({r["source_path"] for _, r in entries}),
                        "forge_source_fingerprint": report["source_fingerprint"]}}, chunks)
            info = {"embed_model": report["embedding_model"], "embed_dimension": report["dimension"],
                    "embed_normalized": not keyword_only, "forge_source_fingerprint": report["source_fingerprint"],
                    "embedding_status": "not_requested" if report["chunk_only"] else "provided",
                    "reference_tier": reference_tier, "embed_model_revision": report["embedding_revision"]}
            if "nomic-embed-text" in report["embedding_model"]:
                info["embed_query_prefix"] = "search_query: "
                info["embed_document_prefix"] = "search_document: "
            for key, value in info.items():writer.set_info(key, value)
            writer.optimize()

        if not keyword_only:
            import faiss  # CPU index only: no GPU probing or embedding model.
            vectors = np.load(root / "vectors.npy", mmap_mode="r", allow_pickle=False)
            index = faiss.IndexIDMap2(faiss.IndexFlatIP(report["dimension"]))
            for start in range(0, len(order), 1024):
                block = np.array(vectors[order[start:start + 1024]], dtype=np.float32, order="C", copy=True)
                faiss.normalize_L2(block)
                ids = np.arange(start + 1, start + len(block) + 1, dtype=np.int64)
                index.add_with_ids(block, ids)
            faiss.write_index(index, str(stage / (library + ".faiss")))

        # Preserve producer metadata without repeating passage text in the index.
        metadata = stage / (library + ".forge-meta.jsonl")
        with metadata.open("w", encoding="utf-8", newline="\n") as output:
            for entries in grouped.values():
                for _, row in entries:
                    kept = {k: v for k, v in row.items() if k not in ("text", "retrieval_text", "enriched_text")}
                    output.write(json.dumps(kept, ensure_ascii=False) + "\n")
        after = inspect_export(root)
        if after["source_fingerprint"] != report["source_fingerprint"] or after["seal_sha256"] != report["seal_sha256"]:
            raise ValueError("Producer snapshot changed during import")
        report.update({"library": library, "documents": len(grouped), "reference_tier": reference_tier,
                       "keyword_only": keyword_only, "already_published": False,
                       "output_sha256": {p.name: sha256(p) for p in stage.iterdir() if p.is_file()}})
        (stage / feed_path.name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        # The database is the visibility barrier. A reader never sees it before
        # the associated vector file, provenance record and import manifest.
        with _publication_lock(destination, library):
            if published.exists():return _existing_report(feed_path, report["source_fingerprint"])
            for path in stage.iterdir():
                if path != db:os.replace(path, destination / path.name)
            os.replace(db, published)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "import"))
    parser.add_argument("export_dir")
    parser.add_argument("--index-dir")
    parser.add_argument("--name", default="forge_references")
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    if args.action == "import":
        if not args.index_dir:parser.error("import requires --index-dir")
        result = import_export(args.export_dir, args.index_dir, args.name, keyword_only=args.keyword_only)
    else:result = inspect_export(args.export_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":main()
