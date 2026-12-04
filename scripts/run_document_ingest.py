"""Run ingest_documents() on all rare-format downloads.

Ingests EPUBs, XLS/XLSX, SVGs, .dia, .drawio, .rst files using
the parser registry and HybridRAG-compatible chunking (1200/200/768).
"""
import os
import sys
import time

# Ensure project root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import replace

from core.config import ModelConfig, load_config
from core.embedding_engine import EmbeddingEngine
from ingestion.corpus_pipeline import CorpusPipeline


def embedder_config(config=None) -> ModelConfig:
    """The embedder every other index is built and queried with.

    This script used to hardcode nomic-embed-text-v2-moe while the
    configured embedder (config/models.yaml, also what
    tools/build_faiss_indexes.py and the query side use) is a different
    model: same 768 dimensions, incomparable vectors, so searches against
    the resulting index returned noise.  JCODER_EMBED_MODEL overrides the
    name, as in the other embedding scripts.
    """
    # resolve_provider=False: the embedder does not depend on the chat
    # provider, and resolving one probes local ports.
    cfg = (config or load_config(resolve_provider=False)).embedder
    override = os.environ.get("JCODER_EMBED_MODEL", "").strip()
    if override:
        cfg = replace(cfg, name=override)
    if not cfg.dimension:
        cfg = replace(cfg, dimension=768)
    return cfg


def main():
    config = load_config(resolve_provider=False)
    # The configured storage paths are absolute; StorageConfig() defaults
    # ("data") depended on the directory the script was started from.
    storage = config.storage
    print(f"Data dir: {storage.data_dir}")

    embed_config = embedder_config(config)
    print(f"Embedder: {embed_config.name} ({embed_config.dimension}d)")
    embedder = EmbeddingEngine(config=embed_config)

    pipeline = CorpusPipeline(
        embedding_engine=embedder,
        storage_config=storage,
        batch_size=64,
        dimension=embed_config.dimension,
    )

    source_dir = os.path.join(storage.data_dir, "raw_downloads", "rare_formats")
    if not os.path.isdir(source_dir):
        print(f"ERROR: Source dir not found: {source_dir}")
        sys.exit(1)

    print(f"Source: {source_dir}")
    print("Starting document ingest (HybridRAG-compatible: 1200/200/768)...")
    t0 = time.time()

    stats = pipeline.ingest_documents(
        source_dir=source_dir,
        index_name="rare_format_documents",
        hybridrag_compat=True,
    )

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  Files processed: {stats.files_processed}")
    print(f"  Chunks created:  {stats.chunks_created}")
    print(f"  Chunks embedded: {stats.chunks_embedded}")
    if stats.errors:
        print(f"  Errors ({len(stats.errors)}):")
        for e in stats.errors[:10]:
            print(f"    - {e}")


if __name__ == "__main__":
    main()
