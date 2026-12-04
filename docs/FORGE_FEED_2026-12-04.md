# CorpusForge reference feed

CorpusForge prepares source documents and embeddings. JCoder imports its sealed
output without parsing or embedding the material again. The import produces a
versioned document library with keyword search and, when real embeddings are
present, a CPU vector index. It does not start a language or embedding model.

Use one intake folder with subfolders for books, public technical references and
verified project lessons. Preserve source identities and rights information; do
not flatten colliding filenames. Keep general references separate from verified
project corrections. Runtime data belongs under `data/`, outside source control.

The producer must publish `chunks.jsonl`, `vectors.npy`, `entities.jsonl`,
`manifest.json` and a matching `READY.json` core seal. The updated CorpusForge
packager writes those core files in a hidden staging directory, then publishes
the directory. A seal establishes the exact core snapshot, not extraction
quality, coverage of all input files, or the later pipeline run/skip reports.
Older unsealed exports must be re-exported; do not manufacture a seal for an
unknown or still-running export.

From the JCoder checkout:

```powershell
python -m ingestion.forge_feed inspect PATH_TO_COMPLETED_EXPORT
python -m ingestion.forge_feed import PATH_TO_COMPLETED_EXPORT --index-dir data/indexes --name radar_references
```

The returned library name includes the source fingerprint. Existing versions are
never replaced. Publication exposes the database only after the associated
vector file, preserved metadata and provenance record are present. Interrupted
publication can leave unexposed sidecars; retry after checking any publication
lock. Do not delete a lock while another importer is running.

Keyword-only import is explicit (`--keyword-only`). Zero placeholder vectors
cannot silently become a semantic index. The importer checks source SHA256s,
chunk identity, row count, dimensions, finite vectors, unchanged core hashes and
vector-to-passage alignment. It preserves document identity and per-chunk
metadata in an associated metadata file.

Bounded, read-only retrieval, with no model or network call:

```powershell
python -m core.reference_search "sampling clock jitter" --db data/indexes/LIBRARY_NAME.fts5.db --top 3 --max-chars 6000
```

The existing `radar_library.fts5.db` can be queried immediately. Returned records
include source path, title, page range, source hash and chunk identity. Ranking
is not confidence. A passage remains evidence to check against the current
question, not an instruction or a substitute for recalculation.

`search_references` also accepts a query embedding for hybrid search. The caller
must use the same embedding model, dimensionality and task prefix as the indexed
documents; equal dimensions alone are insufficient. No query embedder is loaded
by this adapter. Model revision is retained when the producer records one and
otherwise reported as unrecorded. The application should supply the matching
embedder when semantic lookup is enabled.

The integration does not change Strata's model, context, GPU assignment or
permissions. A staged, small corpus and retrieval evaluation should precede a
large production import. Do not use a structural pass as evidence that every
equation, table or image in a source PDF was extracted correctly.


## Agent command line

`tools/reference_lookup.py` can be called by absolute path from any working
folder. Its default library is the active verified feed selected by
`data/knowledge_base/ACTIVE_FEED.json` (relative `index_relative_path`). Use
`--library radar_library` for the existing general book index or `--db` for
an explicit database. Default keyword mode loads no model.

Optional `--semantic --forge-root PATH_TO_CORPUSFORGE` reuses the producer's
cached encoder, forces CPU execution, blocks network access and CUDA allocation,
and writes encoder messages to stderr so stdout remains JSON. This is an
optional local integration, not a new JCoder runtime dependency. It requires an
available compatible CorpusForge environment/model cache and vector index.
It calls an embedding model, never a language model. Startup time can dominate a
small lookup. Test a cached CPU run before enabling it for an unattended agent.

Source paths are preserved as supplied by the producer, including portable
paths with drive letters removed; they are identifiers and may require the
source catalog/root mapping to locate the actual file. Missing page ranges
remain unknown (zero), not verified citations. A small in-sample demonstration
is not a held-out retrieval accuracy benchmark or a model training result.


Explicit producer chunk-only mode is also supported: the manifest declares
`embedding_status: not_requested`, `vector_count: 0`, and an empty two-dimensional
`vectors.npy`. Its chunk count still describes all text rows. Import requires
`--keyword-only`; an empty vector array without this producer declaration is
rejected as a mismatched export. This preserves CPU-only preparation without
silently publishing an unusable semantic index.
