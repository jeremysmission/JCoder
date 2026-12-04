"""`jcoder library ...`: fill, inspect and search document libraries.

A library is a document index (core/doc_index.py) built from a folder of
books, papers, notes and slides.  It lives in the index folder next to the
code indexes, so `ask`, the agent's knowledge search and federated search
all find it without further set-up.

None of these commands needs the chat model.  `embed` loads the embedding
model; everything else is plain file reading and SQLite.
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

import click
from rich.console import Console
from rich.table import Table

console = Console()


def _index_dir(ctx) -> str:
    config = ctx.obj["config"]
    return os.path.abspath(config.storage.index_dir)


def _context_options(ctx, plain: bool):
    """Context options from default.yaml, or None for raw ranked hits."""
    if plain:
        return None
    from core.context_builder import ContextOptions

    retrieval = ctx.obj["config"].retrieval
    if not getattr(retrieval, "context_builder", True):
        return None
    return ContextOptions.from_mapping({
        "mmr_lambda": retrieval.mmr_lambda,
        "neighbor_window": retrieval.neighbor_window,
        "max_passage_chars": retrieval.max_passage_chars,
        "context_order": retrieval.context_order,
    })


def _library_names(index_dir: str) -> List[str]:
    """Names of the document libraries in the index folder."""
    import sqlite3

    from core.doc_index import is_document_index

    names = []
    if not os.path.isdir(index_dir):
        return names
    for entry in sorted(os.scandir(index_dir), key=lambda e: e.name):
        if not entry.name.endswith(".fts5.db") or not entry.is_file():
            continue
        try:
            conn = sqlite3.connect(f"file:{entry.path}?mode=ro", uri=True)
            try:
                if is_document_index(conn):
                    names.append(entry.name[: -len(".fts5.db")])
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    return names


def _require_library(index_dir: str, name: str) -> str:
    path = os.path.join(index_dir, name + ".fts5.db")
    if not os.path.exists(path):
        known = ", ".join(_library_names(index_dir)) or "none yet"
        raise click.ClickException(
            f"No library named '{name}' in {index_dir} (libraries: {known}). "
            f"Create it with: jcoder library add <folder> --name {name}")
    return path


def open_library_engine(ctx, name: str):
    """IndexEngine opened on a library (keyword search; vectors if present)."""
    from core.index_engine import IndexEngine

    config = ctx.obj["config"]
    _require_library(_index_dir(ctx), name)
    engine = IndexEngine(config.embedder.dimension or 768, config.storage,
                         config.retrieval.rrf_k, sparse_only=True)
    engine.load(name)
    if not engine.is_document_index:
        engine.close()
        raise click.ClickException(
            f"'{name}' is an index in the older format, not a document library. "
            f"`jcoder library search` can still read it; for answers use "
            f"`jcoder ask --index-name {name}`.")
    return engine


def _is_document_library(path: str) -> bool:
    import sqlite3
    from core import doc_index
    try:
        conn = sqlite3.connect("file:" + path.replace(os.sep, "/") + "?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        return bool(doc_index.is_document_index(conn))
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _search_older_index(ctx, name: str, query: str, top: int):
    """Keyword hits from a code or knowledge index in the older format.

    These hold no sections, pages or neighbours, so the hits are shown as
    they rank.  Rows are read on demand: nothing is loaded into memory.
    """
    from agent.config_yaml_helpers import _load_fts5_index

    engine = _load_fts5_index(_require_library(_index_dir(ctx), name), name)
    try:
        return [dict(meta, score=score)
                for score, meta in engine.search_fts5_direct(query, top)]
    finally:
        engine.close()


@click.group("library")
@click.pass_context
def library_cmd(ctx):
    """Document libraries: add books and papers, list, search, embed."""


@library_cmd.command("add")
@click.argument("paths", nargs=-1, required=True,
                type=click.Path(exists=True, file_okay=True, dir_okay=True))
@click.option("--name", default="library", show_default=True,
              help="Library to add to (created if missing).")
@click.option("--all-versions", is_flag=True,
              help="Keep every version and copy of a document, not only the newest.")
@click.option("--ocr", is_flag=True,
              help="Run OCR on scanned pages (needs the tesseract program).")
@click.option("--max-files", default=0, help="Stop after this many files (0 = all).")
@click.pass_context
def library_add(ctx, paths, name, all_versions, ocr, max_files):
    """Add files or folders (PDF, Word, PowerPoint, EPUB, Markdown, text).

    Safe to repeat: unchanged files are skipped, changed files replace
    their earlier version, and of several versions of one document only
    the newest is kept.  The source folders are only read.
    """
    from ingestion.library import LibraryBuilder

    try:
        builder = LibraryBuilder(_index_dir(ctx), name,
                                 progress=lambda message: console.print(f"  {message}"))
        report = builder.add([os.path.abspath(p) for p in paths],
                             all_versions=all_versions, ocr=ocr, max_files=max_files)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    console.print(
        f"[bold green][OK][/] {len(report.added)} document(s), "
        f"{report.chunks_added} passages added to '{name}' in {report.elapsed_s:.0f}s")
    table = Table(show_header=False, box=None)
    for label, count in (
            ("already in the library (unchanged)", len(report.unchanged)),
            ("older versions / copies skipped", len(report.superseded)),
            ("earlier versions replaced", len(report.replaced)),
            ("no readable text", len(report.empty)),
            ("failed", len(report.failed)),
            ("archives not opened (extract first)", len(report.archives)),
            ("other file types ignored", len(report.unsupported))):
        if count:
            table.add_row(f"  {label}", str(count))
    if table.row_count:
        console.print(table)
    for path, why in report.failed:
        console.print(f"  [red]failed[/] {os.path.basename(path)}: {why}")
    for path in report.empty:
        console.print(f"  [yellow]no text[/] {os.path.basename(path)}")
    for doc in report.needs_attention:
        console.print(f"  [yellow]check[/] {os.path.basename(doc['path'])}: "
                      + "; ".join(doc["warnings"]))
    if report.added:
        console.print(f"Search it: jcoder library search \"your question\" --name {name}")
    if report.failed and not report.added and not report.unchanged:
        raise SystemExit(1)


@library_cmd.command("list")
@click.option("--name", default=None, help="Show the documents of one library.")
@click.pass_context
def library_list(ctx, name):
    """List libraries, or the documents in one."""
    from ingestion.library import LibraryBuilder

    index_dir = _index_dir(ctx)
    if name is None:
        names = _library_names(index_dir)
        if not names:
            console.print(f"No libraries in {index_dir}. "
                          "Create one with: jcoder library add <folder> --name <name>")
            return
        table = Table(title=f"Libraries in {index_dir}")
        for column in ("Name", "Documents", "Passages", "Vectors", "Size MB"):
            table.add_column(column)
        for library in names:
            builder = LibraryBuilder(index_dir, library)
            docs = builder.documents()
            vectors = "-"
            if os.path.exists(builder.vector_path):
                try:
                    vectors = str(len(builder.embedded_rowids()))
                except Exception:
                    vectors = "?"
            table.add_row(library, str(len(docs)), str(sum(d["chunks"] or 0 for d in docs)),
                          vectors, f"{os.path.getsize(builder.db_path) / 1e6:.1f}")
        console.print(table)
        return
    _require_library(index_dir, name)
    docs = LibraryBuilder(index_dir, name).documents()
    table = Table(title=f"Library '{name}': {len(docs)} documents")
    for column in ("Title", "Pages", "Passages", "Text quality", "Added", "File"):
        table.add_column(column)
    for doc in docs:
        quality = doc["meta"].get("text_quality")
        table.add_row(
            (doc["title"] or "")[:60], str(doc["pages"] or ""), str(doc["chunks"] or 0),
            f"{quality:.2f}" if isinstance(quality, (int, float)) else "",
            time.strftime("%Y-%m-%d", time.localtime(doc["ingested_at"] or 0)),
            os.path.basename(doc["source_path"] or "")[:48])
    console.print(table)


@library_cmd.command("search")
@click.argument("query")
@click.option("--name", default="library", show_default=True)
@click.option("-k", "--top", default=5, show_default=True, help="Passages to show.")
@click.option("--plain", is_flag=True,
              help="Raw ranked hits: no variety selection, no neighbouring passages.")
@click.option("--vectors/--no-vectors", default=False,
              help="Also use the library's vectors (loads the embedding model).")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
@click.option("--chars", default=700, show_default=True, help="Characters shown per passage.")
@click.pass_context
def library_search(ctx, query, name, top, plain, vectors, as_json, chars):
    """Search a library and show the passages (no chat model involved).

    Also reads the code and knowledge indexes built by `ingest` and
    `ingest-corpus` (for example --name python_docs), by keyword.
    """
    from core.retrieval_engine import RetrievalEngine
    from core.context_builder import citation

    config = ctx.obj["config"]
    if not _is_document_library(_require_library(_index_dir(ctx), name)):
        started = time.perf_counter()
        passages = _search_older_index(ctx, name, query, top)
        _show_passages(passages, query, name, (time.perf_counter() - started) * 1000,
                       as_json, chars)
        return
    engine = open_library_engine(ctx, name)
    embedder = None
    try:
        if vectors and engine.has_vectors:
            from cli.commands import _build_embedder
            from core.network_gate import NetworkGate
            gate = NetworkGate(mode=config.network.mode, allowlist=config.network.allowlist)
            embedder = _build_embedder(config, gate)
        else:
            # No vectors wanted: make the engine blind to the vector file.
            engine._doc_cache_for_path()["vectors"] = None
        retriever = RetrievalEngine(
            embedder, engine, None, top_k=max(top * 6, 30), rerank_top_n=top,
            context_options=_context_options(ctx, plain),
            local_rerank=bool(getattr(config.retrieval, "local_rerank", False)))
        started = time.perf_counter()
        passages = retriever.retrieve(query)
        elapsed_ms = (time.perf_counter() - started) * 1000
    finally:
        engine.close()
        if embedder is not None:
            embedder.close()
    _show_passages(passages, query, name, elapsed_ms, as_json, chars)


def _show_passages(passages, query, name, elapsed_ms, as_json, chars):
    from core.context_builder import citation

    if as_json:
        click.echo(json.dumps({
            "query": query, "library": name, "elapsed_ms": round(elapsed_ms, 1),
            "passages": [{
                "label": citation(p), "content": p.get("content", ""),
                "source_path": p.get("source_path", ""), "doc_title": p.get("doc_title", ""),
                "context": p.get("context", ""), "page_start": p.get("page_start", 0),
                "page_end": p.get("page_end", 0), "chunk_ids": p.get("chunk_ids", [p.get("id")]),
            } for p in passages]}, ensure_ascii=False, indent=1))
        return
    if not passages:
        console.print("No passages found.")
        return
    for number, passage in enumerate(passages, 1):
        console.print(f"[bold cyan][{number}] {citation(passage)}[/]", highlight=False)
        text = passage.get("content", "")
        shown = text if len(text) <= chars else text[:chars].rstrip() + " ..."
        console.print(shown, highlight=False, markup=False)
        console.print()
    console.print(f"[dim]{len(passages)} passage(s) in {elapsed_ms:.0f} ms[/]")


@library_cmd.command("embed")
@click.option("--name", default="library", show_default=True)
@click.option("--batch-size", default=32, show_default=True)
@click.option("--limit", default=0, help="Embed at most this many passages now (0 = all).")
@click.pass_context
def library_embed(ctx, name, batch_size, limit):
    """Add vectors to a library (optional; resumable).

    Loads the embedding model: on a GPU when one has free memory, otherwise
    on the CPU.  Set JCODER_EMBED_DEVICE=cpu to keep it off the GPUs.  Can
    be stopped and run again; passages that already have a vector are
    skipped.  Keyword search works without this step.
    """
    from cli.commands import _build_embedder
    from core.network_gate import NetworkGate
    from ingestion.library import LibraryBuilder

    config = ctx.obj["config"]
    index_dir = _index_dir(ctx)
    _require_library(index_dir, name)
    if ctx.obj.get("mock"):
        from core.mock_backend import MockEmbedder
        embedder = MockEmbedder(dimension=config.embedder.dimension or 768)
        model_name = "mock"
    else:
        gate = NetworkGate(mode=config.network.mode, allowlist=config.network.allowlist)
        embedder = _build_embedder(config, gate)
        model_name = config.embedder.name
    builder = LibraryBuilder(index_dir, name,
                             progress=lambda message: console.print(f"  {message}"))
    try:
        result = builder.embed(embedder, model_name=model_name,
                               batch_size=batch_size, limit=limit)
    except (ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        embedder.close()
    console.print(
        f"[bold green][OK][/] {result['embedded']} passages embedded in "
        f"{result['elapsed_s']:.0f}s; {result['vectors']} vectors in '{name}', "
        f"{result['remaining']} still without one")


@library_cmd.command("remove")
@click.argument("selector")
@click.option("--name", default="library", show_default=True)
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
@click.pass_context
def library_remove(ctx, selector, name, yes):
    """Remove documents whose title, file path or id contains SELECTOR."""
    from ingestion.library import LibraryBuilder

    index_dir = _index_dir(ctx)
    _require_library(index_dir, name)
    builder = LibraryBuilder(index_dir, name)
    needle = selector.lower()
    matches = [d for d in builder.documents()
               if needle == d["doc_id"].lower() or needle in (d["title"] or "").lower()
               or needle in (d["source_path"] or "").lower()]
    if not matches:
        console.print(f"Nothing in '{name}' matches '{selector}'.")
        return
    for doc in matches:
        console.print(f"  {doc['title']}  ({os.path.basename(doc['source_path'] or '')})")
    if not yes and not click.confirm(f"Remove {len(matches)} document(s) from '{name}'?"):
        console.print("Nothing removed.")
        return
    removed = builder.remove(selector)
    console.print(f"[bold green][OK][/] removed {len(removed)} document(s)")


@library_cmd.command("eval")
@click.option("--name", default="library", show_default=True)
@click.option("--questions", "questions_path", required=True,
              type=click.Path(exists=True, dir_okay=False),
              help="JSON lines: {\"question\": ..., \"expect\": [text fragments]} per line.")
@click.option("-k", "--top", default=10, show_default=True)
@click.option("--show-misses", is_flag=True)
@click.option("--ablation", is_flag=True,
              help="Also show what each retrieval step contributes: the question "
                   "set is run once per configuration with one step switched off.")
@click.pass_context
def library_eval(ctx, name, questions_path, top, show_misses, ablation):
    """Measure retrieval quality on a question file (no chat model)."""
    from evaluation.retrieval_metrics import ablation as run_ablation
    from evaluation.retrieval_metrics import evaluate_library, load_questions

    engine = open_library_engine(ctx, name)
    rows = []
    try:
        engine._doc_cache_for_path()["vectors"] = None
        questions = load_questions(questions_path)
        summary = evaluate_library(engine, questions, top_k=top,
                                   context_options=_context_options(ctx, False))
        if ablation:
            rows = run_ablation(engine, questions, top_k=top)
    finally:
        engine.close()
    if rows:
        steps = Table(title=f"What each step contributes ({summary['questions']} questions)")
        for column in ("Configuration", "hit@1", "hit@5", f"hit@{top}", "MRR", "Text returned"):
            steps.add_column(column)
        for row in rows:
            steps.add_row(row["name"], f"{row['hit@1']:.3f}", f"{row.get('hit@5', 0.0):.3f}",
                          f"{row.get(f'hit@{top}', 0.0):.3f}", f"{row['mrr']:.3f}",
                          f"{row['mean_context_chars']:,.0f}")
        console.print(steps)
        console.print("One question is "
                      f"{100.0 / max(1, summary['questions']):.1f} points; smaller "
                      "differences are noise.", highlight=False)
    table = Table(title=f"Retrieval on '{name}': {summary['questions']} questions")
    table.add_column("Metric")
    table.add_column("Value")
    for key in ("hit@1", "hit@3", "hit@5", f"hit@{top}", "mrr", f"ndcg@{top}"):
        if key in summary:
            table.add_row(key, f"{summary[key]:.3f}")
    console.print(table)
    if show_misses:
        for miss in summary.get("misses", []):
            console.print(f"  miss: {miss}", highlight=False, markup=False)
