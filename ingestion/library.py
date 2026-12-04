"""
Library builder
---------------
Fills a document index from a folder of books, papers, notes and slides.

Non-programmer explanation:
Point it at a folder.  For every readable file it works out the structure
(ingestion/pdf_parser.py and friends), cuts it into passages
(ingestion/book_chunker.py) and stores them (core/doc_index.py).  It is
safe to run again and again:

  * a file already in the library (same bytes) is skipped;
  * a changed file replaces its earlier self;
  * of several versions of one document ("Guide_v1.3", "Guide_v1.9",
    "Guide_v1.9 - Copy", dated copies, a .pdf render of a .docx) only the
    newest is kept, because old versions answer questions with text that
    has since been corrected.  ``all_versions=True`` keeps them all;
  * each file is its own transaction, so an interrupted run loses nothing.

Nothing is written to the source folder.  No model is needed: the result
is keyword-searchable at once.  Vectors are a separate, resumable step
(``embed``) that can wait until a GPU is free.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .book_chunker import BookChunker, ChunkerSettings, mine_acronyms
from .doc_structure import ParsedDocument

# Formats read with their own structure-aware parser, best first when the
# same document exists in several formats.
_FORMAT_RANK = {
    ".docx": 0, ".pptx": 1, ".pdf": 2, ".epub": 3, ".md": 4, ".rst": 5,
    ".html": 6, ".htm": 6, ".odt": 7, ".odp": 7, ".ppt": 8, ".txt": 9,
}
SUPPORTED_EXTENSIONS = frozenset(_FORMAT_RANK)
_ARCHIVES = frozenset({".zip", ".gz", ".tar", ".tgz", ".7z", ".rar"})
_SKIP_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv", "$recycle.bin",
    "system volume information",
})

_COPY = re.compile(r"(?:[\s_-]+copy(?:[\s_-]*\(?\d+\)?)?|\s*\(\d+\))$", re.IGNORECASE)
_HASH_TAIL = re.compile(r"__[0-9a-f]{6,12}$", re.IGNORECASE)
_DATE = re.compile(r"(?<!\d)(20\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?:[-_T]?\d{4,6})?(?!\d)")
_VERSION = re.compile(r"(?<![a-z0-9])(?:v|ver|version|rev)[\s_.-]?(\d+(?:\.\d+){0,3})(?![a-z0-9])", re.IGNORECASE)


def version_family(path: str) -> Tuple[str, Tuple]:
    """``(family, order)`` for a file name.

    Files in one family are versions or copies of the same document; the
    one with the greatest ``order`` is the newest.  The family is the name
    with copy marks, dates, version numbers and extraction hashes removed.
    """
    base = os.path.basename(path)
    stem, ext = os.path.splitext(base)
    ext = ext.lower()
    if stem.lower().endswith(".tar"):
        stem = stem[:-4]
    name = stem
    for _ in range(3):
        cleaned = _COPY.sub("", name)
        cleaned = _HASH_TAIL.sub("", cleaned)
        if cleaned == name:
            break
        name = cleaned
    dates = [m.group(1) + m.group(2) + m.group(3) for m in _DATE.finditer(name)]
    name = _DATE.sub(" ", name)
    versions = [tuple(int(part) for part in m.group(1).split(".")) for m in _VERSION.finditer(name)]
    name = _VERSION.sub(" ", name)
    family = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    if len(family) < 3:
        family = re.sub(r"[^a-z0-9]+", " ", stem.lower()).strip() or base.lower()
    order = (max(versions) if versions else (), max(dates) if dates else "",
             -_FORMAT_RANK.get(ext, 99))
    return family, order


@dataclass
class Candidate:
    path: str
    family: str
    order: Tuple
    mtime: float
    size: int


@dataclass
class LibraryReport:
    """What one ``add`` run did."""

    added: List[Dict[str, Any]] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)
    superseded: List[Tuple[str, str]] = field(default_factory=list)   # (skipped, kept)
    replaced: List[str] = field(default_factory=list)
    empty: List[str] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)
    unsupported: List[str] = field(default_factory=list)
    archives: List[str] = field(default_factory=list)
    chunks_added: int = 0
    elapsed_s: float = 0.0

    @property
    def needs_attention(self) -> List[Dict[str, Any]]:
        """Documents whose text is doubtful: scanned pages or poor OCR."""
        return [d for d in self.added if d.get("warnings")]


def discover(paths: Sequence[str]) -> Tuple[List[str], List[str], List[str]]:
    """``(supported files, unsupported files, archives)`` under the given paths."""
    files: List[str] = []
    unsupported: List[str] = []
    archives: List[str] = []

    def consider(path: str) -> None:
        name = os.path.basename(path)
        if name.startswith("~$") or name.startswith("."):
            return                              # Office lock files, dot files
        ext = os.path.splitext(name)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            files.append(path)
        elif ext in _ARCHIVES:
            archives.append(path)
        else:
            unsupported.append(path)

    for root in paths:
        if os.path.isfile(root):
            consider(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in _SKIP_DIRS)
            for filename in sorted(filenames):
                consider(os.path.join(dirpath, filename))
    return files, unsupported, archives


def plan(files: Sequence[str], all_versions: bool = False
         ) -> Tuple[List[Candidate], List[Tuple[str, str]]]:
    """Choose which files to read. Returns ``(chosen, [(skipped, kept)])``."""
    candidates: List[Candidate] = []
    for path in files:
        try:
            stat = os.stat(path)
        except OSError:
            continue
        family, order = version_family(path)
        candidates.append(Candidate(path, family, order, stat.st_mtime, stat.st_size))
    if all_versions:
        return sorted(candidates, key=lambda c: c.path.lower()), []
    best: Dict[str, Candidate] = {}
    for candidate in candidates:
        current = best.get(candidate.family)
        if current is None or _newer(candidate, current):
            best[candidate.family] = candidate
    chosen = sorted(best.values(), key=lambda c: c.path.lower())
    kept_by_family = {c.family: c.path for c in chosen}
    skipped = [(c.path, kept_by_family[c.family]) for c in candidates
               if kept_by_family[c.family] != c.path]
    return chosen, skipped


def _newer(a: Candidate, b: Candidate) -> bool:
    """True when ``a`` should be kept instead of ``b``."""
    version_a, date_a, format_a = a.order
    version_b, date_b, format_b = b.order
    if version_a != version_b and (version_a and version_b):
        return version_a > version_b
    if date_a != date_b and (date_a and date_b):
        return date_a > date_b
    if format_a != format_b:
        return format_a > format_b
    if bool(version_a or date_a) != bool(version_b or date_b):
        # "Guide.docx" next to "Guide_2026-12-01.docx": the file's own
        # modification time decides which is the latest.
        return a.mtime > b.mtime
    if abs(a.mtime - b.mtime) > 1.0:
        return a.mtime > b.mtime
    return len(os.path.basename(a.path)) < len(os.path.basename(b.path))


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_document(path: str, ocr: bool = False) -> ParsedDocument:
    """Parse any supported file into blocks."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from .pdf_parser import PdfParser
        return PdfParser(ocr=ocr).parse(path)
    if ext == ".docx":
        from .office_modern_parser import DocxParser
        return DocxParser().parse(path)
    if ext == ".pptx":
        from .office_modern_parser import PptxParser
        return PptxParser().parse(path)
    from .office_modern_parser import text_to_blocks
    from .pdf_parser import title_from_filename
    if ext in (".md", ".txt", ".rst"):
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        parser_name = "text"
    else:
        from .parser_registry import parse_file
        text, details = parse_file(path)
        if details.get("error") and not text:
            raise ValueError(str(details["error"]))
        parser_name = str(details.get("parser", "registry"))
    blocks = text_to_blocks(text)
    title = title_from_filename(path)
    first = next((b for b in blocks if b.kind == "heading" and b.level == 1), None)
    if first is not None and ext == ".md":
        title = first.text
    return ParsedDocument(path, title, blocks, {"parser": parser_name, "pages": 0})


_TOKEN = re.compile(r"\S+")
_EDGE = ".,;:()[]{}\"'!?*\u201c\u201d\u2018\u2019\u2022<>/|=+-\u2013\u2014\u2212"
_WORDLIKE = re.compile(r"[^\W\d_]+(?:[-'\u2019/][^\W\d_]+)*")
_VOWEL = re.compile(r"[aeiouyAEIOUY\u00c0-\u024f\u0370-\u03ff]")
_SAMPLES = 5
_QUALITY_WARNING = 0.8


def text_quality(text: str, sample: int = 20000) -> float:
    """Rough 0-1 score: the share of word-bearing tokens that read as words.

    Numbers, units and operators do not count either way, so a table of
    figures or a page of equations is not mistaken for a bad scan.  What
    lowers the score is letters tangled with symbols ("~ileitsure~l",
    "4HE") and consonant strings: the marks of poorly recognised scans and
    of fonts without a character map.  A text with no words at all
    scores 0 unless it is mostly numbers.
    """
    if not text:
        return 0.0
    # Several stretches spread over the text: one bad chapter should show.
    piece = max(1000, sample // _SAMPLES)
    if len(text) <= sample:
        parts = [text]
    else:
        step = (len(text) - piece) // (_SAMPLES - 1)
        parts = [text[i * step:i * step + piece] for i in range(_SAMPLES)]
    words = junk = numbers = 0
    for part in parts:
        for token in _TOKEN.findall(part):
            core = token.strip(_EDGE)
            if not core:
                continue
            if not any(ch.isalpha() for ch in core):
                numbers += any(ch in "0123456789" for ch in core)
                continue
            if _WORDLIKE.fullmatch(core) and (len(core) <= 3 or _VOWEL.search(core)):
                words += 1
            elif len(core) <= 6 and core[0].isalpha() and not re.search(r"[^\w.()^'+=/-]", core):
                continue              # symbols and units: "f(u0)", "x2", "Pd", "Tk+1"
            else:
                junk += 1
    judged = words + junk
    if judged < 20:
        return 1.0 if numbers >= 20 else 0.0
    return words / judged


class LibraryBuilder:
    """Adds documents to (and removes them from) one document index."""

    def __init__(self, index_dir: str, name: str,
                 settings: Optional[ChunkerSettings] = None,
                 progress: Optional[Callable[[str], None]] = None):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name or ""):
            raise ValueError(
                "library name must be letters, digits, '_', '-' or '.', "
                "starting with a letter or digit")
        self.index_dir = index_dir
        self.name = name
        self.db_path = os.path.join(index_dir, name + ".fts5.db")
        self.vector_path = os.path.join(index_dir, name + ".faiss")
        self._chunker = BookChunker(settings)
        self._progress = progress or (lambda message: None)

    # -- adding ------------------------------------------------------------

    def add(self, paths: Sequence[str], all_versions: bool = False,
            ocr: bool = False, max_files: int = 0) -> LibraryReport:
        from core.doc_index import DocIndexWriter

        started = time.monotonic()
        report = LibraryReport()
        files, report.unsupported, report.archives = discover(paths)
        chosen, report.superseded = plan(files, all_versions)
        if max_files:
            chosen = chosen[:max_files]
        removed_rowids: List[int] = []
        with DocIndexWriter(self.db_path) as writer:
            for position, candidate in enumerate(chosen, 1):
                label = os.path.basename(candidate.path)
                try:
                    file_hash = file_sha256(candidate.path)
                    if writer.has_file_hash(file_hash):
                        report.unchanged.append(candidate.path)
                        continue
                    self._progress(f"[{position}/{len(chosen)}] {label}")
                    doc = parse_document(candidate.path, ocr=ocr)
                    doc_id = file_hash[:16]
                    chunks = self._chunker.chunk(doc, doc_id=doc_id)
                    if not chunks:
                        report.empty.append(candidate.path)
                        continue
                    # An earlier version of this file, or of its family, goes.
                    stale = set(writer.document_ids_for(source_path=candidate.path))
                    if not all_versions:
                        stale.update(writer.document_ids_for(family=candidate.family))
                    stale.discard(doc_id)
                    for old in sorted(stale):
                        removed_rowids.extend(writer.remove_document(old))
                        report.replaced.append(old)
                    quality = text_quality(doc.text)
                    pages = int(doc.meta.get("pages") or 0)
                    missing = int(doc.meta.get("pages_without_text") or 0)
                    warnings = []
                    if pages and missing and missing / pages > 0.1:
                        warnings.append(f"{missing} of {pages} pages are scans with no text")
                    repair = doc.meta.get("font_repair") or {}
                    lost = int(repair.get("dropped_chars") or 0)
                    if lost > 0.02 * max(1, len(doc.text)):
                        warnings.append(
                            f"{lost} characters are in fonts that cannot be read "
                            f"({', '.join(repair.get('unreadable_fonts', [])[:4])})")
                    if quality < _QUALITY_WARNING:
                        warnings.append(
                            f"text quality {quality:.2f}: poorly recognised scan, or fonts "
                            "whose characters cannot be read")
                    meta = dict(doc.meta)
                    meta["text_quality"] = round(quality, 3)
                    stored = writer.add_document({
                        "doc_id": doc_id, "title": doc.title,
                        "source_path": candidate.path, "file_hash": file_hash,
                        "family": candidate.family, "pages": pages,
                        "file_mtime": candidate.mtime, "meta": meta,
                    }, chunks, mine_acronyms(doc.text))
                    report.chunks_added += stored
                    report.added.append({
                        "path": candidate.path, "title": doc.title, "pages": pages,
                        "chunks": stored, "chars": doc.char_count,
                        "text_quality": round(quality, 3), "warnings": warnings,
                        "pages_without_text": missing,
                    })
                except Exception as exc:
                    report.failed.append((candidate.path, f"{type(exc).__name__}: {exc}"))
            if report.added or report.replaced:
                writer.optimize()
        if removed_rowids:
            self._remove_vectors(removed_rowids)
        report.elapsed_s = time.monotonic() - started
        return report

    def remove(self, selector: str) -> List[str]:
        """Remove documents whose id, title or path contains ``selector``."""
        from core.doc_index import DocIndexWriter

        needle = selector.lower()
        removed: List[str] = []
        rowids: List[int] = []
        with DocIndexWriter(self.db_path) as writer:
            for doc in writer.documents():
                if (needle == doc["doc_id"].lower() or needle in (doc["title"] or "").lower()
                        or needle in (doc["source_path"] or "").lower()):
                    rowids.extend(writer.remove_document(doc["doc_id"]))
                    removed.append(doc["title"] or doc["source_path"])
        if rowids:
            self._remove_vectors(rowids)
        return removed

    def documents(self) -> List[Dict[str, Any]]:
        from core.doc_index import DocIndexWriter

        if not os.path.exists(self.db_path):
            return []
        with DocIndexWriter(self.db_path) as writer:
            return writer.documents()

    # -- vectors -----------------------------------------------------------

    def _remove_vectors(self, rowids: Sequence[int]) -> None:
        if not os.path.exists(self.vector_path):
            return
        try:
            import faiss
            import numpy as np
            index = faiss.read_index(self.vector_path)
            index.remove_ids(np.asarray(list(rowids), dtype=np.int64))
            _write_faiss(index, self.vector_path)
        except Exception as exc:               # vectors are an optional extra
            self._progress(f"[WARN] could not update {self.vector_path}: {exc}")

    def embedded_rowids(self) -> set:
        if not os.path.exists(self.vector_path):
            return set()
        import faiss
        index = faiss.read_index(self.vector_path)
        if getattr(index, "ntotal", 0) == 0:
            return set()
        return set(int(i) for i in faiss.vector_to_array(index.id_map))

    def embed(self, embedder: Any, model_name: str = "", batch_size: int = 32,
              save_every: int = 20, limit: int = 0) -> Dict[str, Any]:
        """Embed every passage that has no vector yet. Resumable.

        The breadcrumb is embedded together with the text (contextual
        retrieval), with the document prefix the model was trained with.
        ``limit`` stops after that many passages (0 = all).
        """
        import faiss
        import numpy as np
        from core.doc_index import DocIndexWriter
        from core.embedding_support import embedding_prefixes

        doc_prefix, query_prefix = embedding_prefixes(model_name)
        started = time.monotonic()
        with DocIndexWriter(self.db_path) as writer:
            info = writer.info()
            known_model = info.get("embed_model", "")
            index = None
            if os.path.exists(self.vector_path):
                if known_model and model_name and known_model != model_name:
                    raise ValueError(
                        f"library '{self.name}' was embedded with {known_model}; "
                        f"delete {self.vector_path} to re-embed with {model_name}")
                index = faiss.read_index(self.vector_path)
            done = (set(int(i) for i in faiss.vector_to_array(index.id_map))
                    if index is not None and index.ntotal else set())
            pending_total = writer.chunk_count() - len(done)
            embedded = 0
            batches = 0
            for rows in writer.iter_rows(batch=batch_size):
                todo = [(rowid, context, text) for rowid, context, text in rows
                        if rowid not in done]
                if not todo:
                    continue
                if limit and embedded >= limit:
                    break
                texts = [doc_prefix + (context + "\n" if context else "") + text
                         for _rowid, context, text in todo]
                vectors = np.asarray(embedder.embed(texts), dtype=np.float32)
                if vectors.ndim != 2 or len(vectors) != len(todo):
                    raise RuntimeError(
                        f"embedder returned {getattr(vectors, 'shape', '?')} for {len(todo)} texts")
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                vectors = vectors / norms
                if index is None:
                    index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
                elif index.d != vectors.shape[1]:
                    raise ValueError(
                        f"embedder gives {vectors.shape[1]} dimensions, the library has {index.d}")
                index.add_with_ids(vectors, np.asarray([r[0] for r in todo], dtype=np.int64))
                embedded += len(todo)
                batches += 1
                if batches % save_every == 0:
                    _write_faiss(index, self.vector_path)
                    self._progress(f"embedded {embedded}/{pending_total}")
            if index is not None and embedded:
                _write_faiss(index, self.vector_path)
                writer.set_info("embed_model", model_name or known_model)
                writer.set_info("embed_dim", index.d)
                writer.set_info("embed_doc_prefix", doc_prefix)
                writer.set_info("embed_query_prefix", query_prefix)
            total = index.ntotal if index is not None else 0
            if index is not None:
                writer.set_info("embedded_count", total)
        return {"embedded": embedded, "vectors": int(total),
                "remaining": max(0, pending_total - embedded),
                "elapsed_s": time.monotonic() - started}


def _write_faiss(index: Any, path: str) -> None:
    """Write beside the destination and swap, so a crash keeps the old file."""
    import faiss

    tmp = path + ".tmp"
    try:
        faiss.write_index(index, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
