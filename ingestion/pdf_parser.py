"""
PDF parser
----------
Turns a PDF (book, paper, slide deck, application note) into ordered,
labelled blocks: headings with their depth, paragraphs, equations and
captions, each with its page number.

Non-programmer explanation:
A PDF stores where every word sits on the page, not what it means.  This
module rebuilds the reading order (including two-column pages), removes the
running headers, footers and page numbers that repeat on every page, joins
words split by end-of-line hyphens, and works out which lines are chapter
and section titles (from the PDF's bookmarks when it has them, otherwise
from the font size).  Pages that are only a scanned picture are counted and
reported, never silently dropped.

Reads the file only; nothing is written next to it.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .pdf_text_repair import ShiftedTextRepair
from .doc_structure import (
    CAPTION, EQUATION, HEADING, PARAGRAPH, Block, ParsedDocument, clean_text,
    dominant, heading_level_from_text, join_lines, looks_like_equation,
    looks_like_index_page,
)

log = logging.getLogger(__name__)

try:  # PyMuPDF (its old import name, fitz, is deprecated)
    import pymupdf as fitz  # type: ignore
except ImportError:
    try:
        import fitz  # type: ignore
    except ImportError:  # pragma: no cover - exercised only without PyMuPDF
        fitz = None  # type: ignore[assignment]

# A page with fewer characters than this and at least one image is a scan.
_SCAN_TEXT_LIMIT = 25
_MARGIN_BAND = 0.11          # top/bottom share of the page searched for furniture
_LAYER_OVERLAP = 0.6         # bbox overlap that marks a second copy of a block
_HEADING_SIZE_RATIO = 1.12   # font size over body size that marks a heading
_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|table|plate|exhibit)\s+\d", re.IGNORECASE)
_PAGE_NUMBER = re.compile(
    r"^\W*(?:page\s*)?(?:\d{1,4}|[ivxlcdm]{1,7})(?:\s*(?:of|/)\s*\d{1,4})?\W*$",
    re.IGNORECASE)
_BAD_TITLE = re.compile(
    r"^(?:microsoft word\s*-|untitled|title|slide \d|.*\.(?:pdf|dvi|docx?|pptx?|book|indd|tex|qxd)$)",
    re.IGNORECASE)


@dataclass
class _Raw:
    """A text block as it sits on the page."""

    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    lines: List[str]
    size: float
    bold: bool
    text: str = ""
    heading_level: int = 0
    furniture: bool = False


@dataclass
class _Page:
    number: int
    width: float
    height: float
    blocks: List[_Raw] = field(default_factory=list)
    has_images: bool = False
    chars: int = 0
    skip: bool = False      # contents or index page


def _norm_key(text: str) -> str:
    """Comparison key: lower case, digits folded, punctuation dropped."""
    out = re.sub(r"\d+", "#", text.lower())
    return re.sub(r"[^a-z#]+", " ", out).strip()


def _match_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


class PdfParser:
    """Structure-aware PDF reader built on PyMuPDF (pypdf as a fallback)."""

    def __init__(self, ocr: bool = False, max_pages: int = 0,
                 skip_index_pages: bool = True):
        self.ocr = ocr
        self.max_pages = max_pages
        self.skip_index_pages = skip_index_pages

    # -- public API --------------------------------------------------------

    def parse_with_details(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Parser-registry entry point: ``(text, details)``."""
        try:
            doc = self.parse(file_path)
        except Exception as exc:
            return "", {"file": file_path, "parser": "PdfParser",
                        "error": f"{type(exc).__name__}: {exc}"}
        details = {"file": file_path, "parser": "PdfParser",
                   "total_len": doc.char_count, **doc.meta}
        return doc.text, details

    def parse(self, file_path: str) -> ParsedDocument:
        """Parse one PDF into a :class:`ParsedDocument`."""
        if fitz is None:
            return self._parse_with_pypdf(file_path)
        pdf = fitz.open(file_path)
        try:
            if pdf.needs_pass and not pdf.authenticate(""):
                raise ValueError("PDF is password protected")
            return self._parse_fitz(pdf, file_path)
        finally:
            pdf.close()

    # -- PyMuPDF path ------------------------------------------------------

    def _parse_fitz(self, pdf, file_path: str) -> ParsedDocument:
        page_count = pdf.page_count
        limit = min(page_count, self.max_pages) if self.max_pages else page_count
        pages: List[_Page] = []
        scanned: List[int] = []
        ocr_pages = 0
        ocr_ready = self.ocr and shutil.which("tesseract") is not None
        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES

        # Fonts without a character map (see pdf_text_repair): judge them on
        # a spread of pages first, so the first pages are read correctly too.
        repair = ShiftedTextRepair()
        for number in range(0, limit, max(1, limit // 24)):
            try:
                repair.learn(pdf[number].get_text("dict", flags=flags))
            except Exception:
                continue

        for number in range(limit):
            page = pdf[number]
            rect = page.rect
            entry = _Page(number + 1, float(rect.width) or 1.0, float(rect.height) or 1.0)
            data = page.get_text("dict", flags=flags)
            repair.learn(data)
            entry.blocks = self._raw_blocks(data, number + 1, repair)
            entry.chars = sum(len(b.text) for b in entry.blocks)
            if entry.chars < _SCAN_TEXT_LIMIT:
                try:
                    entry.has_images = bool(page.get_images(full=False))
                except Exception:
                    entry.has_images = False
                if entry.has_images:
                    if ocr_ready and self._ocr_page(page, entry):
                        ocr_pages += 1
                    else:
                        scanned.append(number + 1)
            pages.append(entry)

        duplicate_blocks = sum(self._drop_duplicate_layer(entry) for entry in pages)
        if self.skip_index_pages:
            # Before headings are looked for: every line of a contents page
            # reads like a section title.
            for entry in pages:
                # A short block is one entry even when the title and its
                # page number were stored as separate lines.
                entry.skip = looks_like_index_page("\n".join(
                    b.text if len(b.lines) <= 2 else "\n".join(b.lines)
                    for b in entry.blocks))
        body_size = self._body_size(pages)
        toc = self._toc(pdf, limit)
        toc_rich = len(toc) >= max(3, limit // 25)
        # Bookmarked titles first: a slide title repeated on many slides is
        # a heading, not a running header.
        self._mark_toc_headings(pages, toc)
        self._mark_furniture(pages)
        if not toc_rich:
            self._mark_font_headings(pages, body_size, base_level=self._deepest(toc))

        blocks: List[Block] = []
        index_pages = 0
        pending_toc = self._toc_by_page(toc)
        for entry in pages:
            if entry.skip:
                index_pages += 1
                continue
            live = [b for b in entry.blocks if not b.furniture]
            # Bookmarks whose title was not found in the page text still open
            # a section: they are the author's own outline.
            matched = {_match_key(b.text) for b in live if b.heading_level}
            for level, title in pending_toc.get(entry.number, []):
                if _match_key(title) in ("cover", "frontcover", "backcover", "titlepage"):
                    continue
                key = _match_key(title)
                if key and not any(key in m or m in key for m in matched if m):
                    blocks.append(Block(title, HEADING, level, entry.number))
            for raw in self._reading_order(live, entry.width):
                block = self._to_block(raw)
                if block is not None:
                    blocks.append(block)

        title = self._title(pdf, pages, file_path)
        meta = {
            "parser": "PdfParser",
            "pages": page_count,
            "pages_read": limit,
            "pages_without_text": len(scanned),
            "scanned_pages": scanned[:50],
            "ocr_pages": ocr_pages,
            "index_pages_skipped": index_pages,
            "duplicate_layer_blocks": duplicate_blocks,
            "font_repair": repair.summary(),
            "bookmarks": len(toc),
            "heading_source": "bookmarks" if toc_rich else ("bookmarks+font" if toc else "font"),
            "author": clean_text((pdf.metadata or {}).get("author") or "")[:200],
        }
        if self.ocr and not ocr_ready:
            meta["ocr_note"] = "OCR requested but the tesseract program is not installed"
        return ParsedDocument(file_path, title, blocks, meta)

    @staticmethod
    def _page_direction(data: Dict[str, Any]) -> Tuple[int, int]:
        """Direction most of the page's text runs in (rotated pages exist)."""
        weights: Dict[Tuple[int, int], int] = {}
        for block in data.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                direction = line.get("dir") or (1.0, 0.0)
                key = (int(round(float(direction[0]))), int(round(float(direction[1]))))
                size = sum(len(span.get("text", "")) for span in line.get("spans", []))
                weights[key] = weights.get(key, 0) + size
        if not weights:
            return (1, 0)
        return max(weights.items(), key=lambda item: item[1])[0]

    @classmethod
    def _raw_blocks(cls, data: Dict[str, Any], page_number: int,
                    repair: Optional[ShiftedTextRepair] = None) -> List[_Raw]:
        out: List[_Raw] = []
        main_direction = cls._page_direction(data)
        for block in data.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            lines: List[str] = []
            sizes: List[float] = []
            bold_chars = 0
            total_chars = 0
            for line in block.get("lines", []):
                direction = line.get("dir") or (1.0, 0.0)
                if (int(round(float(direction[0]))),
                        int(round(float(direction[1])))) != main_direction:
                    continue          # sideways text: margin stamps, axis labels
                parts: List[str] = []
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    if text and repair is not None:
                        text = repair.apply(text, str(span.get("font", "")))
                    if not text:
                        continue
                    parts.append(text)
                    count = len(text.strip())
                    if count:
                        sizes.extend([round(float(span.get("size", 0.0)) * 2) / 2] * count)
                        total_chars += count
                        font = str(span.get("font", "")).lower()
                        if int(span.get("flags", 0)) & 16 or "bold" in font or "black" in font:
                            bold_chars += count
                text = clean_text("".join(parts)).strip()
                if text:
                    lines.append(text)
            if not lines:
                continue
            x0, y0, x1, y1 = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
            raw = _Raw(page_number, float(x0), float(y0), float(x1), float(y1), lines,
                       float(dominant(sizes, 0.0) or 0.0),
                       total_chars > 0 and bold_chars / total_chars > 0.6)
            raw.text = join_lines(lines)
            out.append(raw)
        return out

    @staticmethod
    def _ocr_page(page, entry: _Page) -> bool:
        """Fill a scanned page from OCR. False if OCR could not run."""
        try:
            textpage = page.get_textpage_ocr(dpi=200, full=True)
            text = clean_text(page.get_text("text", textpage=textpage))
        except Exception as exc:
            log.debug("OCR failed on page %d: %s", entry.number, exc)
            return False
        paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            return False
        step = entry.height / (len(paragraphs) + 1)
        entry.blocks = []
        for position, paragraph in enumerate(paragraphs):
            lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
            raw = _Raw(entry.number, 0.0, step * (position + 1), entry.width,
                       step * (position + 2), lines, 0.0, False)
            raw.text = join_lines(lines)
            entry.blocks.append(raw)
        entry.chars = sum(len(b.text) for b in entry.blocks)
        return True

    @staticmethod
    def _word_quality(text: str) -> float:
        """Share of a block that reads as words (used to pick an OCR layer)."""
        tokens = text.split()
        if not tokens:
            return 0.0
        good = sum(1 for t in tokens if len(t) >= 3 and t.strip(".,;:()'\"").isalpha())
        return good / len(tokens)

    @classmethod
    def _drop_duplicate_layer(cls, entry: _Page) -> int:
        """Remove the second copy of blocks on pages with two text layers.

        Scanned books are often saved with the OCR text stored twice (two
        passes, each slightly different).  Left alone, every paragraph is
        indexed twice and the copies crowd out other results.  Two blocks
        that cover the same area are the same paragraph: the better-reading
        one is kept.
        """
        blocks = entry.blocks
        if len(blocks) < 2:
            return 0
        dropped = set()
        for i, first in enumerate(blocks):
            if i in dropped:
                continue
            area_first = max(1e-6, (first.x1 - first.x0) * (first.y1 - first.y0))
            for j in range(i + 1, len(blocks)):
                if j in dropped:
                    continue
                second = blocks[j]
                width = min(first.x1, second.x1) - max(first.x0, second.x0)
                height = min(first.y1, second.y1) - max(first.y0, second.y0)
                if width <= 0 or height <= 0:
                    continue
                area_second = max(1e-6, (second.x1 - second.x0) * (second.y1 - second.y0))
                if width * height / min(area_first, area_second) < _LAYER_OVERLAP:
                    continue
                shorter, longer = sorted((len(first.text), len(second.text)))
                if longer == 0 or shorter / longer < 0.5:
                    continue          # a caption inside a figure box, not a copy
                if cls._word_quality(second.text) > cls._word_quality(first.text):
                    dropped.add(i)
                    break
                dropped.add(j)
        if dropped:
            entry.blocks = [b for k, b in enumerate(blocks) if k not in dropped]
        return len(dropped)

    @staticmethod
    def _body_size(pages: List[_Page]) -> float:
        weights: Dict[float, int] = {}
        for entry in pages:
            for raw in entry.blocks:
                if raw.size > 0:
                    weights[raw.size] = weights.get(raw.size, 0) + len(raw.text)
        if not weights:
            return 0.0
        return max(weights.items(), key=lambda item: item[1])[0]

    @staticmethod
    def _mark_furniture(pages: List[_Page]) -> None:
        """Flag running headers, footers and page numbers."""
        seen: Dict[str, int] = {}
        in_band: List[Tuple[_Raw, str]] = []
        for entry in pages:
            top = entry.height * _MARGIN_BAND
            bottom = entry.height * (1.0 - _MARGIN_BAND)
            keys_here = set()
            # A book scanned with wide margins puts its running head below
            # the band (Skolnik's handbook: y 114 of 792), so the page's first
            # and last text blocks are candidates too.  Repetition across
            # pages still decides; one page's opening line never qualifies.
            texts = [raw for raw in entry.blocks if raw.text.strip()]
            edges = set()
            if texts:
                edges.add(id(min(texts, key=lambda raw: raw.y0)))
                edges.add(id(max(texts, key=lambda raw: raw.y1)))
            for raw in entry.blocks:
                if raw.heading_level:
                    continue
                if raw.y1 <= top or raw.y0 >= bottom or id(raw) in edges:
                    if len(raw.text) > 160:
                        continue
                    if _PAGE_NUMBER.match(raw.text):
                        raw.furniture = True
                        continue
                    key = _norm_key(raw.text)
                    if key:
                        in_band.append((raw, key))
                        keys_here.add(key)
            for key in keys_here:
                seen[key] = seen.get(key, 0) + 1
        # A book's running head changes with the chapter, so it never
        # reaches a share of all pages; a dozen repeats in the margin is
        # enough.  Short files need proportionally fewer.
        threshold = max(3, min(12, int(len(pages) * 0.2)))
        for raw, key in in_band:
            if seen.get(key, 0) >= threshold:
                raw.furniture = True

    @staticmethod
    def _toc(pdf, limit: int) -> List[Tuple[int, str, int]]:
        try:
            entries = pdf.get_toc(simple=True) or []
        except Exception:
            return []
        out = []
        for entry in entries:
            if len(entry) < 3:
                continue
            # A bookmark with a second line carries the author under the title.
            first_line = (str(entry[1]).replace("\r", "\n").strip().split("\n") or [""])[0]
            level, title, page = int(entry[0]), clean_text(first_line).strip(), int(entry[2])
            if title and 1 <= page <= limit:
                out.append((max(1, min(level, 5)), title[:200], page))
        return out

    @staticmethod
    def _toc_by_page(toc: List[Tuple[int, str, int]]) -> Dict[int, List[Tuple[int, str]]]:
        by_page: Dict[int, List[Tuple[int, str]]] = {}
        for level, title, page in toc:
            by_page.setdefault(page, []).append((level, title))
        return by_page

    @staticmethod
    def _deepest(toc: List[Tuple[int, str, int]]) -> int:
        return max((level for level, _t, _p in toc), default=0)

    def _mark_toc_headings(self, pages: List[_Page], toc: List[Tuple[int, str, int]]) -> None:
        by_page = self._toc_by_page(toc)
        for entry in pages:
            wanted = by_page.get(entry.number)
            if not wanted or entry.skip:
                continue
            for level, title in wanted:
                key = _match_key(title)
                if len(key) < 3:
                    continue
                for raw in entry.blocks:
                    if raw.furniture or raw.heading_level or len(raw.text) > 220:
                        continue
                    text_key = _match_key(raw.text)
                    if not text_key:
                        continue
                    # "3.2 Noise Figure" in the page vs "Noise Figure" in the
                    # bookmark (or the reverse), allowing a wrapped title.
                    if (text_key == key or text_key.endswith(key) or key.endswith(text_key)
                            and len(text_key) >= 0.5 * len(key)):
                        raw.heading_level = level
                        break
                    if len(text_key) >= 6 and len(raw.text) <= 40 and key.startswith(text_key):
                        raw.heading_level = level
                        raw.text = title
                        break

    @staticmethod
    def _reads_like_title(text: str) -> bool:
        """Numbered list items and reference entries are not headings.

        "3.2 Noise Figure" is a title; "1. Weather radars with rotating
        antennas that" and "6. P. Lacomme, J. Hardange, ..." are not.
        """
        words = text.split()[1:]
        if not words or len(words) > 9 or len(text) > 72:
            return False
        if text.rstrip().endswith(("-", ",", ";", ":")) or text.count(",") > 1:
            return False
        if any(mark in text for mark in ("\u201c", "\u201d", '"', " et al")):
            return False
        long_words = [w for w in words if len(w) > 3 and w[0].isalpha()]
        capitalised = sum(w[0].isupper() for w in long_words)
        return not long_words or capitalised >= 0.5 * len(long_words)

    def _mark_font_headings(self, pages: List[_Page], body_size: float,
                            base_level: int = 0) -> None:
        """Headings from font size and numbering, for files without bookmarks."""
        candidates: List[_Raw] = []
        for entry in pages:
            if entry.skip:
                continue
            for raw in entry.blocks:
                if raw.furniture or raw.heading_level:
                    continue
                text = raw.text
                if not text or len(text) > 150 or len(raw.lines) > 3:
                    continue
                if _CAPTION.match(text) or looks_like_equation(text):
                    continue
                if not any(ch.isalpha() for ch in text):
                    continue
                bigger = body_size > 0 and raw.size >= body_size * _HEADING_SIZE_RATIO
                numbered = heading_level_from_text(text)
                # Large type alone is weak evidence in scanned books (OCR
                # guesses the size per line): it must also read like a title.
                words = [w for w in re.findall(r"[A-Za-z]{3,}", text)]
                letters = sum(ch.isalpha() or ch.isspace() for ch in text)
                titled = len(words) >= 2 and letters >= 0.75 * len(text)
                if bigger and (numbered or titled) and not text.rstrip().endswith((".", ",", ";")):
                    candidates.append(raw)
                elif numbered and (raw.bold or len(raw.lines) == 1 and (
                        "." in text.split()[0] or numbered == 1)
                        and self._reads_like_title(text)):
                    raw.heading_level = min(5, base_level + numbered)
        if not candidates:
            return
        sizes = sorted({raw.size for raw in candidates}, reverse=True)[:4]
        tier = {size: position + 1 for position, size in enumerate(sizes)}
        for raw in candidates:
            numbered = heading_level_from_text(raw.text)
            level = numbered or tier.get(raw.size, len(sizes))
            raw.heading_level = min(5, base_level + level)

    @staticmethod
    def _reading_order(blocks: List[_Raw], width: float) -> List[_Raw]:
        """Top-to-bottom order that reads a two-column page column by column."""
        if len(blocks) < 4:
            return sorted(blocks, key=lambda b: (round(b.y0, 1), b.x0))
        mid = width / 2.0
        slack = width * 0.04
        left = [b for b in blocks if b.x1 <= mid + slack]
        right = [b for b in blocks if b.x0 >= mid - slack]
        if len(left) < 2 or len(right) < 2:
            return sorted(blocks, key=lambda b: (round(b.y0, 1), b.x0))
        left_ids = {id(b) for b in left}
        right_ids = {id(b) for b in right}
        ordered: List[_Raw] = []
        col_left: List[_Raw] = []
        col_right: List[_Raw] = []

        def flush() -> None:
            ordered.extend(sorted(col_left, key=lambda b: b.y0))
            ordered.extend(sorted(col_right, key=lambda b: b.y0))
            col_left.clear()
            col_right.clear()

        for raw in sorted(blocks, key=lambda b: b.y0):
            if id(raw) in left_ids and id(raw) not in right_ids:
                col_left.append(raw)
            elif id(raw) in right_ids and id(raw) not in left_ids:
                col_right.append(raw)
            else:
                # Spans both columns (title, wide figure caption, table):
                # everything above it is read first.
                flush()
                ordered.append(raw)
        flush()
        return ordered

    @staticmethod
    def _to_block(raw: _Raw) -> Optional[Block]:
        text = raw.text.strip()
        if not text:
            return None
        if raw.heading_level:
            return Block(text, HEADING, raw.heading_level, raw.page)
        if _CAPTION.match(text) and len(text) < 400:
            return Block(text, CAPTION, 0, raw.page)
        if len(raw.lines) <= 4 and all(looks_like_equation(line) for line in raw.lines):
            return Block("\n".join(raw.lines), EQUATION, 0, raw.page)
        return Block(text, PARAGRAPH, 0, raw.page)

    @staticmethod
    def _title(pdf, pages: List[_Page], file_path: str) -> str:
        title = clean_text((pdf.metadata or {}).get("title") or "").strip()
        if (len(title) >= 4 and sum(ch.isalpha() for ch in title) >= 3
                and not _BAD_TITLE.match(title)):
            return title[:200]
        return title_from_filename(file_path)

    # -- pypdf fallback ----------------------------------------------------

    def _parse_with_pypdf(self, file_path: str) -> ParsedDocument:
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        blocks: List[Block] = []
        empty = 0
        total = len(reader.pages)
        limit = min(total, self.max_pages) if self.max_pages else total
        for number in range(limit):
            text = clean_text(reader.pages[number].extract_text() or "")
            if len(text.strip()) < _SCAN_TEXT_LIMIT:
                empty += 1
                continue
            if self.skip_index_pages and looks_like_index_page(text):
                continue
            for paragraph in re.split(r"\n\s*\n", text):
                lines = [ln for ln in paragraph.splitlines() if ln.strip()]
                if not lines:
                    continue
                level = heading_level_from_text(lines[0]) if len(lines) == 1 else 0
                if level:
                    blocks.append(Block(lines[0].strip(), HEADING, level, number + 1))
                else:
                    blocks.append(Block(join_lines(lines), PARAGRAPH, 0, number + 1))
        meta = {"parser": "PdfParser(pypdf)", "pages": total, "pages_read": limit,
                "pages_without_text": empty, "heading_source": "text"}
        return ParsedDocument(file_path, title_from_filename(file_path), blocks, meta)


_NAME_NOISE = re.compile(
    r"(?:[_\s-]+(?:copy|final|draft|full[_\s]book|pdf|\d+[_\s]?mb)\b|\(\d+\)|__[0-9a-f]{6,10}$)",
    re.IGNORECASE)


def title_from_filename(file_path: str) -> str:
    """Readable title from a file name: underscores to spaces, noise dropped."""
    stem = os.path.splitext(os.path.basename(file_path))[0]
    stem = _NAME_NOISE.sub("", stem)
    stem = re.sub(r"[_]+", " ", stem)
    return re.sub(r"\s{2,}", " ", stem).strip() or os.path.basename(file_path)
