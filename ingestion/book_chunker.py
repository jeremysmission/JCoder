"""
Book chunker
------------
Cuts a parsed document into retrieval-sized passages along its own
structure, and records for every passage where it sits in the document.

Non-programmer explanation:
Search works on passages of a few paragraphs, not whole books.  Cutting a
book every N characters slices sentences in half and loses the "where am
I" information.  This chunker:

  * never crosses a section boundary, and cuts between paragraphs or
    sentences, never inside one;
  * keeps an equation with the paragraph that introduces it;
  * gives each passage a breadcrumb ("Book > Chapter 2 > 2.3 Receiver
    Noise") that is searched and embedded together with the text, so a
    passage that only says "it is proportional to bandwidth" can still be
    found by a question about receiver noise (the "contextual retrieval"
    idea, done from the document's own outline instead of by a model);
  * numbers the passages in reading order, so the passages before and
    after a hit can be fetched and shown with it;
  * leaves out the table of contents and the back-of-book index, which
    match every query and answer none.

It also collects the abbreviations a document defines ("pulse repetition
frequency (PRF)") so a search for one form can find the other.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from .doc_structure import (
    CAPTION, EQUATION, HEADING, TABLE, Block, ParsedDocument, is_noise_section,
)

CHUNKER_VERSION = "book-2.1"
CONTEXT_SEPARATOR = " > "

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9(\[\"'])")
_ABBREVIATION_END = re.compile(
    r"(?:\b(?:fig|figs|eq|eqs|ref|refs|sec|ch|no|vol|pp|p|vs|dr|mr|mrs|prof|inc|ltd|"
    r"e\.g|i\.e|et al|cf|approx|ca)\.|\b[A-Z]\.)$", re.IGNORECASE)
_CONTENTS_ENTRY = re.compile(r"(?:\s/\s*|\.{3,}\s*|…\s*|\s{3,})\d{1,4}(?:\.\d{1,3})?\s*$")


def looks_like_contents_entry(text: str) -> bool:
    """A table-of-contents line: a title followed by its page reference."""
    return len(text) < 160 and bool(_CONTENTS_ENTRY.search(text))


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences without breaking after "Fig." or "e.g."."""
    pieces = _SENTENCE_SPLIT.split(text)
    out: List[str] = []
    for piece in pieces:
        if not piece:
            continue
        if out and _ABBREVIATION_END.search(out[-1]):
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    return out


_FILE_NAME = re.compile(
    r"(?:\.(?:pdf|docx?|pptx?|tex|dvi|txt|html?)$|(?:[^_\s]+_){3,}|^[0-9a-f]{16,}\b)",
    re.IGNORECASE)
_ODD_CHAR = re.compile(r"[^\w\s.,:;()\[\]'’\"\-–/&*+=?!%#<>]")
# OCR noise inside a word: "Ll!3FmRY" (a mark followed by more word), or
# "mA’y’’oRK" (several quote marks in one word).
_ODD_INSIDE = re.compile(r"[!?][\w]|(?:['’‘“”].*){2,}")


def crumb_worthy(heading: str, title: str = "") -> bool:
    """Whether a heading helps as part of a passage's breadcrumb.

    Left out: a heading that repeats the document title (a book's first
    bookmark is often "<title> ISBN:..."), a file name used as a bookmark
    ("nl_21_ch_5_matched_filte...", "notes.pdf"), and a heading that is
    mostly unreadable OCR ("SCJENCE Ll!3FmRY").  The breadcrumb is searched
    with twice the weight of the text, so such words cost more there.
    """
    text = heading.strip()
    if not text:
        return False
    lowered, own = text.lower(), title.strip().lower()
    if own and len(own) >= 8 and (lowered.startswith(own) or own.startswith(lowered)):
        return False
    if _FILE_NAME.search(text):
        return False
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    if not words:
        return True     # "4.2" and the like: a section number is fine
    odd = sum(1 for w in words if _ODD_CHAR.search(w) or _ODD_INSIDE.search(w))
    return odd / len(words) < 0.34


@dataclass
class ChunkerSettings:
    """Sizes in characters (about four characters to a token)."""

    target_chars: int = 1100     # a passage is closed once it reaches this
    max_chars: int = 1800        # hard ceiling, also for glued equations
    min_chars: int = 220         # shorter tails join the passage before them
    skip_noise_sections: bool = True


class BookChunker:
    """Structure-aware chunker for books, papers, notes and slide decks."""

    def __init__(self, settings: Optional[ChunkerSettings] = None):
        self.settings = settings or ChunkerSettings()

    # -- public API --------------------------------------------------------

    def chunk(self, doc: ParsedDocument, doc_id: str = "") -> List[Dict]:
        """Return the document's passages in reading order."""
        cfg = self.settings
        doc_id = doc_id or hashlib.sha256(
            doc.source_path.encode("utf-8", "replace")).hexdigest()[:16]
        title = (doc.title or "").strip()
        now = datetime.now(timezone.utc).isoformat()

        chunks: List[Dict] = []
        seen_ids: Dict[str, int] = {}
        stack: List[Tuple[int, str]] = []
        buffer: List[Tuple[str, int]] = []      # (text, page)
        buffer_len = 0
        section_first_chunk = 0                  # index in `chunks` of this section's first
        skip_level = 0                           # >0 while inside a noise section

        def breadcrumb() -> List[str]:
            parts = [title] if title else []
            for _level, heading in stack:
                if not crumb_worthy(heading, title):
                    continue
                if not parts or heading.lower() != parts[-1].lower():
                    parts.append(heading)
            return parts

        def emit(units: List[Tuple[str, int]]) -> None:
            text = "\n".join(t for t, _p in units).strip()
            if not text:
                return
            pages = [p for _t, p in units if p]
            path = breadcrumb()
            digest = hashlib.sha256(
                (doc_id + "\n" + text).encode("utf-8", "replace")).hexdigest()
            repeat = seen_ids.get(digest, 0)
            seen_ids[digest] = repeat + 1
            chunk_id = digest if not repeat else hashlib.sha256(
                f"{digest}:{repeat}".encode()).hexdigest()
            chunks.append({
                "id": chunk_id,
                "content": text,
                "context": CONTEXT_SEPARATOR.join(path),
                "heading": stack[-1][1] if stack else "",
                "doc_id": doc_id,
                "doc_title": title,
                "source_path": doc.source_path,
                "seq": len(chunks),
                "page_start": min(pages) if pages else 0,
                "page_end": max(pages) if pages else 0,
                "content_hash": hashlib.sha256(
                    text.encode("utf-8", "replace")).hexdigest(),
                "ingestion_date": now,
                "chunker_version": CHUNKER_VERSION,
                "chunk_strategy": "book",
            })

        def flush(end_of_section: bool = False) -> None:
            nonlocal buffer, buffer_len
            if not buffer:
                return
            if (end_of_section and buffer_len < cfg.min_chars
                    and len(chunks) > section_first_chunk):
                # A short tail belongs with the passage before it.
                previous = chunks[-1]
                joined = previous["content"] + "\n" + "\n".join(t for t, _p in buffer)
                if len(joined) <= cfg.max_chars:
                    pages = [p for _t, p in buffer if p]
                    previous["content"] = joined
                    if pages:
                        previous["page_end"] = max(previous["page_end"], max(pages))
                        previous["page_start"] = previous["page_start"] or min(pages)
                    previous["content_hash"] = hashlib.sha256(
                        joined.encode("utf-8", "replace")).hexdigest()
                    buffer, buffer_len = [], 0
                    return
            emit(buffer)
            buffer, buffer_len = [], 0

        def add(text: str, page: int, glue: bool = False) -> None:
            nonlocal buffer_len
            size = len(text)
            if buffer and not glue and buffer_len + size > cfg.target_chars:
                flush()
            elif buffer and glue and buffer_len + size > cfg.max_chars:
                flush()
            buffer.append((text, page))
            buffer_len += size + 1
            # Not closed here even when full: an equation or caption that
            # follows must still be able to join it.

        for block in doc.blocks:
            text = (block.text or "").strip()
            if not text:
                continue
            if block.kind == HEADING:
                flush(end_of_section=True)
                level = block.level or 1
                if skip_level and level > skip_level:
                    continue                      # sub-heading inside index/contents
                skip_level = 0
                while stack and stack[-1][0] >= level:
                    stack.pop()
                if looks_like_contents_entry(text):
                    continue
                if cfg.skip_noise_sections and is_noise_section(text):
                    skip_level = level
                    continue
                stack.append((level, text[:200]))
                section_first_chunk = len(chunks)
                continue
            if skip_level:
                continue
            if looks_like_contents_entry(text):
                continue
            if block.kind in (EQUATION, CAPTION):
                # Stays with the text it belongs to, even past the target size.
                add(text, block.page, glue=True)
                continue
            if block.kind == TABLE:
                for part in self._split_table(text):
                    flush()
                    add(part, block.page, glue=True)
                    flush()
                continue
            if len(text) > cfg.max_chars:
                for part in self._split_long(text):
                    add(part, block.page)
                continue
            add(text, block.page)
        flush(end_of_section=True)
        return chunks

    # -- helpers -----------------------------------------------------------

    def _split_long(self, text: str) -> List[str]:
        """Pack the sentences of an over-long paragraph into passage-sized parts."""
        cfg = self.settings
        parts: List[str] = []
        current: List[str] = []
        size = 0
        for sentence in split_sentences(text):
            while len(sentence) > cfg.max_chars:          # no sentence ends: hard cut at a space
                cut = sentence.rfind(" ", 0, cfg.max_chars)
                cut = cut if cut > cfg.max_chars // 2 else cfg.max_chars
                if current:
                    parts.append(" ".join(current))
                    current, size = [], 0
                parts.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if current and size + len(sentence) > cfg.target_chars:
                parts.append(" ".join(current))
                current, size = [], 0
            if sentence:
                current.append(sentence)
                size += len(sentence) + 1
        if current:
            parts.append(" ".join(current))
        return parts

    def _split_table(self, text: str) -> List[str]:
        """Split a large table on row boundaries, repeating the header row."""
        cfg = self.settings
        if len(text) <= cfg.max_chars:
            return [text]
        rows = text.split("\n")
        header, body = rows[0], rows[1:]
        parts: List[str] = []
        current: List[str] = []
        size = len(header)
        for row in body:
            if current and size + len(row) + 1 > cfg.max_chars:
                parts.append("\n".join([header] + current))
                current, size = [], len(header)
            current.append(row[:cfg.max_chars])
            size += len(row) + 1
        if current:
            parts.append("\n".join([header] + current))
        return parts


# -- abbreviations ---------------------------------------------------------

_DEFINITION = re.compile(
    r"((?:[A-Za-z][A-Za-z'/\-]*\s+){1,9}[A-Za-z][A-Za-z'/\-]*)\s*\(\s*([A-Z][A-Za-z0-9&/\-]{1,9})s?\s*\)")
_SKIP_WORDS = {"of", "and", "the", "to", "for", "in", "on", "a", "an", "with", "by", "per", "or"}


def _long_form(words: List[str], short: str) -> str:
    """The words before "(ABBR)" that spell it, or "" if they do not."""
    letters = [ch.lower() for ch in short if ch.isalpha()]
    if len(letters) < 2:
        return ""
    # Hyphenated words count part by part: "signal-to-noise ratio (SNR)".
    tokens: List[Tuple[str, int]] = []
    for index, word in enumerate(words):
        for part in re.split(r"[-/]", word):
            if part:
                tokens.append((part.lower(), index))
    # Walk backwards: every letter must start a token, small words skipped.
    position = len(tokens) - 1
    start = len(words)
    for letter in reversed(letters):
        found = False
        while position >= 0:
            token, index = tokens[position]
            position -= 1
            if token[0] == letter:
                start = index
                found = True
                break
            if token not in _SKIP_WORDS:
                return ""
        if not found:
            return ""
    chosen = words[start:]
    long_form = " ".join(chosen)
    if len(chosen) > len(letters) + 3 or len(long_form) < len(short) + 3:
        return ""
    return long_form


def mine_acronyms(text: str) -> Dict[Tuple[str, str], int]:
    """Abbreviations defined in running text: {(short, long form): count}.

    Looks for "long form (SHORT)" where the capitals of SHORT are the
    initials of the words before it.  Only definitions the text itself
    makes are returned; nothing is guessed.
    """
    found: Dict[Tuple[str, str], int] = {}
    for match in _DEFINITION.finditer(text):
        short = match.group(2)
        if short.isdigit() or sum(ch.isupper() for ch in short) < 2:
            continue
        words = match.group(1).split()
        long_form = _long_form(words, short)
        if not long_form:
            continue
        key = (short.upper(), long_form.lower())
        found[key] = found.get(key, 0) + 1
    return found
