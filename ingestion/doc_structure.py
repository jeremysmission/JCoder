"""
Document structure
------------------
The common shape every document parser (PDF, Word, PowerPoint, EPUB, text)
produces before chunking: an ordered list of blocks with headings marked.

Non-programmer explanation:
A book is not one long string.  It has chapters, sections, paragraphs,
tables and equations.  Parsers turn a file into this list of labelled
pieces so the chunker can cut at section boundaries and every piece can
later say "I came from chapter 3, section 3.2, page 45".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

HEADING = "heading"
PARAGRAPH = "para"
TABLE = "table"
EQUATION = "equation"
LIST_ITEM = "list"
CAPTION = "caption"
CODE = "code"


@dataclass
class Block:
    """One piece of a document, in reading order."""

    text: str
    kind: str = PARAGRAPH
    level: int = 0          # heading depth, 1 = chapter; 0 for non-headings
    page: int = 0           # 1-based page (or slide) number; 0 = unknown


@dataclass
class ParsedDocument:
    """A parsed file: title, blocks and what the parser noticed."""

    source_path: str
    title: str = ""
    blocks: List[Block] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """All block text joined, for callers that want one string."""
        return "\n\n".join(b.text for b in self.blocks if b.text)

    @property
    def char_count(self) -> int:
        return sum(len(b.text) for b in self.blocks)


# -- text cleaning ---------------------------------------------------------

_LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
    "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st",
}
_SPACES = dict.fromkeys(
    [0x00A0, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007,
     0x2008, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000], " ")
_INVISIBLE = dict.fromkeys([0x00AD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF], None)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Text set in the "Symbol" font comes out of a PDF as private-use characters
# (U+F000 + the Symbol code).  Radar texts are full of them: wavelength,
# cross-section, angles, degrees.  Map them back to the real characters.
_SYMBOL_LETTERS = dict(zip(
    "abcdefghijklmnopqrstuvwxyz",
    "αβχδεφγηιϕκλμνοπθρστυϖωξψζ"))
_SYMBOL_CAPS = dict(zip(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ"))
_SYMBOL_OTHER = {
    0x20: " ", 0xA3: "≤", 0xA5: "∞", 0xAB: "↔", 0xAC: "←", 0xAE: "→",
    0xB0: "°", 0xB1: "±", 0xB2: "″", 0xB3: "≥", 0xB4: "×", 0xB5: "∝",
    0xB6: "∂", 0xB7: "•", 0xB8: "÷", 0xB9: "≠", 0xBA: "≡", 0xBB: "≈",
    0xBC: "…", 0xC5: "⊕", 0xC7: "∩", 0xC8: "∪", 0xCE: "∈", 0xD0: "∠",
    0xD1: "∇", 0xD5: "∏", 0xD6: "√", 0xD7: "⋅", 0xDE: "⇒", 0xE5: "∑",
    0xF2: "∫", 0x2D: "−", 0x2B: "+", 0x3D: "=", 0x28: "(", 0x29: ")",
    0x2F: "/", 0x2A: "∗", 0x7E: "∼", 0x40: "≅", 0x5E: "⊥", 0x27: "∋",
    0x22: "∀", 0x24: "∃",
}
_PRIVATE_USE = re.compile("[\uf000-\uf0ff]")
_PRIVATE_ANY = re.compile("[\ue000-\uf8ff]")


def _symbol_font(match: "re.Match[str]") -> str:
    code = ord(match.group(0)) - 0xF000
    char = chr(code)
    if char in _SYMBOL_LETTERS:
        return _SYMBOL_LETTERS[char]
    if char in _SYMBOL_CAPS:
        return _SYMBOL_CAPS[char]
    if char.isdigit():
        return char
    return _SYMBOL_OTHER.get(code, " ")
_MULTISPACE = re.compile(r"[ \t]{2,}")


def clean_text(text: str) -> str:
    """Normalise text taken from a document.

    Ligatures become plain letters (so "ﬁlter" is found by "filter"),
    odd spaces become spaces, soft hyphens and zero-width characters go.
    Letters, digits, Greek and maths symbols are kept as they are.
    """
    if not text:
        return ""
    for src, dst in _LIGATURES.items():
        if src in text:
            text = text.replace(src, dst)
    text = text.translate(_SPACES).translate(_INVISIBLE)
    text = _CONTROL.sub(" ", text)
    if _PRIVATE_ANY.search(text):
        text = _PRIVATE_USE.sub(_symbol_font, text)
        text = _PRIVATE_ANY.sub(" ", text)
    # NFC keeps maths symbols and Greek, and joins letter + combining accent.
    text = unicodedata.normalize("NFC", text)
    return _MULTISPACE.sub(" ", text)


_HYPHEN_END = re.compile(r"([A-Za-z]{2,})-$")


def join_lines(lines: List[str]) -> str:
    """Join the lines of one paragraph, undoing end-of-line hyphenation.

    "detec-" + "tion" becomes "detection".  A hyphen is kept when the next
    line starts with a capital or a digit ("X-" + "Band", "signal-to-" is
    not matched because the next word decides), which is where real
    hyphenated compounds break.
    """
    out: List[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if out:
            previous = out[-1]
            match = _HYPHEN_END.search(previous)
            if match and line[:1].islower():
                out[-1] = previous[:-1] + line
                continue
        out.append(line)
    return " ".join(out)


# -- heading recognition ---------------------------------------------------

_NUMBERED = re.compile(
    r"^(?P<num>(?:\d{1,2}(?:\.\d{1,3}){0,4}|[A-Z](?:\.\d{1,3}){1,4}))\.?\s+"
    r"(?P<title>[A-Z(\"'][^\n]{1,140})$")
_CHAPTER = re.compile(
    r"^(?:chapter|part|appendix|section|lecture|module|unit|lesson)\s+"
    r"(?:\d{1,3}|[ivxlcdm]{1,7}|[a-z])\b[\s.:\-]*(?P<title>.*)$",
    re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?;,]$")
# Journal style: "II. SIGNAL MODEL" (level 1) and "A. Radar Returns Model" (level 2)
_ROMAN = re.compile(r"^(?:[IVX]{1,5})\.\s+[A-Z][A-Z0-9 ,:&/\-]{2,90}$")
_LETTERED = re.compile(r"^[A-Z]\.\s+(?:[A-Z][\w\-]*|of|and|the|in|for|on|to|a|an|with|via)"
                       r"(?:\s+(?:[A-Z(][\w\-()]*|of|and|the|in|for|on|to|a|an|with|via|vs\.?)){0,8}$")


def heading_level_from_text(line: str) -> int:
    """Heading depth a line of text implies on its own, 0 if it is not one.

    Used when a file has no bookmarks and no usable font information.
    "Chapter 4 ..." is level 1; "3.2 Noise Figure" is level 2; "3.2.1 ..."
    is level 3.  Deliberately strict: a false heading splits a section.
    """
    text = line.strip()
    if not text or len(text) > 150 or "\n" in text:
        return 0
    if _CHAPTER.match(text) or _ROMAN.match(text):
        return 1
    if _LETTERED.match(text):
        return 2
    match = _NUMBERED.match(text)
    if match:
        title = match.group("title").strip()
        words = title.split()
        if (len(words) <= 14 and not _SENTENCE_END.search(title)
                and sum(ch.isalpha() for ch in title) >= 3
                and not match.group("num").startswith("0")      # "0.93 Zdr" is a value
                # "12 dB of loss" style lines are quantities, not headings
                and not re.match(r"^(?:dB|Hz|kHz|MHz|GHz|km|m|s|ms|W|kW|%)\b", title)):
            return min(4, match.group("num").count(".") + 1)
    return 0


_NOISE_SECTIONS = re.compile(
    r"^(?:(?:table\s+of\s+)?contents|index|subject\s+index|author\s+index|"
    r"list\s+of\s+(?:figures|tables|illustrations|symbols|acronyms)|"
    r"copyright|about\s+the\s+authors?)\s*$",
    re.IGNORECASE)


def is_noise_section(title: str) -> bool:
    """Sections that match many searches and answer none (index, contents)."""
    cleaned = re.sub(r"^[\dA-Z.\s]{0,8}(?=[A-Za-z])", "", title.strip(), count=1)
    return bool(_NOISE_SECTIONS.match(cleaned) or _NOISE_SECTIONS.match(title.strip()))


# "Pulse compression, 420-434", "2.3 Receiver Noise ..... 27",
# "1.8 Some Past Advances in Radar / 1.19": words, then a page reference.
_INDEX_LINE = re.compile(
    r"^(?=.*[A-Za-z]{3}).{2,80}?[,./\s]\s*\d{1,4}(?:\.\d{1,3})?"
    r"(?:\s*[-–,]\s*\d{1,4}(?:\.\d{1,3})?)*\s*$")


def looks_like_index_page(text: str) -> bool:
    """True for back-of-book index or contents pages (term ..... 123)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 12:
        return False
    hits = sum(1 for ln in lines if len(ln) < 90 and _INDEX_LINE.match(ln))
    return hits / len(lines) >= 0.6


_EQ_NUMBER = re.compile(r"\(\s*\d{1,2}(?:[.\-]\d{1,3}){0,2}[a-z]?\s*\)\s*$")
_MATH_CHARS = set("=+−-×·/^∑∫√≈≤≥≠∞πλσθφωΔµμτρβαγδηε|<>∂∇")


def looks_like_equation(text: str) -> bool:
    """A short line that is mostly symbols, or ends with an equation number."""
    line = text.strip()
    if not line or len(line) > 160 or "\n" in line:
        return False
    letters = sum(ch.isalpha() for ch in line)
    maths = sum(ch in _MATH_CHARS for ch in line)
    words = [w for w in re.findall(r"[A-Za-z]{4,}", line)]
    if _EQ_NUMBER.search(line) and len(words) <= 4 and ("=" in line or maths >= 2):
        return True
    return "=" in line and len(words) <= 2 and maths >= 2 and letters < 0.7 * len(line)


def dominant(values: List[Any], default: Optional[Any] = None) -> Any:
    """Most common value (ties: first seen)."""
    counts: Dict[Any, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return default
    return max(counts.items(), key=lambda item: item[1])[0]
