"""Text normalization for cross-format duplicate detection.

Strips format-specific artifacts (extra whitespace, page breaks, headers,
bullet variations, encoding differences) so that the same document saved
as .docx and .pdf produces identical or near-identical shingle sets.
"""

from __future__ import annotations

import re
import unicodedata


# Bullet/list-marker variants across formats
_BULLET_RE = re.compile(
    r"^[\s]*["
    r"•‣◦⁃∙▪●○"  # Unicode bullets
    r"\-\*·"  # ASCII bullets
    r"]\s*",
    re.MULTILINE,
)

# Page numbers, headers/footers injected by PDF extraction
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+)?\d{1,4}\s*(?:of\s+\d{1,4})?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Repeated whitespace (spaces, tabs, form feeds)
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")

# Multiple blank lines
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Soft hyphens, zero-width chars, BOM
_INVISIBLE_RE = re.compile(
    r"[­​‌‍﻿⁠ ]"
)

# Common ligatures
_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "Œ": "OE",
    "œ": "oe",
    "Æ": "AE",
    "æ": "ae",
}
_LIGATURE_RE = re.compile("|".join(re.escape(k) for k in _LIGATURES))


def normalize_text(text: str) -> str:
    """Normalize text to a canonical form for cross-format dedup.

    Steps:
    1. Unicode NFKC normalization (compatibility decomposition)
    2. Replace ligatures with ASCII equivalents
    3. Strip invisible/zero-width characters and soft hyphens
    4. Normalize bullet/list markers to a single form
    5. Remove page numbers / standalone digit lines
    6. Collapse whitespace
    7. Lowercase
    8. Strip leading/trailing whitespace per line
    """
    if not text:
        return ""

    # 1. Unicode normalization -- NFKC folds compatibility chars
    text = unicodedata.normalize("NFKC", text)

    # 2. Ligatures
    text = _LIGATURE_RE.sub(lambda m: _LIGATURES[m.group()], text)

    # 3. Invisible chars
    text = _INVISIBLE_RE.sub("", text)

    # 4. Normalize bullets to "- "
    text = _BULLET_RE.sub("- ", text)

    # 5. Remove page-number lines
    text = _PAGE_NUM_RE.sub("", text)

    # 6. Collapse whitespace
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)

    # 7. Lowercase
    text = text.lower()

    # 8. Strip per-line whitespace
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)

    return text.strip()


def filename_stem(path: str) -> str:
    """Extract normalized filename stem, stripping _N suffixes.

    'Report_1.docx' and 'Report.pdf' both return 'report'.
    """
    import os
    name = os.path.splitext(os.path.basename(path))[0]
    # Strip trailing _N suffix (common download duplicate pattern)
    name = re.sub(r"_\d+$", "", name)
    return name.lower().strip()
