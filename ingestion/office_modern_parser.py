"""
Word and PowerPoint parsers (.docx, .pptx)
------------------------------------------
Structure-aware readers for the current Office formats, producing the same
block list as the PDF parser (ingestion/doc_structure.py).

Non-programmer explanation:
A Word file already says which paragraphs are headings (their style is
"Heading 1", "Heading 2", ...), and a PowerPoint slide already has a title
box.  These parsers read that structure directly instead of guessing it
from font sizes, keep tables as rows, and include the speaker notes of
slides, which often hold the actual explanation.

Both need their library (python-docx, python-pptx); without it the file is
reported as unreadable rather than skipped silently.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Tuple

from .doc_structure import (
    EQUATION, HEADING, LIST_ITEM, PARAGRAPH, TABLE, Block, ParsedDocument,
    clean_text, heading_level_from_text, looks_like_equation,
)

_HEADING_STYLE = re.compile(r"^(?:heading|überschrift|titre|título|titolo)\s*(\d)", re.IGNORECASE)


def _title_from_name(file_path: str) -> str:
    from .pdf_parser import title_from_filename
    return title_from_filename(file_path)


class DocxParser:
    """Reads .docx: headings from styles, tables as rows, in document order."""

    def parse_with_details(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        try:
            doc = self.parse(file_path)
        except Exception as exc:
            return "", {"file": file_path, "parser": "DocxParser",
                        "error": f"{type(exc).__name__}: {exc}"}
        return doc.text, {"file": file_path, "parser": "DocxParser",
                          "total_len": doc.char_count, **doc.meta}

    def parse(self, file_path: str) -> ParsedDocument:
        import docx  # python-docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = docx.Document(file_path)
        blocks: List[Block] = []
        title = ""
        tables = 0
        body = document.element.body
        for child in body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                paragraph = Paragraph(child, document)
                text = clean_text(paragraph.text).strip()
                if not text:
                    continue
                style = ""
                try:
                    style = paragraph.style.name or ""
                except Exception:
                    style = ""
                match = _HEADING_STYLE.match(style)
                if style.lower() == "title":
                    title = title or text
                    blocks.append(Block(text, HEADING, 1, 0))
                elif match:
                    blocks.append(Block(text, HEADING, min(5, int(match.group(1))), 0))
                elif "list" in style.lower():
                    blocks.append(Block("- " + text, LIST_ITEM, 0, 0))
                elif looks_like_equation(text):
                    blocks.append(Block(text, EQUATION, 0, 0))
                else:
                    blocks.append(Block(text, PARAGRAPH, 0, 0))
            elif tag == "tbl":
                rows = _table_rows(Table(child, document))
                if rows:
                    tables += 1
                    blocks.append(Block("\n".join(rows), TABLE, 0, 0))
        if not any(b.kind == HEADING for b in blocks):
            _promote_text_headings(blocks)
        core_title = ""
        try:
            core_title = clean_text(document.core_properties.title or "").strip()
        except Exception:
            core_title = ""
        meta = {"parser": "DocxParser", "pages": 0, "tables": tables,
                "heading_source": "styles"}
        return ParsedDocument(file_path, core_title or title or _title_from_name(file_path),
                              blocks, meta)


class PptxParser:
    """Reads .pptx: one section per slide, title as heading, notes included."""

    def parse_with_details(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        try:
            doc = self.parse(file_path)
        except Exception as exc:
            return "", {"file": file_path, "parser": "PptxParser",
                        "error": f"{type(exc).__name__}: {exc}"}
        return doc.text, {"file": file_path, "parser": "PptxParser",
                          "total_len": doc.char_count, **doc.meta}

    def parse(self, file_path: str) -> ParsedDocument:
        from pptx import Presentation

        presentation = Presentation(file_path)
        blocks: List[Block] = []
        deck_title = ""
        slides = 0
        for number, slide in enumerate(presentation.slides, 1):
            slides = number
            title_shape = None
            try:
                title_shape = slide.shapes.title
            except Exception:
                title_shape = None
            title = clean_text(title_shape.text_frame.text).strip() if (
                title_shape is not None and title_shape.has_text_frame) else ""
            title = re.sub(r"\s+", " ", title)
            if number == 1 and title:
                deck_title = title
            blocks.append(Block(title or f"Slide {number}", HEADING, 1, number))
            for shape in _iter_shapes(slide.shapes):
                if title_shape is not None and shape.shape_id == title_shape.shape_id:
                    continue
                if getattr(shape, "has_table", False) and shape.has_table:
                    rows = _table_rows(shape.table)
                    if rows:
                        blocks.append(Block("\n".join(rows), TABLE, 0, number))
                    continue
                if not getattr(shape, "has_text_frame", False) or not shape.has_text_frame:
                    continue
                for paragraph in shape.text_frame.paragraphs:
                    text = clean_text("".join(run.text for run in paragraph.runs)
                                      or paragraph.text).strip()
                    if not text:
                        continue
                    indent = "  " * int(getattr(paragraph, "level", 0) or 0)
                    kind = EQUATION if looks_like_equation(text) else PARAGRAPH
                    blocks.append(Block(indent + text, kind, 0, number))
            try:
                if slide.has_notes_slide:
                    notes = clean_text(slide.notes_slide.notes_text_frame.text).strip()
                    if notes:
                        blocks.append(Block("Notes: " + notes, PARAGRAPH, 0, number))
            except Exception:
                pass
        core_title = ""
        try:
            core_title = clean_text(presentation.core_properties.title or "").strip()
        except Exception:
            core_title = ""
        if core_title.lower() in ("powerpoint presentation", "slide 1", "no slide title"):
            core_title = ""
        meta = {"parser": "PptxParser", "pages": slides, "heading_source": "slide titles"}
        return ParsedDocument(file_path, core_title or deck_title or _title_from_name(file_path),
                              blocks, meta)


def _iter_shapes(shapes):
    """Shapes in reading order (top to bottom, left to right), groups opened."""
    flat = []
    for shape in shapes:
        if shape.shape_type == 6 and hasattr(shape, "shapes"):   # group
            flat.extend(_iter_shapes(shape.shapes))
        else:
            flat.append(shape)
    def position(shape):
        return (getattr(shape, "top", 0) or 0, getattr(shape, "left", 0) or 0)
    return sorted(flat, key=position)


def _table_rows(table) -> List[str]:
    rows = []
    for row in table.rows:
        cells = []
        previous = None
        for cell in row.cells:
            text = re.sub(r"\s+", " ", clean_text(cell.text)).strip()
            if text == previous:
                continue                # merged cells repeat their text
            previous = text
            cells.append(text)
        line = " | ".join(cells).strip(" |")
        if line:
            rows.append(line)
    return rows


def _promote_text_headings(blocks: List[Block]) -> None:
    """For files written without heading styles: numbered lines become headings."""
    for block in blocks:
        if block.kind == PARAGRAPH and len(block.text) < 150:
            level = heading_level_from_text(block.text)
            if level:
                block.kind, block.level = HEADING, level


def text_to_blocks(text: str) -> List[Block]:
    """Plain text or Markdown to blocks: '#' and numbered lines are headings."""
    blocks: List[Block] = []
    paragraph: List[str] = []
    in_code = False

    def flush() -> None:
        if paragraph:
            joined = " ".join(line.strip() for line in paragraph).strip()
            if joined:
                blocks.append(Block(joined, PARAGRAPH, 0, 0))
            paragraph.clear()

    code: List[str] = []
    for raw in clean_text(text).splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            if in_code:
                blocks.append(Block("\n".join(code), TABLE, 0, 0))   # kept whole, like a table
                code = []
            else:
                flush()
            in_code = not in_code
            continue
        if in_code:
            code.append(line)
            continue
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        marks = re.match(r"^(#{1,6})\s+(.*\S)\s*#*$", stripped)
        if marks:
            flush()
            blocks.append(Block(marks.group(2), HEADING, len(marks.group(1)), 0))
            continue
        level = heading_level_from_text(stripped) if not paragraph else 0
        if level and len(stripped) < 120:
            flush()
            blocks.append(Block(stripped, HEADING, level, 0))
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            flush()
            if blocks and blocks[-1].kind == TABLE:
                blocks[-1].text += "\n" + stripped
            else:
                blocks.append(Block(stripped, TABLE, 0, 0))
            continue
        paragraph.append(stripped)
    flush()
    if code:
        blocks.append(Block("\n".join(code), TABLE, 0, 0))
    return blocks
