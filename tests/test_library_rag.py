"""
Document libraries and the retrieval upgrades built for them.

Covers: text clean-up and heading recognition, the PDF / Word / PowerPoint
parsers, the structure-aware chunker, the schema-2 document index, query
processing (abbreviations, closeness), the context builder (variety,
neighbouring passages, ordering, citations), the library builder
(versions, copies, replace, remove, vectors) and the CLI.

No model, no network: PDFs are generated in tmp_path, vectors come from
the deterministic MockEmbedder.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time

import numpy as np
import pytest
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import context_builder as cb
from core import query_processing as qp
from core.config import StorageConfig
from core.doc_index import (
    DocIndexWriter, fetch_neighbors, is_document_index, load_glossary,
    normalize_for_search,
)
from core.embedding_support import embedding_prefixes
from core.federated_search import FederatedSearch
from core.index_engine import IndexEngine, _normalize_for_search
from core.mock_backend import MockEmbedder
from core.retrieval_engine import RetrievalEngine
from ingestion.book_chunker import (
    BookChunker, ChunkerSettings, looks_like_contents_entry, mine_acronyms,
    split_sentences,
)
from ingestion.doc_structure import (
    EQUATION, HEADING, PARAGRAPH, TABLE, Block, ParsedDocument, clean_text,
    heading_level_from_text, is_noise_section, join_lines, looks_like_equation,
    looks_like_index_page,
)
from ingestion.library import (
    LibraryBuilder, discover, parse_document, plan, text_quality, version_family,
)

fitz = pytest.importorskip("pymupdf")
faiss = pytest.importorskip("faiss")

LOREM = (
    "The radar transmits a short pulse and listens for the echo. The delay of "
    "the echo gives the range to the target, because the pulse travels at the "
    "speed of light. A longer pulse carries more energy but resolves range "
    "less finely, which is the reason pulse compression was invented. "
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pdf(path, pages, toc=None, header="", two_column=False):
    """Write a PDF. ``pages`` is a list of lists of (text, fontsize)."""
    doc = fitz.open()
    for number, items in enumerate(pages, 1):
        page = doc.new_page(width=595, height=842)
        if header:
            page.insert_text((72, 40), header, fontsize=8)
            page.insert_text((290, 815), str(number), fontsize=8)
        y = 90
        for text, size in items:
            if two_column and size <= 10:
                half = len(text) // 2
                cut = text.rfind(" ", 0, half)
                page.insert_textbox(fitz.Rect(60, y, 285, y + 260), text[:cut], fontsize=size)
                page.insert_textbox(fitz.Rect(310, y, 535, y + 260), text[cut:], fontsize=size)
                y += 270
            elif size > 10:
                page.insert_text((72, y), text, fontsize=size)
                y += size + 14
            else:
                rect = fitz.Rect(72, y, 523, y + 150)
                page.insert_textbox(rect, text, fontsize=size)
                y += 160
    if toc:
        doc.set_toc(toc)
    doc.save(str(path))
    doc.close()
    return str(path)


def sample_chunks(doc_id="d1", source="lib/Radar_Book.pdf"):
    rows = [
        ("The pulse repetition frequency (PRF) sets the maximum unambiguous range.",
         "Radar Book > Ch 2 > Ambiguity", 10),
        ("A low PRF avoids range ambiguity but makes Doppler ambiguous.",
         "Radar Book > Ch 2 > Ambiguity", 11),
        ("Antennas with larger apertures have narrower beams and higher gain.",
         "Radar Book > Ch 2 > Ambiguity", 12),
        ("Receiver noise is proportional to bandwidth. The noise figure measures "
         "how much the receiver degrades the signal-to-noise ratio.",
         "Radar Book > Ch 3 > Receiver Noise", 20),
        ("Thermal noise power equals k T B for a matched load.",
         "Radar Book > Ch 3 > Receiver Noise", 21),
    ]
    return [{"id": f"{doc_id}-c{i}", "content": text, "context": context, "seq": i,
             "page_start": page, "page_end": page, "source_path": source}
            for i, (text, context, page) in enumerate(rows)]


@pytest.fixture
def library_dir(tmp_path):
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    with DocIndexWriter(str(index_dir / "lib.fts5.db")) as writer:
        writer.add_document(
            {"doc_id": "d1", "title": "Radar Book", "source_path": "lib/Radar_Book.pdf",
             "file_hash": "h1", "family": "radar book", "pages": 30},
            sample_chunks(), {("PRF", "pulse repetition frequency"): 3})
    return index_dir


def open_engine(index_dir, name="lib"):
    engine = IndexEngine(8, StorageConfig(data_dir=str(index_dir), index_dir=str(index_dir)),
                         sparse_only=True)
    engine.load(name)
    return engine


# ---------------------------------------------------------------------------
# Text clean-up and structure recognition
# ---------------------------------------------------------------------------

class TestDocStructure:
    def test_ligatures_and_odd_spaces(self):
        assert clean_text("matched\u00a0\ufb01lter\u200b e\ufb03ciency") == "matched filter efficiency"

    def test_symbol_font_private_use_characters_become_greek(self):
        # U+F06C is "l" in the Symbol font: lambda.  U+F0B0 is the degree sign.
        assert clean_text("\uf06c/2 at 30\uf0b0") == "λ/2 at 30°"

    def test_unknown_private_use_characters_are_dropped(self):
        assert clean_text("a\ue123b").replace(" ", "") == "ab"

    def test_join_lines_undoes_hyphenation_only_before_lower_case(self):
        assert join_lines(["target detec-", "tion in noise"]) == "target detection in noise"
        assert join_lines(["operates at X-", "Band frequencies"]) == "operates at X- Band frequencies"

    @pytest.mark.parametrize("line,level", [
        ("Chapter 4 MTI and Pulse Doppler Radar", 1),
        ("II. SIGNAL MODEL", 1),
        ("A. Radar Returns Model", 2),
        ("3.2 Noise Figure", 2),
        ("3.2.1 Thermal Noise", 3),
        ("1 Introduction", 1),
    ])
    def test_headings_recognised(self, line, level):
        assert heading_level_from_text(line) == level

    @pytest.mark.parametrize("line", [
        "12 dB of loss in the feed",
        "A. The radar transmits a pulse and waits.",
        "The range is 3.2 km in this example.",
        "",
        "x" * 200,
    ])
    def test_non_headings_rejected(self, line):
        assert heading_level_from_text(line) == 0

    def test_noise_sections(self):
        assert is_noise_section("Index")
        assert is_noise_section("TABLE OF CONTENTS")
        assert is_noise_section("Contents")
        assert not is_noise_section("Index of Refraction")
        assert not is_noise_section("2.3 Receiver Noise")

    def test_index_page_detected_and_prose_is_not(self):
        index = "\n".join(f"Pulse compression term {i}, {100 + i}-{110 + i}" for i in range(20))
        assert looks_like_index_page(index)
        contents = "\n".join(f"{i}.1 Some Section Title / {i}.{i + 3}" for i in range(1, 20))
        assert looks_like_index_page(contents)
        assert not looks_like_index_page("\n".join([LOREM] * 15))
        numbers = "\n".join("12.5 13.5 14.5 99" for _ in range(20))
        assert not looks_like_index_page(numbers)

    def test_equation_lines(self):
        assert looks_like_equation("R = c T / 2 (2.1)")
        assert looks_like_equation("P_r = P_t G^2 λ^2 σ / (4π)^3 R^4")
        assert not looks_like_equation("The received power falls with the fourth power of range.")

    def test_contents_entry(self):
        assert looks_like_contents_entry("1.8 Some Past Advances in Radar / 1.19")
        assert looks_like_contents_entry("2.3 Receiver Noise ........ 27")
        assert not looks_like_contents_entry("2.3 Receiver Noise")


# ---------------------------------------------------------------------------
# PDF parser
# ---------------------------------------------------------------------------

class TestPdfParser:
    def test_bookmarks_become_headings_with_levels_and_pages(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        path = make_pdf(tmp_path / "book.pdf", [
            [("1 The Radar Equation", 18), (LOREM * 2, 10)],
            [("1.1 Receiver Noise", 14), (LOREM * 2, 10)],
        ], toc=[[1, "The Radar Equation", 1], [2, "Receiver Noise", 2]])
        doc = PdfParser().parse(path)
        heads = [(b.level, b.page, b.text) for b in doc.blocks if b.kind == HEADING]
        assert heads == [(1, 1, "1 The Radar Equation"), (2, 2, "1.1 Receiver Noise")]
        assert doc.meta["pages"] == 2 and doc.meta["heading_source"].startswith("bookmarks")
        assert any(b.kind == PARAGRAPH and "pulse compression" in b.text for b in doc.blocks)

    def test_font_size_headings_without_bookmarks(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        path = make_pdf(tmp_path / "paper.pdf", [
            [("Matched Filter Theory", 18), (LOREM * 3, 10), ("Detection Performance", 14),
             (LOREM * 2, 10)],
        ])
        doc = PdfParser().parse(path)
        heads = [b.text for b in doc.blocks if b.kind == HEADING]
        assert heads == ["Matched Filter Theory", "Detection Performance"]
        levels = [b.level for b in doc.blocks if b.kind == HEADING]
        assert levels[0] < levels[1]

    def test_running_header_and_page_numbers_removed(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        pages = [[(f"Section {i} Overview", 16), (LOREM * 2, 10)] for i in range(1, 9)]
        path = make_pdf(tmp_path / "rep.pdf", pages, header="CONFIDENTIAL DRAFT REPORT")
        text = PdfParser().parse(path).text
        assert "CONFIDENTIAL DRAFT REPORT" not in text
        assert "Section 3 Overview" in text

    def test_running_header_below_the_margin_band_removed(self, tmp_path):
        # A scanned book with wide margins: the running head sits at y 120 of
        # 842, under the band searched for furniture, with the page number.
        from ingestion.pdf_parser import PdfParser
        doc = fitz.open()
        for number in range(1, 15):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 130), f"8.{number} RADAR HANDBOOK", fontsize=9)
            page.insert_textbox(fitz.Rect(72, 200, 523, 600),
                                f"Body of page {number}. " + LOREM, fontsize=10)
        doc.save(str(tmp_path / "wide.pdf"))
        doc.close()
        text = PdfParser().parse(str(tmp_path / "wide.pdf")).text
        assert "RADAR HANDBOOK" not in text
        assert "Body of page 1." in text and "Body of page 14." in text

    def test_two_columns_read_column_by_column(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        left = " ".join(f"alpha{i}" for i in range(60))
        right = " ".join(f"omega{i}" for i in range(60))
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        for row in range(4):
            y = 80 + row * 150
            page.insert_textbox(fitz.Rect(50, y, 285, y + 140),
                                " ".join(left.split()[row * 15:(row + 1) * 15]), fontsize=10)
            page.insert_textbox(fitz.Rect(310, y, 545, y + 140),
                                " ".join(right.split()[row * 15:(row + 1) * 15]), fontsize=10)
        doc.save(str(tmp_path / "cols.pdf"))
        doc.close()
        text = PdfParser().parse(str(tmp_path / "cols.pdf")).text
        assert text.index("alpha59") < text.index("omega0")

    def test_second_text_layer_is_dropped(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        rect = fitz.Rect(72, 100, 523, 260)
        page.insert_textbox(rect, LOREM, fontsize=10)
        page.insert_textbox(rect, LOREM.replace("radar", "r4d@r"), fontsize=10)
        doc.save(str(tmp_path / "twice.pdf"))
        doc.close()
        parsed = PdfParser().parse(str(tmp_path / "twice.pdf"))
        assert parsed.meta["duplicate_layer_blocks"] >= 1
        assert parsed.text.count("listens for the echo") == 1
        assert "r4d@r" not in parsed.text          # the better-reading copy is kept

    def test_image_only_pages_are_counted_not_hidden(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        doc = fitz.open()
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40))
        pix.clear_with(200)
        page.insert_image(fitz.Rect(50, 50, 300, 300), pixmap=pix)
        doc.new_page().insert_textbox(fitz.Rect(72, 100, 523, 300), LOREM, fontsize=10)
        doc.save(str(tmp_path / "scan.pdf"))
        doc.close()
        parsed = PdfParser().parse(str(tmp_path / "scan.pdf"))
        assert parsed.meta["pages_without_text"] == 1
        assert parsed.meta["scanned_pages"] == [1]

    def test_registry_reads_pdf_docx_pptx(self, tmp_path):
        from ingestion.parser_registry import DOCUMENT_EXTENSIONS, parse_file
        assert {".pdf", ".docx", ".pptx"} <= set(DOCUMENT_EXTENSIONS)
        path = make_pdf(tmp_path / "r.pdf", [[(LOREM, 10)]])
        text, details = parse_file(path)
        assert "pulse" in text and details["parser"] == "PdfParser"

    def test_unreadable_pdf_reports_an_error(self, tmp_path):
        from ingestion.pdf_parser import PdfParser
        bad = tmp_path / "bad.pdf"
        bad.write_bytes(b"not a pdf at all")
        text, details = PdfParser().parse_with_details(str(bad))
        assert text == "" and "error" in details


class TestOfficeParsers:
    def test_docx_headings_tables_order(self, tmp_path):
        docx = pytest.importorskip("docx")
        from ingestion.office_modern_parser import DocxParser
        document = docx.Document()
        document.add_heading("Radar Range Equation", level=1)
        document.add_paragraph(LOREM)
        document.add_heading("Losses", level=2)
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "Loss", "dB"
        table.cell(1, 0).text, table.cell(1, 1).text = "Beam shape", "1.6"
        path = tmp_path / "lesson.docx"
        document.save(str(path))
        parsed = DocxParser().parse(str(path))
        kinds = [(b.kind, b.level) for b in parsed.blocks]
        assert kinds == [(HEADING, 1), (PARAGRAPH, 0), (HEADING, 2), (TABLE, 0)]
        assert parsed.blocks[-1].text == "Loss | dB\nBeam shape | 1.6"

    def test_pptx_slides_titles_and_notes(self, tmp_path):
        pptx = pytest.importorskip("pptx")
        from ingestion.office_modern_parser import PptxParser
        presentation = pptx.Presentation()
        layout = presentation.slide_layouts[1]
        slide = presentation.slides.add_slide(layout)
        slide.shapes.title.text = "Doppler Processing"
        slide.placeholders[1].text = "Coherent integration over the dwell"
        slide.notes_slide.notes_text_frame.text = "Explain the FFT bank here."
        path = tmp_path / "deck.pptx"
        presentation.save(str(path))
        parsed = PptxParser().parse(str(path))
        assert parsed.blocks[0].kind == HEADING and parsed.blocks[0].text == "Doppler Processing"
        assert parsed.blocks[0].page == 1
        body = parsed.text
        assert "Coherent integration" in body and "Notes: Explain the FFT bank" in body

    def test_markdown_to_blocks(self):
        from ingestion.office_modern_parser import text_to_blocks
        blocks = text_to_blocks("# Title\n\nFirst para\ncontinues.\n\n## Sub\n\n| a | b |\n| 1 | 2 |\n")
        assert [(b.kind, b.level) for b in blocks] == [
            (HEADING, 1), (PARAGRAPH, 0), (HEADING, 2), (TABLE, 0)]
        assert blocks[1].text == "First para continues."


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

def _doc(blocks, title="Radar Book"):
    return ParsedDocument("lib/Radar_Book.pdf", title, blocks, {})


class TestBookChunker:
    def test_never_crosses_a_section_and_carries_the_breadcrumb(self):
        blocks = [Block("Chapter 2 The Radar Equation", HEADING, 1, 10),
                  Block(LOREM * 2, PARAGRAPH, 0, 10),
                  Block("2.1 Receiver Noise", HEADING, 2, 12),
                  Block(LOREM, PARAGRAPH, 0, 12), Block(LOREM, PARAGRAPH, 0, 13)]
        chunks = BookChunker().chunk(_doc(blocks), doc_id="d")
        assert [c["context"] for c in chunks] == [
            "Radar Book > Chapter 2 The Radar Equation",
            "Radar Book > Chapter 2 The Radar Equation > 2.1 Receiver Noise"]
        assert chunks[1]["page_start"] == 12 and chunks[1]["page_end"] == 13
        assert [c["seq"] for c in chunks] == [0, 1]
        assert all(c["doc_id"] == "d" for c in chunks)

    def test_breadcrumb_leaves_out_title_repeats_file_names_and_ocr_noise(self):
        blocks = [Block("Radar Book ISBN:0070579091", HEADING, 1, 1),
                  Block("nl_21_ch_5_matched_filte_fi_corrected_nov_18", HEADING, 2, 1),
                  Block("SCJENCE Ll!3FmRY mA’y’’oRK", HEADING, 3, 1),
                  Block("5.2 Matched Filter Output", HEADING, 4, 1),
                  Block(LOREM, PARAGRAPH, 0, 1)]
        chunks = BookChunker().chunk(_doc(blocks), doc_id="d")
        assert chunks[0]["context"] == "Radar Book > 5.2 Matched Filter Output"

    def test_crumb_worthy_keeps_ordinary_headings(self):
        from ingestion.book_chunker import crumb_worthy
        for heading in ("Radar Receivers*", "8.1 INTRODUCTION*", "4.2", "Stokes’ Theorem:",
                        "The skip_header and skip_footer arguments", "LabVIEW Basics",
                        "Noise Equivalent Sigma Zero (NESZ)", "HF Over-the-Horizon Radar"):
            assert crumb_worthy(heading, "Some Book"), heading
        for heading in ("notes.pdf", "d3be4ea78b036a6362230fb41780cf54_MIT6_013S09_notes.pdf",
                        "WAVEGUIDE ~HANDBOOK", "Some Book, Second Edition"):
            assert not crumb_worthy(heading, "Some Book"), heading

    def test_sizes_stay_inside_the_limits(self):
        blocks = [Block("1 Intro", HEADING, 1, 1)] + [
            Block(LOREM, PARAGRAPH, 0, 1 + i // 4) for i in range(40)]
        cfg = ChunkerSettings(target_chars=900, max_chars=1500, min_chars=200)
        chunks = BookChunker(cfg).chunk(_doc(blocks))
        assert len(chunks) > 5
        assert all(len(c["content"]) <= cfg.max_chars for c in chunks)
        assert all(len(c["content"]) >= cfg.min_chars for c in chunks)
        # nothing lost, nothing repeated
        joined = "\n".join(c["content"] for c in chunks)
        assert joined.count("pulse compression was invented") == 40

    def test_long_paragraph_is_cut_at_sentence_ends(self):
        long = " ".join(f"Sentence number {i} explains one more radar fact in plain words."
                        for i in range(80))
        chunks = BookChunker(ChunkerSettings(target_chars=600, max_chars=900)).chunk(
            _doc([Block(long, PARAGRAPH, 0, 1)]))
        assert len(chunks) > 3
        assert all(c["content"].rstrip().endswith(".") for c in chunks)
        assert all(c["content"].startswith("Sentence number") for c in chunks)

    def test_equation_stays_with_the_text_before_it(self):
        intro = "The maximum unambiguous range follows from the pulse repetition interval. " * 14
        blocks = [Block(intro, PARAGRAPH, 0, 1), Block("R_u = c T / 2 (2.1)", EQUATION, 0, 1),
                  Block(LOREM * 4, PARAGRAPH, 0, 2)]
        chunks = BookChunker(ChunkerSettings(target_chars=1000, max_chars=1800)).chunk(_doc(blocks))
        assert "R_u = c T / 2" in chunks[0]["content"]
        assert chunks[0]["content"].startswith("The maximum unambiguous range")

    def test_contents_and_index_sections_are_left_out(self):
        blocks = [Block("Contents", HEADING, 1, 2),
                  Block("1 Intro ...... 1", PARAGRAPH, 0, 2),
                  Block("Chapter 1 Introduction", HEADING, 1, 5), Block(LOREM * 2, PARAGRAPH, 0, 5),
                  Block("Index", HEADING, 1, 90), Block("Sub heading in index", HEADING, 2, 90),
                  Block("antenna, 12, 44", PARAGRAPH, 0, 90)]
        chunks = BookChunker().chunk(_doc(blocks))
        assert len(chunks) == 1 and "Introduction" in chunks[0]["context"]

    def test_short_tail_joins_the_previous_passage(self):
        blocks = [Block("1 Intro", HEADING, 1, 1), Block(LOREM * 4, PARAGRAPH, 0, 1),
                  Block("A closing remark.", PARAGRAPH, 0, 2),
                  Block("2 Next", HEADING, 1, 3), Block(LOREM * 2, PARAGRAPH, 0, 3)]
        chunks = BookChunker(ChunkerSettings(target_chars=1000)).chunk(_doc(blocks))
        assert chunks[0]["content"].endswith("A closing remark.")
        assert chunks[0]["page_end"] == 2
        assert len(chunks) == 2

    def test_identical_passages_get_distinct_ids_and_ids_are_stable(self):
        blocks = [Block("1 A", HEADING, 1, 1), Block(LOREM * 2, PARAGRAPH, 0, 1),
                  Block("2 B", HEADING, 1, 2), Block(LOREM * 2, PARAGRAPH, 0, 2)]
        first = BookChunker().chunk(_doc(blocks), doc_id="d")
        again = BookChunker().chunk(_doc(blocks), doc_id="d")
        assert len({c["id"] for c in first}) == 2
        assert [c["id"] for c in first] == [c["id"] for c in again]

    def test_split_sentences_keeps_abbreviations_together(self):
        parts = split_sentences("See Fig. 3 for the geometry. Eq. 2 gives the range. Done.")
        assert parts == ["See Fig. 3 for the geometry.", "Eq. 2 gives the range.", "Done."]

    def test_acronyms_defined_in_text(self):
        found = mine_acronyms(
            "The pulse repetition frequency (PRF) and signal-to-noise ratio (SNR) matter. "
            "A constant false alarm rate (CFAR) detector. See the figure (Fig) below. "
            "The moving target indication (MTI) filter. It costs money (USD).")
        shorts = {short for short, _long in found}
        assert shorts == {"PRF", "SNR", "CFAR", "MTI"}
        assert found[("SNR", "signal-to-noise ratio")] == 1


# ---------------------------------------------------------------------------
# Document index
# ---------------------------------------------------------------------------

class TestDocIndex:
    def test_normalisation_matches_the_engine(self):
        for sample in ("MockReranker foo_bar a.b", "HTTPServer/path\\x", "plain words"):
            assert normalize_for_search(sample) == _normalize_for_search(sample)

    def test_discovery_sees_it_as_an_index(self, library_dir):
        from agent.config_yaml_helpers import _discover_fts5_indexes
        assert "lib" in _discover_fts5_indexes(str(library_dir))

    def test_text_is_stored_as_written(self, library_dir):
        engine = open_engine(library_dir)
        try:
            hits = engine.search_fts5_direct("PRF unambiguous range", 3)
            assert hits[0][1]["content"].startswith("The pulse repetition frequency (PRF)")
            assert hits[0][1]["page_start"] == 10
            assert hits[0][1]["doc_title"] == "Radar Book"
            assert hits[0][1]["context"] == "Radar Book > Ch 2 > Ambiguity"
        finally:
            engine.close()

    def test_stemming_finds_other_word_forms(self, library_dir):
        engine = open_engine(library_dir)
        try:
            assert engine.search_fts5_direct("antenna aperture", 3)[0][1]["id"] == "d1-c2"
            assert engine.search_fts5_direct("degrading receivers", 3)[0][1]["id"] == "d1-c3"
        finally:
            engine.close()

    def test_breadcrumb_is_searched_and_weighs_more(self, library_dir):
        engine = open_engine(library_dir)
        try:
            # "ambiguity" is in the breadcrumb of c0-c2 and in the body of c1.
            ids = [m["id"] for _s, m in engine.search_fts5_direct("ambiguity", 5)]
            assert set(ids) == {"d1-c0", "d1-c1", "d1-c2"}
        finally:
            engine.close()

    def test_replacing_and_removing_a_document(self, tmp_path):
        db = str(tmp_path / "x.fts5.db")
        with DocIndexWriter(db) as writer:
            writer.add_document({"doc_id": "d1", "title": "A", "source_path": "a.pdf",
                                 "file_hash": "h1"}, sample_chunks())
            assert writer.chunk_count() == 5
            # same doc_id again: replaced, not doubled
            writer.add_document({"doc_id": "d1", "title": "A", "source_path": "a.pdf",
                                 "file_hash": "h1"}, sample_chunks()[:2])
            assert writer.chunk_count() == 2
            removed = writer.remove_document("d1")
            assert len(removed) == 2 and writer.chunk_count() == 0
        conn = sqlite3.connect(db)
        try:
            # the keyword index is empty too, and still consistent
            assert conn.execute(
                "SELECT count(*) FROM chunks WHERE chunks MATCH '\"prf\"'").fetchone()[0] == 0
            conn.execute("INSERT INTO chunks(chunks) VALUES('integrity-check')")
        finally:
            conn.close()

    def test_an_older_format_index_is_refused_not_overwritten(self, tmp_path):
        db = tmp_path / "old.fts5.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE VIRTUAL TABLE chunks USING fts5(search_content, source_path, chunk_id)")
        conn.execute("INSERT INTO chunks VALUES('keep me', 'p', 'c')")
        conn.commit()
        conn.close()
        with pytest.raises(ValueError, match="older format"):
            DocIndexWriter(str(db))
        conn = sqlite3.connect(str(db))
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
        conn.close()

    def test_glossary_and_neighbours(self, library_dir):
        conn = sqlite3.connect(str(library_dir / "lib.fts5.db"))
        try:
            assert is_document_index(conn)
            assert load_glossary(conn) == {"PRF": ["pulse repetition frequency"]}
            around = fetch_neighbors(conn, "d1", 1, 1, 1)
            assert [m["seq"] for m in around] == [0, 1, 2]
        finally:
            conn.close()

    def test_older_indexes_still_load_and_search(self, tmp_path):
        storage = StorageConfig(data_dir=str(tmp_path), index_dir=str(tmp_path))
        engine = IndexEngine(8, storage, sparse_only=True)
        engine.add_vectors(np.zeros((1, 8), dtype=np.float32),
                           [{"id": "a", "content": "def safety_margin(): pass",
                             "source_path": "x.py"}])
        engine.save("legacy")
        engine.close()
        again = IndexEngine(8, storage, sparse_only=True)
        again.load("legacy")
        try:
            assert not again.is_document_index and again.count == 1
            assert again.neighbors({"doc_id": "x", "seq": 0}) == []
            assert again.hybrid_search(np.zeros(8, dtype=np.float32), "safety margin", 3)
        finally:
            again.close()


# ---------------------------------------------------------------------------
# Query processing
# ---------------------------------------------------------------------------

class TestQueryProcessing:
    GLOSSARY = {"PRF": ["pulse repetition frequency"], "SNR": ["signal-to-noise ratio"]}

    def test_filler_words_dropped_and_terms_quoted(self):
        expr = qp.build_match_expression("What is the noise figure of a receiver?", proximity=False)
        assert expr == '"noise" OR "figure" OR "receiver"'

    def test_only_filler_words_still_searches(self):
        assert qp.build_match_expression("what is it") != '""'
        assert qp.build_match_expression("   ") == '""'
        assert qp.build_match_expression("?!") == '""'

    def test_adjacent_words_get_a_closeness_term(self):
        expr = qp.build_match_expression("noise figure")
        assert 'NEAR("noise" "figure", 3)' in expr

    def test_abbreviation_adds_its_long_form(self):
        expr = qp.build_match_expression("why does PRF matter", self.GLOSSARY)
        assert 'NEAR("pulse" "repetition" "frequency", 4)' in expr
        assert '"prf"' in expr

    def test_long_form_adds_its_abbreviation(self):
        expr = qp.build_match_expression("improve the signal to noise ratio", self.GLOSSARY)
        assert '"snr"' in expr

    def test_lower_case_word_is_not_treated_as_an_abbreviation(self):
        assert qp.find_acronyms("the prf and Snr and PRFs and A") == ["PRF"]

    def test_hostile_text_cannot_change_the_expression(self):
        expr = qp.build_match_expression('range" OR NEAR(x) AND -col: * ^ {a}')
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(c)")
        conn.execute("INSERT INTO t VALUES('range near col')")
        assert conn.execute("SELECT count(*) FROM t WHERE t MATCH ?", (expr,)).fetchone()[0] == 1
        conn.close()

    def test_a_pasted_paragraph_is_capped(self):
        expr = qp.build_match_expression(" ".join(f"word{i}" for i in range(400)))
        assert expr.count(" OR ") < 40

    def test_expression_runs_against_a_real_library(self, library_dir):
        engine = open_engine(library_dir)
        try:
            # The question never says "PRF"; the passage about it is found
            # through the glossary and ranks first.
            hits = engine.search_fts5_direct("PRF ambiguity trade", 5)
            assert hits and hits[0][1]["id"] in ("d1-c0", "d1-c1")
        finally:
            engine.close()

    def test_prefixes_by_model(self):
        assert embedding_prefixes("nomic-embed-text") == ("search_document: ", "search_query: ")
        assert embedding_prefixes("intfloat/e5-base-v2") == ("passage: ", "query: ")
        assert embedding_prefixes("unknown-model") == ("", "")


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _hit(i, text, **extra):
    return {"id": f"c{i}", "content": text, "source_path": "lib/Book.pdf", **extra}


class TestContextBuilder:
    def test_near_duplicates_are_dropped(self):
        hits = [_hit(0, LOREM), _hit(1, LOREM + " "), _hit(2, "Clutter is the unwanted echo from "
                "the ground, the sea and rain, and it competes with the target echo.")]
        picked = cb.mmr_select(hits, 3)
        assert [h["id"] for h in picked] == ["c0", "c2"]

    def test_lambda_one_keeps_rank_order(self):
        topics = ["clutter sea rain", "antenna gain beamwidth", "doppler velocity filter",
                  "receiver noise figure", "pulse compression chirp", "tracking kalman gate"]
        hits = [_hit(i, f"{topic} explained in passage {topic.split()[0]} " * 5)
                for i, topic in enumerate(topics)]
        assert [h["id"] for h in cb.mmr_select(hits, 4, mmr_lambda=1.0)] == ["c0", "c1", "c2", "c3"]

    def test_variety_prefers_a_different_passage_over_a_similar_one(self):
        base = "pulse compression chirp waveform matched filter sidelobes range resolution "
        hits = [_hit(0, base * 3), _hit(1, base * 3 + "weighting window"),
                _hit(2, "sea clutter statistics k distribution spiky returns grazing angle " * 3)]
        assert [h["id"] for h in cb.mmr_select(hits, 2, mmr_lambda=0.5)] == ["c0", "c2"]

    def _store(self):
        section_a, section_b = "Book > Ch 1", "Book > Ch 2"
        rows = [(0, section_a), (1, section_a), (2, section_a), (3, section_b), (4, section_b)]
        return {seq: {"id": f"c{seq}", "content": f"text {seq}", "doc_id": "d", "seq": seq,
                      "context": context, "page_start": 10 + seq, "page_end": 10 + seq}
                for seq, context in rows}

    def test_neighbours_from_the_same_section_only(self):
        store = self._store()

        def fetch(hit, before, after):
            return [store[s] for s in range(hit["seq"] - before, hit["seq"] + after + 1)
                    if s in store]
        out = cb.expand_neighbors([store[2]], fetch, window=1)
        assert out[0]["content"] == "text 1\ntext 2"        # seq 3 is another section
        assert (out[0]["page_start"], out[0]["page_end"]) == (11, 12)
        assert out[0]["chunk_ids"] == ["c1", "c2"] and out[0]["hit_ids"] == ["c2"]
        assert out[0]["expanded"] is True

    def test_touching_hits_merge_into_one_passage(self):
        store = self._store()

        def fetch(hit, before, after):
            return [store[s] for s in range(hit["seq"] - before, hit["seq"] + after + 1)
                    if s in store]
        out = cb.expand_neighbors([store[0], store[1], store[4]], fetch, window=1)
        assert len(out) == 2
        assert out[0]["content"] == "text 0\ntext 1\ntext 2"
        assert out[0]["hit_ids"] == ["c0", "c1"]
        assert out[1]["content"] == "text 3\ntext 4"

    def test_budget_trims_neighbours_never_the_hit(self):
        store = {seq: {"id": f"c{seq}", "content": "x" * 1000, "doc_id": "d", "seq": seq,
                       "context": "S"} for seq in range(5)}

        def fetch(hit, before, after):
            return [store[s] for s in range(hit["seq"] - before, hit["seq"] + after + 1)
                    if s in store]
        out = cb.expand_neighbors([store[2]], fetch, window=2, max_chars=2500)
        assert "c2" in out[0]["chunk_ids"] and len(out[0]["chunk_ids"]) == 2

    def test_hits_without_position_pass_through(self):
        out = cb.expand_neighbors([_hit(0, "code chunk")], lambda *a: [], window=1)
        assert out == [_hit(0, "code chunk")]
        assert cb.expand_neighbors([_hit(0, "x")], None, window=1) == [_hit(0, "x")]

    def test_a_failing_neighbour_lookup_keeps_the_hit(self):
        def boom(*_a):
            raise sqlite3.OperationalError("locked")
        hit = {"id": "c", "content": "t", "doc_id": "d", "seq": 3, "context": "S"}
        assert cb.expand_neighbors([hit], boom, window=1)[0]["content"] == "t"

    def test_edges_order_puts_the_best_at_both_ends(self):
        items = [{"id": i} for i in range(1, 7)]
        assert [x["id"] for x in cb.order_for_prompt(items, "edges")] == [1, 3, 5, 6, 4, 2]
        assert [x["id"] for x in cb.order_for_prompt(items, "rank")] == [1, 2, 3, 4, 5, 6]
        assert [x["id"] for x in cb.order_for_prompt(items[:3], "edges")] == [1, 2, 3]

    def test_citation_labels(self):
        assert cb.citation({"context": "Book > Ch 2 > Noise", "page_start": 27, "page_end": 28}) \
            == "Book > Ch 2 > Noise (p. 27-28)"
        assert cb.citation({"context": "Deck > Slide", "page_start": 4, "page_end": 4}) \
            == "Deck > Slide (p. 4)"
        assert cb.citation({"source_path": "C:\\repo\\core\\index_engine.py"}) == "index_engine.py"
        assert cb.citation({}) == "source"

    def test_numbered_blocks_match_the_sources_list(self):
        passages = [{"content": "alpha", "context": "A", "page_start": 1},
                    {"content": "beta", "source_path": "x/y.py"}]
        blocks = cb.format_passages(passages)
        assert blocks == ["[1] A (p. 1)\nalpha", "[2] y.py\nbeta"]
        assert cb.sources_list(passages) == ["[1] A (p. 1)", "[2] y.py"]

    def test_options_from_config_ignore_bad_values(self):
        good = cb.ContextOptions.from_mapping({"mmr_lambda": 0.4, "neighbor_window": 2,
                                               "context_order": "rank"})
        assert (good.mmr_lambda, good.neighbor_window, good.order) == (0.4, 2, "rank")
        assert cb.ContextOptions.from_mapping({"mmr_lambda": "abc"}) == cb.ContextOptions()
        assert cb.ContextOptions.from_mapping({"context_order": "sideways"}).order == "edges"
        assert cb.ContextOptions.from_mapping(None) == cb.ContextOptions()


# ---------------------------------------------------------------------------
# Retrieval engine and federated search with a library
# ---------------------------------------------------------------------------

class CountingEmbedder(MockEmbedder):
    def __init__(self, dimension=8):
        super().__init__(dimension)
        self.queries = []

    def embed_single(self, text):
        self.queries.append(text)
        return super().embed_single(text)


class TestRetrievalWithLibrary:
    def test_keyword_library_never_touches_the_embedder(self, library_dir):
        engine = open_engine(library_dir)
        embedder = CountingEmbedder()
        try:
            out = RetrievalEngine(embedder, engine, None, top_k=10, rerank_top_n=3).retrieve(
                "receiver noise figure")
            assert out and out[0]["id"] == "d1-c3"
            assert embedder.queries == []
        finally:
            engine.close()

    def test_context_options_widen_and_merge(self, library_dir):
        engine = open_engine(library_dir)
        try:
            retriever = RetrievalEngine(None, engine, None, top_k=10, rerank_top_n=2,
                                        context_options=cb.ContextOptions(order="rank"))
            out = retriever.retrieve("thermal noise power matched load")
            assert out[0]["content"].count("\n") == 1          # c3 + c4, same section
            assert "noise figure" in out[0]["content"] and "k T B" in out[0]["content"]
            assert (out[0]["page_start"], out[0]["page_end"]) == (20, 21)
        finally:
            engine.close()

    def test_without_options_results_are_the_plain_hits(self, library_dir):
        engine = open_engine(library_dir)
        try:
            out = RetrievalEngine(None, engine, None, top_k=10, rerank_top_n=2).retrieve(
                "thermal noise power matched load")
            assert out[0]["id"] == "d1-c4" and "\n" not in out[0]["content"]
        finally:
            engine.close()

    def test_federated_search_includes_the_library_and_its_neighbours(self, library_dir):
        engine = open_engine(library_dir)
        embedder = CountingEmbedder()
        fed = FederatedSearch(embedding_engine=embedder)
        fed.add_index("lib", engine)
        try:
            results = fed.search("unambiguous range pulse repetition frequency", top_k=3)
            assert results[0].index_name == "lib"
            assert results[0].metadata["page_start"] == 10
            assert embedder.queries == []                      # no vectors, no embedding
            meta = dict(results[0].metadata, federated_index="lib")
            assert [m["seq"] for m in fed.neighbors(meta, 0, 1)] == [0, 1]
            assert fed.neighbors({"federated_index": "nope"}) == []
        finally:
            fed.close()

    def test_agent_knowledge_search_labels_and_widens(self, library_dir):
        from agent.config_loader import format_rag_results
        engine = open_engine(library_dir)
        fed = FederatedSearch()
        fed.add_index("lib", engine)
        try:
            text = format_rag_results(fed, "thermal noise power matched load", 2)
            assert text.startswith("[1] Radar Book > Ch 3 > Receiver Noise (p. 20-21) (lib)")
            assert "noise figure" in text and "k T B" in text
            assert format_rag_results(fed, "zzzz qqqq", 2).startswith("[No relevant")
        finally:
            fed.close()

    def test_orchestrator_shows_the_model_labelled_sources(self, library_dir):
        from core.mock_backend import MockLLM
        from core.orchestrator import Orchestrator
        engine = open_engine(library_dir)
        seen = {}

        class Recorder(MockLLM):
            def generate(self, question, context_chunks, **kwargs):
                seen["chunks"] = list(context_chunks)
                return "answer [1]"
        try:
            retriever = RetrievalEngine(None, engine, None, top_k=10, rerank_top_n=2,
                                        context_options=cb.ContextOptions())
            result = Orchestrator(retriever, Recorder(), timeout=20).answer("receiver noise figure")
            assert seen["chunks"][0].startswith("[1] Radar Book > Ch 3 > Receiver Noise (p. 20")
            assert result.citations[0].startswith("[1] Radar Book > Ch 3 > Receiver Noise")
        finally:
            engine.close()

    def test_real_runtime_default_prompt_is_swapped_for_the_citing_one(self):
        from core.orchestrator import grounded_generate
        from core.runtime import DEFAULT_SYSTEM_PROMPT

        class FakeRuntime:
            def __init__(self, prompt):
                self._system_prompt = prompt
                self.calls = []

            def generate(self, question, chunks, **kwargs):
                self.calls.append(kwargs)
                return "ok"
        default = FakeRuntime(DEFAULT_SYSTEM_PROMPT)
        custom = FakeRuntime("my own prompt")
        chunks = [{"content": "x", "source_path": "a.py"}]
        grounded_generate(default, "q", chunks)
        grounded_generate(custom, "q", chunks)
        assert default.calls[0]["system_prompt"] == cb.GROUNDED_SYSTEM_PROMPT
        assert custom.calls[0] == {}


class TestRecencyInFederatedSearch:
    def _index(self, tmp_path, name, rows):
        with DocIndexWriter(str(tmp_path / f"{name}.fts5.db")) as writer:
            for doc_id, text, age_days in rows:
                writer.add_document(
                    {"doc_id": doc_id, "title": doc_id, "source_path": f"{doc_id}.md",
                     "file_hash": doc_id, "ingested_at": time.time() - age_days * 86400},
                    [{"id": doc_id + "-c", "content": text, "context": doc_id, "seq": 0}])
        return open_engine(tmp_path, name)

    def test_newer_wins_between_equally_relevant_passages(self, tmp_path):
        text = "the cache invalidation lesson learned about stale results"
        old = self._index(tmp_path, "old", [("old-note", text + " one", 400)])
        new = self._index(tmp_path, "new", [("new-note", text + " two", 1)])
        fed = FederatedSearch(recency={"indexes": "*", "half_life_days": 30, "strength": 0.5})
        fed.add_index("a_old", old)
        fed.add_index("b_new", new)
        try:
            assert [r.index_name for r in fed.search("cache invalidation lesson", 2)] == [
                "b_new", "a_old"]
        finally:
            fed.close()

    def test_recency_is_a_bias_not_a_filter(self, tmp_path):
        engine = self._index(tmp_path, "mix", [
            ("old-right", "kalman filter track initiation gating association logic", 900),
            ("new-wrong", "kalman cooking recipe for bread", 0)])
        fed = FederatedSearch(recency={"indexes": ["mix"], "half_life_days": 30, "strength": 0.5})
        fed.add_index("mix", engine)
        try:
            results = fed.search("kalman filter track initiation gating", 2)
            assert results[0].metadata["doc_id"] == "old-right"   # relevance still decides
            assert len(results) == 2
        finally:
            fed.close()

    def test_off_by_default_and_only_for_named_indexes(self, tmp_path):
        text = "identical relevance text about lessons"
        old = self._index(tmp_path, "o", [("o", text + " a", 500)])
        new = self._index(tmp_path, "n", [("n", text + " b", 0)])
        fed = FederatedSearch()
        fed.add_index("a_old", old)
        fed.add_index("b_new", new)
        try:
            assert fed.search("identical relevance lessons", 2)[0].index_name == "a_old"
        finally:
            fed.close()
        assert FederatedSearch(recency={"indexes": []})._recency is None
        assert FederatedSearch(recency={"indexes": ["x"], "strength": "bad"})._recency is None


class TestExpansionAsSecondOpinion:
    """The expanded query (closeness, abbreviations) votes with part weight
    next to the plain one; measured to beat either alone (see
    core/query_processing.py)."""

    def test_agreeing_lists_keep_their_order_and_scores(self):
        from core.query_processing import fuse_second_opinion
        primary = [(1, 9.0), (2, 7.0), (3, 4.0)]
        assert fuse_second_opinion(primary, list(primary)) == primary
        assert fuse_second_opinion(primary, []) == primary
        assert fuse_second_opinion([], [(5, 2.0)]) == [(5, 2.0)]

    def test_one_vote_from_the_expansion_does_not_unseat_the_plain_winner(self):
        from core.query_processing import fuse_second_opinion
        primary = [(1, 9.0), (2, 7.0), (3, 4.0)]
        secondary = [(3, 30.0), (2, 20.0), (1, 10.0)]
        merged = fuse_second_opinion(primary, secondary)
        assert merged[0][0] == 1

    def test_expansion_adds_passages_the_plain_query_missed(self):
        from core.query_processing import fuse_second_opinion
        merged = fuse_second_opinion([(1, 9.0), (2, 7.0)], [(8, 12.0), (1, 6.0)])
        assert [key for key, _score in merged][0] == 1
        assert 8 in [key for key, _score in merged]

    def test_scores_never_rise_down_the_list(self):
        from core.query_processing import fuse_second_opinion
        merged = fuse_second_opinion([(1, 9.0), (2, 7.0), (3, 4.0)],
                                     [(7, 50.0), (3, 20.0), (2, 1.0)])
        scores = [score for _key, score in merged]
        assert scores == sorted(scores, reverse=True)
        # Passage 2 has both votes and leads; it keeps its plain-query score,
        # not the 1.0 the expanded query gave it.
        assert merged[0] == (2, 7.0)

    def test_zero_weight_is_the_plain_ranking(self):
        from core.query_processing import fuse_second_opinion
        primary = [(1, 9.0), (2, 7.0)]
        assert fuse_second_opinion(primary, [(2, 99.0)], weight=0.0) == primary

    def test_engine_options_switch_between_fused_alone_and_plain(self, library_dir):
        engine = open_engine(library_dir)
        try:
            question = "what does the PRF decide"
            engine.doc_query_options = {"proximity": False, "glossary": False}
            plain = [meta["id"] for _s, meta in engine.search_fts5_direct(question, 5)]
            engine.doc_query_options = {"expansion": "alone"}
            alone = [meta["id"] for _s, meta in engine.search_fts5_direct(question, 5)]
            engine.doc_query_options = {}
            fused = engine.search_fts5_direct(question, 5)
            assert plain and set(plain) <= set(alone)
            assert {meta["id"] for _s, meta in fused} == set(alone)
            scores = [score for score, _meta in fused]
            assert scores == sorted(scores, reverse=True) and scores[-1] > 0
            assert all(meta["score_kind"] == "bm25" for _s, meta in fused)
        finally:
            engine.doc_query_options = {}
            engine.close()


class TestRecencyWithoutDates:
    """Older-format indexes store no dates: insertion order is the clock."""

    def _legacy(self, tmp_path, name, texts):
        storage = StorageConfig(data_dir=str(tmp_path), index_dir=str(tmp_path))
        engine = IndexEngine(8, storage, sparse_only=True)
        engine.add_vectors(np.zeros((len(texts), 8), dtype=np.float32),
                           [{"id": f"{name}-{i}", "content": text, "source_path": f"{i}.md"}
                            for i, text in enumerate(texts)])
        engine.save(name)
        engine.close()
        from agent.config_yaml_helpers import _load_fts5_index
        return _load_fts5_index(str(tmp_path / f"{name}.fts5.db"), name)

    def test_position_is_reported_only_when_asked(self, tmp_path):
        engine = self._legacy(tmp_path, "notes", ["alpha lesson one", "alpha lesson two",
                                                  "alpha lesson three"])
        try:
            plain = engine.search_fts5_direct("alpha lesson", 5)
            assert all(set(meta) == {"id", "content", "source_path"} for _s, meta in plain)
            placed = {meta["id"]: meta["insert_position"]
                      for _s, meta in engine.search_fts5_direct("alpha lesson", 5,
                                                                with_position=True)}
            assert placed["notes-2"] == 1.0
            assert placed["notes-0"] < placed["notes-1"] < placed["notes-2"]
        finally:
            engine.close()

    def test_the_lesson_added_last_wins_a_tie(self, tmp_path):
        filler = [f"unrelated filler row number {i} about nothing" for i in range(30)]
        texts = (["retry storms need jittered backoff lesson"] + filler
                 + ["retry storms need jittered backoff lesson learned again"])
        plain = FederatedSearch()
        plain.add_index("lessons", self._legacy(tmp_path, "lessons", texts))
        aged = FederatedSearch(recency={"indexes": ["lessons"], "strength": 0.5})
        aged.add_index("lessons", self._legacy(tmp_path, "lessons", texts))
        try:
            query = "retry storms jittered backoff lesson"
            assert plain.search(query, 2)[0].metadata["id"] == "lessons-0"
            assert aged.search(query, 2)[0].metadata["id"] == "lessons-31"
        finally:
            plain.close()
            aged.close()

    def test_a_clearly_better_old_row_still_wins(self, tmp_path):
        texts = (["kalman filter track initiation gating association logic"]
                 + [f"filler row {i}" for i in range(30)] + ["kalman recipe for bread"])
        aged = FederatedSearch(recency={"indexes": "*", "strength": 0.5})
        aged.add_index("lessons", self._legacy(tmp_path, "lessons", texts))
        try:
            top = aged.search("kalman filter track initiation gating", 2)[0]
            assert top.metadata["id"] == "lessons-0"
        finally:
            aged.close()

    def test_agent_config_carries_the_recency_settings(self, tmp_path):
        from agent.config_loader import AgentConfig, _build_federated
        self._legacy(tmp_path, "lessons", ["one lesson about caching"]).close()
        config = AgentConfig()
        config.federated_data_dir = str(tmp_path)
        config.memory_index_dir = ""
        config.federated_recency = {"indexes": ["lessons"], "strength": 0.4}
        fed = _build_federated(config)
        try:
            assert fed._recency["strength"] == 0.4 and fed._recency_applies("lessons")
        finally:
            fed.close()

    def test_shipped_config_names_only_ageing_indexes(self):
        import yaml
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "config", "memory.yaml"), encoding="utf-8") as handle:
            recency = yaml.safe_load(handle)["federated_search"]["recency"]
        assert FederatedSearch(recency=recency)._recency is not None
        assert "agent_memory" in recency["indexes"]
        assert not any("csn" in name or "stack" in name or "docs" in name
                       for name in recency["indexes"])


# ---------------------------------------------------------------------------
# Library builder
# ---------------------------------------------------------------------------

class TestVersionFamilies:
    @pytest.mark.parametrize("a,b", [
        ("Guide_v1.9_2026-12-02.docx", "Guide_v1.6_2026-12-01 - Copy.docx"),
        ("Sources_Library_2026-12-01 - Copy.docx", "Sources_Library.docx"),
        ("A_Tutorial_on_SAR__b76037ec.txt", "A_Tutorial_on_SAR.pdf"),
        ("Course (1).pdf", "Course.pdf"),
    ])
    def test_same_family(self, a, b):
        assert version_family(a)[0] == version_family(b)[0]

    @pytest.mark.parametrize("a,b", [
        ("Radar_Course_Volume_1.pdf", "Radar_Course_Volume_2.pdf"),
        ("R01_Mental_Model.docx", "R02_Mental_Model.docx"),
        ("Lecture_2_Radar_Equation.pdf", "Lecture_4_Radar_Equation.pdf"),
        ("arXiv_2003.05981_x.pdf", "arXiv_2003.07306_x.pdf"),
    ])
    def test_different_documents_stay_apart(self, a, b):
        assert version_family(a)[0] != version_family(b)[0]

    def test_newest_version_is_chosen(self, tmp_path):
        names = ["Guide_v1.1.docx", "Guide_v1.9_2026-12-02.docx", "Guide_v1.9_2026-12-02 - Copy.docx",
                 "Guide_v1.6_2026-12-01.docx", "Other.pdf", "Other__abcdef12.txt"]
        for name in names:
            (tmp_path / name).write_text("x", encoding="utf-8")
        chosen, skipped = plan([str(tmp_path / n) for n in names])
        assert sorted(os.path.basename(c.path) for c in chosen) == [
            "Guide_v1.9_2026-12-02.docx", "Other.pdf"]
        assert len(skipped) == 4
        every, none = plan([str(tmp_path / n) for n in names], all_versions=True)
        assert len(every) == 6 and none == []

    def test_dated_name_beats_undated_only_when_newer_on_disk(self, tmp_path):
        old = tmp_path / "Notes_2026-01-01.md"
        new = tmp_path / "Notes.md"
        old.write_text("x", encoding="utf-8")
        new.write_text("y", encoding="utf-8")
        os.utime(old, (1_700_000_000, 1_700_000_000))
        os.utime(new, (1_800_000_000, 1_800_000_000))
        chosen, _ = plan([str(old), str(new)])
        assert os.path.basename(chosen[0].path) == "Notes.md"

    def test_discover_sorts_out_file_kinds(self, tmp_path):
        for name in ("a.pdf", "b.docx", "c.zip", "d.png", "~$lock.docx", ".hidden.md"):
            (tmp_path / name).write_bytes(b"x")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "e.md").write_text("x", encoding="utf-8")
        files, unsupported, archives = discover([str(tmp_path)])
        assert sorted(os.path.basename(f) for f in files) == ["a.pdf", "b.docx"]
        assert [os.path.basename(f) for f in archives] == ["c.zip"]
        assert [os.path.basename(f) for f in unsupported] == ["d.png"]


class TestLibraryBuilder:
    def _folder(self, tmp_path):
        source = tmp_path / "books"
        source.mkdir()
        make_pdf(source / "Radar_Basics.pdf", [
            [("1 Range Measurement", 18), (LOREM * 3, 10)],
            [("2 Doppler", 18),
             ("The Doppler shift of the echo gives the radial velocity of the target. "
              "A moving target indication (MTI) filter rejects clutter. " * 6, 10)],
        ], toc=[[1, "Range Measurement", 1], [1, "Doppler", 2]])
        (source / "notes.md").write_text(
            "# Antenna Notes\n\n## Gain\n\nAntenna gain grows with aperture area and falls "
            "with wavelength squared. " * 3 + "\n", encoding="utf-8")
        return source

    def test_add_is_repeatable_and_searchable(self, tmp_path):
        source = self._folder(tmp_path)
        index_dir = tmp_path / "idx"
        builder = LibraryBuilder(str(index_dir), "radar")
        report = builder.add([str(source)])
        assert len(report.added) == 2 and report.chunks_added >= 3 and not report.failed
        again = builder.add([str(source)])
        assert not again.added and len(again.unchanged) == 2
        engine = open_engine(index_dir, "radar")
        try:
            hit = engine.search_fts5_direct("radial velocity of the target", 3)[0][1]
            assert hit["doc_title"] == "Radar Basics" and hit["page_start"] == 2
            assert hit["context"].endswith("2 Doppler")
            assert engine.glossary() == {"MTI": ["moving target indication"]}
            assert engine.count == report.chunks_added
        finally:
            engine.close()

    def test_changed_file_replaces_its_earlier_self(self, tmp_path):
        source = self._folder(tmp_path)
        index_dir = tmp_path / "idx"
        builder = LibraryBuilder(str(index_dir), "radar")
        builder.add([str(source)])
        (source / "notes.md").write_text(
            "# Antenna Notes\n\n## Gain\n\nCorrected: gain is 4 pi A over lambda squared, "
            "with A the effective aperture. " * 3, encoding="utf-8")
        report = builder.add([str(source)])
        assert len(report.added) == 1 and len(report.replaced) == 1
        engine = open_engine(index_dir, "radar")
        try:
            assert engine.search_fts5_direct("effective aperture corrected", 3)
            assert not engine.search_fts5_direct("falls wavelength squared grows", 3) or \
                "Corrected" in engine.search_fts5_direct("falls wavelength squared grows", 3)[0][1]["content"]
            titles = [d["title"] for d in builder.documents()]
            assert titles.count("Antenna Notes") == 1
        finally:
            engine.close()

    def test_new_version_of_a_family_replaces_the_old_one(self, tmp_path):
        source = tmp_path / "s"
        source.mkdir()
        index_dir = tmp_path / "idx"
        (source / "Guide_v1.0.md").write_text("# Guide\n\nThe old wrong number is 41. " * 4,
                                              encoding="utf-8")
        builder = LibraryBuilder(str(index_dir), "lib")
        builder.add([str(source)])
        (source / "Guide_v1.1.md").write_text("# Guide\n\nThe corrected number is 42. " * 4,
                                              encoding="utf-8")
        report = builder.add([str(source)])
        assert len(report.replaced) == 1
        docs = builder.documents()
        assert len(docs) == 1 and docs[0]["source_path"].endswith("Guide_v1.1.md")
        kept = LibraryBuilder(str(tmp_path / "idx2"), "lib")
        both = kept.add([str(source)], all_versions=True)
        assert len(both.added) == 2

    def test_remove_and_bad_files(self, tmp_path):
        source = self._folder(tmp_path)
        (source / "broken.pdf").write_bytes(b"%PDF-1.4 garbage")
        (source / "empty.md").write_text("   \n", encoding="utf-8")
        builder = LibraryBuilder(str(tmp_path / "idx"), "radar")
        report = builder.add([str(source)])
        assert [os.path.basename(p) for p, _why in report.failed] == ["broken.pdf"]
        assert [os.path.basename(p) for p in report.empty] == ["empty.md"]
        assert len(report.added) == 2
        assert builder.remove("antenna notes") == ["Antenna Notes"]
        assert [d["title"] for d in builder.documents()] == ["Radar Basics"]

    def test_bad_library_names_are_refused(self, tmp_path):
        for name in ("", "../escape", "a/b", "name with space", "x" * 80):
            with pytest.raises(ValueError):
                LibraryBuilder(str(tmp_path), name)

    def test_vectors_are_resumable_and_follow_removals(self, tmp_path):
        source = self._folder(tmp_path)
        index_dir = tmp_path / "idx"
        builder = LibraryBuilder(str(index_dir), "radar")
        report = builder.add([str(source)])
        embedder = MockEmbedder(dimension=8)
        first = builder.embed(embedder, model_name="nomic-embed-text", batch_size=2, limit=2)
        assert first["embedded"] == 2 and first["remaining"] == report.chunks_added - 2
        second = builder.embed(embedder, model_name="nomic-embed-text", batch_size=2)
        assert second["vectors"] == report.chunks_added and second["remaining"] == 0
        assert builder.embed(embedder, model_name="nomic-embed-text")["embedded"] == 0
        with pytest.raises(ValueError, match="was embedded with"):
            builder.embed(embedder, model_name="other-model")

        engine = open_engine(index_dir, "radar")
        try:
            assert engine.has_vectors
            assert engine.query_prefix == "search_query: "
            counting = CountingEmbedder(8)
            out = RetrievalEngine(counting, engine, None, top_k=5, rerank_top_n=3).retrieve(
                "doppler shift radial velocity")
            assert counting.queries == ["search_query: doppler shift radial velocity"]
            assert out and out[0]["score_kind"] == "rank_fusion"
            # a query vector of the wrong size falls back to keywords
            wrong = RetrievalEngine(MockEmbedder(dimension=4), engine, None, top_k=5,
                                    rerank_top_n=3).retrieve("doppler shift radial velocity")
            assert wrong and wrong[0]["score_kind"] == "bm25"
        finally:
            engine.close()

        builder.remove("antenna notes")
        remaining = sum(d["chunks"] for d in builder.documents())
        assert len(builder.embedded_rowids()) == remaining

    def test_text_quality_flags_bad_scans(self):
        assert text_quality(LOREM * 20) > 0.9
        # letters tangled with symbols: bad recognition, or a font with no character map
        assert text_quality("4HE 2!$!2 %15!4)/. ~ileitsure~l scluarncss thc(( rdr~# " * 50) < 0.5
        assert text_quality("≡ … ¹ ↔ ² ÷ ∑ " * 100) == 0.0
        assert text_quality("") == 0.0

    def test_text_quality_does_not_punish_numbers_and_equations(self):
        assert text_quality("120.00000000 -16123.95878459 2006 6 26 " * 100) == 1.0
        maths = LOREM * 5 + " P(k + 1 | k) = f(u0) + x2 − Tk+1 for SNR in dB " * 40
        assert text_quality(maths) > 0.9

    def test_parse_document_by_type(self, tmp_path):
        md = tmp_path / "x.md"
        md.write_text("# My Title\n\nBody text here.\n", encoding="utf-8")
        parsed = parse_document(str(md))
        assert parsed.title == "My Title" and parsed.blocks[0].kind == HEADING


# ---------------------------------------------------------------------------
# Retrieval metrics and the CLI
# ---------------------------------------------------------------------------

class TestRetrievalMetrics:
    def test_scores(self):
        from evaluation.retrieval_metrics import evaluate, score_ranking
        assert score_ranking([False, True, False], 3)["rr"] == 0.5
        assert score_ranking([False, False], 2) == {"first": 0.0, "rr": 0.0, "ndcg": 0.0}
        questions = [{"question": "a", "expect": ["Alpha  beta"]},
                     {"question": "b", "expect": ["nowhere"]}]

        def retrieve(question):
            return [{"content": "x"}, {"content": "alpha,\nBETA gamma"}]
        summary = evaluate(retrieve, questions, top_k=5)
        assert summary["hit@1"] == 0.0 and summary["hit@3"] == 0.5
        assert summary["mrr"] == 0.25 and summary["misses"] == ["b"]

    def test_question_file_validation(self, tmp_path):
        from evaluation.retrieval_metrics import is_relevant, load_questions
        good = tmp_path / "q.jsonl"
        good.write_text('{"question": "q1", "expect": "frag"}\n# comment\n'
                        '{"question": "q2", "expect": ["a", "b"], "doc": "Book"}\n',
                        encoding="utf-8")
        loaded = load_questions(str(good))
        assert loaded[0]["expect"] == ["frag"] and loaded[1]["doc"] == "Book"
        assert is_relevant({"content": "has A inside", "doc_title": "The Book"}, loaded[1])
        assert not is_relevant({"content": "has a inside", "doc_title": "Other"}, loaded[1])
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"question": "q1"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="expect"):
            load_questions(str(bad))


@pytest.fixture
def cfg_dir(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    data = tmp_path / "data"
    (config / "default.yaml").write_text(
        "storage:\n"
        f"  data_dir: \"{data.as_posix()}\"\n"
        f"  index_dir: \"{(data / 'indexes').as_posix()}\"\n",
        encoding="utf-8")
    return config


def _run(args, **kwargs):
    from cli.commands import cli
    return CliRunner().invoke(cli, args, **kwargs)


class TestLibraryCli:
    def _source(self, tmp_path):
        source = tmp_path / "books"
        source.mkdir()
        make_pdf(source / "Radar_Basics.pdf", [
            [("1 Range Measurement", 18), (LOREM * 3, 10)],
            [("2 Doppler", 18), ("The Doppler shift of the echo gives the radial velocity "
                                 "of the target. " * 8, 10)],
        ], toc=[[1, "Range Measurement", 1], [1, "Doppler", 2]])
        return source

    def test_add_list_search_eval_remove(self, tmp_path, cfg_dir):
        source = self._source(tmp_path)
        base = ["--config-dir", str(cfg_dir)]
        added = _run(base + ["library", "add", str(source), "--name", "radar"])
        assert added.exit_code == 0, added.output
        assert "1 document(s)" in added.output

        listed = _run(base + ["library", "list"])
        assert "radar" in listed.output
        docs = _run(base + ["library", "list", "--name", "radar"])
        assert "Radar Basics" in docs.output

        found = _run(base + ["library", "search", "radial velocity of the target",
                             "--name", "radar", "--json"])
        assert found.exit_code == 0, found.output
        payload = json.loads(found.output)
        assert payload["passages"][0]["page_start"] == 2
        assert "2 Doppler" in payload["passages"][0]["label"]

        shown = _run(base + ["library", "search", "echo delay gives range", "--name", "radar"])
        assert "[1] Radar Basics" in shown.output

        questions = tmp_path / "q.jsonl"
        questions.write_text(json.dumps(
            {"question": "how is radial velocity measured", "expect": ["Doppler shift of the echo"]})
            + "\n", encoding="utf-8")
        scored = _run(base + ["library", "eval", "--name", "radar",
                              "--questions", str(questions)])
        assert scored.exit_code == 0, scored.output
        assert "hit@1" in scored.output and "1.000" in scored.output

        steps = _run(base + ["library", "eval", "--name", "radar",
                             "--questions", str(questions), "--ablation"])
        assert steps.exit_code == 0, steps.output
        assert "What each step contributes" in steps.output
        assert "bare keyword" in " ".join(steps.output.lower().split())

        asked = _run(base + ["--mock", "ask", "how is radial velocity measured",
                             "--index-name", "radar"])
        assert asked.exit_code == 0, asked.output
        assert "[1] Radar Basics" in asked.output

        removed = _run(base + ["library", "remove", "radar basics", "--name", "radar", "--yes"])
        assert "removed 1 document" in removed.output

    def test_embed_with_mock_and_vector_search_flag(self, tmp_path, cfg_dir):
        source = self._source(tmp_path)
        base = ["--config-dir", str(cfg_dir)]
        _run(base + ["library", "add", str(source), "--name", "radar"])
        embedded = _run(base + ["--mock", "library", "embed", "--name", "radar"])
        assert embedded.exit_code == 0, embedded.output
        assert "still without one" in embedded.output and " 0 still" in embedded.output
        listed = _run(base + ["library", "list"])
        assert listed.exit_code == 0

    def test_search_reads_an_index_in_the_older_format(self, tmp_path, cfg_dir):
        """Code and knowledge indexes built by `ingest` can be looked up
        without a model too; they have no sections or pages to show."""
        index_dir = tmp_path / "data" / "indexes"
        index_dir.mkdir(parents=True)
        engine = IndexEngine(8, StorageConfig(data_dir=str(tmp_path / "data"),
                                              index_dir=str(index_dir)), sparse_only=True)
        engine.add_vectors(np.zeros((2, 8), dtype=np.float32), [
            {"id": "a", "content": "contextlib.suppress ignores the listed exceptions",
             "source_path": "docs/contextlib.md"},
            {"id": "b", "content": "itertools.chain joins iterables end to end",
             "source_path": "docs/itertools.md"}])
        engine.save("pydocs")
        engine.close()
        base = ["--config-dir", str(cfg_dir)]
        shown = _run(base + ["library", "search", "suppress exceptions", "--name", "pydocs"])
        assert shown.exit_code == 0, shown.output
        assert "[1] contextlib.md" in shown.output and "suppress" in shown.output
        found = _run(base + ["library", "search", "chain iterables", "--name", "pydocs", "--json"])
        payload = json.loads(found.output)
        assert payload["passages"][0]["source_path"] == "docs/itertools.md"
        # The other library commands still say what the index is.
        scored = _run(base + ["library", "embed", "--name", "pydocs"])
        assert scored.exit_code == 1 and "older format" in scored.output

    def test_unknown_library_and_bad_name_are_messages(self, tmp_path, cfg_dir):
        base = ["--config-dir", str(cfg_dir)]
        missing = _run(base + ["library", "search", "x", "--name", "nope"])
        assert missing.exit_code == 1 and "No library named 'nope'" in missing.output
        assert "Traceback" not in missing.output
        source = self._source(tmp_path)
        bad = _run(base + ["library", "add", str(source), "--name", "../evil"])
        assert bad.exit_code == 1 and "library name must be" in bad.output

    def test_gui_catalogue_lists_the_library_commands(self):
        from cli.commands import cli
        from gui.command_catalog import build_command_catalog
        names = {" ".join(spec.path) if hasattr(spec, "path") else str(spec)
                 for spec in build_command_catalog(cli)}
        assert any("library" in name and "search" in name for name in names)
