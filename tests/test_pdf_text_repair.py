"""
PDF fonts without a character map: recognising and repairing them.

The page dictionaries here are built by hand in the shape PyMuPDF returns,
with text encoded the way such fonts come out (glyph numbers, not
characters), so no PDF file and no font is needed.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.doc_structure import clean_text, heading_level_from_text
from ingestion.pdf_parser import PdfParser
from ingestion.pdf_text_repair import (
    _SORTED_NAMES, ShiftedTextRepair, _decode_sorted, _shift_latin,
)

PROSE = ("The radar transmits a short pulse and listens for the echo. The delay of the "
         "echo gives the range to the target, because the pulse travels at the speed of "
         "light. Figure 2.16 shows typical values near 10 GHz (after Barton). ")


def shifted(text: str) -> str:
    """Text as a standard-order font without a character map extracts."""
    return "".join(chr(ord(c) - 0x20) for c in text)


_SORTED_CODE = {}
for _position, _name in enumerate(_SORTED_NAMES, 1):
    if len(_name) == 1:
        _SORTED_CODE[_name] = _position
_SORTED_CODE.update({
    " ": _SORTED_NAMES.index("space") + 1, ".": _SORTED_NAMES.index("period") + 1,
    ",": _SORTED_NAMES.index("comma") + 1, "-": _SORTED_NAMES.index("hyphen") + 1,
})
for _digit, _name in enumerate("zero one two three four five six seven eight nine".split()):
    _SORTED_CODE[str(_digit)] = _SORTED_NAMES.index(_name) + 1


def name_sorted(text: str) -> str:
    """Text as a font in glyph-name order extracts."""
    return "".join(chr(_SORTED_CODE[c]) for c in text)


def page(*spans):
    """A PyMuPDF-style page dict with one line per (font, text) pair."""
    return {"blocks": [{"type": 0, "bbox": (72, 100 + 20 * i, 500, 115 + 20 * i),
                        "lines": [{"dir": (1.0, 0.0),
                                   "spans": [{"font": font, "text": text, "size": 10.0,
                                              "flags": 0}]}]}
                       for i, (font, text) in enumerate(spans)]}


class TestStandardOrder:
    def test_round_trip(self):
        assert _shift_latin(shifted(PROSE)) == PROSE

    def test_characters_after_tilde_follow_the_standard_list(self):
        # quotes, en dash, ellipsis, bullet, o-slash, as the glyph numbers arrive
        assert _shift_latin("\x68legal\x76".replace("legal", shifted("legal"))) == "“legal”"
        assert _shift_latin(shifted("pp. 10") + "\x6e" + shifted("16")) == "pp. 10–16"
        assert _shift_latin(shifted("0, 1, ") + "\x78") == "0, 1, …"
        assert _shift_latin("\x8c" + shifted(". Gr") + "\x92" + shifted("nlie")) == "Ø. Grønlie"

    def test_a_space_added_by_the_reader_stays_a_space(self):
        assert _shift_latin(shifted("Rule 3.") + " " + shifted("Design")) == "Rule 3. Design"

    def test_font_is_recognised_and_repaired(self):
        repair = ShiftedTextRepair()
        repair.learn(page(("Times-Roman", shifted(PROSE)), ("Arial", PROSE)))
        assert repair.apply(shifted("The radar equation"), "Times-Roman") == "The radar equation"
        assert repair.apply("The radar equation", "Arial") == "The radar equation"
        summary = repair.summary()
        assert summary["repaired_fonts"] == ["Times-Roman"] and summary["repaired_chars"] == 18

    def test_normal_fonts_are_never_touched(self):
        repair = ShiftedTextRepair()
        samples = [
            ("Body", PROSE * 10),
            ("Caps", "AN INTRODUCTION AND OVERVIEW OF RADAR SYSTEMS, 2ND EDITION. " * 30),
            ("Digits", "12.5 13.5 14.5 99 100 250 1,024 3.14159 2006-06-26 " * 30),
            ("Code", "for i in range(10):\n\tprint(i)  # tab-indented\n" * 40),
        ]
        repair.learn(page(*samples))
        for font, text in samples:
            assert repair.apply(text, font) == text
        assert repair.summary()["repaired_fonts"] == []
        assert repair.summary()["unreadable_fonts"] == []

    def test_figure_numbers_in_a_digits_only_font(self):
        repair = ShiftedTextRepair()
        repair.learn(page(("Helvetica", shifted("0 10 20 30 40 50 60 70 80 90 100 -10 -20 " * 6)),
                          ("Times-Roman", shifted(PROSE))))
        assert repair.apply(shifted("-20 dB"), "Helvetica") == "-20 dB"

    def test_symbol_font_becomes_greek(self):
        repair = ShiftedTextRepair()
        symbols = shifted("s = t l h q p ") * 6
        repair.learn(page(("Times-Roman", shifted(PROSE)), ("Symbol", symbols)))
        fixed = clean_text(repair.apply(shifted("s"), "Symbol") + " and "
                           + repair.apply(shifted("l"), "Symbol"))
        assert fixed == "σ and λ"

    def test_symbol_font_alone_is_left_as_it_is(self):
        repair = ShiftedTextRepair()
        repair.learn(page(("Symbol", "abc = def " * 20), ("Arial", PROSE)))
        assert repair.apply("a", "Symbol") == "a"

    def test_unrecoverable_font_is_dropped_not_indexed(self):
        import random
        rng = random.Random(7)
        noise = "".join(chr(rng.choice([1, 2, 3, 5, 9, 17, 30, 0x40, 0x5B, 0x5C, 0x5E, 0x3E]))
                        for _ in range(400))
        repair = ShiftedTextRepair()
        repair.learn(page(("Mystery", noise)))
        assert repair.apply(noise[:50], "Mystery") == ""
        assert repair.summary()["unreadable_fonts"] == ["Mystery"]
        assert repair.summary()["dropped_chars"] == 50


class TestNameSortedOrder:
    def test_decoding(self):
        assert _decode_sorted(name_sorted("7.1 INTRODUCTION")) == "7.1 INTRODUCTION"
        assert _decode_sorted(name_sorted("Automatic Detection, Tracking")) \
            == "Automatic Detection, Tracking"
        assert _decode_sorted(" ") == " "           # a gap between spans, not the letter N

    def test_font_is_recognised_whatever_the_case_mix(self):
        repair = ShiftedTextRepair()
        repair.learn(page(
            ("Univers-BoldOblique", name_sorted("2.4 CLUTTER CHARACTERISTICS AND DEFINITIONS " * 4)),
            ("Univers-Bold", name_sorted("Automatic Detection, Tracking, and Sensor Integration "
                                         "by William Shrader and George Bath. " * 3)),
            ("Arial", PROSE)))
        assert repair.apply(name_sorted("MTI FILTER DESIGN"), "Univers-BoldOblique") \
            == "MTI FILTER DESIGN"
        assert repair.apply(name_sorted("Carlo Kopp"), "Univers-Bold") == "Carlo Kopp"
        assert repair.apply("MTI FILTER DESIGN", "Arial") == "MTI FILTER DESIGN"

    def test_thin_early_evidence_does_not_settle_a_font_as_normal(self):
        repair = ShiftedTextRepair()
        # First sight: only digits and lower-case, which could be anything.
        repair.learn(page(("Univers-Bold", name_sorted("7.1 7.2 7.3 " * 8))))
        repair.learn(page(("Univers-Bold", name_sorted("RADAR CLUTTER MAPS AND ADAPTIVE MTI " * 4))))
        assert repair.apply(name_sorted("DEFINITIONS"), "Univers-Bold") == "DEFINITIONS"


class TestParserUsesTheRepair:
    def test_raw_blocks_come_out_readable(self):
        repair = ShiftedTextRepair()
        data = page(("Univers-BoldOblique", name_sorted("2.4 CLUTTER CHARACTERISTICS " * 3)),
                    ("Times-Roman", shifted(PROSE)))
        repair.learn(data)
        blocks = PdfParser._raw_blocks(data, 1, repair)
        assert blocks[0].text.startswith("2.4 CLUTTER CHARACTERISTICS")
        assert blocks[1].text.startswith("The radar transmits a short pulse")

    def test_without_repair_argument_nothing_changes(self):
        data = page(("Arial", PROSE))
        assert PdfParser._raw_blocks(data, 1)[0].text.startswith("The radar transmits")


class TestHeadingStrictness:
    def test_list_items_and_references_are_not_titles(self):
        ok = PdfParser._reads_like_title
        assert ok("3.2 Noise Figure")
        assert ok("1 Introduction")
        assert ok("2.9 MTI Filter Design for Weather Radars")
        assert not ok("1. Weather Doppler radars with rotating antennas that")
        assert not ok("6. P. Lacomme, J. Hardange, J. Marchais, and E. Normant, Air and Spaceborne")
        assert not ok("1. Firm correlation DF signal goes with radar track having largest Pj (i.e., Pmax)")
        assert not ok("4. The second loop is the range-")

    def test_single_letter_and_zero_numbers(self):
        assert heading_level_from_text("L Coherent transmission and reception of each pulse") == 0
        assert heading_level_from_text("0.93 Zdr") == 0
        assert heading_level_from_text("A.1 Derivation of the Range Equation") == 2
        assert heading_level_from_text("3.2 Noise Figure") == 2

    def test_bookmark_title_replaces_a_partial_page_heading(self, tmp_path):
        fitz = __import__("pytest").importorskip("pymupdf")
        doc = fitz.open()
        first = doc.new_page(width=595, height=842)
        first.insert_text((72, 90), "Chapter 2", fontsize=18)
        first.insert_textbox(fitz.Rect(72, 130, 523, 300), PROSE * 2, fontsize=10)
        second = doc.new_page(width=595, height=842)
        second.insert_textbox(fitz.Rect(72, 90, 523, 300), PROSE * 2, fontsize=10)
        doc.set_toc([[1, "Chapter 2 MTI Radar\rWilliam W. Shrader", 1]])
        path = str(tmp_path / "book.pdf")
        doc.save(path)
        doc.close()
        parsed = PdfParser().parse(path)
        heads = [(b.level, b.text) for b in parsed.blocks if b.kind == "heading"]
        assert heads == [(1, "Chapter 2 MTI Radar")]
