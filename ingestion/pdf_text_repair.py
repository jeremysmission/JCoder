"""
Repair of PDF text whose fonts carry no character map
-----------------------------------------------------
Non-programmer explanation:
A PDF draws letters by glyph number.  To copy or search the text, the file
also needs a table saying "glyph 52 is the letter T".  Some PDFs (several
publishers' e-book editions among them) ship fonts without that table.
A reader then sees the raw glyph numbers, and a page that looks perfect on
screen extracts as "4HE 2!$!2 %15!4)/." instead of "The radar equation".

For fonts in the standard glyph order the numbers are simply the usual
character codes moved down by 32, so the text can be recovered exactly.
This module recognises such fonts (lots of control characters, hardly any
lower-case letters), shifts them back, and checks that the result reads as
text.  Fonts whose numbers follow no known order cannot be recovered; their
text is noise and is dropped instead of being indexed.

Nothing here touches fonts that extract normally.
"""

from __future__ import annotations

from typing import Any, Dict, List

_MIN_EVIDENCE = 60          # characters seen before a font is judged
_FIRM_EVIDENCE = 1500       # characters after which "extracts normally" is final
_SAMPLE_CAP = 4000

_SHIFT = "shift"
_SORTED = "sorted"
_SYMBOL = "symbol"
_DROP = "drop"
_KEEP = "keep"

# Standard glyph order after "~": position (code as extracted) -> character.
_HIGH = {
    0x5F: "¡", 0x60: "¢", 0x61: "£", 0x62: "/", 0x63: "¥",
    0x64: "f", 0x65: "§", 0x66: "¤", 0x67: "'", 0x68: "“",
    0x69: "«", 0x6A: "<", 0x6B: ">", 0x6C: "fi", 0x6D: "fl", 0x6E: "–",
    0x6F: "†", 0x70: "‡", 0x71: "·", 0x72: "¶", 0x73: "•",
    0x74: ",", 0x75: "„", 0x76: "”", 0x77: "»", 0x78: "…",
    0x79: "‰", 0x7A: "¿",
    0x88: "—", 0x89: "Æ", 0x8B: "Ł", 0x8C: "Ø", 0x8D: "Œ",
    0x8E: "°",            # the masculine ordinal, set as a degree sign
    0x8F: "æ", 0x90: "ı", 0x91: "ł", 0x92: "ø", 0x93: "œ",
    0x94: "ß", 0x95: "¹",
    0x96: "−", 0x97: "µ",
    # Seen in practice beyond the standard order.
    0xA7: "µ", 0xBE: "×", 0xD3: "ü", 0xB6: "ñ", 0xDA: "©",
}
_ODD = set("`_^\\[]{|}~@#")

# Second layout met in practice: the standard Latin glyphs sorted by glyph
# name ("A", "AE", "Aacute", ... "Z", "Zcaron", "a", "aacute", ...), numbered
# from 1.  "N" lands on code 0x20, so a space in such text is not a space
# (the font's own space is further up the list).
_SORTED_NAMES = (
    "A AE Aacute Acircumflex Adieresis Agrave Aring Atilde B C Ccedilla D E Eacute "
    "Ecircumflex Edieresis Egrave Eth F G H I Iacute Icircumflex Idieresis Igrave J K L "
    "Lslash M N Ntilde O OE Oacute Ocircumflex Odieresis Ograve Oslash Otilde P Q R S "
    "Scaron T Thorn U Uacute Ucircumflex Udieresis Ugrave V W X Y Yacute Ydieresis Z "
    "Zcaron a aacute acircumflex acute adieresis ae agrave ampersand aring asciicircum "
    "asciitilde asterisk at atilde b backslash bar braceleft braceright bracketleft "
    "bracketright breve brokenbar bullet c caron ccedilla cedilla cent circumflex colon "
    "comma copyright currency d dagger daggerdbl degree dieresis divide dollar dotaccent "
    "dotlessi e eacute ecircumflex edieresis egrave eight ellipsis emdash endash equal eth "
    "exclam exclamdown f fi five fl florin four fraction g germandbls grave greater "
    "guillemotleft guillemotright guilsinglleft guilsinglright h hungarumlaut hyphen i "
    "iacute icircumflex idieresis igrave j k l less logicalnot lslash m macron minus mu "
    "multiply n nine ntilde numbersign o oacute ocircumflex odieresis oe ogonek ograve one "
    "onehalf onequarter onesuperior ordfeminine ordmasculine oslash otilde p paragraph "
    "parenleft parenright percent period periodcentered perthousand plus plusminus q "
    "question questiondown quotedbl quotedblbase quotedblleft quotedblright quoteleft "
    "quoteright quotesinglbase quotesingle r registered ring s scaron section semicolon "
    "seven six slash space sterling t thorn three threequarters threesuperior tilde "
    "trademark two twosuperior u uacute ucircumflex udieresis ugrave underscore v w x y "
    "yacute ydieresis yen z zcaron zero").split()
_NAMED = {
    "AE": "AE", "OE": "OE", "ae": "ae", "oe": "oe", "Eth": "D", "eth": "d", "Thorn": "Th",
    "thorn": "th", "germandbls": "ss", "fi": "fi", "fl": "fl", "dotlessi": "i",
    "ampersand": "&", "asterisk": "*", "at": "@", "backslash": "\\", "bar": "|",
    "bracketleft": "[", "bracketright": "]", "braceleft": "{", "braceright": "}",
    "bullet": "\u2022", "colon": ":", "comma": ",", "copyright": "\u00a9", "degree": "\u00b0",
    "divide": "\u00f7", "dollar": "$", "ellipsis": "\u2026", "emdash": "\u2014",
    "endash": "\u2013", "equal": "=", "exclam": "!", "fraction": "/", "greater": ">",
    "hyphen": "-", "less": "<", "minus": "\u2212", "mu": "\u00b5", "multiply": "\u00d7",
    "numbersign": "#", "paragraph": "\u00b6", "parenleft": "(", "parenright": ")",
    "percent": "%", "period": ".", "periodcentered": "\u00b7", "plus": "+",
    "plusminus": "\u00b1", "question": "?", "quotedbl": '"', "quotedblleft": "\u201c",
    "quotedblright": "\u201d", "quoteleft": "'", "quoteright": "'", "quotesingle": "'",
    "registered": "\u00ae", "section": "\u00a7", "semicolon": ";", "slash": "/",
    "space": " ", "sterling": "\u00a3", "trademark": "\u2122", "underscore": "_",
    "yen": "\u00a5", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "onehalf": "1/2", "onequarter": "1/4", "threequarters": "3/4",
}
_ACCENTS = ("acute", "grave", "circumflex", "dieresis", "tilde", "ring", "cedilla",
            "caron", "slash")


def _glyph_char(name: str) -> str:
    if len(name) == 1:
        return name
    if name in _NAMED:
        return _NAMED[name]
    if name[0].isalpha() and name[1:] in _ACCENTS:
        return name[0]                # accented letter: its base letter
    return ""                         # free-standing accents and the like


_SORTED_TABLE = {position: _glyph_char(name)
                 for position, name in enumerate(_SORTED_NAMES, 1)}
_SORTED_CAPITALS = len([n for n in _SORTED_NAMES if n[0].isupper()])
_SORTED_PLAIN = {position for position, name in enumerate(_SORTED_NAMES, 1)
                 if len(name) == 1 and name.isupper()}


def _decode_sorted(text: str) -> str:
    if text == " ":
        return text                   # a gap the PDF reader put between spans
    return "".join(_SORTED_TABLE.get(ord(c), " ") for c in text)
_NUMERIC = set("0123456789 .,-+()%/:=")


def _shift_latin(text: str) -> str:
    out: List[str] = []
    for char in text:
        code = ord(char)
        if code == 0x20:
            # A real space here was put in by the PDF reader between words;
            # the font's own space is glyph 0.
            out.append(" ")
        elif code <= 0x5E:
            out.append(chr(code + 0x20))
        else:
            out.append(_HIGH.get(code, " "))
    return "".join(out)


def _shift_symbol(text: str, base: int) -> str:
    """Symbol-font codes as private-use characters (clean_text names them)."""
    out: List[str] = []
    for char in text:
        code = ord(char)
        if code == 0x20 or (code == 0 and base == 0x20):
            out.append(" ")
        elif code <= 0x5E:
            out.append(chr(0xF000 + min(0xFF, code + base)))
        elif code + base + 0x22 <= 0xFF:
            # The Symbol encoding has a gap between "~" and the second block.
            out.append(chr(0xF000 + code + base + 0x22))
        else:
            out.append(" ")
    return "".join(out)


def _is_symbol_font(name: str) -> bool:
    return "symbol" in name.lower()


class ShiftedTextRepair:
    """Per-document memory of which fonts need repair."""

    def __init__(self) -> None:
        self._samples: Dict[str, List[str]] = {}
        self._sizes: Dict[str, int] = {}
        self._verdict: Dict[str, str] = {}
        self._symbol_base: Dict[str, int] = {}
        self.repaired_chars = 0
        self.dropped_chars = 0

    # -- learning ----------------------------------------------------------

    def learn(self, page_dict: Dict[str, Any]) -> None:
        """Add one page's spans to the evidence, then judge what can be judged."""
        for block in page_dict.get("blocks", []):
            for line in block.get("lines", []) or []:
                for span in line.get("spans", []):
                    font = str(span.get("font", ""))
                    if font in self._verdict:
                        continue
                    text = span.get("text", "")
                    size = self._sizes.get(font, 0)
                    if text and size < _SAMPLE_CAP:
                        self._samples.setdefault(font, []).append(text)
                        self._sizes[font] = size + len(text)
        self._settle()

    def _settle(self) -> None:
        pending_symbols = []
        for font, size in self._sizes.items():
            if font in self._verdict or size < _MIN_EVIDENCE:
                continue
            if _is_symbol_font(font):
                pending_symbols.append(font)
                continue
            verdict = self._judge_latin("".join(self._samples[font]))
            if verdict == _KEEP and size < _FIRM_EVIDENCE:
                continue              # looks normal so far; keep watching
            self._verdict[font] = verdict
            self._samples.pop(font, None)
        any_shifted = _SHIFT in self._verdict.values()
        for font in pending_symbols:
            sample = "".join(self._samples.pop(font))
            lower = sum("a" <= c <= "z" for c in sample) / len(sample)
            if any_shifted and lower <= 0.15:
                self._verdict[font] = _SYMBOL
                self._symbol_base[font] = 0x20 if "\x00" in sample else 0x21
            else:
                self._verdict[font] = _KEEP

    @staticmethod
    def _judge_latin(sample: str) -> str:
        total = len(sample)
        control = sum(ord(c) < 0x20 for c in sample)
        lower = sum("a" <= c <= "z" for c in sample)
        # The name-sorted order: of its 61 capital positions only 26 are
        # plain letters, and real text uses those.  Capitals A-M sit on
        # control codes, which text from a mapped font never contains.
        capitals = [ord(c) for c in sample if ord(c) <= _SORTED_CAPITALS and ord(c) != 0x20]
        if control >= 10 and len(capitals) >= 20:
            plain = sum(code in _SORTED_PLAIN for code in capitals)
            if plain / len(capitals) >= 0.93:
                return _SORTED
        shifted = control / total >= 0.08 and lower / total <= 0.10
        if shifted:
            fixed = _shift_latin(sample)
            solid = [c for c in fixed if not c.isspace()]
            if not solid:
                return _DROP
            letters = sum(c.isalpha() for c in solid)
            if letters / len(solid) < 0.3:
                # Figure and table numbers: accept when it is all number-like.
                if sum(c in _NUMERIC for c in fixed) / len(fixed) >= 0.9:
                    return _SHIFT
            elif sum(c in _ODD for c in solid) / len(solid) < 0.03:
                return _SHIFT
        return _DROP if shifted else _KEEP

    # -- use ---------------------------------------------------------------

    def apply(self, text: str, font: str) -> str:
        """The span's text, repaired or dropped when its font needs it."""
        verdict = self._verdict.get(font, _KEEP)
        if verdict == _KEEP or not text:
            return text
        if verdict == _DROP:
            self.dropped_chars += len(text)
            return ""
        self.repaired_chars += len(text)
        if verdict == _SYMBOL:
            return _shift_symbol(text, self._symbol_base.get(font, 0x20))
        if verdict == _SORTED:
            return _decode_sorted(text)
        return _shift_latin(text)

    def summary(self) -> Dict[str, Any]:
        return {
            "repaired_fonts": sorted(f for f, v in self._verdict.items()
                                     if v in (_SHIFT, _SYMBOL, _SORTED)),
            "unreadable_fonts": sorted(f for f, v in self._verdict.items() if v == _DROP),
            "repaired_chars": self.repaired_chars,
            "dropped_chars": self.dropped_chars,
        }
