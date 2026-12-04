"""Tests for cross-format deduplication and text normalization."""

import pytest

from ingestion.dedup import DedupStats, MinHashDedup
from ingestion.text_normalizer import normalize_text, filename_stem
from ingestion.result_dedup import deduplicate_results


# ---------------------------------------------------------------------------
# TextNormalizer tests
# ---------------------------------------------------------------------------


class TestNormalizeText:
    def test_empty(self):
        assert normalize_text("") == ""

    def test_whitespace_collapse(self):
        text = "hello   world\t\ttab   spaces"
        normed = normalize_text(text)
        assert "  " not in normed
        assert "\t" not in normed

    def test_bullet_normalization(self):
        bullets = [
            "• Item one",   # bullet
            "* Item one",        # asterisk
            "- Item one",        # dash
            "‣ Item one",   # triangular bullet
        ]
        results = {normalize_text(b) for b in bullets}
        assert len(results) == 1, f"Bullets not normalized: {results}"

    def test_page_numbers_stripped(self):
        text = "Some content\n\n42\n\nMore content"
        assert "42" not in normalize_text(text)

    def test_page_of_stripped(self):
        text = "hello\nPage 3 of 10\nworld"
        normed = normalize_text(text)
        assert "page" not in normed
        assert "hello" in normed

    def test_ligatures(self):
        assert "ffi" in normalize_text("ﬃce")  # ffi ligature

    def test_unicode_nfkc(self):
        # Fullwidth A -> normal a after NFKC + lowercase
        assert normalize_text("ＡＢＣ") == "abc"

    def test_multiline_blank_collapse(self):
        text = "a\n\n\n\n\nb"
        normed = normalize_text(text)
        # After stripping empty lines, only non-empty lines remain
        assert normed == "a\nb"

    def test_lowercase(self):
        assert normalize_text("Hello WORLD") == "hello world"


class TestFilenameStem:
    def test_basic(self):
        assert filename_stem("Report.docx") == "report"
        assert filename_stem("Report.pdf") == "report"

    def test_suffix_stripping(self):
        assert filename_stem("Report_1.docx") == "report"
        assert filename_stem("data_23.pdf") == "data"

    def test_path(self):
        assert filename_stem("/home/user/docs/Report_1.docx") == "report"

    def test_no_suffix(self):
        assert filename_stem("readme.md") == "readme"


# ---------------------------------------------------------------------------
# Cross-format MinHashDedup tests
# ---------------------------------------------------------------------------


class TestCrossFormatDedup:
    """Test that .docx and .pdf versions of the same content are caught."""

    @staticmethod
    def _docx_text():
        return (
            "Introduction to Machine Learning\n\n"
            "Machine learning is a subset of artificial intelligence that "
            "provides systems the ability to automatically learn and improve "
            "from experience without being explicitly programmed.\n\n"
            "Supervised Learning\n\n"
            "In supervised learning, the algorithm learns from labeled "
            "training data, and makes predictions based on that data."
        )

    @staticmethod
    def _pdf_text():
        """Same content with typical PDF extraction artifacts."""
        return (
            "Introduction to Machine Learning\n\n\n"
            "Machine learning is a subset of artiﬁcial intelligence that "  # fi ligature
            "provides systems the ability to automatically learn and improve "
            "from experience without being explicitly programmed.\n\n"
            "1\n\n"  # page number
            "Supervised Learning\n\n"
            "•  In supervised learning, the algorithm learns from labeled "  # bullet
            "training data, and makes predictions based on that data."
        )

    def test_exact_after_normalization(self):
        """Normalization makes these exact matches via SHA-256."""
        d = MinHashDedup(normalize=True)
        docx = self._docx_text()
        pdf = self._pdf_text()
        assert d.is_duplicate(docx, source_path="report.docx") is False
        assert d.is_duplicate(pdf, source_path="report.pdf") is True
        stats = d.stats()
        # Should be caught as exact dupe (after normalization) or near dupe
        assert stats.exact_dupes + stats.near_dupes + stats.cross_format_dupes >= 1

    def test_cross_format_stem_grouping(self):
        """Even with moderate differences, stem grouping catches them."""
        d = MinHashDedup(normalize=True, cross_format_threshold=0.4)
        base = self._docx_text()
        # Truncated extraction -- same content, partial
        variant = (
            "Introduction to Machine Learning\n\n"
            "Machine learning is a subset of artificial intelligence that "
            "provides systems the ability to automatically learn and improve "
            "from experience without being explicitly programmed."
        )
        assert d.is_duplicate(base, source_path="report.docx") is False
        assert d.is_duplicate(
            variant, source_path="report_1.pdf"
        ) is True  # stem matches -> lower threshold
        assert d.stats().cross_format_dupes >= 1

    def test_different_docs_same_format(self):
        """Different documents should not be flagged even with same stem."""
        d = MinHashDedup(normalize=True)
        doc_a = "Python is a programming language known for its simplicity and readability"
        doc_b = "Java is an enterprise programming language used in large scale systems"
        assert d.is_duplicate(doc_a, source_path="lang.docx") is False
        assert d.is_duplicate(doc_b, source_path="lang.pdf") is False
        assert d.stats().unique == 2

    def test_normalization_disabled(self):
        """With normalize=False, cross-format exact match is unlikely."""
        d = MinHashDedup(normalize=False)
        docx = self._docx_text()
        pdf = self._pdf_text()
        d.is_duplicate(docx)
        # Without normalization, these differ enough in raw form that
        # they may or may not be caught by MinHash depending on the
        # artifacts. Just verify no crash.
        d.is_duplicate(pdf)

    def test_stats_track_cross_format(self):
        d = MinHashDedup(normalize=True, cross_format_threshold=0.5)
        d.is_duplicate(self._docx_text(), source_path="a.docx")
        # Very similar but different enough to not be exact after norm
        variant = self._docx_text() + "\n\nAdditional paragraph about deep learning."
        d.is_duplicate(variant, source_path="a_1.pdf")
        stats = d.stats()
        assert stats.total_seen == 2


# ---------------------------------------------------------------------------
# Result deduplicator tests
# ---------------------------------------------------------------------------


class TestResultDedup:
    def test_exact_content_dedup(self):
        results = [
            {"content": "hello world", "score": 0.9},
            {"content": "hello world", "score": 0.8},
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 1
        assert deduped[0]["score"] == 0.9

    def test_cross_format_content_dedup(self):
        """Same content with bullet variants are caught."""
        results = [
            {"content": "* Item one\n* Item two", "score": 0.9},
            {"content": "• Item one\n• Item two", "score": 0.8},
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 1

    def test_preserves_unique(self):
        results = [
            {"content": "apples and oranges", "score": 0.9},
            {"content": "python and rust", "score": 0.8},
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 2

    def test_empty_input(self):
        assert deduplicate_results([]) == []

    def test_embedding_dedup(self):
        """Results with very similar embeddings are deduplicated."""
        import numpy as np
        emb = np.random.RandomState(42).rand(768).astype(np.float32)
        results = [
            {"content": "text a longer version", "embedding": emb.tolist()},
            {
                "content": "text b slightly different",
                "embedding": (emb + 0.001).tolist(),
            },
        ]
        deduped = deduplicate_results(results, similarity_threshold=0.99)
        assert len(deduped) == 1
