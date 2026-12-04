"""Tests for table-aware chunking in DocumentChunker."""

from ingestion.chunker import DocumentChunker


def _col_row(n_cols, row_id):
    """Generate a TSV row like 'col0_r1\\tcol1_r1\\tcol2_r1'."""
    return "\t".join(f"col{c}_r{row_id}" for c in range(n_cols))


def _make_table(n_cols, n_rows, header=True):
    """Build a TSV table string."""
    lines = []
    if header:
        lines.append("\t".join(f"header_{c}" for c in range(n_cols)))
    for r in range(n_rows):
        lines.append(_col_row(n_cols, r))
    return "\n".join(lines)


class TestTableDetection:
    def test_detects_tsv_table(self):
        table = _make_table(4, 10)
        blocks = list(DocumentChunker._detect_table_blocks(table))
        assert len(blocks) == 1

    def test_no_false_positive_on_prose(self):
        prose = "This is a normal paragraph.\nAnother line.\nAnd more text."
        blocks = list(DocumentChunker._detect_table_blocks(prose))
        assert blocks == []

    def test_csv_detected(self):
        rows = "\n".join(f"a,b,c,{i}" for i in range(5))
        blocks = list(DocumentChunker._detect_table_blocks(rows))
        assert len(blocks) == 1


class TestTableChunking:
    def test_rows_never_split(self):
        """No chunk should contain a partial row."""
        table = _make_table(5, 50)
        dc = DocumentChunker(chunk_size=300, overlap=50)
        chunks = dc.chunk_text(table, "data.tsv")
        assert len(chunks) > 1
        for ch in chunks:
            content = ch["content"]
            # Every line should be a complete row (or the [TABLE] tag)
            for line in content.split("\n"):
                stripped = line.strip()
                if not stripped or stripped.startswith("[TABLE]"):
                    continue
                # TSV rows have tabs; header has tabs
                assert "\t" in stripped, f"Partial row found: {stripped!r}"

    def test_header_in_every_chunk(self):
        """The header row must appear in every table chunk."""
        table = _make_table(4, 40)
        dc = DocumentChunker(chunk_size=300, overlap=50)
        chunks = dc.chunk_text(table, "data.tsv")
        assert len(chunks) > 1
        header_line = "\t".join(f"header_{c}" for c in range(4))
        for ch in chunks:
            assert header_line in ch["content"]

    def test_chunk_strategy_tag(self):
        table = _make_table(3, 10)
        dc = DocumentChunker(chunk_size=2000, overlap=200)
        chunks = dc.chunk_text(table, "data.csv")
        for ch in chunks:
            assert ch["chunk_strategy"] == "hybridrag_table"

    def test_prose_still_works(self):
        prose = "Hello world. " * 200
        dc = DocumentChunker(chunk_size=300, overlap=50)
        chunks = dc.chunk_text(prose, "doc.txt")
        assert len(chunks) > 1
        for ch in chunks:
            assert ch["chunk_strategy"] == "hybridrag_document"


class TestMixedContent:
    def test_prose_then_table(self):
        prose = "Some intro text.\n" * 10
        table = _make_table(4, 20)
        text = prose + "\n" + table + "\nSome conclusion.\n"
        dc = DocumentChunker(chunk_size=400, overlap=50)
        chunks = dc.chunk_text(text, "report.txt")
        strategies = {ch["chunk_strategy"] for ch in chunks}
        assert "hybridrag_document" in strategies
        assert "hybridrag_table" in strategies
