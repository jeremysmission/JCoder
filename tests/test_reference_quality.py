"""Source corrections must filter content, not accidentally erase good aliases."""
import hashlib
import json

import pytest

from core.doc_index import DocIndexWriter
from core.reference_quality import SourceQualityCatalog
from core.reference_search import search_references


def catalog(tmp_path, rows):
    path = tmp_path / "quality.json"
    path.write_text(json.dumps({"catalog_version": 1, "as_of": "2026-12-04", "items": rows}))
    return path


def row(digest, include=True, **kw):
    return {"sha256": digest, "recommended_index_include": include,
            "actual_title": "Correct chapter title", "disposition": "technical_reference", **kw}


def database(tmp_path):
    path = tmp_path / "library.fts5.db"
    writer = DocIndexWriter(str(path))
    for ident, digest, title in [("bad", "a" * 64, "Mislabeled tutorial"),
                                 ("good", "b" * 64, "Wrong whole-book title"),
                                 ("other", "c" * 64, "Unreviewed source")]:
        writer.add_document({"doc_id": ident, "file_hash": digest, "title": title},
                            [{"id": ident, "content": "Radar signal processing tutorial explanation", "page_start": 3}])
    writer.close()
    return path


def test_filter_by_content_hash_and_correct_metadata_without_mutating_index(tmp_path):
    db = database(tmp_path)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    policy = catalog(tmp_path, [row("a" * 64, False, disposition="governance_listing_not_technical_tutorial"),
                                row("b" * 64),
                                row("b" * 64, False, disposition="duplicate_alias_retained")])
    found = search_references(db, "Radar", limit=3, quality_catalog=policy)
    assert {h["document_id"] for h in found["hits"]} == {"good", "other"}
    good = next(h for h in found["hits"] if h["document_id"] == "good")
    assert good["title"] == "Correct chapter title"
    assert good["indexed_title"] == "Wrong whole-book title"
    assert good["page_start"] == 3
    assert next(h for h in found["hits"] if h["document_id"] == "other")["source_quality"]["status"] == "not_catalogued"
    assert found["quality_filter"]["excluded_candidate_passages"] == 1
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert len(search_references(db, "Radar", limit=3)["hits"]) == 3


@pytest.mark.parametrize("rows", [
    [row("a" * 24)],
    [row("a" * 64, "false")],
    [row("a" * 64), row("a" * 64, False, disposition="invalid_pdf")],
    [row("a" * 64), row("a" * 64, actual_title="Conflicting chapter")],
    [row("a" * 64, False, disposition="duplicate_alias_retained")],
])
def test_malformed_or_conflicting_policy_is_not_silently_ignored(tmp_path, rows):
    with pytest.raises(ValueError):
        SourceQualityCatalog(catalog(tmp_path, rows))


def test_explicit_missing_catalog_fails_instead_of_unfiltered_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        search_references(database(tmp_path), "Radar", quality_catalog=tmp_path / "missing.json")


def test_all_excluded_can_return_empty_honestly(tmp_path):
    policy = catalog(tmp_path, [row(ch * 64, False) for ch in "abc"])
    found = search_references(database(tmp_path), "Radar", quality_catalog=policy)
    assert found["hits"] == []
    assert found["quality_filter"]["excluded_candidate_passages"] == 3


def test_hashes_are_case_insensitive(tmp_path):
    assert SourceQualityCatalog(catalog(tmp_path, [row("A" * 64)])).lookup("a" * 64)["include"]
