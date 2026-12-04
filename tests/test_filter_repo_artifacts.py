"""Maintenance checks for local git-filter-repo metadata artifacts.

These tests validate the structure and internal consistency of the
`.git/filter-repo/` files produced by git-filter-repo in this working clone.
They are intentionally local-artifact checks, not application behavior tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FILTER_REPO_DIR = PROJECT_ROOT / ".git" / "filter-repo"
HEX40 = "0123456789abcdef"


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _is_hex40(value: str) -> bool:
    return len(value) == 40 and all(ch in HEX40 for ch in value)


def _parse_commit_map(path: Path) -> dict[str, str]:
    lines = _read_lines(path)
    assert lines, "commit-map is empty"
    assert lines[0].split() == ["old", "new"]
    mapping: dict[str, str] = {}
    for line in lines[1:]:
        old, new = line.split()
        assert _is_hex40(old), f"invalid old commit id: {old!r}"
        assert _is_hex40(new), f"invalid new commit id: {new!r}"
        mapping[old] = new
    return mapping


def _parse_ref_map(path: Path) -> list[tuple[str, str, str]]:
    lines = _read_lines(path)
    assert lines, "ref-map is empty"
    assert lines[0].split() == ["old", "new", "ref"]
    rows: list[tuple[str, str, str]] = []
    for line in lines[1:]:
        old, new, ref = line.split(maxsplit=2)
        assert _is_hex40(old), f"invalid old ref oid: {old!r}"
        assert _is_hex40(new), f"invalid new ref oid: {new!r}"
        assert ref.startswith("refs/"), f"invalid ref name: {ref!r}"
        rows.append((old, new, ref))
    return rows


def _parse_first_changed_commits(path: Path) -> set[tuple[str, str]]:
    rows: set[tuple[str, str]] = set()
    for line in _read_lines(path):
        old, new = line.split()
        assert _is_hex40(old), f"invalid first-changed old oid: {old!r}"
        assert _is_hex40(new), f"invalid first-changed new oid: {new!r}"
        rows.add((old, new))
    return rows


pytestmark = pytest.mark.skipif(
    not FILTER_REPO_DIR.exists(),
    reason=".git/filter-repo artifacts are not present in this clone",
)


def test_filter_repo_artifact_set_exists():
    names = {path.name for path in FILTER_REPO_DIR.iterdir() if path.is_file()}
    assert {
        "already_ran",
        "changed-refs",
        "commit-map",
        "first-changed-commits",
        "ref-map",
        "suboptimal-issues",
    }.issubset(names)


def test_commit_map_and_ref_map_have_valid_shape():
    commit_map = _parse_commit_map(FILTER_REPO_DIR / "commit-map")
    ref_map = _parse_ref_map(FILTER_REPO_DIR / "ref-map")

    assert commit_map, "commit-map should contain at least one rewrite row"
    assert ref_map, "ref-map should contain at least one ref row"
    for old, new, _ref in ref_map:
        assert old != new, "ref-map should record rewritten refs"


def test_changed_refs_and_first_changed_commits_are_consistent():
    changed_refs = {
        line.strip()
        for line in _read_lines(FILTER_REPO_DIR / "changed-refs")
        if line.strip()
    }
    ref_map = _parse_ref_map(FILTER_REPO_DIR / "ref-map")
    commit_map = _parse_commit_map(FILTER_REPO_DIR / "commit-map")
    first_changed = _parse_first_changed_commits(
        FILTER_REPO_DIR / "first-changed-commits"
    )

    assert changed_refs, "changed-refs should not be empty"
    assert changed_refs == {ref for _old, _new, ref in ref_map}
    for old, new in first_changed:
        assert commit_map.get(old) == new


def test_status_files_capture_successful_filter_repo_run():
    already_ran = (FILTER_REPO_DIR / "already_ran").read_text(encoding="utf-8")
    suboptimal = (FILTER_REPO_DIR / "suboptimal-issues").read_text(encoding="utf-8")
    normalized = " ".join(already_ran.split())

    assert "allow you to filter again without --force" in already_ran
    assert "metadata files should be updated instead of rewritten" in normalized
    assert suboptimal.strip() == "No filtering problems encountered."
