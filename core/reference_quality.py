"""Read-only, content-addressed source corrections for technical retrieval.

A catalog records an audit, not mathematical truth or reuse permission.
Unlisted sources remain unreviewed. No library rows or source files change.
"""
from __future__ import annotations

import json
from pathlib import Path
import re


class SourceQualityCatalog:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if self.path.stat().st_size > 5_000_000:
            raise ValueError("Source quality catalog exceeds 5 MB")
        data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("catalog_version") != 1 or not isinstance(data.get("items"), list):
            raise ValueError("Expected source quality catalog version 1 with items")
        self.as_of = data.get("as_of")
        self.records: dict[str, dict] = {}
        grouped: dict[str, list[dict]] = {}
        for row in data["items"]:
            if not isinstance(row, dict):
                raise ValueError("Invalid source quality catalog item")
            digest = row.get("sha256", "")
            include = row.get("recommended_index_include")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError("Source quality entries require full SHA256 hashes")
            if type(include) is not bool:
                raise ValueError("Source quality entries require a boolean include decision")
            grouped.setdefault(digest.lower(), []).append(row)
        for digest, rows in grouped.items():
            included = [r for r in rows if r["recommended_index_include"]]
            excluded = [r for r in rows if not r["recommended_index_include"]]
            if not included and any(r.get("disposition") == "duplicate_alias_retained" for r in excluded):
                raise ValueError("Duplicate alias requires a retained canonical entry for its SHA256")
            # Excluded duplicate aliases have the SAME good content as the
            # retained canonical copy. Never suppress that hash altogether.
            if included and any(r.get("disposition") != "duplicate_alias_retained" for r in excluded):
                raise ValueError("Conflicting content inclusion decisions for one SHA256")
            if included and len({r.get("actual_title") for r in included}) > 1:
                raise ValueError("Conflicting corrected titles for one SHA256")
            record = included[0] if included else rows[0]
            self.records[digest] = {
                "include": bool(included),
                "actual_title": record.get("actual_title"),
                "disposition": record.get("disposition"),
                "canonical_online_url": record.get("canonical_online_url"),
                "reason": record.get("reason"),
            }

    def lookup(self, digest: str) -> dict | None:
        return self.records.get(str(digest).lower())
