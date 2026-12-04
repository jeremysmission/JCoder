"""Build a breadth-and-depth bank of stdin/stdout tasks from the downloaded
Codeforces practice set (data/raw_downloads/codeforces_practice).

Kept: complete official tests, plain stdio, not interactive, no special
checker (one correct output), rating known. Stratified over rating bands
and spread over tags. Tests are capped in number and size.

usage: python -I build_cf_bank.py SRC_DIR OUT.json [per_band]
"""
import collections
import glob
import json
import random
import sys

import pyarrow.parquet as pq

src, out = sys.argv[1], sys.argv[2]
per_band = int(sys.argv[3]) if len(sys.argv) > 3 else 30
cols = ["id", "rating", "tags", "title", "description", "input_format", "output_format",
        "note", "examples", "official_tests", "official_tests_complete", "input_mode",
        "executable", "interaction_format", "generated_checker", "time_limit", "memory_limit"]
rows = []
for f in sorted(glob.glob(f"{src}/*.parquet")):
    rows += pq.read_table(f, columns=cols).to_pylist()


def usable(r):
    return (r["official_tests_complete"] and r["executable"] and not r["interaction_format"]
            and r["input_mode"] == "stdio" and r["rating"] and r["official_tests"]
            and not r["generated_checker"] and "*special" not in (r["tags"] or [])
            and r["description"])


pool = [r for r in rows if usable(r)]
print("usable without checker:", len(pool))
rng = random.Random(20261203)
bands = collections.defaultdict(list)
for r in pool:
    if 800 <= r["rating"] <= 2400:
        bands[(r["rating"] // 200) * 200].append(r)

chosen = []
for band in sorted(bands):
    items = bands[band]
    rng.shuffle(items)
    # Round-robin over the first tag so each band covers many topics.
    by_tag = collections.defaultdict(list)
    for r in items:
        by_tag[(r["tags"] or ["untagged"])[0]].append(r)
    picked = []
    while len(picked) < per_band and any(by_tag.values()):
        for tag in sorted(by_tag, key=lambda t: -len(by_tag[t])):
            if by_tag[tag] and len(picked) < per_band:
                picked.append(by_tag[tag].pop())
    chosen += picked


def small_tests(tests, limit=12, max_chars=20000):
    ordered = sorted(tests, key=lambda t: len(t["input"]) + len(t["output"]))
    kept = [t for t in ordered if len(t["input"]) + len(t["output"]) <= max_chars][:limit]
    return [{"input": t["input"].replace("\r\n", "\n"),
             "output": t["output"].replace("\r\n", "\n")} for t in kept]


bank = []
for r in chosen:
    tests = small_tests(r["official_tests"])
    if len(tests) < 3:
        continue
    parts = [r["description"]]
    if r["input_format"]:
        parts.append("Input\n" + r["input_format"])
    if r["output_format"]:
        parts.append("Output\n" + r["output_format"])
    for i, ex in enumerate(r["examples"] or [], 1):
        parts.append(f"Example {i}\nInput:\n{ex['input'].strip()}\nOutput:\n{ex['output'].strip()}")
    if r["note"]:
        parts.append("Note\n" + r["note"])
    bank.append({
        "id": f"cf_{r['id']}", "title": r["title"], "category": "/".join(r["tags"][:3]),
        "rating": r["rating"], "tags": r["tags"],
        "description": "\n\n".join(parts),
        "io_tests": tests, "time_limit": float(r["time_limit"] or 2.0),
    })
json.dump(bank, open(out, "w", encoding="utf-8"), indent=0)
print("bank:", len(bank), sorted(collections.Counter(b["rating"] for b in bank).items()))
print("tags:", collections.Counter(t for b in bank for t in b["tags"]).most_common(20))
