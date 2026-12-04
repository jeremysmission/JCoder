# Verified learning and source corrections

The agent finishing its tool loop is activity. It is not evidence that its answer
is correct. By default, ordinary agent runs record an unknown outcome and do not
reinforce correctness. Reflection scores and retrieval ranks are not correctness
labels either. Existing unverified records retain their historical data.

Automatic memory persists its typed host evidence through saving, reload, search,
recent views and tool captions. Manual/model notes remain labeled unverified
reference. Production verified-only digests exclude unknown memories. Exact text
with compatible evidence/scope can be deduplicated; cosine similarity alone cannot
merge a changed number or negation. This may retain more paraphrases.

Python integrations can provide a host `outcome_verifier` returning
`core.outcome_verification.OutcomeEvidence`. A determinate reward requires a named
verifier and an explicit independence attestation. This is a caller trust decision,
not proof that the check is adequate or secure.

## Optional command-line check

`jcoder agent run "write answer 42" --working-dir ./project --verification-plan ./checks/plan.json`

Load the plan before running. Use a trusted check written or independently reviewed
for that exact task. Keep check files outside the agent's editable project. Example:

```json
{
  "version": 1,
  "task": "write answer 42",
  "verifier_id": "answer-file-v1",
  "command": ["{python}", "-I", "{plan_dir}/check_answer.py", "{workspace}"],
  "timeout_seconds": 60,
  "protected_files": [
    {"path": "check_answer.py", "sha256": "REPLACE_WITH_FULL_64_HEX_SHA256"}
  ]
}
```

The placeholder hash intentionally fails validation. Obtain the actual digest with
`Get-FileHash ./checks/check_answer.py -Algorithm SHA256` in PowerShell or a trusted file hash tool.
Protected paths are relative to the plan directory; absolute paths also work.
Entire argv tokens `{python}` and `{workspace}` expand, and `{plan_dir}` within a
token expands to the plan's directory. No shell is used. The example can move
with its check file; the agent's workspace is supplied separately.

Check exit status is the contract: 0 means its assertions passed, 1 means a tested
expectation failed, any other status means unknown. Missing/tampered files, launch
errors and timeouts are unknown. A check must distinguish assertion failures from
its own setup errors. Printed `PASS` has no effect. Plan and protected-file hashes
are checked before and after execution; include all relevant checker dependencies.
These checks do not isolate hostile Python code or prevent an agent from changing
and restoring a file between observations. Use trusted checks and OS isolation
when required. A passing check establishes only its stated, task-specific scope.

The CLI reports loop completion separately from outcome verification. A failed
host check produces process status 1. With an explicit plan, unknown produces
status 2; verified pass plus loop completion produces 0. Without a plan, status 0
only means loop completion. Unknown is not a positive training label. This
feature does not fine-tune model weights.

## Source-quality overlay

`tools/reference_lookup.py` loads `data/knowledge_base/SOURCE_QUALITY_CATALOG.json`
when present. Override it with `--quality-catalog` or
`JCODER_SOURCE_QUALITY_CATALOG`. The core `search_references` API accepts the same
optional catalog path; it does not silently apply a machine-specific default.

Catalog version 1 matches full content SHA256 hashes. It excludes audited invalid
or nontechnical items from this technical lookup and presents corrected titles
without rewriting the index. A duplicate alias does not exclude its retained
canonical content. Unlisted sources are explicitly unreviewed. An invalid supplied
catalog fails visibly instead of returning unfiltered results. Retrieval remains
bounded and may miss eligible material beyond its candidate pool.

Removing the optional local catalog restores the prior retrieval behavior; raw
files and index rows are preserved. Catalog decisions do not establish factual
correctness or commercial reuse rights. The current local catalog covers a small
audited subset, not all 287 reference documents. Other search interfaces need to
opt into the overlay themselves.
