"""Stable exact-task identities shared by training, storage and holdout gates."""
from dataclasses import asdict
import hashlib
import json


def task_fingerprint(task) -> str:
    fields = asdict(task)
    fields.pop("task_id", None)  # renaming a training item does not make it held out
    for key in ("title", "description", "category", "expected_function"):
        fields[key] = " ".join(str(fields.get(key, "")).split())
    fields["test_code"] = fields["test_code"].replace("\r\n", "\n").strip()
    fields["scopes"] = sorted(set(fields.get("scopes") or []))
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def origin_keys(evidence) -> set[str]:
    """Keep available identity types; never fabricate missing historical data."""
    keys = set()
    for ev in evidence:
        if not isinstance(ev, dict):
            continue
        fingerprint = ev.get("task_fingerprint")
        if isinstance(fingerprint, str) and fingerprint:
            keys.add("task:" + fingerprint)
        task_id = ev.get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            keys.add("id:" + task_id.strip())
        prompt = " ".join(str(ev.get("task", "")).split())
        if prompt:
            keys.add("prompt:" + hashlib.sha256(prompt.encode()).hexdigest())
    return keys
