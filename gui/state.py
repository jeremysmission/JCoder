"""Small JSON store for what the GUI should remember between launches."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

_DISABLED = {"off", "0", "none", "false", "disabled"}


def state_path() -> Optional[Path]:
    """Where GUI state lives, or ``None`` when persistence is switched off.

    ``JCODER_GUI_STATE`` overrides the location; ``off`` disables it (the
    test suite does this so a developer's saved window never leaks into a
    test, and a test never rewrites it).
    """
    override = os.environ.get("JCODER_GUI_STATE", "").strip()
    if override.lower() in _DISABLED:
        return None
    if override:
        return Path(override).expanduser()
    return Path.home() / ".jcoder" / "gui_state.json"


def load_state() -> Dict[str, Any]:
    """Saved state, or ``{}`` when there is none or it cannot be read."""
    path = state_path()
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(state: Dict[str, Any]) -> bool:
    """Write state atomically.  Never raises: losing it is not worth a crash."""
    path = state_path()
    if path is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except (OSError, TypeError, ValueError):
        return False
