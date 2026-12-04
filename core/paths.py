"""
Where JCoder keeps its own files.

Indexes, sessions, logs and the self-learning databases are configured with
relative paths ("data/indexes", "_telemetry/agent_events.db").  Those used to
be resolved against the *current directory*, so running ``jcoder`` from any
folder other than the checkout silently started a second, empty set of
databases there and could not find the indexes.

Relative data paths are now resolved against one root: ``$JCODER_HOME`` when
set, otherwise the checkout.  Paths under ``data/`` additionally follow
``$JCODER_DATA`` (the documented way to keep the large indexes on another
drive), and ``${VAR}`` / ``${VAR:-fallback}`` placeholders are expanded, both
via :mod:`core.path_config`.  The agent's ``working_dir`` is deliberately not
resolved this way -- that is the user's project and stays relative to where
the command was run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

from core.path_config import expand_path_config, get_data_root

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """Directory that relative data paths are resolved against."""
    home = os.environ.get("JCODER_HOME", "").strip()
    return Path(home).expanduser() if home else REPO_ROOT


def resolve_data_path(path: Union[str, os.PathLike]) -> str:
    """Absolute form of a configured data path (absolute input is kept)."""
    if not path:
        return str(path)
    raw = str(path)
    root = data_root()
    data_dir = get_data_root(root / "data")
    expanded = expand_path_config(raw, default_data_root=data_dir)
    p = Path(expanded)
    # A rooted path (POSIX "/srv/x", a UNC share, a drive path) is already
    # anchored and is passed through as written; only a truly relative path
    # gets the data root.
    if p.is_absolute() or p.anchor:
        return raw if expanded == raw else str(p)
    if p.parts and p.parts[0] == "data":
        return str(data_dir.joinpath(*p.parts[1:]))
    return str(root / p)
