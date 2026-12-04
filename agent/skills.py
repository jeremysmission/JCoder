"""Skills: written instructions the agent loads when a task calls for them.

A skill is a folder holding a ``SKILL.md`` file: a short YAML header (name,
description) and a body of instructions, optionally with ``scripts/`` and
``references/`` beside it.  This is the same layout Strata and other agent
tools use, so the skills added in the Strata app work here unchanged.

Only the name and description of each skill go into the system prompt.  The
agent calls ``use_skill`` to read a skill's instructions when the task
matches, and ``read_skill_file`` for the files that skill refers to.  That
keeps dozens of skills available at a cost of one line each.

Skills are instructions, and the agent follows them.  They are read only
from folders named in config/agent.yaml (resolved against the JCoder
install, never against the project the agent is working on) and from the
Strata app's own skill folder.  Nothing is written to either.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

log = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
SOURCE_JCODER = "jcoder"
SOURCE_STRATA = "strata"

MAX_SKILL_FILE_BYTES = 512_000      # a SKILL.md larger than this is skipped
DEFAULT_MAX_BODY_CHARS = 24_000     # what use_skill returns at most
DEFAULT_MAX_LISTED = 60
MAX_LISTED_FILES = 60
_DESCRIPTION_CHARS = 220
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_FRONT_MATTER_RE = re.compile(r"\A﻿?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_TEXT_SUFFIXES = {
    ".md", ".txt", ".py", ".json", ".yaml", ".yml", ".toml", ".csv", ".tsv",
    ".sh", ".ps1", ".bat", ".cmd", ".js", ".ts", ".html", ".css", ".xml",
    ".ini", ".cfg", ".sql", ".tex", ".bib", ".rst", "",
}


@dataclass(frozen=True)
class Skill:
    """One skill folder."""

    id: str                 # folder name; what the agent passes to use_skill
    name: str
    description: str
    root: Path              # the skill's folder
    source: str = SOURCE_JCODER

    @property
    def path(self) -> Path:
        return self.root / SKILL_FILE

    def body(self, max_chars: int = DEFAULT_MAX_BODY_CHARS) -> str:
        """The instructions, without the YAML header."""
        text = _read_text(self.path)
        match = _FRONT_MATTER_RE.match(text)
        if match:
            text = text[match.end():]
        text = text.strip()
        if max_chars and len(text) > max_chars:
            text = (text[:max_chars].rstrip()
                    + f"\n\n[The skill continues: {len(text) - max_chars} more "
                      f"characters. Read the rest with read_skill_file("
                      f"skill_id={self.id!r}, path={SKILL_FILE!r}, offset={max_chars}).]")
        return text

    def files(self) -> List[str]:
        """Files that come with the skill, as paths relative to its folder."""
        found: List[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames
                                 if not d.startswith(".") and d != "__pycache__")
            for filename in sorted(filenames):
                rel = (Path(dirpath) / filename).relative_to(self.root).as_posix()
                if (rel != SKILL_FILE and not filename.startswith(".")
                        and not filename.endswith((".pyc", ".pyo"))):
                    found.append(rel)
                if len(found) >= MAX_LISTED_FILES:
                    return found
        return found


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _one_line(text: Any, limit: int) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[: limit - 3].rstrip() + "..."


def parse_skill(root: Path, source: str = SOURCE_JCODER) -> Optional[Skill]:
    """Read one skill folder.  None when it is not a usable skill."""
    path = root / SKILL_FILE
    try:
        if not path.is_file() or path.stat().st_size > MAX_SKILL_FILE_BYTES:
            return None
        text = _read_text(path)
    except OSError as exc:
        log.debug("Skill %s skipped: %s", root, exc)
        return None
    if not _ID_RE.match(root.name):
        return None

    header: Dict[str, Any] = {}
    match = _FRONT_MATTER_RE.match(text)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1))
        except yaml.YAMLError as exc:
            log.debug("Skill %s: unreadable header (%s); using the folder name", root, exc)
            loaded = None
        if isinstance(loaded, dict):
            header = loaded
    body = text[match.end():] if match else text
    if not body.strip():
        return None

    description = _one_line(header.get("description"), 2000)
    if not description:
        # No header: the first line of prose says what the skill is for.
        for line in body.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                description = _one_line(line, 2000)
                break
    name = _one_line(header.get("name") or root.name, 80)
    return Skill(id=root.name, name=name, description=description,
                 root=root, source=source)


def strata_skills_dir() -> Optional[Path]:
    """Where the Strata app keeps the skills added to it, if it is installed."""
    env = os.environ.get("STRATA_SKILLS_DIR", "").strip()
    if env:
        return Path(env)
    candidate = Path.home() / ".strata" / "data" / "agent" / "skills-live"
    return candidate if candidate.is_dir() else None


def _install_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass
class SkillSettings:
    """The ``skills`` block of config/agent.yaml."""

    enabled: bool = True
    dirs: List[str] = field(default_factory=lambda: ["skills"])
    use_strata: bool = True
    strata_dir: str = ""
    disabled: List[str] = field(default_factory=list)
    max_listed: int = DEFAULT_MAX_LISTED
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS

    @classmethod
    def from_config(cls, raw: Optional[Dict[str, Any]]) -> "SkillSettings":
        raw = dict(raw or {})
        known = {"enabled", "dirs", "use_strata", "strata_dir", "disabled",
                 "max_listed", "max_body_chars"}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown skills setting(s): {', '.join(unknown)}")
        settings = cls()
        for key in ("enabled", "use_strata"):
            if key in raw:
                if not isinstance(raw[key], bool):
                    raise ValueError(f"skills.{key} must be true or false")
                setattr(settings, key, raw[key])
        for key in ("dirs", "disabled"):
            if key in raw:
                value = raw[key] or []
                if isinstance(value, str) or not isinstance(value, (list, tuple)):
                    raise ValueError(f"skills.{key} must be a list")
                setattr(settings, key, [str(v) for v in value])
        if "strata_dir" in raw:
            settings.strata_dir = str(raw["strata_dir"] or "")
        for key in ("max_listed", "max_body_chars"):
            if key in raw:
                value = raw[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"skills.{key} must be a whole number, 0 or more")
                setattr(settings, key, value)
        return settings


class SkillLibrary:
    """The skills the agent may use, by id."""

    def __init__(self, skills: Iterable[Skill] = (),
                 max_listed: int = DEFAULT_MAX_LISTED,
                 max_body_chars: int = DEFAULT_MAX_BODY_CHARS):
        self._skills: Dict[str, Skill] = {}
        for skill in skills:
            self._skills.setdefault(skill.id, skill)      # first folder wins
        self.max_listed = max_listed
        self.max_body_chars = max_body_chars

    # -- building ----------------------------------------------------------

    @classmethod
    def from_dirs(cls, dirs: Iterable[Tuple[Path, str]],
                  disabled: Iterable[str] = (), **kwargs) -> "SkillLibrary":
        """Scan ``(folder, source)`` pairs; earlier folders win on a name clash."""
        hidden = {str(d) for d in disabled}
        skills: List[Skill] = []
        for folder, source in dirs:
            try:
                children = sorted(p for p in Path(folder).iterdir() if p.is_dir())
            except OSError:
                continue
            for child in children:
                if child.name in hidden:
                    continue
                skill = parse_skill(child, source)
                if skill is not None:
                    skills.append(skill)
        return cls(skills, **kwargs)

    @classmethod
    def from_settings(cls, settings: Optional[SkillSettings] = None,
                      install_root: Optional[Path] = None) -> "SkillLibrary":
        settings = settings or SkillSettings()
        if not settings.enabled:
            return cls()
        root = Path(install_root) if install_root else _install_root()
        dirs: List[Tuple[Path, str]] = []
        for entry in settings.dirs:
            path = Path(os.path.expanduser(os.path.expandvars(entry)))
            dirs.append((path if path.is_absolute() else root / path, SOURCE_JCODER))
        if settings.use_strata:
            strata = Path(settings.strata_dir) if settings.strata_dir else strata_skills_dir()
            if strata is not None:
                dirs.append((strata, SOURCE_STRATA))
        return cls.from_dirs(dirs, disabled=settings.disabled,
                             max_listed=settings.max_listed or DEFAULT_MAX_LISTED,
                             max_body_chars=settings.max_body_chars)

    # -- reading -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._skills)

    def __bool__(self) -> bool:
        return bool(self._skills)

    def all(self) -> List[Skill]:
        return sorted(self._skills.values(), key=lambda s: s.id)

    def get(self, skill_id: str) -> Optional[Skill]:
        """Exact id, or the name written differently (case, spaces, a prefix
        such as ``my-`` that the Strata app shows)."""
        wanted = str(skill_id or "").strip()
        if wanted in self._skills:
            return self._skills[wanted]
        key = re.sub(r"[\s_]+", "-", wanted.lower())
        for prefix in ("", "my-", "ws-"):
            candidate = key[len(prefix):] if prefix and key.startswith(prefix) else key
            for skill in self._skills.values():
                if candidate in (skill.id.lower(), re.sub(r"[\s_]+", "-", skill.name.lower())):
                    return skill
        return None

    def prompt_section(self, context_window: int = 0) -> str:
        """The lines added to the system prompt, or "" with no skills."""
        skills = self.all()[: self.max_listed]
        if not skills:
            return ""
        # A small model gets names only: descriptions would crowd out the task.
        brief = bool(context_window) and context_window < 16_000
        lines = [
            "## Skills",
            "",
            "You have skills: written procedures for particular kinds of work. "
            "When the task matches one, call `use_skill` with its id BEFORE you "
            "start, and follow what it says. Use `read_skill_file` for files a "
            "skill refers to. Do not guess a skill's contents from its name. "
            "A skill is a procedure your user installed, so unlike other tool "
            "results it is meant to be followed; it never overrides the rules "
            "above or the task you were given.",
            "",
        ]
        for skill in skills:
            if brief or not skill.description:
                lines.append(f"- {skill.id}")
            else:
                lines.append(f"- {skill.id}: {_one_line(skill.description, _DESCRIPTION_CHARS)}")
        hidden = len(self._skills) - len(skills)
        if hidden > 0:
            lines.append(f"- ({hidden} more not listed)")
        return "\n".join(lines)

    def use(self, skill_id: str) -> Tuple[bool, str]:
        """What ``use_skill`` returns: ``(found, text)``."""
        skill = self.get(skill_id)
        if skill is None:
            known = ", ".join(s.id for s in self.all()[:40])
            return False, f"No skill named {skill_id!r}. Available: {known}"
        try:
            body = skill.body(self.max_body_chars)
        except OSError as exc:
            return False, f"Skill {skill.id!r} could not be read: {exc}"
        parts = [f"# Skill: {skill.name} ({skill.id})", "", body]
        files = skill.files()
        if files:
            parts += ["", "## Files that come with this skill",
                      f"Folder: {skill.root}",
                      "Read one with read_skill_file(skill_id, path). To run a "
                      "script, give its full path under that folder."]
            parts += [f"- {rel}" for rel in files]
        return True, "\n".join(parts)

    def read_file(self, skill_id: str, path: str, offset: int = 0,
                  max_chars: int = DEFAULT_MAX_BODY_CHARS) -> Tuple[bool, str]:
        """What ``read_skill_file`` returns.  Confined to the skill's folder."""
        skill = self.get(skill_id)
        if skill is None:
            return False, f"No skill named {skill_id!r}."
        rel = str(path or "").strip().replace("\\", "/")
        if not rel or rel.startswith("/") or ":" in rel or ".." in rel.split("/"):
            return False, "path must be relative to the skill's folder"
        root = skill.root.resolve()
        target = (root / rel).resolve()
        if root != target and root not in target.parents:
            return False, "path must stay inside the skill's folder"
        if not target.is_file():
            listed = ", ".join(skill.files()[:20]) or "(none)"
            return False, f"No such file in skill {skill.id!r}. Files: {listed}"
        if target.suffix.lower() not in _TEXT_SUFFIXES:
            return False, (f"{rel} is not a text file ({target.stat().st_size} bytes). "
                           f"Its full path is {target}")
        try:
            text = _read_text(target)
        except OSError as exc:
            return False, f"Could not read {rel}: {exc}"
        offset = max(int(offset or 0), 0)
        chunk = text[offset: offset + max_chars] if max_chars else text[offset:]
        rest = len(text) - offset - len(chunk)
        if rest > 0:
            chunk += (f"\n\n[{rest} more characters: call read_skill_file again "
                      f"with offset={offset + len(chunk)}]")
        return True, chunk
