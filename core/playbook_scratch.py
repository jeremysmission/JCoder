"""Owned scratch cleanup for playbook experiments, never an arbitrary worktree."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import stat


class PlaybookScratch:
    MARKER = ".jcoder-playbook-scratch.json"

    def __init__(self, folder: str):
        self.path = Path(folder).absolute()
        self._root = None
        self._token = secrets.token_hex(24)

    @staticmethod
    def _junction(path: Path) -> bool:
        # Path.is_junction arrived in3.12; JCoder also supports3.10/3.11.
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        return (os.name == "nt" and
                getattr(info, "st_reparse_tag", 0) ==
                getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003))

    @classmethod
    def _link(cls, path: Path) -> bool:
        return path.is_symlink() or cls._junction(path)

    def reset(self) -> str:
        if self._link(self.path):
            raise ValueError("Playbook scratch root cannot be a symlink or junction")
        self.path.mkdir(parents=True, exist_ok=True)
        root = self.path.resolve(strict=True)
        if root == root.parent:
            raise ValueError("A filesystem root cannot be playbook scratch")
        marker = root / self.MARKER
        expected = {"root": str(root), "token": self._token}
        if self._root is None:
            if any(root.iterdir()):
                raise ValueError("Refusing nonempty unowned playbook working directory")
            # Exclusive creation prevents a concurrent owner being overwritten.
            with marker.open("x", encoding="utf-8") as fh:
                json.dump(expected, fh)
            self._root = root
        else:
            if root != self._root or self._link(marker):
                raise ValueError("Playbook scratch ownership/root changed")
            try:
                actual = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError("Playbook scratch ownership marker unavailable") from exc
            if actual != expected:
                raise ValueError("Playbook scratch ownership marker changed")
        for child in root.iterdir():
            if child != marker:
                self._remove(child, root)
        return str(root)

    def _remove(self, path: Path, root: Path) -> None:
        # Test every descendant before entering it: a directory may contain an
        # external junction even though its immediate parent is owned scratch.
        if path.is_symlink():
            path.unlink()
            return
        if self._junction(path):
            os.rmdir(path)  # remove the junction itself, never recurse into target
            return
        if not path.resolve().is_relative_to(root):
            raise ValueError("Playbook cleanup target escaped owned scratch")
        if path.is_dir():
            for child in path.iterdir():
                self._remove(child, root)
            path.rmdir()
        else:
            path.unlink()
