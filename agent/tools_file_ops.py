"""File operation tools mixin for ToolRegistry."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from typing import Any, Iterator, List, Optional, Tuple

from agent.tool_policy import is_secret_file


# Avoid circular import -- ToolResult and MAX_OUTPUT_BYTES live in tools.py
# The mixin accesses them via self (ToolResult) or module-level import at
# class-body time.  We do a lazy import inside each method instead.

MAX_SEARCH_RESULTS = 500     # ceiling for search_content's max_results
MAX_FILE_MATCHES = 200       # search_files stops here
MAX_MATCH_LINE_CHARS = 500   # one minified line must not fill the context


def _glob_to_regex(pattern: str) -> "re.Pattern[str]":
    """Compile a glob to a regex matched against a relative POSIX path.

    The pattern may match at any depth (``*.py`` finds every Python file), and
    ``**`` crosses directories.  Raises ``ValueError`` for a pattern that is
    empty, absolute or contains ``..``: a search must stay under its root.
    """
    pat = pattern.strip().replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    if not pat:
        raise ValueError("Pattern is empty")
    if pat.startswith("/") or re.match(r"^[A-Za-z]:", pat) or ".." in pat.split("/"):
        raise ValueError(
            "Pattern must be relative to the search directory and must not "
            "contain '..' (use the directory argument instead)"
        )
    out: List[str] = []
    i, n = 0, len(pat)
    while i < n:
        ch = pat[i]
        if pat.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pat.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[" and pat.find("]", i + 2) != -1:
            end = pat.find("]", i + 2)
            body = pat[i + 1:end]
            if body[:1] == "!":
                body = "^" + body[1:]
            out.append("[" + body + "]")
            i = end + 1
            continue
        else:
            out.append(re.escape(ch))
        i += 1
    flags = re.IGNORECASE if os.name == "nt" else 0
    try:
        return re.compile("(?:.*/)?" + "".join(out) + r"\Z", flags)
    except re.error as exc:
        raise ValueError(f"Invalid pattern: {exc}") from exc


def _is_link(entry: "os.DirEntry[str]") -> bool:
    """True for a symlink or a Windows directory junction."""
    if entry.is_symlink():
        return True
    is_junction = getattr(entry, "is_junction", None)
    return bool(is_junction()) if is_junction else False


def _write_atomic(resolved: str, data: bytes) -> None:
    """Replace ``resolved`` with ``data`` without ever leaving half a file.

    The bytes go to a temporary file in the same directory which then takes
    the target's place.  If the swap is refused (the file is open in another
    program on Windows) the file is written in place as before.
    """
    parent = os.path.dirname(resolved) or "."
    fd, tmp = tempfile.mkstemp(prefix=".jcoder-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        if os.path.exists(resolved):
            try:
                shutil.copymode(resolved, tmp)
            except OSError:
                pass
        try:
            os.replace(tmp, resolved)
            return
        except OSError:
            pass
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
    with open(resolved, "wb") as fh:
        fh.write(data)


def _is_pure_crlf(text: str) -> bool:
    """True when every line break in ``text`` is CRLF (and there is one)."""
    crlf = text.count("\r\n")
    return crlf > 0 and text.count("\n") == crlf and text.count("\r") == crlf


def _to_crlf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


class FileOpsMixin:
    """Mixin providing file I/O and search tool implementations."""

    # These attributes are provided by ToolRegistry (the concrete class).
    working_dir: str
    _allowed_dirs: List[str]

    def _resolve_path(self, path: str, for_write: bool = False) -> str:  # type: ignore[override]
        ...  # provided by ToolRegistry

    def _in_sandbox(self, path: str) -> bool:
        """True when ``path`` resolves inside the allowed directories."""
        try:
            self._resolve_path(path)
            return True
        except (PermissionError, OSError, ValueError):
            return False

    def _walk_files(self, root: str) -> Iterator[str]:
        """Yield every file under ``root`` without leaving the sandbox.

        A symlink or junction is followed only when its target is inside the
        allowed directories.  (``Path.rglob`` walked straight through a
        junction, so a search could read files anywhere on the machine.)
        """
        seen_links = set()
        stack = [root]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    items = sorted(it, key=lambda e: e.name)
            except OSError:
                continue
            subdirs: List[str] = []
            for entry in items:
                try:
                    link = _is_link(entry)
                    if link and not self._in_sandbox(entry.path):
                        continue
                    if entry.is_dir():
                        if link:
                            real = os.path.realpath(entry.path)
                            if real in seen_links:
                                continue          # a link back to an ancestor
                            seen_links.add(real)
                        subdirs.append(entry.path)
                    elif entry.is_file():
                        yield entry.path
                except OSError:
                    continue
            stack.extend(reversed(subdirs))

    def _search_root(self, directory: str) -> Tuple[str, Optional[str]]:
        root = self._resolve_path(directory) if directory else self.working_dir
        if not os.path.isdir(root):
            return root, f"Directory not found: {root}"
        return root, None

    # -- File tools --------------------------------------------------------

    def _read_file(self, path: str, max_lines: int = 0) -> Any:
        from agent.tools import ToolResult, MAX_OUTPUT_BYTES

        resolved = self._resolve_path(path)
        try:
            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                if max_lines > 0:
                    lines = []
                    for i, line in enumerate(f):
                        if i >= max_lines:
                            break
                        lines.append(line)
                    content = "".join(lines)
                else:
                    content = f.read()
        except FileNotFoundError:
            return ToolResult(False, "", f"File not found: {resolved}")
        except OSError as exc:
            return ToolResult(False, "", f"Could not read file: {exc}")

        # Truncate huge files
        if len(content) > MAX_OUTPUT_BYTES:
            content = content[:MAX_OUTPUT_BYTES] + "\n... [truncated]"

        return ToolResult(True, content)

    def _write_file(self, path: str, content: str) -> Any:
        from agent.tools import ToolResult

        resolved = self._resolve_path(path, for_write=True)
        parent = os.path.dirname(resolved)
        os.makedirs(parent, exist_ok=True)

        # Keep the line endings of a CRLF file the model rewrites with "\n".
        try:
            with open(resolved, "rb") as fh:
                existing = fh.read().decode("utf-8")
            if _is_pure_crlf(existing):
                content = _to_crlf(content)
        except (OSError, UnicodeDecodeError):
            pass

        try:
            _write_atomic(resolved, content.encode("utf-8"))
        except OSError as exc:
            return ToolResult(False, "", f"Could not write file: {exc}")

        return ToolResult(True, f"Wrote {len(content)} bytes to {resolved}")

    def _edit_file(
        self, path: str, old_text: str, new_text: str
    ) -> Any:
        from agent.tools import ToolResult

        resolved = self._resolve_path(path, for_write=True)
        try:
            with open(resolved, "rb") as f:
                raw = f.read()
        except FileNotFoundError:
            return ToolResult(False, "", f"File not found: {resolved}")
        except OSError as exc:
            return ToolResult(False, "", f"Could not read file: {exc}")

        # Decode strictly and keep the bytes as they are: reading with
        # errors="replace" and universal newlines rewrote every CRLF as LF
        # and every non-UTF-8 byte as U+FFFD across the whole file.
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ToolResult(
                False, "",
                "File is not valid UTF-8; refusing to edit it because the "
                "other bytes in the file would be damaged.",
            )
        if not old_text:
            return ToolResult(False, "", "old_text is empty")

        if _is_pure_crlf(content):
            old_text, new_text = _to_crlf(old_text), _to_crlf(new_text)
        elif "\r\n" in old_text and old_text not in content:
            old_text = old_text.replace("\r\n", "\n")
            new_text = new_text.replace("\r\n", "\n")

        count = content.count(old_text)
        if count == 0:
            return ToolResult(False, "", "old_text not found in file")
        if count > 1:
            return ToolResult(
                False, "",
                f"old_text found {count} times -- must be unique. "
                "Provide more surrounding context.",
            )

        new_content = content.replace(old_text, new_text, 1)
        try:
            _write_atomic(resolved, new_content.encode("utf-8"))
        except OSError as exc:
            return ToolResult(False, "", f"Could not write file: {exc}")

        return ToolResult(True, f"Edited {resolved} (1 replacement)")

    # -- Search tools ------------------------------------------------------

    def _search_files(
        self, pattern: str, directory: str = ""
    ) -> Any:
        from agent.tools import ToolResult

        root, problem = self._search_root(directory)
        if problem:
            return ToolResult(False, "", problem)
        try:
            regex = _glob_to_regex(pattern)
        except ValueError as exc:
            return ToolResult(False, "", str(exc))

        matches = []
        for fpath in self._walk_files(root):
            rel = os.path.relpath(fpath, root).replace(os.sep, "/")
            if regex.match(rel):
                matches.append(fpath)
                if len(matches) >= MAX_FILE_MATCHES:
                    break

        if not matches:
            return ToolResult(True, "No files matched the pattern.")

        return ToolResult(True, "\n".join(matches))

    def _search_content(
        self,
        pattern: str,
        directory: str = "",
        file_pattern: str = "",
        max_results: int = 50,
    ) -> Any:
        from agent.tools import ToolResult

        root, problem = self._search_root(directory)
        if problem:
            return ToolResult(False, "", problem)

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return ToolResult(False, "", f"Invalid regex: {e}")
        try:
            name_regex = _glob_to_regex(file_pattern or "*")
        except ValueError as exc:
            return ToolResult(False, "", str(exc))
        if not isinstance(max_results, int) or max_results <= 0:
            max_results = 50
        max_results = min(max_results, MAX_SEARCH_RESULTS)

        matches = []
        for fpath in self._walk_files(root):
            rel = os.path.relpath(fpath, root).replace(os.sep, "/")
            if not name_regex.match(rel):
                continue
            # Credential files are not searched (their contents would be
            # quoted straight into the conversation).
            policy = getattr(self, "policy", None)
            if (policy is not None and not policy.allow_secret_files
                    and is_secret_file(fpath)):
                continue
            # Skip binary files and large files
            try:
                if os.path.getsize(fpath) > 1_000_000:
                    continue
                with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue

            for i, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    shown = line.strip()
                    if len(shown) > MAX_MATCH_LINE_CHARS:
                        shown = shown[:MAX_MATCH_LINE_CHARS] + " ..."
                    matches.append(f"{fpath}:{i}: {shown}")
                    if len(matches) >= max_results:
                        break
            if len(matches) >= max_results:
                break

        if not matches:
            return ToolResult(True, "No matches found.")

        return ToolResult(True, "\n".join(matches))

    # -- Directory listing tool --------------------------------------------

    def _list_directory(
        self,
        path: str = "",
        recursive: bool = False,
        max_depth: int = 2,
    ) -> Any:
        from agent.tools import ToolResult, MAX_OUTPUT_BYTES

        root = self._resolve_path(path) if path else self.working_dir
        if not os.path.isdir(root):
            return ToolResult(False, "", f"Directory not found: {root}")

        entries: list[str] = []
        cap = 500
        max_depth = max(0, min(int(max_depth), 10))

        def _format_entry(entry_path: str, depth: int) -> str:
            """Format a single directory entry with size and type."""
            name = os.path.basename(entry_path)
            prefix = "  " * depth
            if os.path.isdir(entry_path):
                return f"{prefix}[DIR]  {name}/"
            try:
                size = os.path.getsize(entry_path)
            except OSError:
                size = 0
            if size < 1024:
                size_str = f"{size} B"
            elif size < 1_048_576:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size / 1_048_576:.1f} MB"
            ext = os.path.splitext(name)[1] or "(no ext)"
            return f"{prefix}[FILE] {name}  ({size_str}, {ext})"

        def _walk(dir_path: str, depth: int) -> None:
            if len(entries) >= cap:
                return
            try:
                items = sorted(os.listdir(dir_path))
            except OSError:
                entries.append(f"{'  ' * depth}[PERM DENIED] {dir_path}")
                return

            for item in items:
                if len(entries) >= cap:
                    return
                full = os.path.join(dir_path, item)
                entries.append(_format_entry(full, depth))
                # Do not list what lies behind a link that leaves the sandbox.
                if (recursive and os.path.isdir(full) and depth < max_depth
                        and self._in_sandbox(full)):
                    _walk(full, depth + 1)

        _walk(root, 0)

        if len(entries) >= cap:
            entries.append(f"\n... [capped at {cap} entries]")

        header = f"Directory: {root} ({len(entries)} entries)\n"
        output = header + "\n".join(entries)
        if len(output) > MAX_OUTPUT_BYTES:
            output = output[:MAX_OUTPUT_BYTES] + "\n... [truncated]"
        return ToolResult(True, output)
