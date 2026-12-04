"""
Command guard rail
------------------
Checks a command line before the ``run_command`` tool executes it.

THIS IS A GUARD RAIL, NOT A SANDBOX.  It stops the destructive commands a
confused model is most likely to emit (format a disk, wipe a drive root,
delete a tree recursively, shut the machine down).  It cannot stop a program
that was written to do damage: ``python script.py`` runs whatever the script
says, and so does any interpreter given a file.  Real confinement needs an
operating-system sandbox (container, restricted user, job object limits).

What it does:

* blocks a fixed list of programs by name (``format``, ``diskpart``, ...)
* blocks known destructive argument forms (``rd /s``, ``del /s``,
  ``Remove-Item -Recurse``, ``rm -rf /``, ``reg delete``, ...)
* looks *inside* shell wrappers -- ``cmd /c``, ``powershell -Command``,
  ``bash -c``, ``wsl`` -- and applies the same checks to the wrapped command
  line, splitting it on ``&``, ``&&``, ``|``, ``||`` and ``;`` first
* rejects ``powershell -EncodedCommand`` outright, because the payload cannot
  be inspected
"""

from __future__ import annotations

import os
import re
import shlex
from typing import List, Optional, Tuple

MAX_UNWRAP_DEPTH = 4

# Programs that are always blocked (case-insensitive, extension ignored).
_BLOCKED_COMMANDS = frozenset({
    "format", "diskpart", "shutdown", "reboot", "poweroff",
    "mkfs", "dd", "fdisk", "parted",
    "cipher", "bcdedit", "bootrec",
    "shred", "cfdisk", "sfdisk", "badblocks",
    # PowerShell equivalents of the above
    "format-volume", "clear-disk", "stop-computer", "restart-computer",
    # backup/shadow-copy removal and the usual download-and-run helpers
    "vssadmin", "wbadmin", "mshta", "regsvr32", "rundll32", "bitsadmin",
})
# cmd.exe built-ins that accept switches glued to the name ("rd/s/q").
_GLUED_SWITCH_COMMANDS = frozenset({
    "rd", "rmdir", "del", "erase", "format", "reg", "shutdown",
})
_GLUED_RE = re.compile(r"^([A-Za-z]+)((?:/[A-Za-z?]+)+)$")
# Words that run the command which follows somewhere after them
# ("for %i in (1) do rd /s /q x", "if 1==1 rd ...", "% { ri $_ -Recurse }").
_CONTROL_WORDS = frozenset({
    "for", "if", "else", "elif", "while", "until", "foreach",
    "foreach-object", "%", "where-object", "?", "&", ".", "invoke-command",
    "icm", "xargs", "find", "forfiles",
})
_PS_REMOVE = frozenset({
    "remove-item", "ri", "rm", "rmdir", "rd", "del", "erase",
})
# PowerShell text that hides or performs a delete where argv checks cannot see.
_PS_OPAQUE_PATTERNS = [
    (re.compile(r"frombase64string", re.IGNORECASE),
     "PowerShell decoding a Base64 payload cannot be inspected"),
    (re.compile(r"\]\s*::\s*delete\s*\(", re.IGNORECASE),
     "PowerShell .NET delete call"),
]

# Patterns that are blocked anywhere in the command string
_BLOCKED_PATTERNS = [
    re.compile(r"rm\s+(-[a-zA-Z]*f[a-zA-Z]*\s+)?/\s*$"),  # rm -rf /
    re.compile(r"del\s+/[sS]\s+/[qQ]\s+[A-Z]:\\", re.IGNORECASE),  # del /S /Q C:\
    re.compile(r":\(\)\{.*:\|:&.*\};:"),  # fork bomb
    re.compile(r">\s*/dev/sd[a-z]"),  # write to raw disk
]
_SHELL_OPERATOR_TOKENS = frozenset({"&&", "||", "|", ";", "&", ">", ">>", "<", "<<"})

_CMD_SHELLS = frozenset({"cmd"})
_POWERSHELLS = frozenset({"powershell", "pwsh", "powershell_ise"})
_POSIX_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "ash", "fish"})
# Words that only launch the command that follows them.
_PREFIX_WORDS = frozenset({
    "sudo", "doas", "nohup", "env", "time", "exec", "command", "call", "start",
    "start-process", "saps",
    # shell keywords that only introduce the command after them
    "then", "do",
})
_SUDO_VALUE_FLAGS = frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U"})
# PowerShell switches that take a value (skipped while looking for the command).
_PS_VALUE_FLAGS = (
    "executionpolicy", "windowstyle", "inputformat", "outputformat",
    "workingdirectory", "configurationname", "version", "psconsolefile",
    "custompipename", "settingsfile",
)
_SYSTEM_DIRS = frozenset({
    "/etc", "/usr", "/bin", "/sbin", "/lib", "/var", "/home", "/boot",
    "/root", "/opt", "/dev", "/proc", "/sys",
    "c:/windows", "c:/windows/system32", "c:/users", "c:/programdata",
    "c:/program files", "c:/program files (x86)",
})
_HOME_WORDS = frozenset({
    "~", "$home", "${home}", "$env:userprofile", "$env:homedrive",
    "$env:systemdrive", "$env:systemroot", "$env:windir",
    "%userprofile%", "%homedrive%", "%homepath%", "%systemdrive%",
    "%systemroot%", "%windir%",
})
_CMD_FLAGS_RE = re.compile(r"^(?:/[A-Za-z])+$")


# ---------------------------------------------------------------------------
# Splitting a command line into argv
# ---------------------------------------------------------------------------

def _split_windows(command: str) -> List[str]:
    """Split a command line the way Windows programs read it.

    Follows the Microsoft C runtime rules (double quotes group, a backslash
    escapes a following quote) with two concessions to how models write
    commands: a single-quoted argument (``-m 'two words'``) is one argument,
    and a quoted path that ends in a backslash (``"C:\\dir\\"``) closes there
    instead of swallowing the rest of the line.
    """
    args: List[str] = []
    cur: List[str] = []
    started = False
    in_dq = False
    i, n = 0, len(command)
    while i < n:
        ch = command[i]
        if ch == "\\":
            j = i
            while j < n and command[j] == "\\":
                j += 1
            count = j - i
            started = True
            if j < n and command[j] == '"':
                after = command[j + 1] if j + 1 < n else ""
                escaped = count % 2 == 1 and not (in_dq and after in " \t\r\n")
                if escaped:
                    cur.append("\\" * (count // 2) + '"')
                    i = j + 1
                    continue
                # even count (or a closing quote after a trailing backslash)
                cur.append("\\" * (count // 2 if count % 2 == 0 else count))
                i = j
                continue
            cur.append("\\" * count)
            i = j
            continue
        if ch == '"':
            in_dq = not in_dq
            started = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            prev = command[i - 1] if i else " "
            end = command.find("'", i + 1)
            if end != -1 and prev in " \t\r\n=:":
                cur.append(command[i + 1:end])
                started = True
                i = end + 1
                continue
        if ch in " \t\r\n" and not in_dq:
            if started:
                args.append("".join(cur))
                cur, started = [], False
            i += 1
            continue
        cur.append(ch)
        started = True
        i += 1
    if in_dq:
        raise ValueError("No closing quotation")
    if started:
        args.append("".join(cur))
    return args


def _split_command_args(command: str) -> List[str]:
    """Split a command string into argv without invoking a shell."""
    if os.name == "nt":
        return _split_windows(command)
    return shlex.split(command, posix=True)


def _program_name(token: str) -> str:
    """Lower-case program name without directory or extension."""
    base = token.replace("\\", "/").rsplit("/", 1)[-1]
    return os.path.splitext(base)[0].lower()


def _join_args(args: List[str]) -> str:
    """Rebuild a command line from already-split arguments."""
    if len(args) == 1:
        return args[0]  # one quoted string *is* the wrapped command line
    return " ".join(f'"{a}"' if (not a or re.search(r"\s", a)) else a for a in args)


def _split_on_operators(text: str) -> List[str]:
    """Split a wrapped command line on ``& && | || ;`` and newlines."""
    parts: List[str] = []
    cur: List[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "\"'":
            end = text.find(ch, i + 1)
            if end != -1:                 # a balanced quote: keep it whole
                cur.append(text[i:end + 1])
                i = end + 1
                continue
        if ch in "&|;\n":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur))
    cleaned = (p.strip().lstrip("({ ").rstrip(")} ") for p in parts)
    return [p for p in cleaned if p]


# ---------------------------------------------------------------------------
# Destructive argument forms
# ---------------------------------------------------------------------------

def _is_root_like(target: str) -> bool:
    """True for a filesystem root, a drive root, a home or a system folder."""
    t = target.strip().strip("'\"").lower().replace("\\", "/")
    if not t:
        return False
    core = re.sub(r"/*\*+$", "", t)       # C:\*  ->  c:   and   /*  ->  ""
    core = core.rstrip("/") if core.strip("/") else ""
    if not core:
        return t.startswith("/")
    if core in _HOME_WORDS or core in _SYSTEM_DIRS:
        return True
    return re.fullmatch(r"[a-z]:", core) is not None


def _has_cmd_flag(args: List[str], letter: str) -> bool:
    """True when a cmd.exe style switch such as ``/s`` or ``/s/q`` is present."""
    return any(
        _CMD_FLAGS_RE.match(a) and letter in a.lower().split("/") for a in args
    )


def _has_ps_recurse(args: List[str], min_len: int = 1) -> bool:
    """True when a PowerShell ``-Recurse`` switch (or a prefix of it) is present."""
    for a in args:
        name = a[1:].lower() if a[:1] == "-" else ""
        if len(name) >= min_len and "recurse".startswith(name):
            return True
    return False


def _has_ps_force(args: List[str]) -> bool:
    """True for PowerShell ``-Force`` or an unambiguous prefix (``-fo``)."""
    for a in args:
        name = a[1:].lower() if a[:1] == "-" else ""
        if len(name) >= 2 and "force".startswith(name):
            return True
    return False


def _destructive_reason(prog: str, args: List[str], shell: str = "") -> str:
    """Describe why this program + arguments is refused, or return ''.

    ``shell`` is the wrapper the command line sits in ("cmd", "ps", "sh" or
    ""): inside PowerShell ``rm``/``del``/``rd`` are aliases of Remove-Item.
    """
    low = [a.lower() for a in args]
    targets = [a for a in args if a[:1] != "-"]

    if shell == "ps" and prog in _PS_REMOVE:
        if _has_ps_recurse(args):
            return f"recursive delete ({prog} -Recurse in PowerShell)"
        if _has_ps_force(args) and not targets:
            return f"forced delete of piped items ({prog} -Force)"
    if prog == "robocopy" and any(a in ("/mir", "/purge") for a in low):
        return "robocopy /MIR or /PURGE deletes everything missing from the source"
    if prog == "schtasks" and any(a in ("/create", "/change") for a in low):
        return "creating or changing a scheduled task"
    if prog == "reg" and low[:1] == ["add"] and any(
            "\\run" in a.replace("/", "\\") for a in low):
        return "registry autorun entry (reg add ...\\Run)"
    if prog == "wmic" and ("call" in low or "delete" in low):
        return "wmic call/delete"

    if prog in ("rd", "rmdir") and (_has_cmd_flag(args, "s") or _has_ps_recurse(args)):
        return f"recursive directory delete ({prog} /s)"
    if prog in ("del", "erase") and (_has_cmd_flag(args, "s") or _has_ps_recurse(args)):
        return f"recursive delete ({prog} /s)"
    if prog in ("remove-item", "ri") and _has_ps_recurse(args):
        return "recursive delete (Remove-Item -Recurse)"
    if prog == "rm":
        if "--no-preserve-root" in low or _has_ps_recurse(args, min_len=2):
            return "recursive delete (rm --no-preserve-root / rm -Recurse)"
        recursive = "--recursive" in low or any(
            a[:1] == "-" and a[:2] != "--" and "r" in a[1:].lower() for a in args
        )
        if recursive and any(_is_root_like(t) for t in targets):
            return "rm -r on a root, home, system or drive-root path"
    if prog == "reg" and low[:1] == ["delete"]:
        return "registry delete (reg delete)"
    if prog in ("takeown", "icacls", "cacls") and any(_is_root_like(a) for a in args):
        return f"{prog} on a root, home, system or drive-root path"
    if prog in ("chmod", "chown", "chgrp"):
        recursive = "--recursive" in low or any(
            a[:1] == "-" and a[:2] != "--" and "r" in a[1:].lower() for a in args
        )
        if recursive and any(_is_root_like(t) for t in targets):
            return f"recursive {prog} on a root, home or system path"
    if prog == "wsl" and "--unregister" in low:
        return "wsl --unregister deletes a distribution"
    return ""


# ---------------------------------------------------------------------------
# Shell wrappers
# ---------------------------------------------------------------------------

def _ps_flag_is(name: str, full: str, min_len: int = 1) -> bool:
    return len(name) >= min_len and full.startswith(name)


def _unwrap(prog: str, args: List[str]) -> Tuple[Optional[str], str]:
    """Return ``(inner_command_line, refusal)`` for a shell wrapper.

    ``inner_command_line`` is None when ``prog`` wraps nothing we can read.
    """
    if prog in _CMD_SHELLS:
        for i, a in enumerate(args):
            if a[:2].lower() in ("/c", "/k"):
                rest = ([a[2:]] if len(a) > 2 else []) + args[i + 1:]
                return (_join_args(rest) if rest else None), ""
        return None, ""

    if prog in _POWERSHELLS:
        i = 0
        while i < len(args):
            a = args[i]
            if a[:1] not in "-/" or len(a) < 2:
                return _join_args(args[i:]), ""       # positional command text
            name = a[1:].lower()
            if (name in ("e", "ec", "ea")
                    or (name.startswith("en") and (
                        "encodedcommand".startswith(name)
                        or "encodedarguments".startswith(name)))):
                return None, "Encoded PowerShell commands are not allowed"
            if (name == "c" or _ps_flag_is(name, "command", 2)
                    or name == "cwa" or _ps_flag_is(name, "commandwithargs", 8)):
                rest = args[i + 1:]
                return (_join_args(rest) if rest else None), ""
            if name == "f" or _ps_flag_is(name, "file", 2):
                return None, ""                       # a script file: opaque
            if name == "ep" or any(_ps_flag_is(name, full) for full in _PS_VALUE_FLAGS):
                i += 1                                # skip the switch's value
            i += 1
        return None, ""

    if prog in ("iex", "invoke-expression"):
        return (_join_args(args) if args else None), ""

    if prog == "forfiles":                            # /c "command line"
        for i, a in enumerate(args[:-1]):
            if a.lower() == "/c":
                return args[i + 1], ""
        return None, ""

    if prog in _POSIX_SHELLS:
        for i, a in enumerate(args):
            if a[:1] == "-" and a[:2] != "--" and "c" in a[1:]:
                return (args[i + 1] if i + 1 < len(args) else None), ""
        return None, ""

    if prog == "wsl":
        rest = list(args)
        while rest and rest[0][:1] == "-":
            takes_value = rest[0].lower() in (
                "-d", "--distribution", "-u", "--user", "--cd", "--shell-type")
            rest = rest[2:] if takes_value else rest[1:]
        return (_join_args(rest) if rest else None), ""

    return None, ""


def _strip_prefix_words(argv: List[str]) -> List[str]:
    """Drop launcher words (``sudo -u x``, ``start /b``, ``env X=1``) from argv."""
    for _ in range(MAX_UNWRAP_DEPTH):
        if not argv or _program_name(argv[0]) not in _PREFIX_WORDS:
            break
        word = _program_name(argv[0])
        argv = argv[1:]
        while argv:
            tok = argv[0]
            if tok[:1] == "-":
                takes_value = word in ("sudo", "doas") and tok in _SUDO_VALUE_FLAGS
                argv = argv[2:] if takes_value else argv[1:]
            elif word in ("start", "call") and re.match(r"^/[A-Za-z]+$", tok):
                argv = argv[1:]
            elif word == "env" and "=" in tok:
                argv = argv[1:]
            else:
                break
    return argv


# ---------------------------------------------------------------------------
# Public check
# ---------------------------------------------------------------------------

def _normalise_head(argv: List[str]) -> List[str]:
    """Undo the cmd.exe spellings that hide a program name.

    ``@rd`` (echo off), ``r^d`` (caret escape) and ``rd/s/q`` (switches
    glued to a built-in) all run ``rd``.
    """
    head = argv[0].lstrip("@").replace("^", "")
    if not head:
        return argv[1:]
    glued = _GLUED_RE.match(head)
    if glued and glued.group(1).lower() in _GLUED_SWITCH_COMMANDS:
        return [glued.group(1), glued.group(2)] + argv[1:]
    return [head] + argv[1:]


def _argv_reason(argv: List[str], shell: str) -> str:
    """Refusal for one program + arguments, without looking inside wrappers."""
    prog = _program_name(argv[0].strip("(){}"))
    if prog in _BLOCKED_COMMANDS:
        return f"Blocked command: {prog}"
    reason = _destructive_reason(prog, argv[1:], shell)
    return f"Blocked pattern: {reason}" if reason else ""


def _check(text: str, depth: int, inner: bool, shell: str = "") -> Tuple[bool, str]:
    try:
        argv = _split_command_args(text)
    except ValueError as exc:
        return False, f"Could not parse command: {exc}"
    if not argv:
        return False, "Empty command"

    argv = _strip_prefix_words(argv)
    if argv:
        argv = _normalise_head(argv)
        argv = _strip_prefix_words(argv)       # "@call rd ..." and the like
    if not argv:
        return True, ""

    prog = _program_name(argv[0])
    if prog in _BLOCKED_COMMANDS:
        return False, f"Blocked command: {prog}"

    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(text):
            return False, f"Blocked pattern: {pattern.pattern}"

    reason = _destructive_reason(prog, argv[1:], shell)
    if reason:
        return False, f"Blocked pattern: {reason}"

    if inner:
        # A program name that is a variable ("call %x% /s /q") is decided at
        # run time and cannot be checked here.
        if shell == "cmd" and ("%" in argv[0] or "!" in argv[0]):
            return False, "Program name is a cmd variable and cannot be inspected"
        if shell == "ps":
            for pattern, why in _PS_OPAQUE_PATTERNS:
                if pattern.search(text):
                    return False, f"Blocked pattern: {why}"
        # Control words run a command that starts further along the line.
        if prog in _CONTROL_WORDS:
            for i in range(1, len(argv)):
                tail = [t.strip("(){}") for t in argv[i:]]
                if not tail[0]:
                    continue
                why = _argv_reason(_normalise_head(tail) or tail, shell)
                if why:
                    return False, why

    if not inner:
        bad_token = next((t for t in argv if t in _SHELL_OPERATOR_TOKENS), "")
        if bad_token:
            return False, f"Shell operator not allowed: {bad_token}"

    wrapped, refusal = _unwrap(prog, argv[1:])
    if refusal:
        return False, refusal
    if wrapped is None:
        return True, ""
    if depth >= MAX_UNWRAP_DEPTH:
        return False, "Command wrappers nested too deeply to inspect"
    if prog in _CMD_SHELLS or prog == "forfiles":
        inner_shell = "cmd"
    elif prog in _POWERSHELLS or prog in ("iex", "invoke-expression"):
        inner_shell = "ps"
    else:
        inner_shell = "sh"
    if inner_shell == "ps":
        for pattern, why in _PS_OPAQUE_PATTERNS:
            if pattern.search(wrapped):
                return False, f"Blocked pattern: {why}"
    for part in _split_on_operators(wrapped):
        ok, why = _check(part, depth + 1, inner=True, shell=inner_shell)
        if not ok:
            return False, why
    return True, ""


def _is_command_safe(command: str) -> Tuple[bool, str]:
    """Check a command line against the guard rail. Returns (safe, reason).

    A guard rail, not a sandbox: see the module docstring for what it can and
    cannot stop.
    """
    stripped = command.strip()
    if not stripped:
        return False, "Empty command"
    return _check(stripped, depth=0, inner=False)
