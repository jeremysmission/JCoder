"""Run model-written Python in a separate, isolated interpreter.

Shared by the scripts that execute code a model produced
(run_eval_execution, verify_unit_tests, flywheel_experiment,
procedural_challenges).  Importing this module has no side effects.

The code runs with ``python -I`` (no user site, no PYTHON* variables, the
working directory not on sys.path) in its own throwaway directory, with a
timeout and an environment stripped of the caller's variables, so API keys
and tokens are not readable from the code under test.

This limits damage; it is NOT a security boundary.  The code still runs as
the current user with file-system and network access, so only execute
answers from models you trust, or run the whole script in a VM/container.

Stronger, on Windows with WSL: ``JCODER_SANDBOX=wsl`` (distribution in
``JCODER_SANDBOX_DISTRO``, default Ubuntu-24.04) runs the code in Linux
inside a new user, network and mount namespace (``unshare -rnm``): no
network, and the Windows drives under /mnt are hidden, so the code cannot
read files such as an answer key.  Python there is the distribution's.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.llm_text import strip_reasoning

_FENCE = re.compile(
    r"^```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
    re.DOTALL | re.MULTILINE,
)


def python_blocks(text: str) -> list[str]:
    """Fenced Python (or untagged) code blocks of a model answer.

    A fence only counts at the start of a line and the language tag is read
    from the opening fence, so the closing fence of a ```bash block can no
    longer be taken for the opening of a Python block (which made the prose
    between two blocks the "code").  Reasoning is removed first.
    """
    text = strip_reasoning(text or "")
    return [body.strip() for lang, body in _FENCE.findall(text)
            if lang.lower() in ("python", "py", "") and body.strip()]


def sandbox_env(workdir: str) -> dict:
    """Minimal environment for model-written code.

    Nothing from the caller's environment is inherited except what Windows
    and the interpreter need to start, so API keys and tokens are not
    readable from the code under test; home and temp point into ``workdir``.
    This limits damage, it is not a security boundary: the code still runs
    as the current user with file-system and network access.
    """
    env = {k: v for k, v in os.environ.items()
           if k.upper() in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT",
                            "SYSTEMDRIVE", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")}
    env.update({
        "TEMP": workdir, "TMP": workdir, "TMPDIR": workdir,
        "HOME": workdir, "USERPROFILE": workdir,
        "APPDATA": workdir, "LOCALAPPDATA": workdir,
        "PYTHONIOENCODING": "utf-8",
    })
    return env


_WSL_RUNNER = (
    # $1 = the script under /mnt/...; copy it into the namespace's /tmp,
    # hide the Windows drives, then run it with no network.
    'd=$(mktemp -d) && cp "$1" "$d/candidate.py" && mount -t tmpfs none /mnt '
    '&& cd "$d" && exec timeout -k 1 {t} python3 -I candidate.py')


def _wsl_path(path: str) -> str:
    drive, rest = os.path.splitdrive(os.path.abspath(path))
    return f"/mnt/{drive[0].lower()}" + rest.replace("\\", "/")


def run_in_wsl(code: str, timeout_s: float = 30, stdin: str = "",
               distro: str = ""):
    """Run ``code`` in WSL Linux with no network and no Windows drives.

    Returns the CompletedProcess; raises subprocess.TimeoutExpired.  The
    Linux ``timeout`` stops the program itself; the outer timeout allows
    for WSL's start-up.
    """
    distro = distro or os.environ.get("JCODER_SANDBOX_DISTRO", "Ubuntu-24.04")
    with tempfile.TemporaryDirectory(prefix="jcoder_exec_") as wd:
        script = Path(wd) / "candidate.py"
        script.write_text(code, encoding="utf-8")
        done = subprocess.run(
            ["wsl.exe", "-d", distro, "-e", "unshare", "-rnm", "sh", "-c",
             _WSL_RUNNER.format(t=f"{float(timeout_s):g}"), "sh", _wsl_path(str(script))],
            input=stdin, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=float(timeout_s) + 20,
        )
        if done.returncode == 124:          # GNU timeout: the program ran too long
            raise subprocess.TimeoutExpired(done.args, timeout_s, done.stdout, done.stderr)
        done.stderr = "\n".join(l for l in (done.stderr or "").splitlines()
                                if "wslconfig" not in l and l.strip("\x00 "))
        return done


def run_isolated(code: str, timeout_s: float = 30, stdin: str = ""):
    """Run ``code`` with ``python -I`` in its own throwaway directory.

    ``stdin`` is fed to the program's standard input (empty by default).
    With ``JCODER_SANDBOX=wsl`` the code runs in Linux with no network and
    no Windows drives (see :func:`run_in_wsl`).
    Returns the CompletedProcess; raises subprocess.TimeoutExpired.
    """
    if os.environ.get("JCODER_SANDBOX", "").lower() == "wsl":
        return run_in_wsl(code, timeout_s=timeout_s, stdin=stdin)
    with tempfile.TemporaryDirectory(prefix="jcoder_exec_") as wd:
        script = Path(wd) / "candidate.py"
        script.write_text(code, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-I", str(script)],
            input=stdin, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout_s, cwd=wd, env=sandbox_env(wd),
        )
