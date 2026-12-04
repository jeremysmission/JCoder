"""
Child-process helper for the agent's shell, test and git tools.

One place that gets the awkward parts of running a command right:

* **Timeouts kill the whole process tree.**  ``subprocess.run(timeout=...)``
  kills only the direct child and then waits for the output pipes to close,
  so on Windows a grandchild that inherited the pipes (a dev server, a test
  worker, anything behind ``cmd /c``) kept the tool blocked long after the
  timeout -- forever, if the grandchild never exited.
* **Output goes to temporary files, not pipes**, so nothing can block on a
  pipe and only the first ``max_bytes`` of each stream is ever read into
  memory.  A command that writes more than ``_HARD_CAPTURE_BYTES`` is stopped.
* **Output is decoded as UTF-8 with replacement.**  Decoding with the
  Windows locale codec raised on bytes it does not define and the tool then
  returned no output at all.
* **stdin is closed**, so a command that prompts fails at once instead of
  waiting for a keypress nobody will make.
* **Secrets are not handed to child processes** (see ``child_env``).
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

_HARD_CAPTURE_BYTES = 32 * 1024 * 1024   # per stream, on disk
_POLL_S = 0.25
_KILL_WAIT_S = 10

_SECRET_NAME_RE = re.compile(
    r"_KEY|_TOKEN|_SECRET|SECRET_|PASSWORD|PASSWD|CREDENTIAL|APIKEY|API_KEY"
    r"|_PAT$|_AUTH$|^AUTH_|ACCESS_KEY|PRIVATE_KEY"
)
# A value that carries a login inside a URL (DATABASE_URL, HTTPS_PROXY,
# PIP_INDEX_URL): scheme://user:password@host
_URL_LOGIN_RE = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@", re.IGNORECASE)
_SECRET_EXACT = frozenset({
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "STRATA_API_KEY", "JCODER_API_KEY",
    "OPENROUTER_API_KEY", "HF_TOKEN", "APIKEY", "API_KEY", "TOKEN", "SECRET",
})
_PASS_SECRETS_ENV = "JCODER_AGENT_PASS_SECRETS"


@dataclass
class ProcResult:
    """Outcome of ``run_process``."""
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool = False
    output_capped: bool = False   # stopped for writing too much output


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def is_secret_env_name(name: str) -> bool:
    """True when an environment variable name looks like a credential."""
    upper = name.upper()
    return upper in _SECRET_EXACT or _SECRET_NAME_RE.search(upper) is not None


def child_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment for a command the agent runs.

    Variables whose names look like credentials (``*_KEY``, ``*_TOKEN``,
    ``*_SECRET``, ``*PASSWORD*``, ``*CREDENTIAL*``, ``*APIKEY*``, ``*_PAT``,
    and the provider API key names) are left out, and so is any variable
    whose value is a URL with a login in it (``scheme://user:pass@host``):
    a model that runs ``set`` or ``env`` would otherwise
    copy every API key into the conversation, the session file and the
    provider's logs.  Set ``JCODER_AGENT_PASS_SECRETS=1`` to pass everything.
    """
    env = dict(os.environ)
    if os.environ.get(_PASS_SECRETS_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
        env = {
            k: v for k, v in env.items()
            if not is_secret_env_name(k) and not _URL_LOGIN_RE.search(v or "")
        }
    env["PYTHONIOENCODING"] = "utf-8"
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# Process-tree kill
# ---------------------------------------------------------------------------

def _kernel32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.TerminateJobObject.restype = wintypes.BOOL
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32


def _assign_job(proc: "subprocess.Popen") -> Any:
    """Put the child in a Windows job object so its descendants can be killed.

    Returns the job handle, or None (not Windows, or the call failed -- the
    kill then falls back to ``taskkill /T``).
    """
    if os.name != "nt":
        return None
    try:
        handle = getattr(proc, "_handle", None)
        if handle is None:
            return None
        k32 = _kernel32()
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        if not k32.AssignProcessToJobObject(job, int(handle)):
            k32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _close_job(job: Any) -> None:
    if job:
        try:
            _kernel32().CloseHandle(job)
        except Exception:
            pass


def _kill_tree(proc: "subprocess.Popen", job: Any) -> None:
    """Kill the child and everything it started."""
    if os.name == "nt":
        killed = False
        if job:
            try:
                killed = bool(_kernel32().TerminateJobObject(job, 1))
            except Exception:
                killed = False
        if not killed:
            taskkill = os.path.join(
                os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
            try:
                subprocess.run(
                    [taskkill, "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, timeout=15,
                )
            except Exception:
                pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=_KILL_WAIT_S)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Running a command
# ---------------------------------------------------------------------------

def _size(fh) -> int:
    try:
        return os.fstat(fh.fileno()).st_size
    except OSError:
        return 0


def _read_capped(fh, max_bytes: int) -> str:
    fh.seek(0)
    data = fh.read(max_bytes + 1)
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def run_process(
    argv: List[str],
    cwd: Optional[str] = None,
    timeout_s: float = 120.0,
    env: Optional[Dict[str, str]] = None,
    max_bytes: int = 100_000,
) -> ProcResult:
    """Run ``argv`` (never through a shell) and capture bounded output.

    Each stream is returned as text, at most ``max_bytes + 1`` bytes of it, so
    a caller can tell that there was more.  On timeout the whole process tree
    is killed and whatever was written so far is returned with
    ``timed_out=True``.  Raises ``OSError`` when the program cannot be started.
    """
    popen_kwargs: Dict[str, Any] = {}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True   # own process group

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            argv, shell=False, stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, cwd=cwd, env=env, **popen_kwargs,
        )
        job = _assign_job(proc)
        timed_out = capped = False
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    proc.wait(timeout=min(_POLL_S, remaining))
                    break
                except subprocess.TimeoutExpired:
                    if max(_size(out), _size(err)) > _HARD_CAPTURE_BYTES:
                        capped = True
                        break
            if timed_out or capped:
                _kill_tree(proc, job)
        except BaseException:
            _kill_tree(proc, job)   # Ctrl+C: do not leave the child running
            raise
        finally:
            _close_job(job)

        return ProcResult(
            returncode=proc.returncode,
            stdout=_read_capped(out, max_bytes),
            stderr=_read_capped(err, max_bytes),
            timed_out=timed_out,
            output_capped=capped,
        )
