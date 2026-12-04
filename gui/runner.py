"""Background command execution for the JCoder GUI."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Mapping, Optional


def python_exe() -> str:
    """Interpreter for child commands.

    The launchers start the GUI with ``pythonw.exe`` so no console window
    lingers.  A child started with pythonw has no console and no standard
    streams at all: the "interactive console" opened no window and died on
    its first ``input()``.  Children always use ``python.exe``.
    """
    exe = Path(sys.executable)
    if os.name == "nt" and exe.name.lower() == "pythonw.exe":
        sibling = exe.with_name("python.exe")
        if sibling.exists():
            return str(sibling)
    return str(exe)


def _merge_env(base: dict, extra: Optional[Mapping[str, str]]) -> dict:
    for key, value in (extra or {}).items():
        if value is None or value == "":
            base.pop(key, None)
        else:
            base[key] = str(value)
    return base


def child_env(extra: Optional[Mapping[str, str]] = None) -> dict:
    """Environment for a captured child.

    The parent reads the pipe as UTF-8, so the child must write UTF-8.
    Without this the two sides disagreed (the child wrote the console code
    page or UTF-8 depending on inherited variables, the parent read cp1252):
    a rich table or an arrow in a model's answer either crashed the child
    with UnicodeEncodeError or crashed the reader thread, which the GUI
    showed as "Execution failed" for a command that had worked.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    # rich wraps tables at 80 columns when it cannot see a terminal.
    env.setdefault("COLUMNS", "160")
    return _merge_env(env, extra)


# Runs main.py in a new console and waits for Enter if it failed.
_HOLD_OPEN = """
import runpy, sys
sys.argv = sys.argv[1:]
code = 0
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as exc:
    code = exc.code
except BaseException:
    import traceback
    traceback.print_exc()
    code = 1
if code not in (0, None):
    try:
        input("JCoder exited with an error. Press Enter to close this window.")
    except (EOFError, KeyboardInterrupt):
        pass
sys.exit(code if isinstance(code, int) else 1)
"""


class CommandRunner:
    """Run CLI commands without blocking the tkinter main loop."""

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root)
        self.events: queue.Queue[dict] = queue.Queue()
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._starting = False

    @property
    def is_running(self) -> bool:
        proc = self._process
        if proc is not None and proc.poll() is None:
            return True
        # Between start() and the worker's Popen there is no process yet;
        # a second click in that window used to start a second child.
        return self._starting

    def start(
        self,
        cli_args: list[str],
        external_console: bool = False,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Start a new command run.

        ``env`` holds extra environment variables for the child (the GUI's
        provider choice); an empty value removes the variable.
        """
        with self._lock:
            if external_console:
                # A separate window; it does not occupy the captured slot.
                self._launch_external_console(cli_args, env)
                return
            if self.is_running:
                raise RuntimeError("A command is already running")
            self._starting = True
            self._thread = threading.Thread(
                target=self._run_capture,
                args=(cli_args, env),
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception:
                self._starting = False
                raise

    def stop(self) -> None:
        """Stop the active command and everything it started."""
        proc = self._process
        if proc is None or proc.poll() is not None:
            return
        if os.name == "nt":
            # terminate() ends only the direct child; a tool subprocess the
            # agent started (a test run, a dev server) would keep running.
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=10,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        if proc.poll() is None:
            proc.terminate()

    def _launch_external_console(
        self, cli_args: list[str], env: Optional[Mapping[str, str]] = None,
    ) -> None:
        if os.name != "nt":
            raise RuntimeError("Interactive console launch is only implemented for Windows")
        # The console is Python's own, not `cmd /k`: cmd re-parses its command
        # line, so a field value such as  R&D  or  a|b  would have been split
        # and run as a second command.  _HOLD_OPEN keeps the window open
        # after an error so the message can still be read.
        argv = [python_exe(), "-c", _HOLD_OPEN,
                str(self.repo_root / "main.py"), *cli_args]
        subprocess.Popen(
            argv,
            cwd=self.repo_root,
            env=_merge_env(os.environ.copy(), env),
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        self.events.put({"type": "launched_external", "argv": argv})

    def _run_capture(
        self, cli_args: list[str], env: Optional[Mapping[str, str]] = None,
    ) -> None:
        argv = [python_exe(), str(self.repo_root / "main.py"), *cli_args]
        process = None
        try:
            process = subprocess.Popen(
                argv,
                cwd=self.repo_root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=child_env(env),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._process = process
            self._starting = False
            self.events.put({"type": "started", "argv": argv, "pid": process.pid})
            assert process.stdout is not None
            for line in process.stdout:
                self.events.put({"type": "output", "text": line})
            return_code = process.wait()
            self.events.put({"type": "finished", "return_code": return_code})
        except Exception as exc:
            # Never leave a child running that the GUI can no longer see.
            if process is not None and process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass
            self.events.put({"type": "error", "message": str(exc)})
        finally:
            self._starting = False
            try:
                # Closing the pipe is tidying up: it must never raise here.
                process.stdout.close()
            except Exception:
                pass
            if self._process is process:
                self._process = None
