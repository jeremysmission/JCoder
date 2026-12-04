"""Shell and git operation tools mixin for ToolRegistry."""

from __future__ import annotations

import sys
from typing import Any, List

from agent.proc_utils import ProcResult, child_env, run_process

_DEFAULT_MAX_TIMEOUT_S = 600


def _merge_output(res: ProcResult, limit: int) -> str:
    """stdout, then stderr under a marker, capped at ``limit`` characters."""
    output = res.stdout
    if res.stderr:
        output += f"\n[stderr]\n{res.stderr}"
    if len(output) > limit:
        output = output[:limit] + "\n... [truncated]"
    return output


def _clamp_timeout(timeout_s: Any, default: float, ceiling: float) -> float:
    """A positive number of seconds no larger than ``ceiling``."""
    try:
        value = float(timeout_s)
    except (TypeError, ValueError):
        value = float(default)
    if value <= 0:
        value = float(default)
    return min(value, float(ceiling))


class ShellOpsMixin:
    """Mixin providing shell execution and git tool implementations."""

    # These attributes are provided by ToolRegistry (the concrete class).
    working_dir: str
    _max_command_timeout_s: int

    def _resolve_path(self, path: str, for_write: bool = False) -> str:  # type: ignore[override]
        ...  # provided by ToolRegistry

    def _git(self, args: List[str], timeout_s: float) -> ProcResult:
        return run_process(
            ["git"] + args, cwd=self.working_dir,
            timeout_s=timeout_s, env=child_env(),
        )

    # -- Shell tool --------------------------------------------------------

    def _run_command(
        self, command: str, timeout_s: int = 120
    ) -> Any:
        from agent.tools import (
            ToolResult, MAX_OUTPUT_BYTES,
            _is_command_safe, _split_command_args,
        )

        safe, reason = _is_command_safe(command)
        if not safe:
            return ToolResult(False, "", f"Safety block: {reason}")

        ceiling = getattr(self, "_max_command_timeout_s", _DEFAULT_MAX_TIMEOUT_S)
        limit = _clamp_timeout(timeout_s, 120, ceiling)
        try:
            argv = _split_command_args(command)
            if not argv:
                return ToolResult(False, "", "Command was empty after parsing")
            res = run_process(
                argv, cwd=self.working_dir, timeout_s=limit, env=child_env(),
            )
        except (OSError, ValueError) as exc:
            return ToolResult(False, "", str(exc))

        output = _merge_output(res, MAX_OUTPUT_BYTES)
        if res.timed_out:
            return ToolResult(
                False, output,
                f"Command timed out after {limit:g}s (process tree killed)",
            )
        if res.output_capped:
            return ToolResult(
                False, output,
                "Command stopped: it wrote too much output",
            )
        return ToolResult(
            success=res.returncode == 0,
            output=output,
            error="" if res.returncode == 0 else f"Exit code: {res.returncode}",
        )

    # -- Git tools ---------------------------------------------------------

    def _git_status(self) -> Any:
        from agent.tools import ToolResult, MAX_OUTPUT_BYTES

        # Porcelain status first: it is the call that tells a repository
        # from a plain directory (which used to be reported as "clean").
        try:
            status = self._git(["status", "--porcelain"], 30)
        except OSError as exc:
            return ToolResult(False, "", f"git could not be started: {exc}")
        if status.timed_out:
            return ToolResult(False, "", "git status timed out after 30s")
        if status.returncode != 0:
            return ToolResult(
                False, "",
                status.stderr.strip() or "Not a git repository",
            )

        parts: list[str] = []
        try:
            branch = self._git(["rev-parse", "--abbrev-ref", "HEAD"], 15)
            name = branch.stdout.strip() if branch.returncode == 0 else "(no commits yet)"
            parts.append(f"Branch: {name}")
        except Exception as e:
            parts.append(f"Branch: (error: {e})")

        # rstrip only: the leading column of a porcelain line is significant
        # (" M" = modified but not staged, "M " = staged).
        status_text = status.stdout.rstrip()
        if status_text:
            parts.append(f"\nChanged files:\n{status_text}")
        else:
            parts.append("\nWorking tree clean.")

        try:
            log = self._git(["log", "--oneline", "-5"], 15)
            log_text = log.stdout.strip()
            if log_text:
                parts.append(f"\nRecent commits:\n{log_text}")
        except Exception as e:
            parts.append(f"\nLog error: {e}")

        output = "\n".join(parts)
        if len(output) > MAX_OUTPUT_BYTES:
            output = output[:MAX_OUTPUT_BYTES] + "\n... [truncated]"
        return ToolResult(True, output)

    def _git_diff(
        self, staged: bool = False, path: str = ""
    ) -> Any:
        from agent.tools import ToolResult, MAX_OUTPUT_BYTES

        args = ["diff"]
        if staged:
            args.append("--staged")
        if path:
            args.append("--")
            args.append(path)

        try:
            res = self._git(args, 30)
        except Exception as e:
            return ToolResult(False, "", f"git diff failed: {e}")
        if res.timed_out:
            return ToolResult(False, "", "git diff timed out after 30s")
        output = _merge_output(res, MAX_OUTPUT_BYTES)
        if not output.strip():
            label = "staged" if staged else "unstaged"
            return ToolResult(True, f"No {label} changes.")
        return ToolResult(True, output)

    def _git_commit(
        self, files: List[str], message: str
    ) -> Any:
        from agent.tools import ToolResult, MAX_OUTPUT_BYTES

        # Safety: refuse empty inputs
        if not files:
            return ToolResult(False, "", "Refusing to commit: files list is empty.")
        if not message or not message.strip():
            return ToolResult(False, "", "Refusing to commit: message is empty.")

        # Validate all file paths are within allowed dirs
        resolved_files: list[str] = []
        for f in files:
            try:
                resolved_files.append(self._resolve_path(f))
            except PermissionError as e:
                return ToolResult(False, "", str(e))

        # Stage files
        add_res = self._git(["add", "--"] + resolved_files, 30)
        if add_res.timed_out:
            return ToolResult(False, "", "git add timed out after 30s")
        if add_res.returncode != 0:
            return ToolResult(
                False, "",
                f"git add failed (exit {add_res.returncode}): "
                f"{add_res.stderr.strip()}",
            )

        # Commit only the named paths.  Without the pathspec, ``git commit``
        # also took whatever else the user already had staged.
        commit_res = self._git(
            ["commit", "-m", message.strip(), "--"] + resolved_files, 30,
        )
        if commit_res.timed_out:
            return ToolResult(False, "", "git commit timed out after 30s")
        output = _merge_output(commit_res, MAX_OUTPUT_BYTES)
        return ToolResult(
            success=commit_res.returncode == 0,
            output=output,
            error="" if commit_res.returncode == 0
            else f"git commit failed (exit {commit_res.returncode})",
        )

    # -- Test runner tool --------------------------------------------------

    def _run_tests(
        self,
        target: str = "",
        verbose: bool = True,
        timeout_s: int = 300,
    ) -> Any:
        from agent.tools import ToolResult, MAX_OUTPUT_BYTES

        # The interpreter running the agent, not whichever "python" is first
        # on PATH (another version, another venv, or the Store alias).
        cmd = [sys.executable, "-m", "pytest"]
        target = str(target or "").strip()
        if target:
            # The target is a test path, never a pytest option: options such
            # as --basetemp (deletes the named directory), -p and -c (load
            # arbitrary code) would otherwise be the model's to choose.
            if target.startswith("-"):
                return ToolResult(
                    False, "",
                    "run_tests target must be a test file or directory, "
                    "not a pytest option",
                )
            try:
                self._resolve_path(target.partition("::")[0])   # sandbox check
            except PermissionError as exc:
                return ToolResult(False, "", str(exc))
            cmd.append(target)
        if verbose:
            cmd.append("-v")
        cmd.extend(["--tb=short"])

        limit = _clamp_timeout(timeout_s, 300, _DEFAULT_MAX_TIMEOUT_S)
        try:
            res = run_process(
                cmd, cwd=self.working_dir, timeout_s=limit, env=child_env(),
            )
        except OSError as exc:
            return ToolResult(False, "", f"Could not start pytest: {exc}")

        output = res.stdout
        if res.stderr:
            output += f"\n[stderr]\n{res.stderr}"

        if res.timed_out:
            if len(output) > MAX_OUTPUT_BYTES:
                output = output[:MAX_OUTPUT_BYTES] + "\n... [truncated]"
            return ToolResult(
                False, output,
                f"Tests timed out after {limit:g}s (process tree killed)",
            )

        # Extract summary line (e.g. "5 passed, 1 failed in 2.3s")
        summary_line = ""
        for line in reversed(output.splitlines()):
            stripped = line.strip()
            if "passed" in stripped or "failed" in stripped or "error" in stripped:
                summary_line = stripped
                break

        if summary_line:
            output += f"\n\n=== SUMMARY: {summary_line} ==="

        if len(output) > MAX_OUTPUT_BYTES:
            output = output[:MAX_OUTPUT_BYTES] + "\n... [truncated]"

        return ToolResult(
            success=res.returncode == 0,
            output=output,
            error="" if res.returncode == 0
            else f"Tests failed (exit {res.returncode})",
        )
