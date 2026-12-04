"""
Tool Registry
--------------
Defines the tools available to the JCoder agent and handles execution.
Each tool has a JSON schema (for LLM function calling) and an execute method.

Tools:
- read_file: Read file contents
- write_file: Create or overwrite a file
- edit_file: Surgical string replacement in a file
- run_command: Execute shell command (with safety rails)
- search_files: Find files by glob pattern
- search_content: Search file contents (grep)
- rag_query: Query JCoder's retrieval engine
- memory_search: Search the agent's personal knowledge base
- memory_store: Store learned knowledge for future reference
- web_search: Search the web (when online)
- web_fetch: Fetch and read a web page (when online)
- list_directory: List files and subdirectories with sizes/types
- git_status: Show branch, changed files, recent commits
- git_diff: Show staged or unstaged diff output
- git_commit: Stage files and commit with validation
- run_tests: Run pytest with timeout and summary extraction
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from agent.tool_defs import (
    ToolResultCache,
    _cache_key,
    _validate_tool_args,
    TOOL_PARAM_SCHEMAS as _TOOL_PARAM_SCHEMAS,
)
from agent.tools_file_ops import FileOpsMixin
from agent.tools_shell_ops import ShellOpsMixin
from agent.tools_knowledge_ops import KnowledgeOpsMixin
from agent.tool_policy import (
    UNTRUSTED_SOURCES,
    ToolPolicy,
    is_secret_file,
    is_unc_path,
    protected_write_reason,
    scrub_secrets,
    wrap_untrusted,
)


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
# The command guard rail lives in agent/command_safety.py; the names are
# re-exported here because callers and tests import them from agent.tools.
from agent.command_safety import (  # noqa: F401, E402
    _BLOCKED_COMMANDS,
    _BLOCKED_PATTERNS,
    _SHELL_OPERATOR_TOKENS,
    _is_command_safe,
    _split_command_args,
)

MAX_OUTPUT_BYTES = 100_000  # 100KB max output per command
_TRUNCATED_SUFFIX = "\n... [truncated]"


def _cap_output(text: Any, limit: int = MAX_OUTPUT_BYTES) -> str:
    """Tool output as text, cut to ``limit`` characters (head kept)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if len(text) > limit + len(_TRUNCATED_SUFFIX):
        text = text[:limit] + _TRUNCATED_SUFFIX
    return text


def _is_within_directory(path: str, allowed_dir: str) -> bool:
    """Return True when path is inside allowed_dir after canonicalization."""
    try:
        common = os.path.commonpath(
            [os.path.normcase(path), os.path.normcase(allowed_dir)]
        )
    except ValueError:
        return False
    return common == os.path.normcase(allowed_dir)


# ---------------------------------------------------------------------------
# Tool result
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    """Result of executing a tool."""
    success: bool
    output: str
    error: str = ""
    elapsed_s: float = 0.0


# ---------------------------------------------------------------------------
# Tool definitions (JSON schemas for LLM function calling)
# ---------------------------------------------------------------------------
# Canonical schemas live in agent/tool_schemas.py (single source of truth).
from agent.tool_schemas import TOOL_SCHEMAS  # noqa: F401, E402


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------

class ToolRegistry(FileOpsMixin, ShellOpsMixin, KnowledgeOpsMixin):
    """Executes tools by name with safety guards."""

    def __init__(
        self,
        working_dir: str = ".",
        rag_callback: Optional[Callable[[str], str]] = None,
        allowed_dirs: Optional[List[str]] = None,
        memory: Optional[Any] = None,
        web_searcher: Optional[Any] = None,
        max_command_timeout_s: Optional[int] = None,
        policy: Optional[ToolPolicy] = None,
        skills: Optional[Any] = None,
    ):
        self.working_dir = os.path.realpath(os.path.abspath(working_dir))
        # What may run unasked (agent/tool_policy.py).  The config loader
        # passes the strict policy; a registry built by hand keeps the
        # guard-rail-only behaviour unless it is given one.
        self.policy = policy if policy is not None else ToolPolicy.permissive()
        self._rag_callback = rag_callback
        self._memory = memory
        self._web = web_searcher
        # An agent.skills.SkillLibrary, or None: the skill tools are then
        # neither advertised nor usable.
        self._skills = skills
        # A core.playbook.PlaybookStore, set by the agent bridge when the
        # playbook is on; lesson_evidence is advertised only then.
        self._playbook: Optional[Any] = None
        # Ceiling for run_command's timeout_s (safety.max_command_timeout_s).
        self._max_command_timeout_s = (
            int(max_command_timeout_s)
            if isinstance(max_command_timeout_s, (int, float)) and max_command_timeout_s > 0
            else 600
        )
        self._allowed_dirs = [
            os.path.realpath(os.path.abspath(d)) for d in (allowed_dirs or [])
        ]
        if self.working_dir not in self._allowed_dirs:
            self._allowed_dirs.append(self.working_dir)

        self._dispatch: Dict[str, Callable] = {
            "read_file": self._read_file,
            "write_file": self._write_file,
            "edit_file": self._edit_file,
            "run_command": self._run_command,
            "search_files": self._search_files,
            "search_content": self._search_content,
            "rag_query": self._rag_query,
            "memory_search": self._memory_search,
            "memory_store": self._memory_store,
            "lesson_evidence": self._lesson_evidence,
            "web_search": self._web_search,
            "web_fetch": self._web_fetch,
            "task_complete": self._task_complete,
            "list_directory": self._list_directory,
            "git_status": self._git_status,
            "git_diff": self._git_diff,
            "git_commit": self._git_commit,
            "run_tests": self._run_tests,
            "use_skill": self._use_skill,
            "read_skill_file": self._read_skill_file,
        }

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        """Return tool JSON schemas for LLM function calling.

        Tools whose backing service is not configured (web, memory, RAG) are
        left out: advertising them only made the model spend turns on calls
        that can never succeed.
        """
        unavailable = set()
        if not self._web:
            unavailable.update(("web_search", "web_fetch"))
        if not self._memory:
            unavailable.update(("memory_search", "memory_store"))
        if not self._rag_callback:
            unavailable.add("rag_query")
        if not self._skills:
            unavailable.update(("use_skill", "read_skill_file"))
        if getattr(self, "_playbook", None) is None:
            unavailable.add("lesson_evidence")
        if not unavailable:
            return TOOL_SCHEMAS
        return [
            s for s in TOOL_SCHEMAS
            if s.get("function", {}).get("name") not in unavailable
        ]

    def execute(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        """Execute a tool by name. Returns ToolResult."""
        fn = self._dispatch.get(name)
        if not fn:
            return ToolResult(
                success=False, output="", error=f"Unknown tool: {name}"
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolResult(
                success=False, output="",
                error="Tool arguments must be a JSON object",
            )
        # Check and coerce against the schema: models send "5" for 5,
        # "false" for false and keys the tool does not have.
        valid, problem, arguments = _validate_tool_args(name, arguments)
        if not valid:
            return ToolResult(success=False, output="", error=problem)
        allowed, refusal = self.policy.decide(name, arguments)
        if not allowed:
            return ToolResult(success=False, output="", error=refusal)
        t0 = time.monotonic()
        try:
            result = fn(**arguments)
            # Credentials never reach the model, the session file or the log.
            output = scrub_secrets(_cap_output(result.output))
            if (result.success and self.policy.label_untrusted
                    and name in UNTRUSTED_SOURCES and output.strip()):
                output = wrap_untrusted(UNTRUSTED_SOURCES[name], output)
            result.output = output
            if result.error:
                result.error = scrub_secrets(str(result.error))
            result.elapsed_s = time.monotonic() - t0
            return result
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=scrub_secrets(f"{type(e).__name__}: {e}"),
                elapsed_s=time.monotonic() - t0,
            )

    # -- skills ------------------------------------------------------------

    def _use_skill(self, skill_id: str) -> ToolResult:
        if not self._skills:
            return ToolResult(False, "", "No skills are installed.")
        found, text = self._skills.use(skill_id)
        return ToolResult(True, text) if found else ToolResult(False, "", text)

    def _read_skill_file(self, skill_id: str, path: str, offset: int = 0) -> ToolResult:
        if not self._skills:
            return ToolResult(False, "", "No skills are installed.")
        found, text = self._skills.read_file(skill_id, path, offset=offset)
        return ToolResult(True, text) if found else ToolResult(False, "", text)

    def set_confirm(self, confirm: Optional[Callable[[str, str], bool]]) -> None:
        """Install the function that asks a person to approve a tool call.

        ``confirm(tool_name, description) -> bool``.  Without one, a call
        that needs approval is refused.
        """
        self.policy.confirm = confirm

    def _resolve_path(self, path: str, for_write: bool = False) -> str:
        """Resolve a path relative to working_dir, enforce allowed dirs.

        ``for_write`` adds the protected-path rules: no writes inside a
        ``.git`` directory or into JCoder's own code and config.
        """
        path = str(path)
        # Refused before anything touches the path: resolving a UNC path
        # makes Windows contact the server and offer it the user's login.
        if is_unc_path(path):
            raise PermissionError(
                f"Network (UNC) and device paths are not allowed: {path}"
            )
        if os.path.isabs(path):
            resolved = os.path.realpath(os.path.abspath(path))
        else:
            resolved = os.path.realpath(
                os.path.abspath(os.path.join(self.working_dir, path))
            )

        if self._allowed_dirs:
            if not any(
                _is_within_directory(resolved, allowed_dir)
                for allowed_dir in self._allowed_dirs
            ):
                raise PermissionError(
                    f"Path {resolved} is outside allowed directories"
                )
        if not self.policy.allow_secret_files and is_secret_file(resolved):
            raise PermissionError(
                f"{os.path.basename(resolved)} is a credentials file; the "
                "agent does not read or write those "
                "(safety.allow_secret_files)"
            )
        if for_write:
            reason = protected_write_reason(
                resolved, allow_self_edit=self.policy.allow_self_edit)
            if reason:
                raise PermissionError(f"Protected path {resolved}: {reason}")
        return resolved
