from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The suite must behave the same on every machine and must never touch a
# real model.  These are defaults only: export the variable to override.
#
# * legacy provider: no probing of whatever model server happens to be
#   running on the developer's machine (tests that exercise providers pass
#   an explicit name or config dir).
# * offline Hugging Face + HTTP-only embedding: building an EmbeddingEngine
#   otherwise loads a model onto a GPU and, where huggingface.co is not
#   reachable, retries for minutes per test.
os.environ.setdefault("JCODER_PROVIDER", "legacy")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("JCODER_FORCE_OLLAMA_EMBED", "1")
# A developer's saved GUI window must not leak into tests, nor tests into it.
os.environ.setdefault("JCODER_GUI_STATE", "off")
# Nor the skills they added in the Strata app: an agent stack built in a
# test would otherwise carry this machine's skill list in its prompt.
os.environ.setdefault("STRATA_SKILLS_DIR", str(PROJECT_ROOT / ".tmp_pytest" / "no_strata_skills"))

# ---------------------------------------------------------------------------
# No test may reach a real model server
# ---------------------------------------------------------------------------
# The settings above stop the code from *choosing* a live server, but a test
# that calls a script helper unmocked still dialled Ollama on 11434 (and
# would have loaded a model onto a GPU had one been installed).  This guard
# makes the well-known model-server ports on this machine, and every address
# off this machine, look like "nothing is listening", so the suite behaves
# the same next to a busy Strata or Ollama as on a clean CI runner.
# Simulated servers (tests/sim_llm_server.py) bind ephemeral ports and are
# not affected.  JCODER_TEST_ALLOW_LIVE=1 switches the guard off.
import errno
import ipaddress
import socket

LIVE_MODEL_PORTS = frozenset({
    11434,          # Ollama
    8080,           # llama.cpp
    1234,           # LM Studio
    8000,           # vLLM
    18500, 47831,   # Strata engine and app
})
BLOCKED_CONNECTS: list[tuple[str, int, str]] = []    # (host, port, test id)


def _blocked_reason(address: Any) -> str:
    if not isinstance(address, tuple) or len(address) < 2:
        return ""                                   # unix socket, bluetooth ...
    host, port = str(address[0]), address[1]
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        return "off-machine address"
    if port in LIVE_MODEL_PORTS:
        return "live model-server port"
    return ""


def _install_connect_guard() -> None:
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def _note(address: Any) -> None:
        test = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
        BLOCKED_CONNECTS.append((str(address[0]), int(address[1]), test))

    def connect(self, address):                      # noqa: ANN001
        reason = _blocked_reason(address)
        if reason:
            _note(address)
            raise ConnectionRefusedError(
                errno.ECONNREFUSED, f"blocked by tests/conftest.py: {reason}")
        return real_connect(self, address)

    def connect_ex(self, address):                   # noqa: ANN001
        if _blocked_reason(address):
            _note(address)
            return errno.ECONNREFUSED
        return real_connect_ex(self, address)

    socket.socket.connect = connect                  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex            # type: ignore[method-assign]


if os.environ.get("JCODER_TEST_ALLOW_LIVE", "") != "1":
    _install_connect_guard()


def pytest_terminal_summary(terminalreporter) -> None:  # noqa: ANN001
    """Name the tests that tried to reach a real server, so they get mocked."""
    if not BLOCKED_CONNECTS:
        return
    by_test: dict[str, set[str]] = {}
    for host, port, test in BLOCKED_CONNECTS:
        by_test.setdefault(test or "(outside a test)", set()).add(f"{host}:{port}")
    terminalreporter.section("connections refused by the test guard")
    for test, targets in sorted(by_test.items()):
        terminalreporter.write_line(f"{test}  ->  {', '.join(sorted(targets))}")


PYTEST_TEMP_ROOT = PROJECT_ROOT / ".tmp_pytest"
PYTEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)

# NOTE: Do NOT override tempfile.tempdir or TMP/TEMP/TMPDIR at module level.
# This conflicts with pytest's capture plugin (ValueError: I/O on closed file).
# Instead, tests that need custom temp dirs should use the tmp_path fixture
# or explicitly set tempfile.tempdir within a fixture/test scope.

from agent.memory import AgentMemory
from core.network_gate import NetworkGate


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test.sqlite3"


class _MockLLM:
    def __init__(self, responses: list[Any], *, default: str = "") -> None:
        self._responses = list(responses)
        self._default = default
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        question: str = "",
        context_chunks: Any = None,
        system_prompt: str = "",
        temperature: float = 0,
        max_tokens: int = 256,
    ) -> str:
        call = {
            "question": question,
            "context_chunks": context_chunks,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        self.calls.append(call)
        if not self._responses:
            return self._default

        response = self._responses.pop(0)
        if callable(response):
            return response(**call)
        return str(response)


@pytest.fixture
def mock_llm() -> Callable[..., _MockLLM]:
    def factory(*responses: Any, default: str = "") -> _MockLLM:
        return _MockLLM(list(responses), default=default)

    return factory


@pytest.fixture
def mock_gate() -> NetworkGate:
    return NetworkGate(mode="offline")


@pytest.fixture
def agent_memory(tmp_path: Path) -> AgentMemory:
    memory = AgentMemory(
        embedding_engine=None,
        index_dir=str(tmp_path / "idx"),
        index_name="test_memory",
        knowledge_dir=str(tmp_path / "knowledge"),
        dimension=768,
    )
    try:
        yield memory
    finally:
        memory.close()


@pytest.fixture
def closables() -> Callable[[Any], Any]:
    resources: list[Any] = []

    def register(resource: Any) -> Any:
        resources.append(resource)
        return resource

    try:
        yield register
    finally:
        while resources:
            resource = resources.pop()
            close = getattr(resource, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
