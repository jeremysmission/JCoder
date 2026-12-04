"""Regression tests for the portability / breakage fixes in scripts/.

Nothing here loads a model, touches a GPU, opens a socket or reads the real
data directories: every model call goes through a fake backend, every path
is a tmp_path, and scripts that are not safe to import (the training
scripts load torch and pick a GPU at import time) are tested through their
pure helpers, which are lifted out of the source with ast.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import types
import urllib.request
import warnings
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"

# Every Python script edited in this pass.  Each must still compile.
EDITED_SCRIPTS = [
    "adversarial_training",
    "approve_module",
    "audit_side_hustle_sync",
    "autonomous_improve",
    "bootstrap_beast",
    "build_csn_python_index",
    "build_faiss_from_fts5",
    "build_fts5_indexes",
    "bulk_ingest_se",
    "claude_vs_phi4",
    "convert_csn_remaining",
    "demo",
    "download_phase6_datasets",
    "download_python_docs",
    "download_rfc",
    "embed_fts5_backlog",
    "eval_compare",
    "evolve_prompts",
    "flywheel_experiment",
    "full_training_qlora",
    "generate_git_eval",
    "generate_sprint_report_docx",
    "generate_training_marathon",
    "generate_training_marathon_batch2",
    "ingest_commentary_live",
    "ingest_repo_knowledge",
    "learning_cycle",
    "mine_git_curriculum",
    "overnight_eval_chain",
    "parallel_sanitize_se",
    "prep_distillation",
    "prep_stage_for_index",
    "prepare_training_data",
    "procedural_challenges",
    "provider_cli",
    "rag_canary_eval",
    "recover_download_urls",
    "retest_failures",
    "run_blind_head2head",
    "run_document_ingest",
    "run_eval_api",
    "run_eval_claude_max",
    "run_eval_codex",
    "run_eval_execution",
    "run_eval_local",
    "run_eval_pipeline",
    "run_jcoder_thinking_refactor_probe",
    "run_judge_rescore",
    "run_neutral_eval",
    "run_retrieval_eval",
    "run_targeted_holdout_canary",
    "sandbox_exec",
    "scrape_wayback_recent",
    "self_iterate",
    "smoke_test_qlora",
    "verify_unit_tests",
    "war_room_staleness_check",
]

GOOD_ANSWER = "```python\ndef f():\n    return 1\n```"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_script(name: str, fresh: bool = False):
    """Import scripts/<name>.py under a private module name.

    Several scripts replace sys.stdout at import on Windows
    (``sys.stdout = io.TextIOWrapper(sys.stdout.buffer, ...)``).  Under
    pytest that would wrap the capture stream and close it when the wrapper
    is collected, so the import runs against throwaway streams and the real
    ones are put back afterwards.  ``fresh`` re-executes the module (for
    constants that are read from the environment at import).
    """
    key = f"_qa_script_{name}"
    if not fresh and key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    real_out, real_err = sys.stdout, sys.stderr
    fake_out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    fake_err = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    sys.stdout, sys.stderr = fake_out, fake_err
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    finally:
        for current, fake in ((sys.stdout, fake_out), (sys.stderr, fake_err)):
            if current is not fake:
                try:
                    current.detach()  # do not let it close the shared buffer
                except Exception:
                    pass
        sys.stdout, sys.stderr = real_out, real_err
    return module


def extract_defs(script: str, names: set, namespace: dict) -> dict:
    """Run only the named top-level defs/assignments of a script.

    For scripts that must never be imported in a test (they import torch,
    call nvidia-smi or build a document at import time).
    """
    path = SCRIPTS / f"{script}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    picked, found = [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            picked.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & names:
                picked.append(node)
                found |= targets & names
    assert found == set(names), f"missing in {script}: {set(names) - found}"
    ns = dict(namespace)
    exec(compile(ast.Module(body=picked, type_ignores=[]), str(path), "exec"), ns)
    return ns


def top_level_function_names(script: str) -> set:
    tree = ast.parse((SCRIPTS / f"{script}.py").read_text(encoding="utf-8"))
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


class FakeResponse:
    def __init__(self, content: str):
        self.content = content
        self.reasoning = ""
        self.tool_calls = []
        self.input_tokens = 3
        self.output_tokens = 5


class FakeBackend:
    """Stands in for a backend from agent.llm_backend.create_backend_for()."""

    def __init__(self, replies, model: str = "fake-model"):
        self.model = model
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, temperature=0.1, max_tokens=4096):
        self.calls.append({"messages": messages, "tools": tools,
                           "temperature": temperature, "max_tokens": max_tokens})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse(reply)


class FakeProvider:
    name = "fake"
    kind = "openai"
    base_url = "http://127.0.0.1:9/v1"
    chat_base_url = "http://127.0.0.1:9/v1"
    model = "fake-model"
    api_key = "fake-key"


class FakeRuntime:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.closed = False

    def generate(self, question, chunks, system_prompt=None, **kwargs):
        self.calls.append({"question": question, "chunks": list(chunks),
                           "system_prompt": system_prompt})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self):
        self.closed = True


def write_eval_set(path: Path, count: int = 3) -> Path:
    rows = [
        {
            "id": f"q{i}",
            "category": "python",
            "question": f"Write a function named f{i}.",
            "expected_keywords": ["def"],
            "expected_imports": [],
            "scoring": {"has_code": 0.5, "has_correct_api": 0.5},
        }
        for i in range(1, count + 1)
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Every edited script still compiles; portability of the sources
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", EDITED_SCRIPTS)
def test_edited_script_compiles(name):
    path = SCRIPTS / f"{name}.py"
    raw = path.read_bytes()
    source = raw.decode("utf-8")
    with warnings.catch_warnings():
        # An invalid escape ("\J" in a docstring path) is a SyntaxWarning now
        # and a SyntaxError in a later Python.
        warnings.simplefilter("error", SyntaxWarning)
        warnings.simplefilter("error", DeprecationWarning)
        compile(source, str(path), "exec")
    crlf = raw.count(b"\r\n")
    bare_lf = raw.count(b"\n") - crlf
    assert crlf == 0 or bare_lf == 0, f"{name}: mixed line endings ({crlf} CRLF, {bare_lf} LF)"


@pytest.mark.parametrize("name", EDITED_SCRIPTS)
def test_edited_script_has_no_user_profile_path(name):
    """No path into one particular user's profile (C:\\Users\\<name>\\...)."""
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    hits = re.findall(r"[A-Za-z]:[\\/]+Users[\\/]+\w+", source)
    assert not hits, f"{name}: hardcoded user profile path {hits[:3]}"


def test_requirements_default_to_faiss_cpu():
    lines = (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
    active = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    assert any(ln.startswith("faiss-cpu") for ln in active)
    assert not any(ln.startswith("faiss-gpu") for ln in active)


@pytest.mark.parametrize("name", [
    "run_eval_local", "run_targeted_holdout_canary", "run_eval_pipeline", "prep_distillation",
])
def test_provider_is_not_resolved_at_import(name, monkeypatch):
    """resolve_provider probes local ports: only main() may call it."""
    import core.providers as providers

    def boom(*args, **kwargs):
        raise AssertionError("resolve_provider called at import time")

    monkeypatch.setattr(providers, "resolve_provider", boom)
    load_script(name, fresh=True)


# ---------------------------------------------------------------------------
# run_eval_local
# ---------------------------------------------------------------------------

def test_local_eval_output_dir_is_per_model():
    mod = load_script("run_eval_local")
    a = mod.default_output_dir("phi4-mini")
    b = mod.default_output_dir("vendor/new-model:27b")
    assert a != b
    assert a == "evaluation/results_local_phi4-mini"
    assert re.fullmatch(r"evaluation/results_local_[A-Za-z0-9_.-]+", b)


def test_local_eval_load_completed_skips_error_rows(tmp_path):
    mod = load_script("run_eval_local")
    path = tmp_path / "eval_results.json"
    path.write_text(json.dumps([
        {"question_id": "a", "answer": "fine"},
        {"question_id": "b", "answer": "[ERROR: ConnectError: refused]"},
        {"question_id": "c", "answer": "[TIMEOUT after 1800s]"},
    ]), encoding="utf-8")
    assert set(mod.load_completed(path)) == {"a"}


def test_local_eval_run_meta_refuses_foreign_results(tmp_path):
    mod = load_script("run_eval_local")
    out = tmp_path / "out"
    meta = {"model": "m1", "endpoint": "http://x", "eval_set": "set.json"}
    assert mod.check_run_meta(out, meta, resume=True) == ""
    (out / "eval_results.json").write_text("[]", encoding="utf-8")
    # same model, other port: a discovered server may move, still resumable
    assert mod.check_run_meta(out, {**meta, "endpoint": "http://y"}, resume=True) == ""
    assert "model" in mod.check_run_meta(out, {**meta, "model": "m2"}, resume=True)
    assert "eval_set" in mod.check_run_meta(out, {**meta, "eval_set": "other.json"}, resume=True)
    # explicit overwrite is allowed and re-binds the directory
    assert mod.check_run_meta(out, {**meta, "model": "m2"}, resume=False) == ""
    assert read_json(out / "run_meta.json")["model"] == "m2"


def test_local_eval_results_without_meta_are_not_resumed(tmp_path):
    mod = load_script("run_eval_local")
    out = tmp_path / "out"
    out.mkdir()
    (out / "eval_results.json").write_text("[]", encoding="utf-8")
    problem = mod.check_run_meta(out, {"model": "m", "eval_set": "s"}, resume=True)
    assert "run_meta.json" in problem


def test_local_eval_failed_calls_are_not_recorded_and_resume_keeps_rows(tmp_path, monkeypatch):
    mod = load_script("run_eval_local")
    eval_set = write_eval_set(tmp_path / "set.json")
    out = tmp_path / "out"
    argv = ["--eval-set", str(eval_set), "--output-dir", str(out)]

    backend = FakeBackend(["<think>plan {\"score\": 0}</think>\n" + GOOD_ANSWER,
                           RuntimeError("server went away"),
                           GOOD_ANSWER])
    monkeypatch.setattr(mod, "_resolve_backend", lambda name, timeout: (backend, FakeProvider()))
    assert mod.main(argv) == 2

    rows = read_json(out / "eval_results.json")
    assert [r["question_id"] for r in rows] == ["q1", "q3"]
    assert all("<think>" not in r["answer"] and "plan" not in r["answer"] for r in rows)
    assert all(r["score"] > 0 for r in rows)
    assert read_json(out / "run_meta.json")["model"] == "fake-model"

    # Resume a subset: only the failed question is asked again, and the row
    # outside this invocation's --max window (q3) is still in the file.
    backend2 = FakeBackend([GOOD_ANSWER])
    monkeypatch.setattr(mod, "_resolve_backend", lambda name, timeout: (backend2, FakeProvider()))
    assert mod.main(argv + ["--max", "2"]) == 0
    assert len(backend2.calls) == 1
    assert sorted(r["question_id"] for r in read_json(out / "eval_results.json")) == ["q1", "q2", "q3"]

    # Another model must not resume into this directory.
    backend3 = FakeBackend([], model="another-model")
    monkeypatch.setattr(mod, "_resolve_backend", lambda name, timeout: (backend3, FakeProvider()))
    with pytest.raises(SystemExit) as exc:
        mod.main(argv)
    assert exc.value.code == 1
    assert backend3.calls == []


def test_local_eval_stops_after_consecutive_failures(tmp_path, monkeypatch):
    mod = load_script("run_eval_local")
    eval_set = write_eval_set(tmp_path / "set.json", count=6)
    out = tmp_path / "out"
    backend = FakeBackend([RuntimeError("down")] * 6)
    monkeypatch.setattr(mod, "_resolve_backend", lambda name, timeout: (backend, FakeProvider()))
    assert mod.main(["--eval-set", str(eval_set), "--output-dir", str(out)]) == 2
    assert len(backend.calls) == mod.MAX_CONSECUTIVE_ERRORS
    assert not (out / "eval_results.json").exists()


def test_local_eval_explicit_endpoint_keeps_the_ollama_path(tmp_path, monkeypatch):
    mod = load_script("run_eval_local")
    seen = {}

    def no_provider(*args, **kwargs):
        raise AssertionError("an explicit --endpoint must not consult the provider layer")

    def fake_get(url, timeout=None, headers=None):
        seen["url"], seen["headers"] = url, headers
        raise OSError("refused")

    monkeypatch.setattr(mod, "_resolve_backend", no_provider)
    monkeypatch.setattr(mod, "httpx", types.SimpleNamespace(
        get=fake_get, TimeoutException=TimeoutError))
    monkeypatch.setenv("QA_LOCAL_KEY", "sekret")
    with pytest.raises(SystemExit) as exc:
        mod.main(["--endpoint", "http://127.0.0.1:9", "--api-key-env", "QA_LOCAL_KEY",
                  "--eval-set", str(write_eval_set(tmp_path / "set.json")),
                  "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 1
    assert seen["url"] == "http://127.0.0.1:9/api/tags"
    assert seen["headers"] == {"Authorization": "Bearer sekret"}


def test_local_eval_query_backend_strips_reasoning():
    mod = load_script("run_eval_local")
    backend = FakeBackend(["<think>hidden</think>visible"])
    answer, tokens = mod._query_backend(backend, "hi", temperature=0.3, max_tokens=77)
    assert answer.strip() == "visible"
    assert tokens == 8
    assert backend.calls[0]["temperature"] == 0.3
    assert backend.calls[0]["max_tokens"] == 77


# ---------------------------------------------------------------------------
# run_eval_pipeline
# ---------------------------------------------------------------------------

def test_pipeline_locality_is_decided_by_endpoint_not_model_name():
    mod = load_script("run_eval_pipeline")
    assert mod.endpoint_is_local("http://localhost:8000/v1")
    assert mod.endpoint_is_local("http://127.0.0.1:1234/v1")
    assert not mod.endpoint_is_local("https://api.openai.com/v1")
    # the old name-based guess called this one local and free
    assert mod._is_local("qwen-max") and not mod.endpoint_is_local("https://cloud.example.com/v1")


def test_pipeline_api_key_selection():
    mod = load_script("run_eval_pipeline")
    env = {"OPENAI_API_KEY": "cloud", "JCODER_API_KEY": "local", "MY_KEY": "mine"}
    assert mod.resolve_api_key(True, environ=env) == "local"
    assert mod.resolve_api_key(False, environ=env) == "cloud"
    assert mod.resolve_api_key(True, "MY_KEY", environ=env) == "mine"
    # the OpenAI key is never sent to a local server
    assert mod.resolve_api_key(True, environ={"OPENAI_API_KEY": "cloud"}) == ""


def test_pipeline_token_estimate_is_never_zero_for_text():
    mod = load_script("run_eval_pipeline")
    assert mod.estimate_tokens("q" * 40, ["c" * 400], "a" * 360) == 200
    assert mod.estimate_tokens("", None, "") == 0


def test_pipeline_gate_allows_a_non_loopback_local_server():
    mod = load_script("run_eval_pipeline")
    gate = mod._make_gate("http://192.168.1.50:8000/v1")
    assert gate.allow("http://192.168.1.50:8000/v1/chat/completions")
    assert not gate.allow("https://example.com/v1")
    assert mod._make_gate("http://localhost:8000/v1").mode == "localhost"


def test_pipeline_eval_no_rag_prompt_temperature_and_error_rows(tmp_path, monkeypatch):
    mod = load_script("run_eval_pipeline")
    eval_set = write_eval_set(tmp_path / "set.json")
    out = tmp_path / "out"
    runtime = FakeRuntime(["HELLO",
                           "<think>scratch</think>\n" + GOOD_ANSWER,
                           RuntimeError("server went away"),
                           GOOD_ANSWER])
    built = {}

    def fake_build(endpoint, model, api_key, timeout, temperature=0.1):
        built.update(endpoint=endpoint, model=model, api_key=api_key, temperature=temperature)
        return runtime

    monkeypatch.setattr(mod, "_build_runtime", fake_build)
    monkeypatch.setenv("OPENAI_API_KEY", "cloud-key")
    monkeypatch.delenv("JCODER_API_KEY", raising=False)

    rc = mod.main(["--backend", "ollama", "--endpoint", "http://127.0.0.1:9/v1",
                   "--model", "brand-new-local-model", "--temperature", "0.7",
                   "--eval-set", str(eval_set), "--output-dir", str(out)])

    assert rc == 2
    # a local model whose name is on no list is accepted without a cloud key,
    # the cloud key is not sent to it, and --temperature reaches the runtime
    assert built == {"endpoint": "http://127.0.0.1:9/v1", "model": "brand-new-local-model",
                     "api_key": "", "temperature": 0.7}
    # without --rag the "answer ONLY from the context" default is not used
    assert all(c["system_prompt"] == mod.NO_RAG_SYSTEM_PROMPT for c in runtime.calls)
    rows = read_json(out / "eval_results.json")
    assert [r["question_id"] for r in rows] == ["q1", "q3"]
    assert all("scratch" not in r["answer"] and r["score"] > 0 for r in rows)
    assert all(r["tokens_used"] > 0 for r in rows)
    assert read_json(out / "pipeline_meta.json")["questions_errored"] == ["q2"]
    assert runtime.closed


def test_pipeline_cloud_endpoint_still_requires_a_key(tmp_path, monkeypatch):
    mod = load_script("run_eval_pipeline")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(mod, "_build_runtime", lambda *a, **k: pytest.fail("must not build"))
    with pytest.raises(SystemExit) as exc:
        mod.main(["--model", "qwen-max", "--endpoint", "https://cloud.example.com/v1",
                  "--eval-set", str(write_eval_set(tmp_path / "set.json")),
                  "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 1


# ---------------------------------------------------------------------------
# run_eval_api / run_eval_claude_max / run_eval_codex
# ---------------------------------------------------------------------------

def test_api_eval_failed_calls_are_not_recorded(tmp_path, monkeypatch):
    mod = load_script("run_eval_api")
    eval_set = write_eval_set(tmp_path / "set.json")
    out = tmp_path / "out"
    replies = [("HELLO", 1, 0.0), (GOOD_ANSWER, 10, 0.0), RuntimeError("429"), (GOOD_ANSWER, 10, 0.0)]

    def fake_query(question, model, api_key, endpoint="", **kwargs):
        assert api_key == "from-custom-var"
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(mod, "_query_api", fake_query)
    monkeypatch.setenv("QA_API_KEY", "from-custom-var")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rc = mod.main(["--api-key-env", "QA_API_KEY", "--endpoint", "http://127.0.0.1:9/v1",
                   "--eval-set", str(eval_set), "--output-dir", str(out), "--budget", "0"])
    assert rc == 2
    assert [r["question_id"] for r in read_json(out / "eval_results.json")] == ["q1", "q3"]
    assert set(mod.load_completed(out / "eval_results.json")) == {"q1", "q3"}


@pytest.mark.parametrize("name", ["run_eval_claude_max", "run_eval_codex"])
def test_cli_eval_runners_retry_error_rows_and_save_everything(name):
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    assert 'startswith(("[ERROR", "[TIMEOUT"))' in source
    assert "json.dump(list(completed.values())" in source
    assert "json.dump([asdict(r) for r in results]" not in source


# ---------------------------------------------------------------------------
# run_judge_rescore
# ---------------------------------------------------------------------------

def test_judge_json_is_parsed_after_reasoning_is_removed():
    mod = load_script("run_judge_rescore")
    raw = ('<think>maybe {"correctness": 1} is too harsh</think>\n'
           '{"correctness": 9, "completeness": 8, "code_quality": 7, '
           '"practical_utility": 8, "would_execute": 9, "brief_rationale": "ok"}')
    assert mod.parse_judge_json(raw)["correctness"] == 9
    assert "error" in mod.parse_judge_json("<think>{\"correctness\": 1}</think>no verdict")
    assert "error" in mod.parse_judge_json("{not json}")


def test_judge_missing_ids_and_resume_helpers(tmp_path):
    mod = load_script("run_judge_rescore")
    results = [{"question_id": "a"}, {"question_id": "zz"}]
    assert mod.missing_question_ids(results, {"a": {}}) == ["zz"]
    path = tmp_path / "judge_results.json"
    path.write_text(json.dumps([
        {"question_id": "a", "judge_subscores": {"correctness": 8}},
        {"question_id": "b", "judge_subscores": {"error": "timeout"}},
    ]), encoding="utf-8")
    assert set(mod.load_judged(path)) == {"a"}
    assert mod.load_judged(tmp_path / "missing.json") == {}


def test_judge_refuses_results_from_another_eval_set(tmp_path, monkeypatch):
    mod = load_script("run_judge_rescore")
    eval_set = write_eval_set(tmp_path / "set.json", count=2)
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    results = res_dir / "eval_results.json"
    results.write_text(json.dumps([
        {"question_id": "other_1", "category": "x", "score": 0.5, "answer": "a"}]), encoding="utf-8")
    monkeypatch.setattr(mod, "_call_claude_judge", lambda *a, **k: pytest.fail("must not judge"))
    with pytest.raises(SystemExit) as exc:
        mod.main(["--results", str(results), "--eval-set", str(eval_set)])
    assert exc.value.code == 1


def test_judge_errors_are_not_recorded_as_zero_scores(tmp_path, monkeypatch):
    mod = load_script("run_judge_rescore")
    eval_set = write_eval_set(tmp_path / "set.json", count=2)
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    results = res_dir / "eval_results.json"
    results.write_text(json.dumps([
        {"question_id": "q1", "category": "python", "score": 0.5, "answer": "a"},
        {"question_id": "q2", "category": "python", "score": 0.5, "answer": "b"},
    ]), encoding="utf-8")
    verdict = {"correctness": 8, "completeness": 8, "code_quality": 8,
               "practical_utility": 8, "would_execute": 8}
    replies = [{"error": "claude exit 1"}, verdict]
    monkeypatch.setattr(mod, "_call_claude_judge", lambda *a, **k: replies.pop(0))
    out = tmp_path / "judge"
    rc = mod.main(["--results", str(results), "--eval-set", str(eval_set),
                   "--output-dir", str(out)])
    assert rc == 2
    rows = read_json(out / "judge_results.json")
    assert [r["question_id"] for r in rows] == ["q2"]
    assert rows[0]["judge_score"] == 0.8


# ---------------------------------------------------------------------------
# run_targeted_holdout_canary
# ---------------------------------------------------------------------------

def test_canary_resume_and_result_names(tmp_path):
    mod = load_script("run_targeted_holdout_canary")
    path = tmp_path / "r.json"
    path.write_text(json.dumps([
        {"case_index": 0, "answer": "ok", "error": ""},
        {"case_index": 1, "answer": "", "error": "ConnectError"},
    ]), encoding="utf-8")
    assert set(mod._load_completed(path)) == {0}
    assert mod._load_completed(tmp_path / "none.json") == {}
    assert mod._results_name("jcoder-qwen27b-r2", False) == "jcoder-qwen27b-r2_think_off.json"
    name = mod._results_name("vendor/model:27b", True)
    assert "/" not in name and ":" not in name and name.endswith("_think_on.json")


def test_canary_backend_query_keeps_raw_answer():
    mod = load_script("run_targeted_holdout_canary")
    backend = FakeBackend(["<think>x</think>answer"])
    answer, tokens = mod._query_backend(backend, system="sys", question="q",
                                        temperature=0.0, num_predict=64)
    # the canary records whether a think tag leaked, so nothing is stripped
    assert answer == "<think>x</think>answer"
    assert tokens == 8
    assert [m["role"] for m in backend.calls[0]["messages"]] == ["system", "user"]
    assert backend.calls[0]["max_tokens"] == 64


# ---------------------------------------------------------------------------
# ingest_repo_knowledge
# ---------------------------------------------------------------------------

def test_repo_knowledge_index_is_searchable_and_loadable(tmp_path):
    mod = load_script("ingest_repo_knowledge")
    chunks = mod.chunk_text("def parse_invoice(path):\n    return open(path).read()\n" * 3,
                            "RepoA/src/invoice.py")
    assert mod.build_fts5(chunks, "repo_a", tmp_path) == len(chunks)

    conn = sqlite3.connect(str(tmp_path / "repo_a.fts5.db"))
    try:
        rows = conn.execute(
            "SELECT search_content, source_path, chunk_id FROM chunks "
            "WHERE chunks MATCH ?", ("invoice",)).fetchall()
    finally:
        conn.close()
    # a contentless table returned NULL for every column here
    assert rows and all(all(col for col in row) for row in rows)
    assert rows[0][1] == "RepoA/src/invoice.py"

    meta = read_json(tmp_path / "repo_a.meta.json")
    assert len(meta) == len(chunks)
    assert set(meta[0]) == {"id", "content", "source_path"}
    assert meta[0]["id"] == chunks[0]["chunk_id"]


def test_repo_knowledge_sources_follow_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("JCODER_CORPUSFORGE_REPO", str(tmp_path / "cf"))
    monkeypatch.setenv("JCODER_HYBRIDRAG_REPO", str(tmp_path / "hr"))
    mod = load_script("ingest_repo_knowledge", fresh=True)
    assert mod._CORPUSFORGE == tmp_path / "cf"
    assert mod._HYBRIDRAG == tmp_path / "hr"


# ---------------------------------------------------------------------------
# Execution of model-written code
# ---------------------------------------------------------------------------

MIXED_FENCES = (
    "<think>```python\nraise SystemExit('reasoning is not code')\n```</think>\n"
    "Install first:\n```bash\npip install nothing\n```\n"
    "Then the code:\n```python\ndef add(a, b):\n    return a + b\n```\n"
)


@pytest.mark.parametrize("name", ["run_eval_execution", "verify_unit_tests"])
def test_python_blocks_ignore_other_fences_and_reasoning(name):
    mod = load_script(name)
    assert mod.python_blocks(MIXED_FENCES) == ["def add(a, b):\n    return a + b"]
    assert mod.python_blocks("no code here") == []


@pytest.mark.parametrize("name", ["run_eval_execution", "verify_unit_tests", "sandbox_exec"])
def test_generated_code_runs_isolated(name, monkeypatch):
    mod = load_script(name)
    monkeypatch.setenv("QA_SECRET_TOKEN", "s3cr3t-value")
    monkeypatch.chdir(REPO)
    code = (
        "import os\n"
        "print('token=', os.environ.get('QA_SECRET_TOKEN'))\n"
        "print('cwd=', os.getcwd())\n"
        "try:\n"
        "    import core\n"
        "    print('repo-importable')\n"
        "except ImportError:\n"
        "    print('repo-not-importable')\n"
    )
    proc = mod.run_isolated(code, timeout_s=60)
    assert proc.returncode == 0, proc.stderr
    assert "s3cr3t-value" not in proc.stdout
    assert "repo-not-importable" in proc.stdout
    cwd_line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("cwd="))
    assert os.path.normcase(str(REPO)) not in os.path.normcase(cwd_line)
    assert "QA_SECRET_TOKEN" not in mod.sandbox_env(str(REPO))


def test_verify_unit_tests_counts_only_real_passes(tmp_path):
    mod = load_script("verify_unit_tests")
    test_code = "assert add(1, 2) == 3\nprint('PASS')"
    eval_set = tmp_path / "set.json"
    eval_set.write_text(json.dumps([
        {"id": "e1", "execution_tests": {"test_code": test_code}},
        {"id": "e2", "execution_tests": {"test_code": test_code}},
        {"id": "e3"},
    ]), encoding="utf-8")
    results = tmp_path / "results.json"
    results.write_text(json.dumps([
        {"question_id": "e1", "score": 1.0, "answer": MIXED_FENCES},
        # exits before the test runs: exit code 0 but no PASS
        {"question_id": "e2", "score": 1.0, "answer": "```python\nimport sys\nsys.exit(0)\n```"},
        {"question_id": "e3", "score": 1.0, "answer": "n/a"},
    ]), encoding="utf-8")
    assert mod.main(["--results", str(results), "--eval-set", str(eval_set)]) == (1, 2)


def _retest_helpers():
    from core.llm_text import strip_reasoning
    return extract_defs("retest_failures", {"_FENCE", "extract_code", "run_candidate"}, {
        "os": os, "re": re, "sys": sys, "subprocess": subprocess,
        "tempfile": tempfile, "Path": Path, "strip_reasoning": strip_reasoning,
    })


def test_retest_extract_code_drops_reasoning_and_prose():
    ns = _retest_helpers()
    assert ns["extract_code"](MIXED_FENCES) == "def add(a, b):\n    return a + b"
    assert ns["extract_code"]("<think>hm</think>x = 1") == "x = 1"


def test_retest_candidate_cannot_kill_or_hang_the_caller():
    ns = _retest_helpers()
    run_candidate = ns["run_candidate"]
    assert run_candidate("assert 1 + 1 == 2\n", timeout_s=60) == (True, "")
    ok, why = run_candidate("import sys\nsys.exit(3)\n", timeout_s=60)
    assert not ok and why
    ok, why = run_candidate("raise ValueError('boom')\n", timeout_s=60)
    assert not ok and "ValueError" in why
    ok, why = run_candidate("while True:\n    pass\n", timeout_s=2)
    assert not ok and "timeout" in why


def test_retest_does_not_exec_generated_code_in_process():
    tree = ast.parse((SCRIPTS / "retest_failures.py").read_text(encoding="utf-8"))
    execs = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "exec"]
    assert execs == []


# ---------------------------------------------------------------------------
# Training-data generation and preparation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["generate_training_marathon", "generate_training_marathon_batch2"])
def test_marathon_resume_retries_failed_answers_and_keeps_full_text(name, tmp_path):
    mod = load_script(name)
    path = tmp_path / "marathon_results.json"
    path.write_text(json.dumps([
        {"id": "m1", "answer": "def f():\n    return 1\n"},
        {"id": "m2", "answer": "[ERROR: codex exit code 1]"},
        {"id": "m3", "answer": "[TIMEOUT after 1800s]"},
    ]), encoding="utf-8")
    assert set(mod.load_completed(path)) == {"m1"}
    assert mod.load_completed(tmp_path / "missing.json") == {}
    # answers used to be cut at 8000 characters, mid-function
    assert "[:8000]" not in (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")


def test_marathon_batch2_rejects_the_unimplemented_model(tmp_path, monkeypatch):
    mod = load_script("generate_training_marathon_batch2")
    monkeypatch.setattr(mod, "_query_codex", lambda *a, **k: pytest.fail("must not query"))
    with pytest.raises(SystemExit) as exc:
        mod.main(["--model", "claude", "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2


def test_training_data_filter_rejects_truncated_and_error_answers():
    mod = load_script("prepare_training_data")
    good = "```python\n" + "def handler(event):\n    return {'ok': True, 'event': event}\n" * 4 + "```"
    truncated = "def handler(event):\n    values = [\n" + "        1,\n" * 60
    assert mod.unusable_reason({"answer": good}) == ""
    assert "truncated" in mod.unusable_reason({"answer": truncated})
    assert mod.unusable_reason({"answer": "[ERROR: codex exit code 1] " + "x" * 200}) == "error placeholder"
    assert mod.unusable_reason({"answer": "short"}) == "too short"
    assert mod.unusable_reason({}) == "too short"


def test_training_data_paths_are_not_cwd_relative(tmp_path, monkeypatch):
    monkeypatch.delenv("JCODER_EVAL_DIR", raising=False)
    monkeypatch.delenv("JCODER_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    mod = load_script("prepare_training_data", fresh=True)
    assert mod.EVAL_DIR == REPO / "evaluation"
    assert mod.DATA_DIR == REPO / "data"
    monkeypatch.setenv("JCODER_DATA", str(tmp_path / "d"))
    assert load_script("prepare_training_data", fresh=True).DATA_DIR == tmp_path / "d"
    assert list(tmp_path.iterdir()) == []  # importing creates nothing


# ---------------------------------------------------------------------------
# prep_distillation
# ---------------------------------------------------------------------------

def test_distillation_import_has_no_side_effects(tmp_path, monkeypatch):
    target = tmp_path / "distill"
    monkeypatch.setenv("JCODER_DISTILL_DIR", str(target))
    mod = load_script("prep_distillation", fresh=True)
    assert mod.DISTILL_DIR == target
    assert not target.exists()


def test_distillation_excludes_held_out_questions(tmp_path):
    mod = load_script("prep_distillation")
    holdout = tmp_path / "agent_eval_set_200.json"
    holdout.write_text(json.dumps([
        {"id": "h1", "question": "How do I  reverse a list?"},
        {"id": "h2", "question": "Explain FAISS IVF."},
    ]), encoding="utf-8")
    questions = [
        {"id": "h1", "question": "anything"},                      # same id
        {"id": "t9", "question": "how do i reverse a LIST?"},      # same text, new id
        {"id": "t1", "question": "Write a retry decorator."},
    ]
    kept, dropped = mod.exclude_holdout(questions, [holdout, tmp_path / "missing.json"])
    assert [q["id"] for q in kept] == ["t1"]
    assert [q["id"] for q in dropped] == ["h1", "t9"]


def test_distillation_refuses_when_every_question_is_held_out(tmp_path, monkeypatch):
    mod = load_script("prep_distillation")
    monkeypatch.setattr(mod, "DISTILL_DIR", tmp_path / "distill")
    rows = [{"id": "h1", "question": "How do I reverse a list?"}]
    (tmp_path / "questions.json").write_text(json.dumps(rows), encoding="utf-8")
    (tmp_path / "holdout.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(mod, "_resolve_backend", lambda *a, **k: pytest.fail("must not resolve"))
    with pytest.raises(SystemExit) as exc:
        mod.main(["--question-set", str(tmp_path / "questions.json"),
                  "--holdout", str(tmp_path / "holdout.json")])
    assert exc.value.code == 1
    assert not (tmp_path / "distill").exists()


def test_distillation_teacher_answer_has_no_reasoning():
    mod = load_script("prep_distillation")
    backend = FakeBackend(["<think>draft</think>Use functools.wraps.", RuntimeError("down")])
    result = mod.generate_teacher_response("q", "m", "http://127.0.0.1:9", backend=backend)
    assert result["error"] is None
    assert result["answer"].strip() == "Use functools.wraps."
    assert [m["role"] for m in backend.calls[0]["messages"]] == ["system", "user"]
    failed = mod.generate_teacher_response("q", "m", "http://127.0.0.1:9", backend=backend)
    assert failed["answer"] == "" and "down" in failed["error"]


# ---------------------------------------------------------------------------
# Training scripts (never imported, never run)
# ---------------------------------------------------------------------------

def _training_helpers():
    return extract_defs("full_training_qlora", {"pick_gguf", "modelfile_from_target"},
                        {"os": os, "Path": Path})


def test_training_picks_the_quantised_gguf():
    pick = _training_helpers()["pick_gguf"]
    files = [Path("out/gguf/model.F16.gguf"), Path("out/gguf/model.Q4_K_M.gguf")]
    assert pick(files).name == "model.Q4_K_M.gguf"
    assert pick(list(reversed(files))).name == "model.Q4_K_M.gguf"
    assert pick([Path("b.gguf"), Path("a.gguf")]).name == "a.gguf"


def test_training_modelfile_from_is_relative_to_the_modelfile(tmp_path):
    from_target = _training_helpers()["modelfile_from_target"]
    out = tmp_path / "models" / "run1"
    target = from_target(out / "gguf" / "model.Q4_K_M.gguf", out / "Modelfile")
    assert target == "./gguf/model.Q4_K_M.gguf"
    assert str(tmp_path) not in target


@pytest.mark.parametrize("name", ["full_training_qlora", "smoke_test_qlora", "retest_failures"])
def test_training_scripts_do_not_force_machine_paths(name):
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    assert "FROM {gguf_path.resolve()}" not in source
    assert 'os.environ.setdefault("HF_HOME"' not in source
    assert 'os.environ["HF_HOME"] = r"' not in source
    # every subprocess that captures text names its encoding (cp1252 default
    # raised UnicodeDecodeError on model output)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"):
            continue
        keywords = {k.arg for k in node.keywords}
        if "text" in keywords:
            assert "encoding" in keywords, f"{name}:{node.lineno} subprocess.run without encoding"


def test_training_base_model_names_are_overridable():
    for name in ("full_training_qlora", "smoke_test_qlora"):
        source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
        assert 'os.environ.get("JCODER_QLORA_BASE_MODEL", "unsloth/Qwen3.6-27B")' in source
        assert 'model_name="unsloth/Qwen3.6-27B"' not in source


# ---------------------------------------------------------------------------
# self_iterate
# ---------------------------------------------------------------------------

def test_self_iterate_run_command_survives_non_utf8_output(tmp_path):
    mod = load_script("self_iterate")
    result = mod._run_command(
        "probe",
        [sys.executable, "-c",
         "import sys; sys.stdout.buffer.write(b'ok \\x81\\x8d\\xff\\n'); "
         "sys.stderr.buffer.write(b'\\x9d')"],
        str(tmp_path), tmp_path / "logs" / "probe.log", 120,
    )
    assert result.ok
    assert "ok " in (tmp_path / "logs" / "probe.log").read_text(encoding="utf-8")
    assert mod._as_text(None) == "" and mod._as_text(b"\xffx") .endswith("x")


def test_self_iterate_failed_train_command_stops_the_run(tmp_path, monkeypatch):
    mod = load_script("self_iterate")
    calls = []

    def fake_run(label, command, cwd, log_path, timeout_s):
        calls.append((label, timeout_s))
        return mod.CommandResult(label, list(command),
                                 1 if label.startswith("train_command") else 0,
                                 0.0, str(log_path))

    monkeypatch.setattr(mod, "_run_command", fake_run)
    monkeypatch.setattr(mod, "load_eval_summary", lambda eval_dir: {
        "total": 1, "passed": 0, "avg_score": 0.4, "pass_rate": 0.0,
        "worst_5": [], "weakest_categories": []})
    config = mod.IterationConfig(
        model="m", endpoint="http://127.0.0.1:9/v1", output_root=str(tmp_path),
        no_agent=True, train_commands=["python -c pass"], max_cycles=3, patience=5)

    manifest = mod.run_self_iteration(config)

    assert manifest["stop_reason"] == "train_command_failed_cycle_1"
    assert len(manifest["cycles"]) == 1  # it used to go on and evaluate cycle 2
    labels = [c["label"] for c in manifest["cycles"][0]["commands"]]
    assert labels == ["eval", "train_command_1"]  # no duplicated steps
    # the eval has no wall-clock limit unless --eval-timeout is given
    assert calls[0] == ("eval", None)
    assert calls[1] == ("train_command_1", config.command_timeout_s)


def test_self_iterate_eval_timeout_is_configurable(tmp_path, monkeypatch):
    mod = load_script("self_iterate")
    calls = []

    def fake_run(label, command, cwd, log_path, timeout_s):
        calls.append((label, timeout_s))
        return mod.CommandResult(label, list(command), 1, 0.0, str(log_path))

    monkeypatch.setattr(mod, "_run_command", fake_run)
    config = mod.IterationConfig(model="m", endpoint="http://127.0.0.1:9/v1",
                                 output_root=str(tmp_path), no_agent=True, eval_timeout_s=77)
    manifest = mod.run_self_iteration(config)
    assert calls == [("eval", 77)]
    assert manifest["stop_reason"] == "eval_failed_cycle_1"


# ---------------------------------------------------------------------------
# overnight_eval_chain
# ---------------------------------------------------------------------------

def test_overnight_wait_gives_up(tmp_path):
    mod = load_script("overnight_eval_chain")
    path = tmp_path / "eval_results.json"
    path.write_text(json.dumps([{"question_id": "a"}]), encoding="utf-8")
    assert mod.wait_for_file_count(path, 1, poll_s=0, timeout_s=0) == [{"question_id": "a"}]
    with pytest.raises(TimeoutError):
        mod.wait_for_file_count(path, 5, poll_s=0, timeout_s=0)
    with pytest.raises(TimeoutError):
        mod.wait_for_file_count(tmp_path / "never.json", 1, poll_s=0, timeout_s=0)


def test_overnight_expanded_tests_carry_the_real_question(tmp_path):
    mod = load_script("overnight_eval_chain")
    eval_set = tmp_path / "set.json"
    eval_set.write_text(json.dumps([
        {"id": "q1", "question": "Implement an LRU cache.", "expected_keywords": ["OrderedDict"],
         "expected_imports": ["collections"]},
    ]), encoding="utf-8")
    questions = mod.load_question_map(eval_set)
    assert mod.load_question_map(tmp_path / "missing.json") == {}
    failures = [
        {"question_id": "q1", "category": "python", "score": 0.2, "answer": "x"},
        {"question_id": "unknown", "category": "python", "score": 0.1, "answer": "y"},
    ]
    expanded = mod.generate_expanded_tests(failures, tmp_path / "expanded.json", questions)
    assert [e["id"] for e in expanded] == ["expanded_q1"]
    assert expanded[0]["question"].startswith("Implement an LRU cache.")
    assert expanded[0]["expected_keywords"] == ["OrderedDict"]
    assert expanded[0]["expected_imports"] == ["collections"]
    assert read_json(tmp_path / "expanded.json") == expanded


def test_overnight_distillation_joins_question_text(tmp_path, monkeypatch):
    mod = load_script("overnight_eval_chain")
    prompts = []

    def fake_run(cmd, input=None, **kwargs):
        prompts.append(input)
        return types.SimpleNamespace(returncode=0, stdout=json.dumps({"result": "expert"}),
                                     stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    failures = [{"question_id": "q1", "category": "python", "score": 0.2, "answer": "bad"},
                {"question_id": "nope", "category": "python", "score": 0.2, "answer": "bad"}]
    pairs = mod.distill_failures_with_claude(
        failures, tmp_path / "distill", {"q1": {"question": "Implement an LRU cache."}})
    assert len(pairs) == 1  # it used to write zero pairs: result rows have no question text
    assert pairs[0]["instruction"] == "Implement an LRU cache."
    assert pairs[0]["eval_question_id"] == "q1"
    assert "Implement an LRU cache." in prompts[0]
    lines = (tmp_path / "distill" / "distilled_training_pairs.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_overnight_python_falls_back_to_the_running_interpreter():
    mod = load_script("overnight_eval_chain")
    assert Path(mod.VENV_PYTHON).exists()


# ---------------------------------------------------------------------------
# Embedding / FAISS builders
# ---------------------------------------------------------------------------

class _CountingIndex:
    def __init__(self):
        self.added = 0

    def add(self, vectors):
        self.added += len(vectors)


class _FlakyEmbedder:
    def __init__(self, fail_on_call: int = 0):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed(self, texts):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("CUDA out of memory")
        return [[0.0, 1.0]] * len(texts)


def test_backlog_embedding_reports_a_failed_batch():
    mod = load_script("embed_fts5_backlog")
    texts = [f"text {i}" for i in range(5)]
    index = _CountingIndex()
    meta = mod.embed_texts(texts, _FlakyEmbedder(), index, "db", batch_size=2)
    assert len(meta) == 5 and index.added == 5
    assert meta[0] == {"content": "text 0", "source": "db"}
    # one failed batch: no metadata, so the caller does not save a partial index
    assert mod.embed_texts(texts, _FlakyEmbedder(fail_on_call=2), _CountingIndex(), "db",
                           batch_size=2) is None


def _make_fts5(path: Path, count: int) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE VIRTUAL TABLE chunks USING fts5(search_content, source_path, chunk_id)")
    conn.executemany(
        "INSERT INTO chunks(search_content, source_path, chunk_id) VALUES (?, ?, ?)",
        [(f"chunk number {i} with enough text to be indexed", f"src/{i}.py", f"id{i}")
         for i in range(count)])
    conn.commit()
    conn.close()


def test_faiss_builder_writes_no_index_after_a_failed_batch(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    faiss = pytest.importorskip("faiss")
    mod = load_script("build_faiss_from_fts5")
    _make_fts5(tmp_path / "demo.fts5.db", 5)
    state = {"calls": 0, "fail_on": 2}

    def fake_embed(texts, model="nomic-embed-text"):
        state["calls"] += 1
        if state["calls"] == state["fail_on"]:
            raise RuntimeError("embedding server went away")
        return np.array([[1.0, float(len(t)), 0.5, 0.25] for t in texts], dtype=np.float32)

    monkeypatch.setattr(mod, "embed_batch", fake_embed)

    assert mod.build_faiss_index("demo", str(tmp_path), batch_size=2) is False
    assert not (tmp_path / "demo.faiss").exists()
    assert not (tmp_path / "demo.faiss.meta.json").exists()
    assert read_json(tmp_path / "demo.faiss.progress.json") == {"embedded_count": 2, "total": 5}

    state["fail_on"] = -1
    assert mod.build_faiss_index("demo", str(tmp_path), batch_size=2) is True
    assert state["calls"] == 4  # 1 ok + 1 failed, then the 2 remaining batches only
    assert faiss.read_index(str(tmp_path / "demo.faiss")).ntotal == 5
    assert len(read_json(tmp_path / "demo.faiss.meta.json")) == 5
    assert not (tmp_path / "demo.faiss.progress.json").exists()
    assert not (tmp_path / "demo.faiss.partial.npy").exists()


def test_faiss_builder_embed_endpoint_is_overridable(monkeypatch, tmp_path):
    mod = load_script("build_faiss_from_fts5")
    monkeypatch.delenv("JCODER_EMBED_URL", raising=False)
    monkeypatch.delenv("JCODER_EMBED_API_KEY", raising=False)
    monkeypatch.delenv("JCODER_EMBEDDER_ENDPOINT", raising=False)
    # The default is the configured embedder, read here from a tmp config.
    (tmp_path / "ports.yaml").write_text("embedder: 8123\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("embedder:\n  name: tmp-embed\n", encoding="utf-8")
    monkeypatch.setenv("JCODER_CONFIG_DIR", str(tmp_path))
    assert mod._embed_base_url().rstrip("/") == "http://localhost:8123"
    assert "Authorization" not in mod._embed_headers()
    monkeypatch.setenv("JCODER_EMBED_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("JCODER_EMBED_API_KEY", "k")
    assert mod._embed_base_url().rstrip("/") == "http://127.0.0.1:9"
    assert mod._embed_headers()["Authorization"] == "Bearer k"


# ---------------------------------------------------------------------------
# bootstrap_beast
# ---------------------------------------------------------------------------

def test_bootstrap_smoke_eval_uses_its_own_model_and_directory(tmp_path, monkeypatch):
    mod = load_script("bootstrap_beast")
    if not (REPO / "evaluation" / "agent_eval_set_200.json").exists():
        pytest.skip("eval set not present")
    out = tmp_path / "smoke"
    seen = {}

    def fake_run(cmd, timeout=None, **kwargs):
        seen["cmd"] = [str(c) for c in cmd]
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_results.json").write_text(
            json.dumps([{"passed": True}, {"passed": False}]), encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(mod, "_run", fake_run)
    summary = mod.run_eval_smoke(max_questions=2, model="some-model", output_dir=out)
    assert summary == {"total": 2, "passed": 1, "pass_rate": 0.5}
    cmd = seen["cmd"]
    assert Path(cmd[1]) == SCRIPTS / "run_eval_local.py"
    assert cmd[cmd.index("--model") + 1] == "some-model"
    assert cmd[cmd.index("--output-dir") + 1] == str(out)
    assert cmd[cmd.index("--endpoint") + 1] == mod.OLLAMA_ENDPOINT
    assert "--no-resume" in cmd


def test_bootstrap_models_and_endpoint_follow_the_environment(monkeypatch):
    monkeypatch.setenv("JCODER_BOOTSTRAP_MODEL", "my-chat")
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9")
    mod = load_script("bootstrap_beast", fresh=True)
    assert mod.CHAT_MODEL == "my-chat"
    assert mod.OLLAMA_ENDPOINT.rstrip("/") == "http://127.0.0.1:9"
    monkeypatch.delenv("JCODER_BOOTSTRAP_MODEL")
    monkeypatch.delenv("JCODER_OLLAMA_ENDPOINT")
    assert load_script("bootstrap_beast", fresh=True).CHAT_MODEL == "phi4:14b-q4_K_M"


# ---------------------------------------------------------------------------
# approve_module / ingest_commentary_live
# ---------------------------------------------------------------------------

class _FakeFtsBuilder:
    instances = []

    def __init__(self, path, *args, **kwargs):
        self.path = Path(path)
        assert self.path.parent.is_dir(), "index directory must exist before the builder opens"
        self.added = []
        _FakeFtsBuilder.instances.append(self)

    def add_code(self, text, source_id, language="python"):
        self.added.append(source_id)
        return 1

    def finish(self):
        self.path.write_bytes(b"fts5")
        return (len(self.added), len(self.added), 0.0)


@pytest.fixture
def fake_fts_builder():
    _FakeFtsBuilder.instances = []
    return _FakeFtsBuilder


def test_review_packet_only_approves_its_own_module(tmp_path, monkeypatch):
    mod = load_script("approve_module")
    monkeypatch.setattr(mod, "REVIEW_DIR", tmp_path)
    (tmp_path / "chunker.json").write_text(json.dumps({
        "module": "src/chunk/chunker.py", "repo": "CorpusForge_Dev", "decision": "approved",
    }), encoding="utf-8")
    (tmp_path / "legacy.json").write_text(json.dumps({"decision": "rejected"}), encoding="utf-8")

    assert mod.get_review_decision("CorpusForge_Dev/src/chunk/chunker.py") == "approved"
    assert mod.get_review_decision("CorpusForge_Dev\\src\\chunk\\chunker.py") == "approved"
    other = mod.get_review_decision("HybridRAG_V2_Dev3/src/ingest/chunker.py")
    assert other.startswith("review_packet_is_for:")
    assert mod.get_review_decision("AnyRepo/src/legacy.py") == "rejected"
    assert mod.get_review_decision("AnyRepo/src/unknown.py") == "no_review_packet"


def test_approved_index_skips_modules_changed_after_approval(tmp_path, monkeypatch, fake_fts_builder):
    mod = load_script("approve_module")
    repo = tmp_path / "RepoA"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "same.py").write_bytes(b"x = 1\r\n")
    (repo / "src" / "changed.py").write_text("y = 2\n", encoding="utf-8")
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    monkeypatch.setattr(mod, "REPOS", {"RepoA": repo})
    monkeypatch.setattr(mod, "SEEN_FILE", index_dir / "commentary_seen.json")
    monkeypatch.setattr(mod, "APPROVED_FTS5", index_dir / "jcoder_approved.fts5.db")
    monkeypatch.setattr(mod, "APPROVED_FAISS", index_dir / "jcoder_approved.faiss")
    monkeypatch.setattr(mod, "APPROVED_META", index_dir / "jcoder_approved_meta.json")
    monkeypatch.setattr(mod, "ASTIndexBuilder", fake_fts_builder)
    # never load the embedding model in a test
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    # line endings do not change the hash (the watcher reads with universal newlines)
    assert mod.current_hash("RepoA/src/same.py") == mod.content_hash("x = 1\n")
    assert mod.current_hash("RepoA/src/missing.py") == ""
    mod.save_seen({
        "RepoA/src/same.py": {"status": "approved",
                              "approved_hash": mod.current_hash("RepoA/src/same.py")},
        "RepoA/src/changed.py": {"status": "approved",
                                 "approved_hash": mod.content_hash("y = 1\n")},
        "RepoA/src/unreviewed.py": {"status": "unreviewed", "hash": "x"},
    })
    mod.rebuild_approved()
    assert fake_fts_builder.instances[-1].added == ["RepoA/src/same.py"]


def _commentary_module(tmp_path, monkeypatch, fake_fts_builder, make_dir: bool):
    mod = load_script("ingest_commentary_live")
    repo = tmp_path / "RepoA"
    (repo / "src").mkdir(parents=True)
    index_dir = tmp_path / "indexes"
    unreviewed = index_dir / "unreviewed"
    if make_dir:
        unreviewed.mkdir(parents=True)
    monkeypatch.setattr(mod, "REPOS", {"RepoA": repo})
    monkeypatch.setattr(mod, "DATA_DIR", index_dir)
    monkeypatch.setattr(mod, "SEEN_FILE", index_dir / "commentary_seen.json")
    monkeypatch.setattr(mod, "UNREVIEWED_DIR", unreviewed)
    monkeypatch.setattr(mod, "UNREVIEWED_FTS5", unreviewed / "jcoder_unreviewed.fts5.db")
    monkeypatch.setattr(mod, "UNREVIEWED_FAISS", unreviewed / "jcoder_unreviewed.faiss")
    monkeypatch.setattr(mod, "UNREVIEWED_META", unreviewed / "jcoder_unreviewed_meta.json")
    monkeypatch.setattr(mod, "ASTIndexBuilder", fake_fts_builder)
    return mod, repo, index_dir


def _commented_source(tag: str) -> str:
    return f"# WHY: {tag}\n" + "def run():\n    return 1\n" * 8


def test_commentary_watcher_keeps_approvals_made_while_it_runs(tmp_path, monkeypatch, fake_fts_builder):
    mod, repo, index_dir = _commentary_module(tmp_path, monkeypatch, fake_fts_builder, True)
    rebuilt = []
    monkeypatch.setattr(mod, "rebuild_unreviewed",
                        lambda seen, embedder: rebuilt.append(dict(seen)))
    (repo / "src" / "a.py").write_text(_commented_source("a"), encoding="utf-8")

    assert mod.poll_once(None, False) is True
    assert mod.poll_once(None, False) is False  # nothing changed
    seen = read_json(index_dir / "commentary_seen.json")
    assert seen["RepoA/src/a.py"]["status"] == "unreviewed"

    # approve_module.py (another process) approves a.py while the watcher runs
    seen["RepoA/src/a.py"]["status"] = "approved"
    (index_dir / "commentary_seen.json").write_text(json.dumps(seen), encoding="utf-8")

    (repo / "src" / "b.py").write_text(_commented_source("b"), encoding="utf-8")
    assert mod.poll_once(None, False) is True
    seen = read_json(index_dir / "commentary_seen.json")
    assert seen["RepoA/src/a.py"]["status"] == "approved"  # used to be reverted
    assert seen["RepoA/src/b.py"]["status"] == "unreviewed"
    assert len(rebuilt) == 2


def test_commentary_rebuild_on_a_fresh_checkout(tmp_path, monkeypatch, fake_fts_builder):
    mod, repo, index_dir = _commentary_module(tmp_path, monkeypatch, fake_fts_builder, False)
    (repo / "src" / "a.py").write_text(_commented_source("a"), encoding="utf-8")
    seen = {"RepoA/src/a.py": {"hash": "h", "status": "unreviewed"}}
    # the fake builder asserts that the directory exists when it is opened
    assert mod.rebuild_unreviewed(seen, None) == (None, [])
    assert mod.UNREVIEWED_FTS5.exists()
    assert not mod.UNREVIEWED_FAISS.exists()


def test_commentary_rebuild_without_embedder_keeps_the_vector_index(tmp_path, monkeypatch, fake_fts_builder):
    mod, repo, index_dir = _commentary_module(tmp_path, monkeypatch, fake_fts_builder, True)
    (repo / "src" / "a.py").write_text(_commented_source("a"), encoding="utf-8")
    mod.UNREVIEWED_FAISS.write_bytes(b"previous vectors")
    mod.UNREVIEWED_META.write_text('[{"source": "old"}]', encoding="utf-8")
    seen = {"RepoA/src/a.py": {"hash": "h", "status": "unreviewed"}}

    assert mod.rebuild_unreviewed(seen, None) == (None, [])
    assert mod.UNREVIEWED_FAISS.read_bytes() == b"previous vectors"  # used to become empty
    assert read_json(mod.UNREVIEWED_META) == [{"source": "old"}]
    assert fake_fts_builder.instances[-1].added == ["RepoA/src/a.py"]


def test_commentary_lock_works_before_the_index_directory_exists(tmp_path, monkeypatch):
    mod = load_script("ingest_commentary_live")
    monkeypatch.setattr(mod, "LOCK_FILE", tmp_path / "not_yet" / "ingest.lock")
    try:
        assert mod.acquire_lock() is True
    finally:
        fd = getattr(mod, "_lock_fd", None)
        if fd:
            fd.close()
            mod._lock_fd = None


@pytest.mark.parametrize("name", ["approve_module", "ingest_commentary_live"])
def test_commentary_repos_follow_the_environment(name, tmp_path, monkeypatch):
    monkeypatch.setenv("JCODER_CORPUSFORGE_DEV_REPO", str(tmp_path / "cf"))
    monkeypatch.setenv("JCODER_HYBRIDRAG_DEV_REPO", str(tmp_path / "hr"))
    monkeypatch.setenv("JCODER_INDEX_DIR", str(tmp_path / "idx"))
    mod = load_script(name, fresh=True)
    assert set(map(Path, dict(mod.REPOS).values())) == {tmp_path / "cf", tmp_path / "hr"}
    assert mod.DATA_DIR == tmp_path / "idx"
    assert not (tmp_path / "idx").exists()
    monkeypatch.delenv("JCODER_INDEX_DIR")
    assert load_script(name, fresh=True).DATA_DIR == REPO / "data" / "indexes"


# ---------------------------------------------------------------------------
# Broken imports / entry points
# ---------------------------------------------------------------------------

def test_download_rfc_exports_the_entry_point_download_all_imports():
    assert "download_rfc" in top_level_function_names("download_rfc")
    source = (SCRIPTS / "download_all.py").read_text(encoding="utf-8")
    assert re.search(r"from\s+(scripts\.)?download_rfc\s+import\s+download_rfc", source)


@pytest.mark.parametrize("script, module, name", [
    ("parallel_sanitize_se", "ingestion.sanitizer_archives", "MAGIC_7Z"),
    ("evolve_prompts", "agent.prompts", "CODE_GROUNDED_PROMPT"),
])
def test_script_imports_names_that_exist(script, module, name):
    tree = ast.parse((SCRIPTS / f"{script}.py").read_text(encoding="utf-8"))
    imported = {(n.module, a.name) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names}
    assert (module, name) in imported
    assert hasattr(importlib.import_module(module), name)
    # every name these scripts take from the same package must exist too
    package = module.split(".")[0]
    for mod_name, attr in sorted(i for i in imported if i[0] and i[0].startswith(package + ".")):
        assert hasattr(importlib.import_module(mod_name), attr), f"{mod_name}.{attr}"


def test_weekly_update_launcher_is_location_independent():
    text = (SCRIPTS / "run_weekly_subject_update.cmd").read_text(encoding="ascii")
    assert "%~dp0" in text
    assert not re.search(r"(?i)\b[a-z]:\\", text)
    ps1 = (SCRIPTS / "install_qlora_deps.ps1").read_text(encoding="utf-8")
    assert "param(" in ps1 and "JCODER_QLORA_VENV" in ps1 and "$PSScriptRoot" in ps1
    assert not re.search(r"(?i)[a-z]:\\Users\\", ps1)


# ---------------------------------------------------------------------------
# Model / endpoint defaults that used to be hardcoded
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, old_model", [
    ("run_neutral_eval", "qwen3.6:27b-q4_K_M"),
    ("run_blind_head2head", "qwen3.6:27b-q4_K_M"),
    ("rag_canary_eval", "phi4:14b-q4_K_M"),
    ("flywheel_experiment", "phi4:14b-q4_K_M"),
    ("procedural_challenges", "phi4:14b-q4_K_M"),
    ("learning_cycle", "phi4:14b-q4_K_M"),
])
def test_chat_model_and_endpoint_defaults_are_overridable(name, old_model, monkeypatch):
    monkeypatch.delenv("JCODER_EVAL_MODEL", raising=False)
    monkeypatch.delenv("JCODER_OLLAMA_ENDPOINT", raising=False)
    mod = load_script(name, fresh=True)
    assert mod.DEFAULT_MODEL == old_model
    assert mod.OLLAMA_ENDPOINT == "http://localhost:11434"

    monkeypatch.setenv("JCODER_EVAL_MODEL", "other-model")
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9/")
    mod = load_script(name, fresh=True)
    assert mod.DEFAULT_MODEL == "other-model"
    assert mod.OLLAMA_ENDPOINT == "http://127.0.0.1:9"


class _FakeHttpResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _fake_httpx(payload, seen):
    def post(url, json=None, timeout=None, **kwargs):
        seen.append({"url": url, "json": json})
        return _FakeHttpResponse(payload)
    return types.SimpleNamespace(post=post)


def test_neutral_eval_query_uses_overrides_and_strips_reasoning(monkeypatch):
    monkeypatch.setenv("JCODER_EVAL_MODEL", "other-model")
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9")
    mod = load_script("run_neutral_eval", fresh=True)
    seen = []
    payload = {"message": {"content": "<think>```python\nwrong()\n```</think>\n" + GOOD_ANSWER}}
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx(payload, seen))
    answer = mod._query_qwen("write f")
    assert answer.strip() == GOOD_ANSWER
    assert seen[0]["url"] == "http://127.0.0.1:9/api/chat"
    assert seen[0]["json"]["model"] == "other-model"
    mod._query_qwen("write f", model="explicit")
    assert seen[1]["json"]["model"] == "explicit"


def test_head2head_query_uses_overrides_and_strips_reasoning(monkeypatch):
    monkeypatch.setenv("JCODER_EVAL_MODEL", "other-model")
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9")
    mod = load_script("run_blind_head2head", fresh=True)
    seen = []
    payload = {"message": {"content": "<think>I am the local model</think>The answer."}}
    monkeypatch.setattr(mod, "httpx", _fake_httpx(payload, seen))
    assert mod._query_qwen("q").strip() == "The answer."
    assert seen[0]["url"] == "http://127.0.0.1:9/api/chat"
    assert seen[0]["json"]["model"] == "other-model"
    mod._query_qwen("q", model="m2", endpoint="http://127.0.0.1:10/")
    assert seen[1]["url"] == "http://127.0.0.1:10/api/chat"
    assert seen[1]["json"]["model"] == "m2"


def test_canary_eval_query_uses_overrides_and_strips_reasoning(monkeypatch):
    monkeypatch.setenv("JCODER_EVAL_MODEL", "other-model")
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9")
    mod = load_script("rag_canary_eval", fresh=True)
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(
                {"response": "<think>the canary ZEBRA-42 might fit</think>I do not know."}).encode()

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    answer = mod.query_ollama("what is the canary?")
    assert "ZEBRA-42" not in answer and "I do not know." in answer
    assert seen["url"] == "http://127.0.0.1:9/api/generate"
    assert seen["body"]["model"] == "other-model"


def test_learning_cycle_judge_score_ignores_digits_in_reasoning(monkeypatch):
    monkeypatch.delenv("JCODER_EVAL_MODEL", raising=False)
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9")
    mod = load_script("learning_cycle", fresh=True)
    seen = []
    monkeypatch.setitem(sys.modules, "httpx",
                        _fake_httpx({"response": "<think>3 or maybe 9 ?</think>7"}, seen))
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.7
    assert seen[0]["url"] == "http://127.0.0.1:9/api/generate"
    assert seen[0]["json"]["model"] == "phi4:14b-q4_K_M"


# ---------------------------------------------------------------------------
# Machine paths that used to be hardcoded
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["generate_git_eval", "mine_git_curriculum"])
def test_mined_repo_paths_are_relative_to_the_checkout(name, tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("JCODER_REPO_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("JCODER_REPO_CORPUSFORGE", str(tmp_path / "cf"))
    mod = load_script(name, fresh=True)
    if name == "generate_git_eval":
        paths = dict(mod.REPO_PATHS)
    else:
        paths = {r["name"]: r["path"] for r in mod.REPOS}
    assert len(paths) == 8
    assert Path(paths["jcoder"]) == REPO
    assert Path(paths["corpusforge"]) == tmp_path / "cf"
    assert Path(paths["side_hustle"]) == REPO.parent / "Side Hustle RAG Business"
    assert Path(paths["hybridrag_v2"]) == Path(REPO.anchor) / "HybridRAG_V2_Dev2"


def test_side_hustle_audit_defaults_derive_from_the_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("SIDE_HUSTLE_ROOT", raising=False)
    monkeypatch.delenv("JCODER_ROOT", raising=False)
    mod = load_script("audit_side_hustle_sync", fresh=True)
    assert mod.DEFAULT_JCODER_ROOT == REPO
    assert mod.DEFAULT_SIDE_HUSTLE_ROOT == REPO.parent / "Side Hustle RAG Business"
    monkeypatch.setenv("JCODER_ROOT", str(tmp_path))
    assert load_script("audit_side_hustle_sync", fresh=True).DEFAULT_JCODER_ROOT == tmp_path


def test_war_room_default_is_the_current_users_home(tmp_path, monkeypatch):
    monkeypatch.delenv("WAR_ROOM_DIR", raising=False)
    mod = load_script("war_room_staleness_check", fresh=True)
    assert mod.WAR_ROOM == Path.home() / ".ai_handoff"
    monkeypatch.setenv("WAR_ROOM_DIR", str(tmp_path))
    assert load_script("war_room_staleness_check", fresh=True).WAR_ROOM == tmp_path


def test_refactor_probe_targets_and_model_are_overridable(tmp_path, monkeypatch):
    monkeypatch.setenv("JCODER_HYBRIDRAG_DEV_REPO", str(tmp_path / "hr"))
    monkeypatch.setenv("JCODER_CORPUSFORGE_DEV_REPO", str(tmp_path / "cf"))
    monkeypatch.setenv("JCODER_PROBE_MODEL", "probe-model")
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9/")
    mod = load_script("run_jcoder_thinking_refactor_probe", fresh=True)
    assert mod.MODEL == "probe-model"
    assert mod.ENDPOINT == "http://127.0.0.1:9"
    assert len(mod.TARGETS) == 6
    assert {t.repo_root for t in mod.TARGETS} == {tmp_path / "hr", tmp_path / "cf"}
    assert mod.TARGETS[0].path == tmp_path / "hr" / "src" / "query" / "aggregation_executor.py"

    monkeypatch.delenv("JCODER_PROBE_MODEL")
    monkeypatch.delenv("JCODER_OLLAMA_ENDPOINT")
    mod = load_script("run_jcoder_thinking_refactor_probe", fresh=True)
    assert mod.MODEL == "jcoder-qwen27b-r2"
    assert mod.ENDPOINT == "http://localhost:11434"


# ---------------------------------------------------------------------------
# evolve_prompts
# ---------------------------------------------------------------------------

def test_evolve_failure_examples_read_the_real_telemetry_schema(tmp_path):
    from core.telemetry import TelemetryStore

    mod = load_script("evolve_prompts")
    db = tmp_path / "telemetry" / "agent_events.db"
    store = TelemetryStore(db_path=str(db))  # creates the real query_events table
    store.close()
    conn = sqlite3.connect(str(db))
    conn.executemany(
        "INSERT INTO query_events (query_id, query_text, timestamp, answer_snippet, confidence) "
        "VALUES (?, ?, ?, ?, ?)",
        [("1", "weak question", 2.0, "bad answer", 0.1),
         ("2", "fine question", 1.0, "good answer", 0.9)])
    conn.commit()
    conn.close()
    # selecting "query, answer" raised "no such column", swallowed -> always []
    assert mod._load_failure_examples(str(db)) == [
        {"query": "weak question", "bad_answer": "bad answer"}]

    empty = tmp_path / "empty.db"
    sqlite3.connect(str(empty)).close()
    assert mod._load_failure_examples(str(empty)) == []
    assert mod._load_failure_examples(str(tmp_path / "missing.db")) == []


def test_evolve_run_uses_llm_config_and_current_result_fields(tmp_path, monkeypatch):
    import core.config
    import core.prompt_evolver as prompt_evolver
    import core.runtime

    mod = load_script("evolve_prompts")
    home = tmp_path / "home"
    monkeypatch.setenv("JCODER_HOME", str(home))
    seen = {}

    class FakeRuntime:
        def __init__(self, config, timeout=120):
            seen["config"] = config
            seen["closed"] = False

        def generate(self, **kwargs):
            return "answer"

        def close(self):
            seen["closed"] = True

    class FakeEvolver:  # like the real one: no close()
        def __init__(self, runtime, eval_fn, db_path):
            seen["lineage_db"] = db_path

        def evolve(self, seed_prompt, eval_queries, max_generations,
                   evals_per_candidate, failure_examples):
            seen["failures"] = failure_examples
            champion = prompt_evolver.PromptCandidate(
                prompt_id="p1", text="BEST PROMPT", generation=1,
                mutation_type="rephrase", avg_score=0.75)
            return prompt_evolver.EvolutionResult(
                champion=champion, generations_run=max_generations, total_candidates=9,
                total_evaluations=27, score_history=[0.5, 0.75])

    def fake_failures(path, limit=20):
        seen["telemetry_db"] = path
        return [{"query": "q", "bad_answer": "a"}]

    # the real JCoderConfig has .llm and no .model
    monkeypatch.setattr(core.config, "load_config",
                        lambda *a, **k: types.SimpleNamespace(llm="LLM-CONFIG"))
    monkeypatch.setattr(core.runtime, "Runtime", FakeRuntime)
    monkeypatch.setattr(prompt_evolver, "PromptEvolver", FakeEvolver)
    monkeypatch.setattr(mod, "_load_failure_examples", fake_failures)
    eval_set = tmp_path / "eval.json"
    eval_set.write_text(json.dumps([{"question": f"q{i}"} for i in range(3)]), encoding="utf-8")

    report = mod.run_evolution(str(eval_set), generations=2, output_dir=str(tmp_path / "out"))

    assert seen["config"] == "LLM-CONFIG"
    assert seen["closed"] is True
    assert Path(seen["lineage_db"]) == home / "_prompt_evo" / "lineage.db"
    assert Path(seen["telemetry_db"]) == home / "_telemetry" / "agent_events.db"
    assert seen["failures"] == [{"query": "q", "bad_answer": "a"}]
    assert report["champion_prompt"] == "BEST PROMPT"
    assert report["champion_score"] == 0.75
    assert report["total_candidates"] == 9 and report["total_evaluations"] == 27
    assert report["champion_mutation"] == "rephrase"
    assert [p.read_text(encoding="utf-8") for p in (tmp_path / "out").glob("champion_*.txt")] == [
        "BEST PROMPT"]
    assert len(list((tmp_path / "out").glob("evolution_*.json"))) == 1


def test_evolve_and_adversarial_use_attributes_that_exist():
    """The names these scripts take from core objects exist on disk today."""
    import dataclasses

    from core.adversarial_self_play import AdversarialSelfPlay, SelfPlayResult
    from core.config import JCoderConfig
    from core.prompt_evolver import EvolutionResult, PromptEvolver

    assert "llm" in {f.name for f in dataclasses.fields(JCoderConfig)}
    result_fields = {f.name for f in dataclasses.fields(EvolutionResult)}
    session_fields = {f.name for f in dataclasses.fields(SelfPlayResult)}
    for name, owner_fields, var in (("evolve_prompts", result_fields, "result"),
                                    ("adversarial_training", session_fields, "result")):
        tree = ast.parse((SCRIPTS / f"{name}.py").read_text(encoding="utf-8"))
        used = {n.attr for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id == var}
        assert used <= owner_fields, f"{name}: {var}.{sorted(used - owner_fields)} does not exist"
        config_attrs = {n.attr for n in ast.walk(tree)
                        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                        and n.value.id == "config"}
        assert config_attrs <= {f.name for f in dataclasses.fields(JCoderConfig)}
        for var_name, cls in (("evolver", PromptEvolver), ("self_play", AdversarialSelfPlay)):
            called = {n.func.attr for n in ast.walk(tree)
                      if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                      and isinstance(n.func.value, ast.Name) and n.func.value.id == var_name}
            assert all(hasattr(cls, m) for m in called), f"{name}: {var_name}.{sorted(called)}"


# ---------------------------------------------------------------------------
# adversarial_training
# ---------------------------------------------------------------------------

class _ScriptedRuntime:
    """Enough of core.runtime.Runtime for the self-play generators and judges."""

    def __init__(self, *args, **kwargs):
        self.closed = False
        self.config = args[0] if args else None

    def generate(self, question="", context_chunks=None, system_prompt="", **kwargs):
        if "evaluator" in (system_prompt or ""):
            return "8"  # the judge's 0-10 verdict
        return "Q: What does process_items return?\nA: It returns the transformed valid items."

    def close(self):
        self.closed = True


CODE_CHUNK = {"content": "def process_items(items):\n    return [i for i in items if i]\n",
              "source_path": "core/processor.py"}


def test_adversarial_game_filter_runs_only_that_game(tmp_path):
    from core.adversarial_self_play import AdversarialSelfPlay

    mod = load_script("adversarial_training")
    db = tmp_path / "games.db"
    self_play = AdversarialSelfPlay(runtime=_ScriptedRuntime(), answer_fn=lambda q: "an answer",
                                    db_path=str(db))
    mod._restrict_to_game(self_play, "hardness")
    assert self_play._gen_trick_challenge(CODE_CHUNK, 0.5) is None
    assert self_play._gen_ambiguity_challenge(CODE_CHUNK, 0.5) is None

    result = self_play.play_session([CODE_CHUNK], rounds_per_game=2)
    conn = sqlite3.connect(str(db))
    games = [r[0] for r in conn.execute("SELECT game FROM challenges")]
    conn.close()
    assert games == ["hardness", "hardness"]
    assert result.total_challenges == 2 and result.failed_rounds == 0

    untouched = AdversarialSelfPlay(runtime=_ScriptedRuntime(), answer_fn=lambda q: "a",
                                    db_path=str(tmp_path / "other.db"))
    mod._restrict_to_game(untouched, None)
    assert "_gen_trick_challenge" not in vars(untouched)
    with pytest.raises(ValueError):
        mod._restrict_to_game(untouched, "chess")
    with pytest.raises(RuntimeError):
        mod._restrict_to_game(object(), "trick")


def test_adversarial_run_wires_config_game_and_paths(tmp_path, monkeypatch):
    import core.adversarial_self_play as self_play_mod
    import core.config
    import core.runtime

    mod = load_script("adversarial_training")
    home = tmp_path / "home"
    monkeypatch.setenv("JCODER_HOME", str(home))
    monkeypatch.chdir(tmp_path)  # no ./data here: the synthetic chunks are used
    seen = {}

    class FakeRuntime(_ScriptedRuntime):
        def __init__(self, config, timeout=120):
            super().__init__(config)
            seen["runtime"] = self

    class FakeSelfPlay:  # like the real one: no close()
        def __init__(self, runtime, answer_fn, db_path):
            seen["games_db"] = db_path
            seen["self_play"] = self

        def _gen_hardness_challenge(self, chunk, difficulty):
            return "hardness"

        def _gen_trick_challenge(self, chunk, difficulty):
            return "trick"

        def _gen_ambiguity_challenge(self, chunk, difficulty):
            return "ambiguity"

        def play_session(self, code_chunks, rounds_per_game=5, difficulty_start=0.3):
            seen["generated"] = [self._gen_hardness_challenge({}, 0.1),
                                 self._gen_trick_challenge({}, 0.1),
                                 self._gen_ambiguity_challenge({}, 0.1)]
            return self_play_mod.SelfPlayResult(
                total_challenges=1, correct=0, accuracy=0.0,
                weakness_report={"missed_refusal": 1},
                hardest_failures=[{
                    "challenge_id": "c1", "answer_snippet": "made-up answer",
                    "failure_mode": "missed_refusal", "game": "trick",
                    "question": "What does the frobnicate() helper return?",
                    "expected_behavior": "Refuse: there is no frobnicate() helper in the code.",
                }])

        def weakness_analysis(self, limit=50):
            return {"weaknesses": []}

    monkeypatch.setattr(core.config, "load_config",
                        lambda *a, **k: types.SimpleNamespace(llm="LLM-CONFIG"))
    monkeypatch.setattr(core.runtime, "Runtime", FakeRuntime)
    monkeypatch.setattr(self_play_mod, "AdversarialSelfPlay", FakeSelfPlay)

    report = mod.run_adversarial_training(rounds_per_game=1, game_filter="trick",
                                          output_dir=str(tmp_path / "out"))

    assert seen["runtime"].config == "LLM-CONFIG"
    assert seen["runtime"].closed is True
    assert Path(seen["games_db"]) == home / "_self_play" / "games.db"
    assert seen["generated"] == [None, "trick", None]  # --game was ignored before
    assert report["total_challenges"] == 1
    assert len(list((tmp_path / "out").glob("adversarial_*.json"))) == 1
    # the experience store was opened where the CLI keeps it (it used to
    # raise TypeError, swallowed); the low-confidence record is rejected by
    # the store's own gate, and that is what gets reported
    assert (home / "_experience" / "agent_replay.db").exists()
    assert not (tmp_path / "_experience").exists()


def test_adversarial_failures_are_offered_with_question_and_expected_behavior(tmp_path):
    mod = load_script("adversarial_training")
    db = tmp_path / "replay.db"
    expected = ("Call sorted(items, key=len) and return the new list; "
                "do not mutate the argument in place.")
    failures = [
        {"challenge_id": "c1", "failure_mode": "wrong_answer", "answer_snippet": "items.sort()",
         "question": "How should sort_by_length(items) order its result?",
         "expected_behavior": expected},
        # record from before core added the question: nothing usable to store
        {"challenge_id": "c2", "failure_mode": "wrong_answer", "answer_snippet": "x"},
    ]
    # default confidence (0.1) is below the store's min_confidence: honest count
    assert mod._feed_failures_to_experience(failures, db_path=str(db)) == 0
    assert mod._feed_failures_to_experience(failures, db_path=str(db), confidence=0.9) == 1
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT exp_id, query, answer FROM experiences").fetchall()
    conn.close()
    assert rows == [("adversarial_c1",
                     "[ADVERSARIAL:wrong_answer] How should sort_by_length(items) order its result?",
                     expected)]
    # nothing usable: the store is not even opened
    assert mod._feed_failures_to_experience(failures[1:], db_path=str(tmp_path / "no.db")) == 0
    assert not (tmp_path / "no.db").exists()


# ---------------------------------------------------------------------------
# build_fts5_indexes
# ---------------------------------------------------------------------------

DOCS = {
    "sorting.md": "## Sorting\n\nUse sorted() with a key function to order records by a field.\n",
    "caching.md": "## Caching\n\nAn LRU cache evicts the entry that was used least recently.\n",
    "retries.md": "## Retries\n\nBack off exponentially and add jitter before trying again.\n",
}


def _fts5_builder(tmp_path, monkeypatch):
    mod = load_script("build_fts5_indexes")
    monkeypatch.setattr(mod, "CLEAN_DIR", tmp_path / "clean_source")
    monkeypatch.setattr(mod, "INDEX_DIR", tmp_path / "indexes")
    monkeypatch.setattr(mod, "DEDUP_DIR", tmp_path / "dedup_state")
    return mod


def _write_docs(tmp_path, source_name):
    src = tmp_path / "clean_source" / source_name
    src.mkdir(parents=True)
    for name, text in DOCS.items():
        (src / name).write_text(text, encoding="utf-8")


def _chunk_count(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def test_fts5_rebuild_does_not_dedup_against_its_own_previous_build(tmp_path, monkeypatch):
    mod = _fts5_builder(tmp_path, monkeypatch)
    _write_docs(tmp_path, "src_a")
    monkeypatch.setattr(mod, "SOURCE_CONFIG", {"src_a": {"index": "idx_a", "type": "docs"}})
    monkeypatch.setattr(sys, "argv", ["build_fts5_indexes.py"])
    db = tmp_path / "indexes" / "idx_a.fts5.db"

    mod.main()
    assert _chunk_count(db) == 3
    assert read_json(tmp_path / "dedup_state" / "build_dedup.json.indexes.json") == ["idx_a"]

    db.unlink()          # "delete to rebuild"
    mod.main()           # a new process: dedup state comes back from disk
    assert _chunk_count(db) == 3  # was 0: every chunk "duplicated" the deleted index


def test_fts5_new_index_is_still_deduplicated_against_existing_ones(tmp_path, monkeypatch):
    from ingestion.dedup import MinHashDedup

    mod = _fts5_builder(tmp_path, monkeypatch)
    _write_docs(tmp_path, "src_a")
    _write_docs(tmp_path, "src_b")
    persist = str(tmp_path / "dedup_state" / "build_dedup.json")

    first = MinHashDedup(num_perm=128, threshold=0.8, persist_path=persist)
    stats_a = mod.build_fts5_index("src_a", {"index": "idx_a", "type": "docs"}, dedup=first)
    mod.save_dedup_state(first, [stats_a["index"]])
    assert stats_a["chunks"] == 3

    second = MinHashDedup(num_perm=128, threshold=0.8, persist_path=persist)
    assert mod.prepare_dedup_for_rebuild(second, "idx_b") is False
    stats_b = mod.build_fts5_index("src_b", {"index": "idx_b", "type": "docs"}, dedup=second)
    assert stats_b["chunks"] == 0 and stats_b["dedup_hits"] == 3


def test_fts5_dedup_state_of_unknown_origin_is_reset_on_rebuild(tmp_path, monkeypatch):
    from ingestion.dedup import MinHashDedup

    mod = _fts5_builder(tmp_path, monkeypatch)
    _write_docs(tmp_path, "src_a")
    persist = str(tmp_path / "dedup_state" / "build_dedup.json")
    config = {"index": "idx_a", "type": "docs"}

    first = MinHashDedup(num_perm=128, threshold=0.8, persist_path=persist)
    assert mod.build_fts5_index("src_a", config, dedup=first)["chunks"] == 3
    first.save()  # state written by the old script: no manifest next to it
    (tmp_path / "indexes" / "idx_a.fts5.db").unlink()

    second = MinHashDedup(num_perm=128, threshold=0.8, persist_path=persist)
    assert second.stats().unique == 3
    stats = mod.build_fts5_index("src_a", config, dedup=second)
    assert stats["chunks"] == 3 and stats["dedup_hits"] == 0
    # the reset was persisted before the build, together with an empty manifest
    assert read_json(persist + ".indexes.json") == []
    # an in-memory dedup (no state file) is left alone
    memory_only = MinHashDedup(num_perm=128, threshold=0.8)
    memory_only.add("some text that is long enough to be registered as a chunk")
    assert mod.prepare_dedup_for_rebuild(memory_only, "idx_a") is False
    assert memory_only.stats().unique == 1


# ---------------------------------------------------------------------------
# run_document_ingest
# ---------------------------------------------------------------------------

def test_document_ingest_uses_the_configured_embedder(tmp_path, monkeypatch):
    from core.config import ModelConfig, StorageConfig, load_config

    mod = load_script("run_document_ingest")
    monkeypatch.delenv("JCODER_EMBED_MODEL", raising=False)
    configured = load_config(resolve_provider=False).embedder
    assert mod.embedder_config().name == configured.name
    assert 'name="nomic-embed-text-v2-moe"' not in (
        SCRIPTS / "run_document_ingest.py").read_text(encoding="utf-8")

    data_dir = tmp_path / "data"
    (data_dir / "raw_downloads" / "rare_formats").mkdir(parents=True)
    fake_config = types.SimpleNamespace(
        embedder=ModelConfig(name="configured-embedder", endpoint="http://127.0.0.1:9/v1",
                             dimension=512),
        storage=StorageConfig(data_dir=str(data_dir), index_dir=str(data_dir / "indexes")))
    seen = {}

    class FakeEngine:
        def __init__(self, config):
            seen["embed_config"] = config

    class FakePipeline:
        def __init__(self, embedding_engine, storage_config, batch_size, dimension):
            seen["storage"], seen["dimension"] = storage_config, dimension

        def ingest_documents(self, source_dir, index_name, hybridrag_compat):
            seen["source_dir"] = source_dir
            return types.SimpleNamespace(files_processed=0, chunks_created=0,
                                         chunks_embedded=0, errors=[])

    def fake_load_config(*args, **kwargs):
        assert kwargs.get("resolve_provider") is False  # never probe ports for an embedder
        return fake_config

    monkeypatch.setattr(mod, "load_config", fake_load_config)
    monkeypatch.setattr(mod, "EmbeddingEngine", FakeEngine)
    monkeypatch.setattr(mod, "CorpusPipeline", FakePipeline)

    mod.main()
    assert seen["embed_config"].name == "configured-embedder"
    assert seen["embed_config"].endpoint == "http://127.0.0.1:9/v1"
    assert seen["dimension"] == 512
    assert seen["storage"] is fake_config.storage
    assert Path(seen["source_dir"]) == data_dir / "raw_downloads" / "rare_formats"

    monkeypatch.setenv("JCODER_EMBED_MODEL", "override-embedder")
    assert mod.embedder_config(fake_config).name == "override-embedder"
    assert fake_config.embedder.name == "configured-embedder"  # config object not mutated


# ---------------------------------------------------------------------------
# Security items: model-written code, remote dataset code, archive
# extraction, remote-supplied file names, server bind address
# ---------------------------------------------------------------------------

_PROBE_ANSWER = (
    "Here is the function.\n\n"
    "```python\n"
    "import os\n"
    "import sys\n"
    "\n"
    "def probe():\n"
    "    try:\n"
    "        import core  # the checkout must not be importable\n"
    "        importable = True\n"
    "    except ImportError:\n"
    "        importable = False\n"
    "    return os.environ.get('QA_SECRET_TOKEN'), os.getcwd(), importable, sys.flags.isolated\n"
    "```\n"
)
_PROBE_TEST = (
    "token, cwd, importable, isolated = probe()\n"
    "assert token is None, 'caller environment leaked: %r' % (token,)\n"
    "assert importable is False, 'repo importable from model-written code'\n"
    "assert isolated == 1, 'not run with python -I'\n"
    "assert os.path.basename(cwd).startswith('jcoder_exec_'), cwd\n"
    "print('PASS')\n"
)


def test_flywheel_runs_model_code_isolated(monkeypatch):
    mod = load_script("flywheel_experiment")
    monkeypatch.setenv("QA_SECRET_TOKEN", "s3cr3t-value")
    monkeypatch.chdir(REPO)
    seen = []
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx({"response": _PROBE_ANSWER}, seen))
    challenge = mod.Challenge(
        challenge_id="qa_probe", title="Probe", description="Return the probe tuple.",
        difficulty="hard", category="qa", test_code=_PROBE_TEST, expected_function="probe",
    )
    result = mod.run_challenge(challenge, model="qa-model")
    assert seen and seen[0]["json"]["model"] == "qa-model"
    assert result["passed"] is True, result["error"]
    assert result["error"] == ""


def test_procedural_challenges_run_model_code_isolated(monkeypatch):
    mod = load_script("procedural_challenges")
    monkeypatch.setenv("QA_SECRET_TOKEN", "s3cr3t-value")
    monkeypatch.chdir(REPO)
    seen = []
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx({"response": _PROBE_ANSWER}, seen))
    challenge = mod.ProceduralChallenge(
        challenge_id="qa_probe", title="Probe", description="Return the probe tuple.",
        category="qa", difficulty=1, expected_function="probe", test_cases=_PROBE_TEST,
    )
    # use_lessons=False: the lessons index lives under data/.
    result = mod.evaluate_challenge(challenge, model="qa-model", use_lessons=False)
    assert seen and seen[0]["json"]["model"] == "qa-model"
    assert result["passed"] is True, result["error"]


def test_model_code_failures_are_still_reported(monkeypatch):
    mod = load_script("flywheel_experiment")
    answer = "```python\ndef probe():\n    raise RuntimeError('boom-from-model-code')\n```\n"
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx({"response": answer}, []))
    challenge = mod.Challenge(
        challenge_id="qa_fail", title="Probe", description="d", difficulty="hard",
        category="qa", test_code="assert probe() is None\nprint('PASS')\n", expected_function="probe",
    )
    result = mod.run_challenge(challenge, model="qa-model")
    assert result["passed"] is False
    assert "boom-from-model-code" in result["error"]


@pytest.mark.parametrize("name", [
    "run_eval_execution", "verify_unit_tests", "flywheel_experiment", "procedural_challenges",
])
def test_scripts_share_one_isolated_runner(name):
    shared = importlib.import_module("scripts.sandbox_exec")
    mod = load_script(name)
    assert mod.run_isolated is shared.run_isolated
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    assert '"-c"' not in source  # no ``python -c <model code>`` with the full environment


_PHASE6_ROWS = [{
    "question_title": "Two Sum", "difficulty": "easy",
    "question_content": "Given a list of integers, return the indices of two that add up to a target. " * 2,
    "instance_id": "org__repo-1", "org": "org", "repo": "repo", "title": "Crash on empty input",
    "body": "Calling parse() with an empty string raises IndexError instead of returning []. " * 2,
    "fix_patch": "--- a/parse.py\n+++ b/parse.py\n@@\n-    return items[0]\n+    return items[:1]\n",
    "hints": "",
}]


@pytest.fixture
def phase6(monkeypatch, tmp_path):
    """download_phase6_datasets with tmp output dirs and a fake ``datasets``."""
    monkeypatch.setenv("JCODER_INDEX_DIR", str(tmp_path / "indexes"))
    monkeypatch.setenv("JCODER_DOWNLOAD_DIR", str(tmp_path / "downloads"))
    mod = load_script("download_phase6_datasets", fresh=True)
    assert Path(mod.INDEX_DIR) == tmp_path / "indexes"
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return iter(_PHASE6_ROWS)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    return mod, calls


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes"])
def test_livecodebench_is_skipped_without_opt_in(phase6, monkeypatch, capsys, value):
    mod, calls = phase6
    if value is None:
        monkeypatch.delenv("JCODER_ALLOW_REMOTE_DATASET_CODE", raising=False)
    else:
        monkeypatch.setenv("JCODER_ALLOW_REMOTE_DATASET_CODE", value)
    result = mod.process_livecodebench()
    out = capsys.readouterr().out
    assert result == mod.SKIPPED_REMOTE_CODE
    assert calls == []  # the loader script was never requested
    assert "[SKIP]" in out and "JCODER_ALLOW_REMOTE_DATASET_CODE=1" in out
    assert "trust_remote_code" in out  # says why
    assert not (Path(mod.INDEX_DIR) / "livecodebench.fts5.db").exists()


def test_livecodebench_runs_with_opt_in(phase6, monkeypatch, capsys):
    mod, calls = phase6
    monkeypatch.setenv("JCODER_ALLOW_REMOTE_DATASET_CODE", "1")
    assert mod.process_livecodebench() is True
    (args, kwargs), = calls
    assert args == ("livecodebench/code_generation_lite",)
    assert kwargs["trust_remote_code"] is True and kwargs["streaming"] is True
    assert _chunk_count(Path(mod.INDEX_DIR) / "livecodebench.fts5.db") == 1


def test_multi_swe_bench_never_trusts_remote_code(phase6, monkeypatch, capsys):
    mod, calls = phase6
    monkeypatch.setenv("JCODER_ALLOW_REMOTE_DATASET_CODE", "1")  # even when opted in
    assert mod.process_multi_swe_bench() is True
    (args, kwargs), = calls
    assert args == ("ByteDance-Seed/Multi-SWE-bench",)
    assert "trust_remote_code" not in kwargs
    assert kwargs == {"split": "train", "streaming": True}
    assert _chunk_count(Path(mod.INDEX_DIR) / "multi_swe_bench.fts5.db") == 1
    # Only the gated LiveCodeBench call passes trust_remote_code at all.
    tree = ast.parse((SCRIPTS / "download_phase6_datasets.py").read_text(encoding="utf-8"))
    trusting = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and any(kw.arg == "trust_remote_code" for kw in node.keywords)]
    assert len(trusting) == 1
    assert trusting[0].args[0].value == "livecodebench/code_generation_lite"


def test_phase6_summary_reports_the_skip(phase6, monkeypatch, capsys):
    mod, calls = phase6
    monkeypatch.delenv("JCODER_ALLOW_REMOTE_DATASET_CODE", raising=False)
    monkeypatch.setattr(sys, "argv", ["download_phase6_datasets.py", "--only", "livecodebench"])
    mod.main()
    out = capsys.readouterr().out
    summary = [ln for ln in out.splitlines() if ln.strip().startswith("livecodebench") and ":" in ln]
    assert summary and "SKIPPED" in summary[-1] and "FAIL" not in summary[-1]
    assert calls == []


def _docs_archive(path, members):
    import tarfile
    with tarfile.open(path, "w:bz2") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_python_docs_extraction_refuses_paths_outside_destination(monkeypatch, tmp_path, capsys):
    mod = load_script("download_python_docs")
    monkeypatch.setattr(mod, "DOWNLOAD_DIR", tmp_path / "dl")
    outside = tmp_path / "outside" / "evil.txt"
    archive = tmp_path / "docs.tar.bz2"
    # An absolute member name (drive path on Windows) has no ".." and, on
    # Windows, no leading "/": the old name check let it through and the
    # unfiltered extractall wrote it outside the destination.
    _docs_archive(archive, [("docs/good.txt", b"ok"), (outside.as_posix(), b"evil")])
    extract_dir = mod._extract_archive(archive)
    assert extract_dir == tmp_path / "dl" / "extracted"
    assert (extract_dir / "docs" / "good.txt").read_bytes() == b"ok"
    assert not outside.exists()
    assert not outside.parent.exists()


def test_python_docs_extraction_refuses_links_out_of_destination(monkeypatch, tmp_path, capsys):
    import tarfile
    mod = load_script("download_python_docs")
    monkeypatch.setattr(mod, "DOWNLOAD_DIR", tmp_path / "dl")
    archive = tmp_path / "docs.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tar:
        link = tarfile.TarInfo("docs/escape")
        link.type = tarfile.SYMTYPE
        link.linkname = (tmp_path / "outside").as_posix()
        tar.addfile(link)
        payload = tarfile.TarInfo("docs/escape/evil.txt")
        payload.size = 4
        tar.addfile(payload, io.BytesIO(b"evil"))
    extract_dir = mod._extract_archive(archive)
    assert "[FAIL] Extraction failed" in capsys.readouterr().out
    assert not (tmp_path / "outside").exists()
    assert not (extract_dir / "docs" / "escape").exists()


def test_python_docs_extraction_still_extracts_a_normal_archive(monkeypatch, tmp_path, capsys):
    mod = load_script("download_python_docs")
    monkeypatch.setattr(mod, "DOWNLOAD_DIR", tmp_path / "dl")
    archive = tmp_path / "docs.tar.bz2"
    _docs_archive(archive, [("python-docs-text/library/os.txt", b"os module"),
                            ("python-docs-text/tutorial/index.txt", b"tutorial")])
    extract_dir = mod._extract_archive(archive)
    assert sorted(p.name for p in extract_dir.rglob("*.txt")) == ["index.txt", "os.txt"]
    assert "[OK] Extracted 2 .txt files" in capsys.readouterr().out


def test_wayback_timestamp_is_reduced_to_digits():
    mod = load_script("scrape_wayback_recent")
    assert mod.safe_timestamp("20261201123456") == "20261201123456"
    assert mod.safe_timestamp(20261201123456) == "20261201123456"
    assert mod.safe_timestamp("../..\\2026/12:01") == "20261201"
    assert mod.safe_timestamp("C:\\evil") == ""
    assert mod.safe_timestamp(None) == ""
    assert mod.safe_timestamp("\u0662\u0660\u0662\u0666") == ""  # non-ASCII digits
    assert mod.safe_timestamp("9" * 40) == "9" * 14


def test_wayback_file_names_stay_inside_the_target_dir(monkeypatch, tmp_path, capsys):
    mod = load_script("scrape_wayback_recent")
    monkeypatch.setattr(mod, "WAYBACK_TARGETS",
                        [{"label": "QA Site", "url": "example.invalid/*", "max": 5}])
    rows = [
        {"timestamp": "20261201123456", "url": "https://example.invalid/a/page.html", "length": "9"},
        {"timestamp": "..\\..\\..\\2026/../x", "url": "https://example.invalid/b.html", "length": "9"},
        {"timestamp": "../../evil", "url": "https://example.invalid/c.html", "length": "9"},
    ]
    monkeypatch.setattr(mod, "fetch_wayback_urls", lambda *args, **kwargs: rows)
    fetched = []

    def fake_fetch(timestamp, url, dest):
        fetched.append((timestamp, url, Path(dest)))
        return True

    monkeypatch.setattr(mod, "fetch_wayback_page", fake_fetch)
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(sleep=lambda seconds: None))
    total = mod.scrape_wayback_targets(tmp_path, weeks=1)
    target_dir = tmp_path / "wayback" / "qa_site"
    assert total == 2
    assert [timestamp for timestamp, _, _ in fetched] == ["20261201123456", "2026"]
    for _, _, dest in fetched:
        assert dest.parent == target_dir
        assert re.fullmatch(r"\d+_[A-Za-z0-9._-]+\.html", dest.name), dest.name
    out = capsys.readouterr().out
    assert "[SKIP] https://example.invalid/c.html" in out


def test_vllm_servers_listen_on_loopback_only():
    text = (SCRIPTS / "run_vllm.ps1").read_text(encoding="utf-8")
    launches = text.split("Start-Process")[1:]
    assert len(launches) == 3
    for block in launches:
        arguments = block.split(")")[0]
        assert "vllm.entrypoints.openai.api_server" in arguments
        assert re.search(r'"--host",\s*"127\.0\.0\.1"', arguments), arguments


# ---------------------------------------------------------------------------
# Provider layer for the formerly Ollama-only scripts (scripts/provider_cli.py)
# ---------------------------------------------------------------------------

TOOLS = REPO / "tools"
EDITED_TOOLS = ["build_faiss_indexes", "learning_test", "monkey_brain_test", "wiki_builder_v2"]
DETACHED_TEXT = "JCoder is detached from its model server, so nothing was sent."


def load_tool(name: str, fresh: bool = False):
    """Import tools/<name>.py under a private name (see load_script)."""
    key = f"_qa_tool_{name}"
    if not fresh and key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    real_out, real_err = sys.stdout, sys.stderr
    fake_out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    sys.stdout = fake_out
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    finally:
        if sys.stdout is not fake_out:
            try:
                sys.stdout.detach()
            except Exception:
                pass
        sys.stdout, sys.stderr = real_out, real_err
    return module


def _provider_cli():
    return importlib.import_module("scripts.provider_cli")


def _detached_error():
    import core.providers as providers
    detached = getattr(providers, "ProviderDetached", None)
    return detached() if detached is not None else providers.ProviderError(DETACHED_TEXT)


@pytest.fixture
def provider_layer(monkeypatch):
    """core.providers / agent.llm_backend with a scripted outcome, no network.

    ``state.provider`` is what resolve_provider returns (None = legacy),
    ``state.error`` is raised instead when set, ``state.backend`` is the
    backend handed out.
    """
    import agent.llm_backend as llm_backend
    import core.providers as providers

    state = types.SimpleNamespace(provider=FakeProvider(), backend=FakeBackend([]),
                                  error=None, resolved=[], selected=[])

    def resolve(name=None, config_dir=None, resolve_model=False):
        state.resolved.append(name)
        if state.error is not None:
            raise state.error
        return state.provider

    def select(name=None, config_dir=None):
        state.selected.append(name)
        if state.error is not None:
            raise state.error
        return state.provider

    monkeypatch.setattr(providers, "resolve_provider", resolve)
    monkeypatch.setattr(providers, "select_provider", select)
    monkeypatch.setattr(llm_backend, "create_backend_for",
                        lambda provider, timeout_s=None: state.backend)
    for var in ("JCODER_OLLAMA_ENDPOINT", "JCODER_EVAL_MODEL", "JCODER_PROBE_MODEL",
                "JCODER_ITERATE_MODEL", "JCODER_ITERATE_ENDPOINT", "JCODER_OLLAMA_OPENAI_URL"):
        monkeypatch.delenv(var, raising=False)
    return state


def _target(replies, model="fake-model"):
    cli = _provider_cli()
    return cli.ChatTarget(model=model, endpoint="http://127.0.0.1:9/v1",
                          backend=FakeBackend(replies, model=model), provider="fake",
                          kind="openai")


def _no_http(monkeypatch):
    """Any httpx request from here on fails the test."""
    import httpx

    def refuse(*args, **kwargs):
        raise AssertionError("the native Ollama API must not be called on the provider path")
    # Attributes of the real module, not a stand-in in sys.modules: a module
    # first imported during the test must not keep a fake httpx.
    monkeypatch.setattr(httpx, "post", refuse)
    monkeypatch.setattr(httpx, "get", refuse)


LEGACY = dict(legacy_model="old-model", legacy_endpoint="http://localhost:11434")


def test_chat_target_explicit_endpoint_is_native_ollama(provider_layer, monkeypatch, capsys):
    cli = _provider_cli()
    monkeypatch.setenv("QA_KEY", "sekret")
    target = cli.resolve_chat_target(endpoint="http://127.0.0.1:9/", api_key_env="QA_KEY", **LEGACY)
    assert target.native and target.endpoint == "http://127.0.0.1:9"
    assert target.model == "old-model"
    assert target.headers() == {"Authorization": "Bearer sekret"}
    assert provider_layer.resolved == [] and provider_layer.selected == []
    assert "native Ollama API at http://127.0.0.1:9" in capsys.readouterr().out


def test_chat_target_defaults_to_the_active_provider(provider_layer, capsys):
    cli = _provider_cli()
    target = cli.resolve_chat_target(**LEGACY)
    assert provider_layer.resolved == [None]
    assert not target.native and target.backend is provider_layer.backend
    assert (target.provider, target.model) == ("fake", "fake-model")
    assert "provider fake" in capsys.readouterr().out

    # --model renames the model on the provider path too.
    target = cli.resolve_chat_target(model="other", provider="named", **LEGACY)
    assert provider_layer.resolved[-1] == "named"
    assert target.model == "other" and provider_layer.backend.model == "other"


def test_chat_target_environment_endpoint_and_flag_order(provider_layer, monkeypatch):
    cli = _provider_cli()
    monkeypatch.setenv("QA_ENDPOINT", "http://127.0.0.1:7")
    monkeypatch.setenv("QA_MODEL", "env-model")
    env = dict(endpoint_env="QA_ENDPOINT", model_env="QA_MODEL", announce=False, **LEGACY)

    target = cli.resolve_chat_target(**env)
    assert target.native and target.endpoint == "http://127.0.0.1:7"
    assert target.model == "env-model"
    assert provider_layer.resolved == []        # no probing
    assert provider_layer.selected == [None]    # but the detached state was read

    # A --provider flag beats the ambient endpoint variable.
    target = cli.resolve_chat_target(provider="named", **env)
    assert not target.native and provider_layer.resolved == ["named"]


def test_chat_target_legacy_provider_keeps_the_old_default(provider_layer):
    cli = _provider_cli()
    provider_layer.provider = None
    target = cli.resolve_chat_target(announce=False, **LEGACY)
    assert target.native
    assert (target.model, target.endpoint) == ("old-model", "http://localhost:11434")


def test_provider_error_is_printed_and_exits_2(provider_layer, capsys):
    cli = _provider_cli()
    provider_layer.error = _detached_error()
    with pytest.raises(SystemExit) as exc:
        cli.resolve_chat_target(**LEGACY)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("JCoder is detached")
    assert "Model server" not in captured.out  # nothing was chosen instead


def test_detached_beats_an_ambient_endpoint_but_not_an_explicit_flag(provider_layer, monkeypatch, capsys):
    cli = _provider_cli()
    provider_layer.error = _detached_error()
    monkeypatch.setenv("QA_ENDPOINT", "http://127.0.0.1:7")
    with pytest.raises(SystemExit) as exc:
        cli.resolve_chat_target(endpoint_env="QA_ENDPOINT", **LEGACY)
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")
    # --endpoint is a one-off choice, like --provider NAME.
    target = cli.resolve_chat_target(endpoint="http://127.0.0.1:8", announce=False, **LEGACY)
    assert target.native and target.endpoint == "http://127.0.0.1:8"


def test_provider_failure_exit_codes(capsys):
    import core.providers as providers
    cli = _provider_cli()
    with pytest.raises(SystemExit) as exc:
        cli.provider_failure_exit(providers.ProviderError("profile x has no key"), "x")
    assert exc.value.code == 2
    assert capsys.readouterr().err.strip() == "profile x has no key"
    with pytest.raises(SystemExit) as exc:
        cli.provider_failure_exit(RuntimeError("boom"), "x")
    assert exc.value.code == 1
    assert "[FAIL] Provider 'x' is not usable: boom" in capsys.readouterr().out


def test_chat_target_complete_sends_one_turn_and_strips_reasoning():
    target = _target(["<think>the answer is 3</think>\n7"])
    assert target.complete("score it", system="be terse", temperature=0.0, max_tokens=64) == "7"
    call = target.backend.calls[0]
    assert call["messages"] == [{"role": "system", "content": "be terse"},
                                {"role": "user", "content": "score it"}]
    assert (call["tools"], call["temperature"], call["max_tokens"]) == (None, 0.0, 64)


def test_openai_only_server_with_a_key_end_to_end(monkeypatch):
    """The Strata shape: OpenAI-compatible only, key required, no Ollama API."""
    from tests.sim_llm_server import SimServer

    cli = _provider_cli()
    mod = load_script("flywheel_experiment")
    monkeypatch.delenv("JCODER_PROVIDER", raising=False)
    monkeypatch.delenv("JCODER_OLLAMA_ENDPOINT", raising=False)
    monkeypatch.delenv("JCODER_EVAL_MODEL", raising=False)
    monkeypatch.delenv("JCODER_MODEL", raising=False)
    answer = "```python\ndef probe():\n    return 41 + 1\n```\n"
    with SimServer(script=[{"content": answer}], models=["sim-flash-next"],
                   api_key="sim-key") as sim:
        monkeypatch.setenv("JCODER_BASE_URL", sim.v1)
        monkeypatch.setenv("JCODER_API_KEY", "sim-key")
        target = cli.resolve_chat_target(
            legacy_model=mod.LEGACY_MODEL, legacy_endpoint=mod.LEGACY_ENDPOINT,
            model_env="JCODER_EVAL_MODEL", endpoint_env="JCODER_OLLAMA_ENDPOINT",
            timeout_s=20, announce=False)
        try:
            assert not target.native and target.model == "sim-flash-next"
            challenge = mod.Challenge(
                challenge_id="qa_sim", title="Probe", description="Return 42.",
                difficulty="hard", category="qa", expected_function="probe",
                test_code="assert probe() == 42\nprint('PASS')\n")
            result = mod.run_challenge(challenge, chat=target)
        finally:
            target.close()
        paths = [r["path"] for r in sim.requests]
    assert result["passed"] is True, result["error"]
    assert any(p.endswith("/chat/completions") for p in paths)
    assert not any("/api/" in p or p.endswith("/embeddings") for p in paths)


@pytest.mark.parametrize("name", [
    "flywheel_experiment", "procedural_challenges", "learning_cycle", "run_neutral_eval",
    "run_blind_head2head", "rag_canary_eval", "run_jcoder_thinking_refactor_probe",
    "bootstrap_beast", "self_iterate", "autonomous_improve", "provider_cli",
])
def test_converted_scripts_do_not_resolve_a_provider_at_import(name, monkeypatch):
    import core.providers as providers

    def boom(*args, **kwargs):
        raise AssertionError("provider resolved at import time")

    monkeypatch.setattr(providers, "resolve_provider", boom)
    monkeypatch.setattr(providers, "select_provider", boom)
    load_script(name, fresh=True)


@pytest.mark.parametrize("name", EDITED_TOOLS + ["agent_eval_runner"])
def test_edited_tool_compiles(name):
    folder = REPO / "evaluation" if name == "agent_eval_runner" else TOOLS
    raw = (folder / f"{name}.py").read_bytes()
    assert not (b"\r\n" in raw and b"\n" in raw.replace(b"\r\n", b"")), "mixed line endings"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(raw.decode("utf-8"), f"{name}.py", "exec")


def test_flywheel_uses_the_provider_backend(monkeypatch):
    mod = load_script("flywheel_experiment")
    _no_http(monkeypatch)
    target = _target(["<think>plan</think>\n" + _PROBE_ANSWER])
    challenge = mod.Challenge(
        challenge_id="qa_probe", title="Probe", description="Return the probe tuple.",
        difficulty="hard", category="qa", test_code=_PROBE_TEST, expected_function="probe")
    result = mod.run_challenge(challenge, chat=target)
    assert result["passed"] is True, result["error"]
    assert target.backend.calls[0]["max_tokens"] >= 4096  # room for a reasoning model


def test_flywheel_main_stops_when_detached(provider_layer, monkeypatch, capsys):
    mod = load_script("flywheel_experiment")
    provider_layer.error = _detached_error()
    monkeypatch.setattr(mod, "run_experiment",
                        lambda *a, **k: pytest.fail("must not run when detached"))
    with pytest.raises(SystemExit) as exc:
        mod.main([])
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")


def test_flywheel_main_passes_the_target_on(provider_layer, monkeypatch):
    mod = load_script("flywheel_experiment")
    seen = {}
    monkeypatch.setattr(mod, "run_experiment",
                        lambda output_dir, chat=None: seen.update(dir=output_dir, chat=chat))
    assert mod.main(["--output-dir", "somewhere", "--model", "picked"]) == 0
    assert seen["dir"] == "somewhere"
    assert seen["chat"].backend is provider_layer.backend and seen["chat"].model == "picked"
    monkeypatch.setattr(mod, "_CHAT", None)


def test_native_ollama_errors_are_reported_not_executed(monkeypatch):
    """An HTTP error page has no "response": it must not become empty code."""
    mod = load_script("flywheel_experiment")

    class Refused(_FakeHttpResponse):
        def raise_for_status(self):
            raise RuntimeError("404 Not Found")

    monkeypatch.setitem(sys.modules, "httpx", types.SimpleNamespace(
        post=lambda *a, **k: Refused({"error": "not found"})))
    monkeypatch.setattr(mod, "_CHAT", None)
    challenge = mod.Challenge(
        challenge_id="qa", title="t", description="d", difficulty="hard", category="qa",
        test_code="print('PASS')\n", expected_function="f")
    result = mod.run_challenge(challenge, model="m")
    assert result["passed"] is False
    assert "Generation failed" in result["error"] and "404" in result["error"]


def test_procedural_uses_the_provider_backend_and_demo_asks_once(provider_layer, monkeypatch, capsys):
    mod = load_script("procedural_challenges")
    _no_http(monkeypatch)
    target = _target([_PROBE_ANSWER])
    challenge = mod.ProceduralChallenge(
        challenge_id="qa_probe", title="Probe", description="Return the probe tuple.",
        category="qa", difficulty=1, expected_function="probe", test_cases=_PROBE_TEST)
    result = mod.evaluate_challenge(challenge, use_lessons=False, chat=target)
    assert result["passed"] is True, result["error"]

    asked = []
    monkeypatch.setattr(mod, "evaluate_challenge",
                        lambda c, use_lessons=True, chat=None: asked.append((c.challenge_id, use_lessons))
                        or {"passed": True, "gen_time": 0.0, "error": ""})
    assert mod.main(["--count", "3", "--no-lessons"]) == 0
    assert len(asked) == 3 and len({cid for cid, _ in asked}) == 3  # once each, not three times
    assert all(use_lessons is False for _, use_lessons in asked)
    assert "Score: 3/3" in capsys.readouterr().out
    monkeypatch.setattr(mod, "_CHAT", None)


def test_neutral_eval_uses_the_provider_backend(provider_layer, monkeypatch, tmp_path, capsys):
    mod = load_script("run_neutral_eval")
    _no_http(monkeypatch)
    eval_set = tmp_path / "neutral.json"
    eval_set.write_text(json.dumps([{
        "id": "n1", "category": "qa", "question": "Write probe().",
        "execution_tests": {"test_code": _PROBE_TEST, "timeout_s": 60},
    }]), encoding="utf-8")
    provider_layer.backend = FakeBackend(["<think>hm</think>\n" + _PROBE_ANSWER])
    monkeypatch.setenv("QA_SECRET_TOKEN", "s3cr3t-value")
    out = tmp_path / "out"
    mod.main(["--model", "local", "--eval-set", str(eval_set), "--output-dir", str(out)])
    rows = read_json(out / "neutral_results.json")
    # The model's code ran isolated: _PROBE_TEST asserts no leaked environment.
    assert [(r["question_id"], r["passed"]) for r in rows] == [("n1", True)], rows
    prompt = provider_layer.backend.calls[0]["messages"][-1]["content"]
    assert prompt.startswith(mod.SYSTEM_PROMPT) and prompt.endswith("Write probe().")
    assert provider_layer.backend.calls[0]["temperature"] == 0
    assert mod._model_slug("qwen3.8-flash-next:iq3_s") == "qwen3_8-flash-next_iq3_s"
    monkeypatch.setattr(mod, "_CHAT", None)


def test_neutral_eval_stops_when_detached_but_other_contestants_do_not_care(
        provider_layer, monkeypatch, tmp_path, capsys):
    mod = load_script("run_neutral_eval")
    provider_layer.error = _detached_error()
    eval_set = tmp_path / "neutral.json"
    eval_set.write_text("[]", encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        mod.main(["--model", "qwen", "--eval-set", str(eval_set), "--output-dir", str(out)])
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")
    assert not out.exists()
    assert provider_layer.resolved == [None]
    # claude / codex are their own CLIs: no provider is resolved for them.
    with pytest.raises(ZeroDivisionError):  # the old empty-set summary, reached without resolving
        mod.main(["--model", "claude", "--eval-set", str(eval_set), "--output-dir", str(out)])
    assert provider_layer.resolved == [None]


def test_head2head_uses_the_provider_backend(provider_layer, monkeypatch, tmp_path, capsys):
    mod = load_script("run_blind_head2head")
    monkeypatch.setattr(mod, "httpx", types.SimpleNamespace(
        post=lambda *a, **k: pytest.fail("native Ollama API called on the provider path")))
    monkeypatch.setattr(mod, "_query_claude", lambda prompt, timeout_s=300: "claude says hi")
    verdict = {"response_a": {"correctness": 8}, "response_b": {"correctness": 6},
               "winner": "A", "reasoning": "r"}
    monkeypatch.setattr(mod, "_judge_blind", lambda q, a, b, timeout_s=300: dict(verdict))
    eval_set = write_eval_set(tmp_path / "set.json", count=2)
    provider_layer.backend = FakeBackend(["<think>t</think>\nlocal answer 1", "local answer 2"],
                                         model="sim-flash-next")
    out = tmp_path / "out"
    mod.main(["--eval-set", str(eval_set), "--output-dir", str(out)])
    rows = read_json(out / "blind_results.json")
    assert [r["local_model"] for r in rows] == ["sim-flash-next"] * 2
    assert all("qwen_score" in r for r in rows)  # result keys unchanged
    assert "sim-flash-next" in (out / "blind_report.md").read_text(encoding="utf-8")
    sent = provider_layer.backend.calls[0]["messages"][-1]["content"]
    assert sent.startswith(mod.SYSTEM_PROMPT) and sent.endswith("Answer:")

    # A second run with another model resumes, and says the rows are foreign.
    provider_layer.backend = FakeBackend([], model="another-model")
    mod.main(["--eval-set", str(eval_set), "--output-dir", str(out)])
    assert "came from another" in capsys.readouterr().out
    monkeypatch.setattr(mod, "_CHAT", None)


def test_rag_canary_uses_the_provider_backend(provider_layer, monkeypatch, capsys):
    mod = load_script("rag_canary_eval")
    target = _target(["<think>the canary phrase is X</think>\nI do not know."])
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: pytest.fail("native Ollama API called"))
    assert mod.query_ollama("q?", chat=target) == "I do not know."
    assert target.backend.calls[0]["messages"][0]["role"] == "system"
    broken = _target([RuntimeError("server went away")])
    assert mod.query_ollama("q?", chat=broken).startswith("[ERROR] server went away")

    seen = {}
    monkeypatch.setattr(mod, "run_eval", lambda model="", chat=None: seen.update(model=model, chat=chat))
    monkeypatch.setattr(mod.os, "chdir", lambda path: None)
    mod.main(["--model", "picked"])
    assert seen["model"] == "picked" and seen["chat"].backend is provider_layer.backend
    provider_layer.error = _detached_error()
    with pytest.raises(SystemExit) as exc:
        mod.main([])
    assert exc.value.code == 2
    monkeypatch.setattr(mod, "_CHAT", None)


def test_learning_cycle_judge_uses_the_provider_backend(provider_layer, monkeypatch, tmp_path, capsys):
    mod = load_script("learning_cycle")
    _no_http(monkeypatch)
    target = _target(["<think>3 or maybe 9 ?</think>\n7"])
    assert mod._llm_judge_score("q", ["some context"], ["kw"], chat=target) == 0.7
    assert target.backend.calls[0]["max_tokens"] >= 512  # not the native 5

    mod.use_chat_target(_target(["4"]))
    try:
        assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.4
    finally:
        mod.use_chat_target(None)

    # Phases that never ask the judge do not resolve a provider ...
    provider_layer.error = _detached_error()
    cycle = tmp_path / "cycle"
    mod.main(["--phases", "6", "--cycle-dir", str(cycle)])
    assert provider_layer.resolved == []
    # ... the eval phases do, and stop when JCoder is detached.
    with pytest.raises(SystemExit) as exc:
        mod.main(["--phases", "1", "--cycle-dir", str(cycle),
                  "--eval-set", str(write_eval_set(tmp_path / "set.json"))])
    assert exc.value.code == 2
    assert not (cycle / "baseline_eval.json").exists()
    assert mod._CHAT is None


def test_thinking_probe_uses_the_provider_backend(monkeypatch):
    mod = load_script("run_jcoder_thinking_refactor_probe")
    monkeypatch.setattr(mod, "httpx", types.SimpleNamespace(
        post=lambda *a, **k: pytest.fail("native Ollama API called on the provider path")))
    target = _target(["<think>kept: the probe grades stray tags</think>\nrefactor plan"])
    answer, stats = mod._query("prompt", think=False, num_predict=321, chat=target)
    assert answer.startswith("<think>")  # returned as served, on purpose
    assert target.backend.calls[0]["max_tokens"] == 321
    assert stats["prompt_tokens"] == 3 and stats["eval_tokens"] == 5
    source = (SCRIPTS / "run_jcoder_thinking_refactor_probe.py").read_text(encoding="utf-8")
    assert "resolve_chat_target(" in source
    # 3.10/3.11: no backslash inside an f-string expression.
    assert "replace('\\\\', '_')" not in source


def test_bootstrap_is_an_ollama_bootstrap_and_says_so(provider_layer, monkeypatch, capsys):
    import core.providers as providers
    mod = load_script("bootstrap_beast")
    monkeypatch.setattr(mod, "bootstrap",
                        lambda **k: pytest.fail("Ollama setup must not run for another provider"))
    monkeypatch.setattr(providers, "list_models", lambda provider, timeout=5.0: ["sim-flash-next"])
    smoke = []
    monkeypatch.setattr(mod, "run_eval_smoke",
                        lambda **k: smoke.append(k) or {"total": 10, "passed": 9, "pass_rate": 0.9})
    with pytest.raises(SystemExit) as exc:
        mod.main([])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "sets up a local Ollama server" in out and "fake (openai)" in out
    assert "sim-flash-next" in out and "9/10 passed" in out
    assert smoke == [{"max_questions": 10, "use_provider": True}]

    # --check-only: the provider is checked, no eval is run.
    smoke.clear()
    with pytest.raises(SystemExit) as exc:
        mod.main(["--check-only"])
    assert exc.value.code == 0 and smoke == []

    # The provider does not answer: say so, exit 1.
    def unreachable(provider, timeout=5.0):
        raise providers.ProviderError("fake: no answer")
    monkeypatch.setattr(providers, "list_models", unreachable)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--skip-eval"])
    assert exc.value.code == 1
    assert "[FAIL] fake: no answer" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["ollama", "legacy", "forced"])
def test_bootstrap_still_runs_for_ollama(provider_layer, monkeypatch, case):
    mod = load_script("bootstrap_beast")
    ran = []
    monkeypatch.setattr(mod, "bootstrap", lambda **k: ran.append(k) or True)
    argv = []
    if case == "ollama":
        provider_layer.provider = types.SimpleNamespace(
            name="ollama", kind="ollama", base_url="http://localhost:11434")
    elif case == "legacy":
        provider_layer.provider = None
    else:
        argv = ["--ollama"]
    with pytest.raises(SystemExit) as exc:
        mod.main(argv)
    assert exc.value.code == 0 and len(ran) == 1
    if case == "forced":
        assert provider_layer.resolved == []  # not even consulted


def test_bootstrap_stops_when_detached(provider_layer, monkeypatch, capsys):
    mod = load_script("bootstrap_beast")
    monkeypatch.setattr(mod, "bootstrap", lambda **k: pytest.fail("must not run"))
    provider_layer.error = _detached_error()
    with pytest.raises(SystemExit) as exc:
        mod.main([])
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")


def test_bootstrap_smoke_through_the_provider_names_no_ollama_endpoint(tmp_path, monkeypatch):
    mod = load_script("bootstrap_beast")
    seen = {}

    def fake_run(cmd, timeout=300):
        seen["cmd"] = cmd
        return 1, "", "stopped here"

    monkeypatch.setattr(mod, "_run", fake_run)
    assert mod.run_eval_smoke(max_questions=2, output_dir=tmp_path, use_provider=True) is None
    assert "--endpoint" not in seen["cmd"] and "--model" not in seen["cmd"]
    assert "--no-resume" in seen["cmd"]


def test_local_eval_never_falls_back_when_the_provider_fails(tmp_path, monkeypatch, capsys):
    mod = load_script("run_eval_local")

    def detached(name, timeout):
        raise _detached_error()

    monkeypatch.setattr(mod, "_resolve_backend", detached)
    monkeypatch.setattr(mod, "httpx", types.SimpleNamespace(
        get=lambda *a, **k: pytest.fail("fell back to a hardcoded Ollama server"),
        TimeoutException=TimeoutError))
    with pytest.raises(SystemExit) as exc:
        mod.main(["--eval-set", str(write_eval_set(tmp_path / "set.json")),
                  "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")
    assert not (tmp_path / "out").exists()
    for name in ("run_eval_local", "prep_distillation", "run_targeted_holdout_canary"):
        source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
        assert "Provider resolution failed (" not in source  # the old WARN-and-fall-back


def test_pipeline_local_backend_follows_the_active_provider(provider_layer, monkeypatch, tmp_path, capsys):
    mod = load_script("run_eval_pipeline")
    argv = ["--backend", "ollama", "--eval-set", str(write_eval_set(tmp_path / "set.json")),
            "--output-dir", str(tmp_path / "out")]
    provider_layer.error = _detached_error()
    with pytest.raises(SystemExit) as exc:
        mod.main(argv)
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")
    assert provider_layer.resolved == [None]

    # JCODER_OLLAMA_OPENAI_URL and --endpoint keep the old explicit paths.
    source = (SCRIPTS / "run_eval_pipeline.py").read_text(encoding="utf-8")
    assert "implied = args.backend == \"ollama\" and not args.endpoint and not ollama_env" in source

    # --backend openai is not rerouted: it never consults the provider layer.
    provider_layer.resolved.clear()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--backend", "openai"] + argv[2:])
    assert exc.value.code == 1
    assert provider_layer.resolved == []
    assert "OPENAI_API_KEY not set" in capsys.readouterr().out


def test_self_iterate_defaults_to_the_active_provider(provider_layer, tmp_path, capsys):
    mod = load_script("self_iterate")
    config = mod._resolve_model_server(mod._parse_args([]))
    assert (config.model, config.endpoint, config.provider) == ("", "", "")
    assert provider_layer.resolved == [None]
    eval_cmd = mod._eval_command(config, tmp_path)
    assert "--active-provider" in eval_cmd
    assert "--endpoint" not in eval_cmd and "--model" not in eval_cmd
    agent_cmd = mod._agent_command(config, "fix it")
    assert not {"--endpoint", "--backend", "--model", "--provider"} & set(agent_cmd)

    named = mod._resolve_model_server(mod._parse_args(["--provider", "strata", "--model", "m1"]))
    eval_cmd = mod._eval_command(named, tmp_path)
    assert eval_cmd[eval_cmd.index("--provider") + 1] == "strata"
    assert eval_cmd[eval_cmd.index("--model") + 1] == "m1"
    assert "--active-provider" not in eval_cmd
    agent_cmd = mod._agent_command(named, "fix it")
    assert agent_cmd[agent_cmd.index("--provider") + 1] == "strata"


def test_self_iterate_legacy_explicit_and_detached(provider_layer, monkeypatch, tmp_path, capsys):
    mod = load_script("self_iterate")
    provider_layer.provider = None
    legacy = mod._resolve_model_server(mod._parse_args([]))
    assert (legacy.model, legacy.endpoint) == ("phi4:14b-q4_K_M", "http://localhost:11434/v1")

    provider_layer.resolved.clear()
    explicit = mod._resolve_model_server(
        mod._parse_args(["--endpoint", "http://127.0.0.1:9/v1", "--model", "m"]))
    assert provider_layer.resolved == []
    eval_cmd = mod._eval_command(explicit, tmp_path)
    assert eval_cmd[eval_cmd.index("--endpoint") + 1] == "http://127.0.0.1:9/v1"
    assert "--active-provider" not in eval_cmd
    agent_cmd = mod._agent_command(explicit, "fix it")
    assert agent_cmd[agent_cmd.index("--backend") + 1] == "openai"  # as before

    provider_layer.error = _detached_error()
    with pytest.raises(SystemExit) as exc:
        mod._resolve_model_server(mod._parse_args([]))
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")
    # An endpoint from the environment is ambient, not a one-off choice.
    monkeypatch.setenv("JCODER_ITERATE_ENDPOINT", "http://127.0.0.1:9/v1")
    with pytest.raises(SystemExit) as exc:
        mod._resolve_model_server(mod._parse_args([]))
    assert exc.value.code == 2


def test_learning_test_tool_uses_the_chat_target(monkeypatch):
    mod = load_tool("learning_test")
    _no_http(monkeypatch)
    target = _target(["<think>x</think>\nthe answer"])
    assert mod.ask_llm("q?", "ctx", chat=target) == "the answer"

    # Native target: the Ollama request goes to the target's endpoint and model.
    cli = _provider_cli()
    seen = []
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx({"response": "native"}, seen))
    native = cli.ChatTarget(model="m-native", endpoint="http://127.0.0.1:9")
    assert mod.ask_llm("q?", "", chat=native) == "native"
    assert seen[0]["url"] == "http://127.0.0.1:9/api/generate"
    assert seen[0]["json"]["model"] == "m-native"
    # No target: the old defaults.
    assert mod.ask_llm("q?", "") == "native"
    assert seen[1]["url"] == "http://localhost:11434/api/generate"
    assert seen[1]["json"]["model"] == "phi4-mini"


def test_wiki_builder_summary_uses_the_chat_target(monkeypatch):
    mod = load_tool("wiki_builder_v2")
    _no_http(monkeypatch)
    target = _target(["<think>x</think>\nA short summary."])
    assert mod._llm_summary("content " * 20, "a.md", chat=target) == "A short summary."
    seen = []
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx({"response": " native "}, seen))
    assert mod._llm_summary("content", "a.md") == "native"
    assert seen[0]["url"] == "http://localhost:11434/api/generate"
    assert seen[0]["json"]["model"] == "phi4-mini"


def test_tools_resolve_the_provider_only_in_main():
    for name in ("learning_test", "monkey_brain_test", "wiki_builder_v2"):
        tree = ast.parse((TOOLS / f"{name}.py").read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and getattr(node.func, "id", "") == "resolve_chat_target"]
        assert calls, name
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        inside = {id(n) for n in ast.walk(main)}
        assert all(id(call) in inside for call in calls), name


# ---------------------------------------------------------------------------
# evaluation/agent_eval_runner.py scorer (version 2)
# ---------------------------------------------------------------------------

_WEIGHTS = {"has_code": 0.3, "has_correct_api": 0.3, "has_imports": 0.1,
            "is_runnable": 0.2, "cites_source": 0.1}


def _scorer(tmp_path, keywords=("open", "read"), imports=("pathlib",)):
    from evaluation.agent_eval_runner import AgentEvalRunner
    question = {"id": "q1", "category": "qa", "question": "Read a file.",
                "expected_keywords": list(keywords), "expected_imports": list(imports),
                "scoring": dict(_WEIGHTS)}
    path = tmp_path / "set.json"
    path.write_text(json.dumps([question]), encoding="utf-8")
    return AgentEvalRunner(str(path), output_dir=str(tmp_path / "out")), question


def test_scorer_blank_answer_scores_zero_even_with_nothing_expected(tmp_path):
    runner, question = _scorer(tmp_path, keywords=(), imports=())
    for answer in ("", "   \n", None, "<think>open read pathlib ```python\nx=1\n```</think>"):
        sub = runner.score_answer(question, answer)
        assert all(value == 0.0 for value in sub.values()), (answer, sub)
        assert set(sub) == set(_WEIGHTS) | {"weighted_total"}
    # A real answer keeps the old rule: nothing expected counts as satisfied.
    sub = runner.score_answer(question, "Use the standard library.")
    assert sub["has_imports"] == 1.0 and sub["has_correct_api"] == 1.0
    assert sub["weighted_total"] == 0.4


def test_scorer_ignores_reasoning(tmp_path):
    runner, question = _scorer(tmp_path)
    thought = ("<think>I should open and read with pathlib, see https://x.example "
               "and utils.py\n```python\nimport pathlib\n```</think>\n")
    sub = runner.score_answer(question, thought + "I am not sure.")
    assert sub == {"has_code": 0.0, "has_correct_api": 0.0, "has_imports": 0.0,
                   "is_runnable": 0.0, "cites_source": 0.0, "weighted_total": 0.0}
    full = runner.score_answer(
        question, thought + "```python\nfrom pathlib import Path\n"
        "text = open('f').read()\n```\nSee https://docs.python.org")
    assert full["weighted_total"] == 1.0  # same scale as before


def test_scorer_finds_the_python_block_by_its_opening_fence(tmp_path):
    from evaluation.agent_eval_runner import AgentEvalRunner, fenced_blocks
    runner, question = _scorer(tmp_path)
    answer = ("Install first:\n```bash\npip install x\n```\n"
              "This prose is not code, (it does not even parse.\n"
              "```python\nvalue = open('f').read()\n```\n")
    assert AgentEvalRunner._extract_python(answer) == "value = open('f').read()"
    assert runner.score_answer(question, answer)["is_runnable"] == 1.0
    assert [lang for lang, *_ in fenced_blocks(answer)] == ["bash", "python"]

    # Invalid Python in the real block is still caught ...
    broken = "```bash\nls\n```\n### Implementation\n```python\ndef broken(:\n```\n"
    assert runner.score_answer(question, broken)["is_runnable"] == 0.0
    # ... a fence quoted inside the code does not end the block ...
    nested = ('```python\nPROMPT = """\n    ```python\n    print(1)\n    ```\n"""\n'
              "def build():\n    return PROMPT\n```\nDone.")
    code = AgentEvalRunner._extract_python(nested)
    assert code.endswith("return PROMPT") and AgentEvalRunner._is_valid_python(code)
    # ... and the old lenient forms still work.
    assert "print" in AgentEvalRunner._extract_python("Hi\n```python\nprint('hello')\n```\nBye")
    assert AgentEvalRunner._extract_python("```python\nprint()```") == "print()"
    assert AgentEvalRunner._extract_python("```\nx = 1\n```") == "x = 1"
    assert AgentEvalRunner._extract_python("```js\nlet x\n```") == ""
    assert AgentEvalRunner._extract_python("no code") == ""


@pytest.mark.parametrize("text,expected", [
    ("see https://example.com", True),
    ("file utils.py has it", True),
    ("Check src/utils/reader.py for the implementation.", True),
    ("Documented in README.md and config/agent.yaml:12.", True),
    ("no links here at all", False),
    ("Use os.path.join and self.items, e.g. 3.14 or np.array.", False),
    ("Call response.json() then requests.get(url).", False),
    ("```python\nopen('data.csv').read()\n```", False),           # a file name in code is not a citation
    ("```python\n# see https://docs.python.org\nx = 1\n```", True),  # a URL anywhere still is
])
def test_scorer_citation_needs_a_url_or_a_file_name(text, expected):
    from evaluation.agent_eval_runner import AgentEvalRunner
    assert AgentEvalRunner._cites_source(text) is expected


def test_scorer_version_and_compatibility_helpers():
    import evaluation.agent_eval_runner as runner_mod
    assert runner_mod.SCORER_VERSION == 2
    runner = runner_mod.AgentEvalRunner
    assert runner._token_ratio("anything", []) == 1.0
    assert runner._has_code_block("```python\nprint()```")


# ---------------------------------------------------------------------------
# adversarial_training._load_code_chunks
# ---------------------------------------------------------------------------

def _real_schema_index(path: Path, rows: int = 4) -> Path:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE VIRTUAL TABLE chunks USING fts5(search_content, source_path, chunk_id)")
    for i in range(rows):
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?)",
                     (f"def func_{i}(value):\n    return value + {i}\n" * 4,
                      f"pkg/mod_{i}.py", f"c{i}"))
    conn.execute("INSERT INTO chunks VALUES (?, ?, ?)", ("too short", "pkg/tiny.py", "c-short"))
    conn.commit()
    conn.close()
    return path


def test_adversarial_chunks_come_from_real_schema_indexes(tmp_path, monkeypatch):
    mod = load_script("adversarial_training")
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    first = _real_schema_index(index_dir / "a.fts5.db", rows=4)
    _real_schema_index(index_dir / "b.fts5.db", rows=4)
    before = first.read_bytes()

    chunks = mod._load_code_chunks(str(index_dir), max_chunks=6)
    assert len(chunks) == 6
    assert {c["source_path"] for c in chunks} == {"pkg/mod_0.py", "pkg/mod_1.py", "pkg/mod_2.py"}
    assert all(c["content"].startswith("def func_") for c in chunks)
    assert first.read_bytes() == before  # opened read-only

    # The default folder is the real index folder, not the data root.
    monkeypatch.setenv("JCODER_INDEX_DIR", str(index_dir))
    assert len(mod._load_code_chunks(max_chunks=100)) == 8
    monkeypatch.delenv("JCODER_INDEX_DIR")
    assert Path(mod._default_index_dir()).name == "indexes"
    assert mod._load_code_chunks(str(tmp_path / "missing")) == []


def test_adversarial_and_evolve_dry_runs_resolve_no_provider(tmp_path, monkeypatch):
    import core.providers as providers

    def boom(*args, **kwargs):
        raise AssertionError("a dry run must not resolve a provider")

    monkeypatch.setattr(providers, "resolve_provider", boom)
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    _real_schema_index(index_dir / "a.fts5.db", rows=2)
    mod = load_script("adversarial_training")
    assert mod.run_adversarial_training(dry_run=True, index_dir=str(index_dir)) == {
        "dry_run": True, "chunks": 2}
    for name in ("adversarial_training", "evolve_prompts"):
        source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
        assert "load_config(resolve_provider=not dry_run)" in source
        assert "provider_error_exit(exc)" in source


# ---------------------------------------------------------------------------
# Scripts that need no chat model do not resolve (or wait on) a provider
# ---------------------------------------------------------------------------

def _calls(path: Path, func: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", "")) == func]


@pytest.mark.parametrize("rel,func", [
    ("scripts/bulk_ingest_se.py", "load_config"),
    ("scripts/prep_stage_for_index.py", "load_config"),
    ("scripts/run_retrieval_eval.py", "load_config"),
    ("scripts/run_document_ingest.py", "load_config"),
    ("scripts/learning_cycle.py", "load_config"),
    ("tools/build_faiss_indexes.py", "load_config"),
    ("scripts/run_eval_api.py", "load_agent_config"),
    ("scripts/run_eval_pipeline.py", "load_agent_config"),
])
def test_storage_and_embedding_scripts_skip_the_chat_provider(rel, func):
    """A detached JCoder (or a slow port probe) must not stop index work."""
    calls = _calls(REPO / rel, func)
    assert calls, rel
    for call in calls:
        flags = {kw.arg: kw.value for kw in call.keywords}
        assert "resolve_provider" in flags, f"{rel}:{call.lineno}"
        assert isinstance(flags["resolve_provider"], ast.Constant)
        assert flags["resolve_provider"].value is False, f"{rel}:{call.lineno}"


def test_every_remaining_config_load_in_scripts_is_accounted_for():
    """Any other load_config() resolves a provider and must handle detached."""
    guarded = {"adversarial_training.py", "evolve_prompts.py"}
    for folder in (SCRIPTS, TOOLS):
        for path in sorted(folder.glob("*.py")):
            for func in ("load_config", "load_agent_config"):
                for call in _calls(path, func):
                    flags = {kw.arg: kw.value for kw in call.keywords}
                    value = flags.get("resolve_provider")
                    if isinstance(value, ast.Constant) and value.value is False:
                        continue
                    assert path.name in guarded, f"{path.name}:{call.lineno} resolves a provider"
    for name in guarded:
        assert "provider_error_exit(exc)" in (SCRIPTS / name).read_text(encoding="utf-8")


def test_adversarial_cli_stops_when_detached(monkeypatch, tmp_path, capsys):
    mod = load_script("adversarial_training")
    monkeypatch.setattr(mod, "_fix_stdout", lambda: None)  # would wrap pytest's capture

    def detached(**kwargs):
        raise _detached_error()

    monkeypatch.setattr(mod, "run_adversarial_training", detached)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--index-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("JCoder is detached")

    # Anything else is still a real error, not exit 2.
    def broken(**kwargs):
        raise ValueError("not a provider problem")

    monkeypatch.setattr(mod, "run_adversarial_training", broken)
    with pytest.raises(ValueError):
        mod.main([])

    seen = {}
    monkeypatch.setattr(mod, "run_adversarial_training", lambda **kwargs: seen.update(kwargs))
    mod.main(["--dry-run", "--index-dir", str(tmp_path)])
    assert seen["index_dir"] == str(tmp_path) and seen["dry_run"] is True


# ---------------------------------------------------------------------------
# Detached, through the real provider layer (state in a tmp config folder)
# ---------------------------------------------------------------------------

@pytest.fixture
def detached_checkout(tmp_path, monkeypatch):
    """A config folder whose saved state is "detached"; nothing is patched."""
    import core.providers as providers
    if not hasattr(providers, "detach"):
        pytest.skip("this provider layer has no attach/detach state")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for var in ("JCODER_PROVIDER", "JCODER_BASE_URL", "JCODER_MODEL", "JCODER_OLLAMA_ENDPOINT",
                "JCODER_EVAL_MODEL", "JCODER_ITERATE_ENDPOINT", "JCODER_ITERATE_MODEL",
                "JCODER_OLLAMA_OPENAI_URL", "JCODER_PROBE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("JCODER_CONFIG_DIR", str(config_dir))
    providers.detach(config_dir)
    yield config_dir
    providers.clear_attachment(config_dir)


def _exits_detached(capsys, call) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        call()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("JCoder is detached"), captured
    assert "Traceback" not in captured.err and "11434" not in captured.out


def test_detached_scripts_print_the_message_and_exit_2(detached_checkout, monkeypatch, tmp_path, capsys):
    eval_set = str(write_eval_set(tmp_path / "set.json"))
    out = str(tmp_path / "out")

    def refuse(*args, **kwargs):
        raise AssertionError("a detached JCoder contacted a model server")

    monkeypatch.setattr("urllib.request.urlopen", refuse)

    flywheel = load_script("flywheel_experiment")
    _exits_detached(capsys, lambda: flywheel.main(["--output-dir", out]))
    _exits_detached(capsys, lambda: load_script("procedural_challenges").main(["--count", "1"]))
    _exits_detached(capsys, lambda: load_script("rag_canary_eval").main([]))
    _exits_detached(capsys, lambda: load_script("run_neutral_eval").main(
        ["--model", "local", "--eval-set", eval_set, "--output-dir", out]))
    _exits_detached(capsys, lambda: load_script("run_blind_head2head").main(
        ["--eval-set", eval_set, "--output-dir", out]))
    _exits_detached(capsys, lambda: load_script("learning_cycle").main(
        ["--phases", "1", "--eval-set", eval_set, "--cycle-dir", out]))
    # (run_jcoder_thinking_refactor_probe.main re-wraps sys.stdout on Windows,
    # which pytest's capture does not survive; it resolves through the same
    # resolve_chat_target call, see test_thinking_probe_uses_the_provider_backend.)
    _exits_detached(capsys, lambda: load_script("bootstrap_beast").main([]))
    self_iterate = load_script("self_iterate")
    _exits_detached(capsys, lambda: self_iterate._resolve_model_server(self_iterate._parse_args([])))
    _exits_detached(capsys, lambda: load_script("run_eval_local").main(
        ["--eval-set", eval_set, "--output-dir", out]))
    _exits_detached(capsys, lambda: load_script("run_eval_pipeline").main(
        ["--backend", "ollama", "--eval-set", eval_set, "--output-dir", out]))
    assert not Path(out).exists()  # nothing was started, nothing was written

    # An endpoint that only sits in the environment does not get around it ...
    monkeypatch.setenv("JCODER_OLLAMA_ENDPOINT", "http://127.0.0.1:9")
    _exits_detached(capsys, lambda: flywheel.main(["--output-dir", out]))
    monkeypatch.delenv("JCODER_OLLAMA_ENDPOINT")
    # ... while a provider or endpoint named for this one command does.
    cli = _provider_cli()
    target = cli.resolve_chat_target(endpoint="http://127.0.0.1:9", announce=False, **LEGACY)
    assert target.native and target.endpoint == "http://127.0.0.1:9"
    monkeypatch.setenv("JCODER_PROVIDER", "legacy")
    assert cli.resolve_chat_target(announce=False, **LEGACY).native


def test_detached_adversarial_and_evolve_runs_exit_2(detached_checkout, monkeypatch, tmp_path, capsys):
    adversarial = load_script("adversarial_training")
    monkeypatch.setattr(adversarial, "_fix_stdout", lambda: None)
    _exits_detached(capsys, lambda: adversarial.main(
        ["--index-dir", str(tmp_path), "--output-dir", str(tmp_path / "adv")]))
    assert not (tmp_path / "adv").exists()
    # A dry run asks no model, so it still works while detached.
    adversarial.main(["--dry-run", "--index-dir", str(tmp_path)])
    assert "Dry run" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# No Ollama by default: the provider layer decides, "no server" is an error
# ---------------------------------------------------------------------------

@pytest.fixture
def scratch_config(tmp_path, monkeypatch):
    """A config folder of the test's own, read through JCODER_CONFIG_DIR.

    The embedder sits on port 8123, and ``auto`` knows one profile, on a
    loopback port nothing listens on: resolving finds no model server.
    """
    import core.providers as providers

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "ports.yaml").write_text("embedder: 8123\n", encoding="utf-8")
    (config_dir / "models.yaml").write_text(
        "embedder:\n  name: tmp-embed\n  dimension: 384\n", encoding="utf-8")
    (config_dir / "providers.yaml").write_text(
        "active: auto\nauto_order: [nothing]\nproviders:\n  nothing:\n"
        "    kind: openai\n    base_url: \"http://127.0.0.1:9/v1\"\n    model: auto\n",
        encoding="utf-8")
    for var in ("JCODER_PROVIDER", "JCODER_BASE_URL", "JCODER_MODEL", "JCODER_OLLAMA_ENDPOINT",
                "JCODER_EVAL_MODEL", "JCODER_ITERATE_ENDPOINT", "JCODER_ITERATE_MODEL",
                "JCODER_OLLAMA_OPENAI_URL", "JCODER_PROBE_MODEL", "JCODER_EMBED_URL",
                "JCODER_EMBED_MODEL", "JCODER_EMBED_API_KEY", "JCODER_EMBEDDER_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("JCODER_CONFIG_DIR", str(config_dir))
    reset = getattr(providers, "reset_discovery_cache", None)
    if callable(reset):
        reset()
    yield config_dir
    if callable(reset):
        reset()


def _exits_2(capsys, call, message_start: str) -> str:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        call()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith(message_start), captured
    assert "Traceback" not in captured.err and "11434" not in captured.out
    return captured.out


def test_no_model_server_stops_the_scripts_instead_of_trying_ollama(
        scratch_config, monkeypatch, tmp_path, capsys):
    import core.providers as providers
    if not hasattr(providers, "NoModelServer"):
        pytest.skip("this provider layer still returns None when nothing is running")
    eval_set = str(write_eval_set(tmp_path / "set.json"))
    out = str(tmp_path / "out")
    start = "No model server is running"

    flywheel = load_script("flywheel_experiment")
    _exits_2(capsys, lambda: flywheel.main(["--output-dir", out]), start)
    _exits_2(capsys, lambda: load_script("procedural_challenges").main(["--count", "1"]), start)
    _exits_2(capsys, lambda: load_script("rag_canary_eval").main([]), start)
    _exits_2(capsys, lambda: load_script("run_neutral_eval").main(
        ["--model", "local", "--eval-set", eval_set, "--output-dir", out]), start)
    _exits_2(capsys, lambda: load_script("run_blind_head2head").main(
        ["--eval-set", eval_set, "--output-dir", out]), start)
    _exits_2(capsys, lambda: load_script("learning_cycle").main(
        ["--phases", "1", "--eval-set", eval_set, "--cycle-dir", out]), start)
    self_iterate = load_script("self_iterate")
    _exits_2(capsys, lambda: self_iterate._resolve_model_server(self_iterate._parse_args([])), start)
    _exits_2(capsys, lambda: load_script("run_eval_local").main(
        ["--eval-set", eval_set, "--output-dir", out]), start)
    for backend in ("local", "ollama"):
        _exits_2(capsys, lambda: load_script("run_eval_pipeline").main(
            ["--backend", backend, "--eval-set", eval_set, "--output-dir", out]), start)
    # The Ollama bootstrap does not take "nothing is running" as its cue.
    bootstrap = load_script("bootstrap_beast")
    monkeypatch.setattr(bootstrap, "bootstrap", lambda **k: pytest.fail("Ollama setup started"))
    shown = _exits_2(capsys, lambda: bootstrap.main([]), start)
    assert "--ollama" in shown
    assert not Path(out).exists()

    # Ollama is reached only by name: provider "legacy" (or --endpoint).
    cli = _provider_cli()
    target = cli.resolve_chat_target(provider="legacy", announce=False, **LEGACY)
    assert target.native and target.endpoint == "http://localhost:11434"
    target = cli.resolve_chat_target(endpoint="http://127.0.0.1:9", announce=False, **LEGACY)
    assert target.native and target.endpoint == "http://127.0.0.1:9"


def test_chat_target_or_raise_is_for_library_callers(provider_layer):
    import core.providers as providers
    cli = _provider_cli()
    provider_layer.error = _detached_error()
    with pytest.raises(providers.ProviderError):  # raised, not turned into an exit
        cli.chat_target_or_raise(**LEGACY)
    provider_layer.error = None
    assert cli.chat_target_or_raise(**LEGACY).backend is provider_layer.backend


def test_learning_cycle_judge_defaults_to_the_active_model_server(provider_layer, monkeypatch, capsys):
    """Imported without a target (core/improvement_flywheel.py): no Ollama."""
    mod = load_script("learning_cycle", fresh=True)
    _no_http(monkeypatch)
    provider_layer.backend = FakeBackend(["8", "6", "9"])
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.8
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.6
    assert provider_layer.resolved == [None]            # resolved once
    assert provider_layer.selected == [None]            # detached state re-read per call

    # Detached while running: no judge, no other server, and no exit.
    provider_layer.error = _detached_error()
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.0
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.0
    err = capsys.readouterr().err
    assert err.count("Retrieval judge skipped: JCoder is detached") == 1  # said once
    assert len(provider_layer.backend.calls) == 2

    # Attached again: picked up after the retry pause.
    provider_layer.error = None
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.0
    monkeypatch.setattr(mod, "_DEFAULT_RETRY_AT", 0.0)
    assert mod._llm_judge_score("q", ["some context"], ["kw"]) == 0.9

    # A target chosen by the caller is not second-guessed.
    assert mod._llm_judge_score("q", ["some context"], ["kw"], chat=_target(["4"])) == 0.4


def test_hybrid_retrieve_closes_the_embedding_engine(monkeypatch, tmp_path):
    pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")
    import core.embedding_engine as embedding_engine
    mod = load_script("learning_cycle")
    engines = []

    class Engine:
        fail = True

        def __init__(self, config, timeout=None):
            self.closed = 0
            engines.append(self)

        def embed_single(self, text):
            if Engine.fail:
                raise RuntimeError("embedding server went away")
            return np.zeros(4, dtype=np.float32)

        def close(self):
            self.closed += 1

    monkeypatch.setattr(embedding_engine, "EmbeddingEngine", Engine)
    assert mod._hybrid_retrieve("anything at all", str(tmp_path)) == []
    Engine.fail = False
    assert mod._hybrid_retrieve("anything at all", str(tmp_path)) == []
    assert [engine.closed for engine in engines] == [1, 1]  # failed and normal call


def test_bootstrap_says_how_to_set_up_ollama_when_nothing_runs(provider_layer, monkeypatch, capsys):
    import core.providers as providers
    if not hasattr(providers, "NoModelServer"):
        pytest.skip("this provider layer has no NoModelServer")
    mod = load_script("bootstrap_beast")
    monkeypatch.setattr(mod, "bootstrap", lambda **k: pytest.fail("Ollama setup started"))
    provider_layer.error = providers.NoModelServer()
    shown = _exits_2(capsys, lambda: mod.main([]), "No model server is running")
    assert "bootstrap_beast.py --ollama" in shown
    # Detached is the user's decision: no setup hint.
    provider_layer.error = _detached_error()
    assert "--ollama" not in _exits_2(capsys, lambda: mod.main([]), "JCoder is detached")


def test_pipeline_local_backend_name_and_explicit_legacy(provider_layer, tmp_path, monkeypatch):
    mod = load_script("run_eval_pipeline")
    eval_set = str(write_eval_set(tmp_path / "set.json"))
    built = {}

    def fake_build(endpoint, model, api_key, timeout, temperature=0.1):
        built.update(endpoint=endpoint, model=model)
        return FakeRuntime([GOOD_ANSWER] * 4)  # one check call, three questions

    monkeypatch.setattr(mod, "_build_runtime", fake_build)
    monkeypatch.delenv("JCODER_API_KEY", raising=False)
    monkeypatch.delenv("JCODER_OLLAMA_OPENAI_URL", raising=False)

    # "local" is the name; it follows the active model server.
    mod.main(["--backend", "local", "--eval-set", eval_set, "--output-dir", str(tmp_path / "a")])
    assert built == {"endpoint": "http://127.0.0.1:9/v1", "model": "fake-model"}
    assert provider_layer.resolved == [None]
    assert len(read_json(tmp_path / "a" / "eval_results.json")) == 3

    # An explicit provider "legacy" is the one way to the old Ollama address.
    provider_layer.provider = None
    mod.main(["--backend", "local", "--provider", "legacy", "--model", "old-model",
              "--eval-set", eval_set, "--output-dir", str(tmp_path / "b")])
    assert built == {"endpoint": mod.LEGACY_OLLAMA_OPENAI_URL, "model": "old-model"}
    assert provider_layer.resolved[-1] == "legacy"


def test_self_iterate_eval_backend_is_called_local(provider_layer, tmp_path):
    mod = load_script("self_iterate")
    config = mod._resolve_model_server(mod._parse_args([]))
    eval_cmd = mod._eval_command(config, tmp_path)
    assert eval_cmd[eval_cmd.index("--backend") + 1] == "local"
    old = mod._parse_args(["--eval-backend", "ollama"])  # old command lines still parse
    assert old.eval_backend == "ollama"


@pytest.mark.parametrize("rel", [
    "scripts/provider_cli.py", "scripts/flywheel_experiment.py", "scripts/procedural_challenges.py",
    "scripts/learning_cycle.py", "scripts/run_neutral_eval.py", "scripts/run_blind_head2head.py",
    "scripts/rag_canary_eval.py", "scripts/run_jcoder_thinking_refactor_probe.py",
    "scripts/run_eval_local.py", "scripts/prep_distillation.py",
    "scripts/run_targeted_holdout_canary.py", "scripts/self_iterate.py",
    "tools/learning_test.py", "tools/monkey_brain_test.py", "tools/wiki_builder_v2.py",
])
def test_help_text_names_no_ollama_default(rel):
    """--help may mention Ollama only as something the user has to name."""
    source = (REPO / rel).read_text(encoding="utf-8")
    for stale in ("when no provider is configured", "(default: Ollama",
                  "default when no provider", "else Ollama at"):
        assert stale not in source, f"{rel}: {stale!r}"


# ---------------------------------------------------------------------------
# Embedding scripts: the configured embedder, no server or model of their own
# ---------------------------------------------------------------------------

def test_embedding_scripts_use_the_configured_embedder(scratch_config, monkeypatch):
    cli = _provider_cli()
    assert cli.embedding_server() == ("http://localhost:8123/v1", "tmp-embed", 384)

    faiss_script = load_script("build_faiss_from_fts5", fresh=True)
    assert faiss_script._embed_base_url() == "http://localhost:8123"
    assert faiss_script._embed_model() == "tmp-embed"

    tool = load_tool("build_faiss_indexes", fresh=True)
    assert (tool.EMBED_ENDPOINT, tool.EMBED_MODEL) == ("", "")  # nothing until main asks
    tool.use_configured_embedder()
    assert tool.EMBED_ENDPOINT == "http://localhost:8123/v1/embeddings"
    assert (tool.EMBED_MODEL, tool.DIM) == ("tmp-embed", 384)

    # Another server for one run, by environment.
    monkeypatch.setenv("JCODER_EMBED_URL", "http://127.0.0.1:9/")
    monkeypatch.setenv("JCODER_EMBED_MODEL", "other-embed")
    assert cli.embedding_server() == ("http://127.0.0.1:9/v1", "other-embed", 384)
    assert faiss_script._embed_base_url() == "http://127.0.0.1:9"
    assert faiss_script._embed_model() == "other-embed"
    tool.use_configured_embedder()
    assert tool.EMBED_ENDPOINT == "http://127.0.0.1:9/v1/embeddings"
    monkeypatch.setenv("JCODER_EMBED_URL", "http://127.0.0.1:9/v1")  # a /v1 URL is taken as it is
    assert cli.embedding_server()[0] == "http://127.0.0.1:9/v1"


@pytest.mark.parametrize("rel", [
    "scripts/build_faiss_from_fts5.py", "scripts/bulk_ingest_se.py", "tools/build_faiss_indexes.py",
])
def test_embedding_scripts_name_no_server_or_model(rel):
    source = (REPO / rel).read_text(encoding="utf-8")
    assert "11434" not in source and "nomic-embed-text" not in source
    assert "embedding_server" in source


# ---------------------------------------------------------------------------
# Scorer version in result files
# ---------------------------------------------------------------------------

def _stored_row(**extra):
    row = {"question_id": "q1", "category": "qa", "score": 0.9,
           "subscores": {"has_code": 1.0}, "answer": "a", "elapsed_s": 1.0,
           "tokens_used": 5, "passed": True}
    row.update(extra)
    return row


def test_new_result_rows_carry_the_scorer_version():
    import evaluation.agent_eval_runner as runner_mod
    from dataclasses import asdict

    fresh = runner_mod.EvalResult(**_stored_row())
    assert asdict(fresh)["scorer_version"] == runner_mod.SCORER_VERSION == 2

    # A stored row without the key was scored before the key existed.
    old = runner_mod.EvalResult.from_stored(_stored_row())
    assert old.scorer_version == 1
    assert runner_mod.EvalResult.from_stored(_stored_row(scorer_version=2)).scorer_version == 2
    # Keys a later version may add do not break an older reader.
    assert runner_mod.EvalResult.from_stored(_stored_row(added_later="x")).score == 0.9

    assert runner_mod.stored_scorer_version({"scorer_version": None}) == 1
    assert runner_mod.scorer_versions([_stored_row(), _stored_row(scorer_version=2)]) == [1, 2]
    assert runner_mod.scorer_version_note([_stored_row(scorer_version=2)]) == ""
    assert "scorer version 1" in runner_mod.scorer_version_note([_stored_row()])


def test_runner_stamps_new_rows_and_keeps_the_version_of_resumed_ones(tmp_path, capsys):
    from evaluation.agent_eval_runner import AgentEvalRunner

    eval_set = write_eval_set(tmp_path / "set.json", count=2)
    out = tmp_path / "out"
    out.mkdir()
    (out / "eval_results.json").write_text(
        json.dumps([_stored_row()]), encoding="utf-8")  # a version 1 file

    class Agent:
        def run(self, question, **kwargs):
            return types.SimpleNamespace(summary=GOOD_ANSWER, total_input_tokens=1,
                                         total_output_tokens=1)

    runner = AgentEvalRunner(str(eval_set), agent=Agent(), output_dir=str(out))
    runner.run_all()
    rows = {r["question_id"]: r for r in read_json(out / "eval_results.json")}
    assert rows["q1"]["scorer_version"] == 1 and rows["q1"]["score"] == 0.9  # not re-scored
    assert rows["q2"]["scorer_version"] == 2
    assert "scored by scorer version 1" in capsys.readouterr().out


def test_local_eval_resume_leaves_stored_rows_alone_and_warns(tmp_path, monkeypatch, capsys):
    mod = load_script("run_eval_local")
    eval_set = write_eval_set(tmp_path / "set.json")
    out = tmp_path / "out"
    argv = ["--eval-set", str(eval_set), "--output-dir", str(out)]
    backend = FakeBackend([GOOD_ANSWER, RuntimeError("server went away"), GOOD_ANSWER])
    monkeypatch.setattr(mod, "_resolve_backend", lambda name, timeout: (backend, FakeProvider()))
    mod.main(argv)
    rows = read_json(out / "eval_results.json")
    assert [r["scorer_version"] for r in rows] == [2, 2]

    # Make it a file from before the key existed, then resume.
    for row in rows:
        del row["scorer_version"]
    (out / "eval_results.json").write_text(json.dumps(rows), encoding="utf-8")
    capsys.readouterr()
    backend2 = FakeBackend([GOOD_ANSWER])
    monkeypatch.setattr(mod, "_resolve_backend", lambda name, timeout: (backend2, FakeProvider()))
    assert mod.main(argv) == 0
    assert "scored by scorer version 1" in capsys.readouterr().out
    after = {r["question_id"]: r for r in read_json(out / "eval_results.json")}
    assert "scorer_version" not in after["q1"] and "scorer_version" not in after["q3"]
    assert after["q2"]["scorer_version"] == 2


def test_eval_compare_says_when_scorer_versions_differ(tmp_path):
    mod = load_script("eval_compare")
    old = tmp_path / "old" / "eval_results.json"
    new = tmp_path / "new" / "eval_results.json"
    for path, rows in ((old, [_stored_row()]), (new, [_stored_row(scorer_version=2)])):
        path.parent.mkdir()
        path.write_text(json.dumps(rows), encoding="utf-8")
    report = mod.compare(str(old), str(new))
    assert "Scorer version: baseline 1, candidate 2" in report
    assert "not all scored by the same scorer version" in report
    same = mod.compare(str(new), str(new))
    assert "Scorer version: baseline 2, candidate 2" in same
    assert "not all scored by the same" not in same
