"""
GUI regression tests from the QA pass: child-process handling, argument
building, saved state, the model-server bar and the main window's guards.

Child processes here are the current interpreter running a tiny script from
tmp_path; no JCoder command, model or server is involved.
"""

import os
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli.commands import cli
from gui.command_catalog import build_cli_args, build_command_catalog, get_command_spec
from gui.runner import CommandRunner, child_env, python_exe
from gui import state as gui_state


def _drain(runner, timeout=30.0):
    """Collect events until the run finishes or fails."""
    events, deadline = [], time.time() + timeout
    while time.time() < deadline:
        try:
            event = runner.events.get(timeout=0.2)
        except Exception:
            continue
        events.append(event)
        if event["type"] in ("finished", "error"):
            return events
    raise AssertionError(f"runner did not finish; events so far: {events}")


def _fake_repo(tmp_path, body):
    (tmp_path / "main.py").write_text(body, encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class TestRunnerEncoding:
    def test_non_ascii_output_survives(self, tmp_path, monkeypatch):
        """Box-drawing characters and arrows used to crash child or reader."""
        monkeypatch.delenv("PYTHONIOENCODING", raising=False)
        monkeypatch.delenv("PYTHONUTF8", raising=False)
        repo = _fake_repo(tmp_path, (
            "import sys\n"
            "print('answer: a \\u2192 b')\n"
            "print('\\u250f\\u2501\\u2501\\u2513 \\u4e2d\\u6587')\n"
            "print('args', sys.argv[1:])\n"
        ))
        runner = CommandRunner(repo)
        runner.start(["ask", "x"])
        events = _drain(runner)
        text = "".join(e.get("text", "") for e in events if e["type"] == "output")
        assert events[-1] == {"type": "finished", "return_code": 0}
        assert "a → b" in text
        assert "┏━━┓ 中文" in text
        assert "['ask', 'x']" in text

    def test_parent_utf8_setting_no_longer_matters(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
        repo = _fake_repo(tmp_path, "print('\\u2510\\u2514\\u2518')\n")
        runner = CommandRunner(repo)
        runner.start([])
        events = _drain(runner)
        assert events[-1]["type"] == "finished"
        assert "┐└┘" in "".join(e.get("text", "") for e in events)

    def test_child_does_not_wait_on_stdin(self, tmp_path):
        repo = _fake_repo(tmp_path, (
            "import sys\n"
            "data = sys.stdin.read()\n"
            "print('stdin was', repr(data))\n"
        ))
        runner = CommandRunner(repo)
        runner.start([])
        events = _drain(runner, timeout=20)
        assert events[-1] == {"type": "finished", "return_code": 0}
        assert "stdin was ''" in "".join(e.get("text", "") for e in events)

    def test_env_overrides_reach_the_child(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JCODER_PROVIDER", "legacy")
        repo = _fake_repo(tmp_path, "import os; print('P=' + os.environ.get('JCODER_PROVIDER', 'unset'))\n")
        runner = CommandRunner(repo)
        runner.start([], env={"JCODER_PROVIDER": "strata"})
        assert "P=strata" in "".join(e.get("text", "") for e in _drain(runner))
        runner.start([], env={"JCODER_PROVIDER": ""})      # empty removes it
        assert "P=unset" in "".join(e.get("text", "") for e in _drain(runner))

    def test_child_env_forces_utf8(self):
        env = child_env({"A_VAR": "1", "PATH_TO_DROP": ""})
        assert env["PYTHONIOENCODING"] == "utf-8" and env["PYTHONUTF8"] == "1"
        assert env["A_VAR"] == "1" and "PATH_TO_DROP" not in env


class TestRunnerLifecycle:
    def test_second_start_before_first_spawn_is_refused(self, tmp_path):
        repo = _fake_repo(tmp_path, "import time; time.sleep(0.5)\n")
        runner = CommandRunner(repo)
        runner.start([])
        with pytest.raises(RuntimeError, match="already running"):
            runner.start([])               # no process handle exists yet
        assert _drain(runner)[-1]["type"] == "finished"
        assert runner.is_running is False

    def test_stop_ends_a_running_child(self, tmp_path):
        repo = _fake_repo(tmp_path, "import time\nprint('up', flush=True)\ntime.sleep(120)\n")
        runner = CommandRunner(repo)
        runner.start([])
        deadline = time.time() + 20
        while time.time() < deadline:
            event = runner.events.get(timeout=20)
            if event["type"] == "output":
                break
        started = time.time()
        runner.stop()
        events = _drain(runner, timeout=20)
        assert events[-1]["type"] == "finished"
        assert events[-1]["return_code"] != 0
        assert time.time() - started < 15

    @pytest.mark.skipif(os.name != "nt", reason="process-tree kill is the Windows path")
    def test_stop_ends_grandchildren_too(self, tmp_path):
        marker = tmp_path / "grandchild_alive.txt"
        (tmp_path / "grandchild.py").write_text(
            "import sys, time\n"
            "time.sleep(6)\n"
            f"open(r'{marker}', 'w').write('still here')\n",
            encoding="utf-8",
        )
        repo = _fake_repo(tmp_path, (
            "import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, r'{tmp_path / 'grandchild.py'}'])\n"
            "print('up', flush=True)\n"
            "time.sleep(120)\n"
        ))
        runner = CommandRunner(repo)
        runner.start([])
        while runner.events.get(timeout=20)["type"] != "output":
            pass
        runner.stop()
        _drain(runner, timeout=20)
        time.sleep(8)
        assert not marker.exists(), "grandchild outlived Stop"

    def test_pythonw_is_swapped_for_python(self, tmp_path, monkeypatch):
        if os.name != "nt":
            pytest.skip("pythonw is Windows-only")
        (tmp_path / "pythonw.exe").write_bytes(b"")
        (tmp_path / "python.exe").write_bytes(b"")
        monkeypatch.setattr(sys, "executable", str(tmp_path / "pythonw.exe"))
        assert python_exe() == str(tmp_path / "python.exe")

    def test_reader_failure_kills_the_child(self, tmp_path, monkeypatch):
        import gui.runner as runner_mod

        class Boom:
            def __iter__(self):
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "boom")

        killed = []
        fake = types.SimpleNamespace(
            pid=1, stdout=Boom(), poll=lambda: None,
            kill=lambda: killed.append(True), wait=lambda: 0,
        )
        monkeypatch.setattr(runner_mod.subprocess, "Popen", lambda *a, **k: fake)
        runner = CommandRunner(tmp_path)
        runner.start(["x"])
        events = _drain(runner)
        assert events[-1]["type"] == "error"
        assert killed == [True]
        assert runner._process is None


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

class TestCatalog:
    def test_gui_command_is_not_offered(self):
        ids = {spec.command_id for spec in build_command_catalog(cli)}
        assert "gui" not in ids and "ask" in ids and "provider.test" in ids

    def test_positional_starting_with_dash_is_guarded(self):
        ask = get_command_spec(build_command_catalog(cli), "ask")
        args = build_cli_args(ask, {}, {"question": "--mock: what does this flag do?",
                                        "index_name": "idx"})
        assert args[0] == "ask"
        assert args[-2:] == ["--", "--mock: what does this flag do?"]
        assert args.index("--index-name") < args.index("--")
        from click.testing import CliRunner
        # click must now see it as the question, not as an option.  --mock:
        # the command really runs, and must not reach for a model server.
        result = CliRunner().invoke(cli, ["--mock", *args[:-1], "--help"])
        assert "No such option" not in result.output

    def test_ordinary_arguments_keep_their_order(self):
        ask = get_command_spec(build_command_catalog(cli), "ask")
        args = build_cli_args(ask, {"mock": True}, {"question": "what is x", "index_name": "idx"})
        assert args[:3] == ["--mock", "ask", "what is x"]
        assert "--" not in args

    def test_every_default_command_line_is_all_strings(self):
        for spec in build_command_catalog(cli):
            values = {p.name: ("x" if p.required else p.default) for p in spec.params}
            try:
                args = build_cli_args(spec, {}, values)
            except ValueError:
                continue
            assert all(isinstance(a, str) for a in args), spec.command_id


# ---------------------------------------------------------------------------
# Saved state
# ---------------------------------------------------------------------------

class TestState:
    def test_round_trip(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JCODER_GUI_STATE", str(tmp_path / "sub" / "state.json"))
        assert gui_state.load_state() == {}
        assert gui_state.save_state({"provider": "strata", "geometry": "1200x800+0+0"})
        assert gui_state.load_state()["provider"] == "strata"

    def test_off_disables_reads_and_writes(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JCODER_GUI_STATE", "off")
        assert gui_state.state_path() is None
        assert gui_state.save_state({"a": 1}) is False
        assert gui_state.load_state() == {}

    def test_corrupt_file_is_ignored(self, tmp_path, monkeypatch):
        path = tmp_path / "state.json"
        path.write_text("{not json", encoding="utf-8")
        monkeypatch.setenv("JCODER_GUI_STATE", str(path))
        assert gui_state.load_state() == {}
        path.write_text("[1, 2]", encoding="utf-8")
        assert gui_state.load_state() == {}


# ---------------------------------------------------------------------------
# Window (needs Tk)
# ---------------------------------------------------------------------------

@pytest.fixture
def app(monkeypatch, tmp_path):
    import tkinter as tk
    from gui.app import JCoderGuiApp

    monkeypatch.setenv("JCODER_GUI_STATE", str(tmp_path / "gui_state.json"))
    try:
        window = JCoderGuiApp(repo_root=tmp_path)
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    window.withdraw()
    window.update()
    # Whether this checkout happens to be attached or detached is not what
    # these tests are about.
    window.provider_bar._state_fn = lambda _config_dir: {}
    yield window
    try:
        window.destroy()
    except tk.TclError:
        pass


def _select(app, command_id):
    app.selected_command = app.command_lookup[command_id]
    app._render_selected_command()
    app.update()


class TestWindow:
    def test_boots_with_a_command_selected(self, app):
        assert app.selected_command is not None
        assert app.selected_command.command_id == "ask"
        assert "python main.py ask" in app.preview_text.get("1.0", "end-1c") \
            or "Validation pending" in app.preview_text.get("1.0", "end-1c")

    def test_destroy_cancels_the_poll_timer(self, app):
        assert app._poll_job is not None
        app.destroy()
        assert app._poll_job is None and app._closed is True

    def test_output_is_capped(self, app, monkeypatch):
        import gui.app as app_mod

        monkeypatch.setattr(app_mod, "_MAX_OUTPUT_LINES", 50)
        app._append_output("".join(f"line {i}\n" for i in range(500)))
        text = app.output_text.get("1.0", "end-1c")
        assert len(text.splitlines()) <= 51
        assert "line 499" in text and "line 0\n" not in text

    def test_output_is_read_only_but_clearable(self, app):
        app._append_output("hello\n")
        assert str(app.output_text.cget("state")) == "disabled"
        app._clear_output()
        assert app.output_text.get("1.0", "end-1c") == ""

    def test_poll_survives_a_failing_handler(self, app, monkeypatch):
        calls = []

        def boom(event):
            calls.append(event)
            raise RuntimeError("handler failed")

        monkeypatch.setattr(app, "_handle_runner_event", boom)
        monkeypatch.setattr(app, "report_callback_exception", lambda *a: None)
        app.runner.events.put({"type": "finished", "return_code": 0})
        with pytest.raises(RuntimeError):
            app._poll_runner()
        assert calls and app._poll_job is not None      # still armed

    def test_output_events_are_batched(self, app, monkeypatch):
        inserts = []
        original = app._append_output
        monkeypatch.setattr(app, "_append_output", lambda text: (inserts.append(text), original(text)))
        for i in range(200):
            app.runner.events.put({"type": "output", "text": f"\x1b[31mrow {i}\x1b[0m\n"})
        app._poll_runner()
        assert len(inserts) == 1
        assert "row 199" in inserts[0] and "\x1b" not in inserts[0]

    def test_typed_values_survive_switching_commands(self, app):
        _select(app, "ask")
        app.field_handles["question"].setter("why is the sky blue")
        _select(app, "ingest")
        _select(app, "ask")
        assert app.field_handles["question"].getter() == "why is the sky blue"

    def test_agent_run_needs_an_explicit_working_dir(self, app, monkeypatch):
        import gui.app as app_mod

        shown, started = [], []
        monkeypatch.setattr(app_mod.messagebox, "showerror", lambda *a, **k: shown.append(a))
        monkeypatch.setattr(app.runner, "start", lambda *a, **k: started.append((a, k)))
        _select(app, "agent.run")
        app.field_handles["task"].setter("do a thing")
        assert app.field_handles["working_dir"].getter() == ""
        app._run_selected_command()
        assert shown and shown[0][0] == "Working directory" and not started

        app.field_handles["working_dir"].setter(str(app.repo_root))
        app._run_selected_command()
        assert len(started) == 1
        assert "--working-dir" in started[0][0][0]

    def test_busy_runner_is_refused_before_anything_is_written(self, app, monkeypatch):
        import gui.app as app_mod

        warned = []
        monkeypatch.setattr(app_mod.messagebox, "showwarning", lambda *a, **k: warned.append(a))
        monkeypatch.setattr(type(app.runner), "is_running", property(lambda self: True))
        _select(app, "ask")
        app.field_handles["question"].setter("q")
        app._clear_output()
        app._run_selected_command()
        assert warned and app.output_text.get("1.0", "end-1c") == ""

    def test_provider_choice_is_passed_to_the_child(self, app, monkeypatch):
        started = []
        monkeypatch.setattr(app.runner, "start", lambda *a, **k: started.append(k))
        app.provider_bar.combo.configure(values=["(as configured)", "auto", "strata"])
        app.provider_bar.select("strata")
        _select(app, "ask")
        app.field_handles["question"].setter("q")
        app._run_selected_command()
        assert started[0]["env"] == {"JCODER_PROVIDER": "strata"}
        app.provider_bar.select("(as configured)")
        app._run_selected_command()
        assert started[1]["env"] == {}

    def test_state_is_saved_on_close(self, app, monkeypatch):
        app.provider_bar.combo.configure(values=["(as configured)", "auto", "strata"])
        app.provider_bar.select("strata")
        _select(app, "ingest")
        app._on_close()
        saved = gui_state.load_state()
        assert saved["provider"] == "strata" and saved["last_command"] == "ingest"


class TestProviderBar:
    def _bar(self, app, probe):
        from gui.provider_bar import ProviderBar

        bar = ProviderBar(app, app.theme, get_config_dir=lambda: "",
                          probe_fn=probe, profiles_fn=lambda _d: ["strata", "ollama", "auto"],
                          state_fn=lambda _d: {})
        return bar

    def _wait(self, app, bar, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            bar.poll()
            app.update()
            if not bar._busy:
                return
            time.sleep(0.02)
        raise AssertionError("probe did not finish")

    def test_lists_profiles_with_auto_first(self, app):
        bar = self._bar(app, lambda n, d: None)
        assert list(bar.combo.cget("values")) == ["(as configured)", "auto", "ollama", "strata"]
        assert bar.selection == "" and bar.env() == {}

    def test_successful_probe_shows_model_and_context_but_no_key(self, app):
        provider = types.SimpleNamespace(name="strata", model="qwen-test", context_window=131072,
                                         api_key="sk-secret-value")
        result = types.SimpleNamespace(ok=True, provider=provider, latency_ms=12.0, error="")
        seen = []
        bar = self._bar(app, lambda n, d: (seen.append(n), result)[1])
        bar.select("strata")
        bar.test()
        self._wait(app, bar)
        status = bar.status_var.get()
        assert seen == ["strata"]
        assert "Connected: strata" in status and "qwen-test" in status and "131,072" in status
        assert "sk-secret-value" not in status
        assert str(bar.test_button.cget("state")) == "normal"

    def test_failed_probe_says_why(self, app):
        result = types.SimpleNamespace(ok=False, provider=None, latency_ms=3.0,
                                       error="connection refused")
        bar = self._bar(app, lambda n, d: result)
        bar.test()
        self._wait(app, bar)
        assert bar.status_var.get() == "Not reachable: connection refused"

    def test_probe_that_raises_is_reported_not_propagated(self, app):
        def boom(name, config_dir):
            raise OSError("socket exploded")

        bar = self._bar(app, boom)
        bar.test()
        self._wait(app, bar)
        assert "socket exploded" in bar.status_var.get()

    def test_result_for_an_old_selection_is_dropped(self, app):
        import threading

        release = threading.Event()
        provider = types.SimpleNamespace(name="strata", model="m", context_window=0)

        def slow(name, config_dir):
            release.wait(5)
            return types.SimpleNamespace(ok=True, provider=provider, latency_ms=1.0, error="")

        bar = self._bar(app, slow)
        bar.select("strata")
        bar.test()
        bar.select("ollama")               # user changed their mind
        release.set()
        self._wait(app, bar)
        assert bar.status_var.get() == "Not tested"


class TestExternalConsoleCommandLine:
    """The interactive console must not be started through cmd.exe."""

    def test_arguments_with_shell_characters_reach_python_unchanged(self, tmp_path, monkeypatch):
        import subprocess

        from gui import runner as runner_mod

        captured = {}

        def fake_popen(argv, **kwargs):
            captured["argv"] = list(argv)
            captured["kwargs"] = kwargs
            return object()

        monkeypatch.setattr(runner_mod.os, "name", "nt")
        monkeypatch.setattr(runner_mod.subprocess, "Popen", fake_popen)
        cmd_runner = runner_mod.CommandRunner(tmp_path)
        nasty = ["interactive", "--working-dir", "C:/proj & calc.exe", "a|b", "%PATH%", "x^y"]
        cmd_runner._launch_external_console(nasty)
        argv = captured["argv"]
        assert "cmd" not in [str(a).lower() for a in argv[:2]]
        assert argv[-len(nasty):] == nasty
        assert captured["kwargs"].get("shell") in (None, False)
        # Windows quoting round-trips each argument as a single token.
        line = subprocess.list2cmdline(argv[3:])
        assert '"C:/proj & calc.exe"' in line

    def test_hold_open_wrapper_passes_exit_code_and_arguments(self, tmp_path):
        import subprocess
        import sys

        from gui import runner as runner_mod

        script = tmp_path / "main.py"
        script.write_text(
            "import sys\nprint('ARGS=' + '|'.join(sys.argv[1:]))\nsys.exit(0)\n",
            encoding="utf-8")
        out = subprocess.run(
            [sys.executable, "-c", runner_mod._HOLD_OPEN, str(script), "R&D", "a b"],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        assert out.returncode == 0
        assert "ARGS=R&D|a b" in out.stdout

        script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
        failed = subprocess.run(
            [sys.executable, "-c", runner_mod._HOLD_OPEN, str(script)],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        assert failed.returncode == 3
        assert "Press Enter" in failed.stdout
