"""HybridRAG-style GUI/CLI parity checks adapted for JCoder."""

from __future__ import annotations

import shutil
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from gui.app import JCoderGuiApp

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"
STATUS_MISSING = "missing_gui_surface"
STATUS_MANUAL = "manual_check_required"


@dataclass(frozen=True)
class CliParityCheck:
    cli_command: str
    title: str
    category: str
    gui_surface: str
    probe_name: str | None = None
    notes: str = ""
    requires_backends: bool = False


@dataclass
class ProbeOutcome:
    status: str
    detail: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CliParityResult:
    cli_command: str
    title: str
    category: str
    gui_surface: str
    status: str
    detail: str = ""
    notes: str = ""
    elapsed_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


DEFAULT_CLI_CHECKS: tuple[CliParityCheck, ...] = (
    CliParityCheck(
        cli_command="gui",
        title="Boot GUI shell",
        category="launcher",
        gui_surface="JCoderGuiApp shell",
        probe_name="_probe_boot_gui",
        notes="Confirms the command center boots and mounts its core panes.",
    ),
    CliParityCheck(
        cli_command="doctor.check",
        title="Inspect doctor surface",
        category="ops",
        gui_surface="Command list + doctor preview",
        probe_name="_probe_doctor_surface",
        notes="Maps the doctor CLI surface to the command center form and preview.",
    ),
    CliParityCheck(
        cli_command="ingest",
        title="Run mock ingest",
        category="core",
        gui_surface="Command form + output panel",
        probe_name="_probe_ingest",
        notes="Indexes a temporary sample repository through the GUI with mock backends.",
        requires_backends=True,
    ),
    CliParityCheck(
        cli_command="ask",
        title="Run mock ask",
        category="core",
        gui_surface="Command form + output panel",
        probe_name="_probe_ask",
        notes="Queries the indexed sample repository through the GUI.",
        requires_backends=True,
    ),
    CliParityCheck(
        cli_command="interactive",
        title="Inspect interactive-console surface",
        category="manual",
        gui_surface="Interactive command preview + launch button",
        probe_name="_probe_interactive_surface",
        notes="The external console launch remains a manual QA step.",
    ),
)


class GuiCliParityHarness:
    def __init__(
        self,
        *,
        checks: Sequence[CliParityCheck] | None = None,
        project_root: Path | None = None,
        boot_app: Callable[[], Any] | None = None,
        attach_backends: Callable[[Any], Any] | None = None,
        attach_mode: str = "auto",
    ) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2])
        self.checks = tuple(checks or DEFAULT_CLI_CHECKS)
        self.boot_app = boot_app or self._default_boot_app
        self.attach_backends = attach_backends or self._default_attach_backends
        self.attach_mode = str(attach_mode or "auto").strip().lower()

        self._app: Any = None
        self._backends_attached = False
        self._fixture_root: Path | None = None
        self._config_dir: Path | None = None
        self._sample_repo: Path | None = None
        self._sample_index = "gui_parity"
        self._index_ready = False

    def available_commands(self) -> list[str]:
        return [check.cli_command for check in self.checks]

    def run(
        self,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        started = time.time()
        results: list[CliParityResult] = []
        try:
            for check in self._select_checks(only=only, skip=skip):
                results.append(self._run_check(check))
        finally:
            self._shutdown()

        counts = self._count_statuses(results)
        return {
            "report_name": "gui_cli_parity",
            "timestamp": datetime.now().astimezone().isoformat(),
            "attach_mode": self.attach_mode,
            "ok": counts[STATUS_FAILED] == 0,
            "strict_ok": (
                counts[STATUS_FAILED] == 0
                and counts[STATUS_MISSING] == 0
                and counts[STATUS_MANUAL] == 0
            ),
            "counts": counts,
            "elapsed_ms": int((time.time() - started) * 1000),
            "results": [asdict(result) for result in results],
        }

    def _select_checks(
        self,
        *,
        only: Iterable[str] | None,
        skip: Iterable[str] | None,
    ) -> list[CliParityCheck]:
        only_set = {item for item in (only or ())}
        skip_set = {item for item in (skip or ())}
        selected: list[CliParityCheck] = []
        for check in self.checks:
            if only_set and check.cli_command not in only_set:
                continue
            if check.cli_command in skip_set:
                continue
            selected.append(check)
        return selected

    def _run_check(self, check: CliParityCheck) -> CliParityResult:
        started = time.time()
        if not check.probe_name:
            outcome = ProbeOutcome(
                STATUS_MISSING,
                "No probe is wired for this CLI parity target yet.",
            )
        else:
            try:
                self._ensure_app()
                if check.requires_backends:
                    backend_outcome = self._ensure_backends()
                    if backend_outcome is not None:
                        outcome = backend_outcome
                    else:
                        outcome = getattr(self, check.probe_name)()
                else:
                    outcome = getattr(self, check.probe_name)()
            except Exception as exc:
                outcome = ProbeOutcome(
                    STATUS_FAILED,
                    str(exc),
                    {"traceback": traceback.format_exc()},
                )

        return CliParityResult(
            cli_command=check.cli_command,
            title=check.title,
            category=check.category,
            gui_surface=check.gui_surface,
            status=outcome.status,
            detail=outcome.detail,
            notes=check.notes,
            elapsed_ms=int((time.time() - started) * 1000),
            metadata=outcome.metadata,
        )

    def _default_boot_app(self) -> JCoderGuiApp:
        app = JCoderGuiApp(repo_root=self.project_root)
        app.withdraw()
        app.update_idletasks()
        app.update()
        return app

    def _default_attach_backends(self, _app: Any) -> None:
        return None

    def _ensure_app(self) -> Any:
        if self._app is None:
            self._app = self.boot_app()
        return self._app

    def _ensure_backends(self) -> ProbeOutcome | None:
        if self._backends_attached:
            return None
        if self.attach_mode == "never":
            return ProbeOutcome(STATUS_SKIPPED, "Backend-backed GUI probe skipped because attach_mode=never.")
        self.attach_backends(self._ensure_app())
        self._backends_attached = True
        return None

    def _shutdown(self) -> None:
        app = self._app
        self._app = None
        if app is not None:
            try:
                app.destroy()
            except Exception:
                pass
        fixture_root = self._fixture_root
        self._fixture_root = None
        self._config_dir = None
        self._sample_repo = None
        self._index_ready = False
        if fixture_root is not None:
            shutil.rmtree(fixture_root, ignore_errors=True)

    def _ensure_fixture(self) -> None:
        if self._fixture_root is not None:
            return

        temp_base = self.project_root / ".tmp_gui_cli_parity"
        temp_base.mkdir(parents=True, exist_ok=True)
        fixture_root = Path(tempfile.mkdtemp(prefix="run_", dir=str(temp_base)))
        config_dir = fixture_root / "config"
        data_dir = fixture_root / "data"
        sample_repo = fixture_root / "sample_repo"
        config_dir.mkdir(parents=True, exist_ok=True)
        sample_repo.mkdir(parents=True, exist_ok=True)
        (sample_repo / "sample.py").write_text(
            "def greet(name):\n"
            "    \"\"\"Return a greeting for the supplied user.\"\"\"\n"
            "    return f\"hello {name}\"\n",
            encoding="utf-8",
        )
        (config_dir / "default.yaml").write_text(
            "storage:\n"
            f"  data_dir: \"{data_dir.as_posix()}\"\n"
            f"  index_dir: \"{(data_dir / 'indexes').as_posix()}\"\n",
            encoding="utf-8",
        )
        self._fixture_root = fixture_root
        self._config_dir = config_dir
        self._sample_repo = sample_repo

    def _configure_mock_runtime(self) -> None:
        self._ensure_fixture()
        app = self._ensure_app()
        app.config_dir_var.set(str(self._config_dir))
        app.mock_var.set(True)
        app.update_idletasks()
        app.update()

    def _select_command(self, command_id: str) -> None:
        app = self._ensure_app()
        app.selected_command = app.command_lookup[command_id]
        app._render_selected_command()
        app.update_idletasks()
        app.update()

    def _set_field(self, name: str, value: object) -> None:
        app = self._ensure_app()
        app.field_handles[name].setter(value)
        app.update_idletasks()
        app.update()

    def _run_selected_command(self, timeout: float = 60.0) -> tuple[str, str]:
        app = self._ensure_app()
        app._run_selected_command()
        deadline = time.time() + timeout
        while time.time() < deadline:
            app.update_idletasks()
            app.update()
            status = app.status_var.get()
            if status.startswith("Completed") or status.startswith("Exited") or status == "Execution failed":
                output = ""
                if app.output_text is not None:
                    output = app.output_text.get("1.0", "end-1c")
                return status, output
            time.sleep(0.05)
        raise TimeoutError(f"GUI command timed out; last status was {app.status_var.get()!r}")

    def _probe_boot_gui(self) -> ProbeOutcome:
        app = self._ensure_app()
        mounted = (
            app.command_list.size() > 0
            and app.preview_text is not None
            and app.output_text is not None
            and app.selected_command is not None
        )
        if not mounted:
            return ProbeOutcome(STATUS_FAILED, "Command list, preview, output, or initial selection is missing.")
        return ProbeOutcome(
            STATUS_PASSED,
            "Command list, preview, output, and initial selection are mounted.",
            {"selected_command": app.selected_command.command_id},
        )

    def _probe_doctor_surface(self) -> ProbeOutcome:
        self._select_command("doctor.check")
        app = self._ensure_app()
        preview = ""
        if app.preview_text is not None:
            preview = app.preview_text.get("1.0", "end-1c")
        if "doctor check" not in preview:
            return ProbeOutcome(STATUS_FAILED, f"Doctor preview did not render correctly: {preview!r}")
        return ProbeOutcome(
            STATUS_PASSED,
            "Doctor command is selectable and its preview is rendered.",
            {"preview": preview},
        )

    def _probe_ingest(self) -> ProbeOutcome:
        self._configure_mock_runtime()
        self._select_command("ingest")
        app = self._ensure_app()
        app._clear_output()
        self._set_field("path", str(self._sample_repo))
        self._set_field("index_name", self._sample_index)
        status, output = self._run_selected_command()
        if status == "Completed" and ("[OK] Ingested" in output or "Ingested " in output):
            self._index_ready = True
            return ProbeOutcome(
                STATUS_PASSED,
                "Mock ingest completed successfully.",
                {"status": status},
            )
        return ProbeOutcome(STATUS_FAILED, status or "Mock ingest failed.", {"output": output})

    def _probe_ask(self) -> ProbeOutcome:
        if not self._index_ready:
            ingest_outcome = self._probe_ingest()
            if ingest_outcome.status != STATUS_PASSED:
                return ProbeOutcome(
                    STATUS_SKIPPED,
                    f"Ask probe skipped because ingest did not pass: {ingest_outcome.detail}",
                )
        self._configure_mock_runtime()
        self._select_command("ask")
        app = self._ensure_app()
        app._clear_output()
        self._set_field("question", "How does greet work?")
        self._set_field("index_name", self._sample_index)
        status, output = self._run_selected_command()
        if status == "Completed" and "Question: How does greet work?" in output and "greet" in output.lower():
            return ProbeOutcome(
                STATUS_PASSED,
                "Mock ask completed successfully.",
                {"status": status},
            )
        return ProbeOutcome(STATUS_FAILED, status or "Mock ask failed.", {"output": output})

    def _probe_interactive_surface(self) -> ProbeOutcome:
        self._select_command("interactive")
        app = self._ensure_app()
        preview = ""
        if app.preview_text is not None:
            preview = app.preview_text.get("1.0", "end-1c")
        if app.run_button.cget("text") != "Launch Interactive Console":
            return ProbeOutcome(STATUS_FAILED, "Interactive command did not switch the primary action label.")
        if "interactive" not in preview:
            return ProbeOutcome(STATUS_FAILED, f"Interactive preview did not render correctly: {preview!r}")
        return ProbeOutcome(
            STATUS_MANUAL,
            "Interactive console launch surface is present; opening a new console stays manual.",
            {"preview": preview},
        )

    @staticmethod
    def _count_statuses(results: Sequence[CliParityResult]) -> dict[str, int]:
        counts = {
            STATUS_PASSED: 0,
            STATUS_FAILED: 0,
            STATUS_SKIPPED: 0,
            STATUS_MISSING: 0,
            STATUS_MANUAL: 0,
        }
        for result in results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts
