"""Small Tk action helpers used by GUI e2e tests."""

from __future__ import annotations

import time
import tkinter as tk
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Action:
    action_id: str
    kind: str
    widget_class: str
    widget_path: str
    label: str = ""
    state: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _pump_events(root: tk.Tk, ms: int = 50) -> None:
    deadline = time.time() + (ms / 1000.0)
    while time.time() < deadline:
        try:
            root.update_idletasks()
            root.update()
        except tk.TclError:
            break
        time.sleep(0.005)


def _install_callback_error_trap(app: tk.Tk) -> None:
    """Capture Tk callback failures so tests can fail on async exceptions."""
    errors: list[tuple[type[BaseException], BaseException, Any]] = []
    prior_handler = getattr(app, "report_callback_exception", None)

    def _capture(exc: type[BaseException], val: BaseException, tb: Any) -> None:
        errors.append((exc, val, tb))
        if callable(prior_handler):
            try:
                prior_handler(exc, val, tb)
            except Exception:
                pass

    app._gui_test_callback_errors = errors
    app.report_callback_exception = _capture


def _raise_callback_error(app: tk.Tk, baseline_errors: int) -> None:
    errors = getattr(app, "_gui_test_callback_errors", [])
    if len(errors) <= baseline_errors:
        return
    _exc, value, tb = errors[baseline_errors]
    raise value.with_traceback(tb)


def _invoke_action(app: tk.Tk, action: Action, pump_ms: int = 50) -> None:
    """Invoke a small set of widget actions and surface delayed callback errors."""
    baseline_errors = len(getattr(app, "_gui_test_callback_errors", []))

    widget = app.nametowidget(action.widget_path)
    if action.kind == "button":
        if hasattr(widget, "invoke"):
            widget.invoke()
        else:
            widget.event_generate("<Button-1>")
            widget.event_generate("<ButtonRelease-1>")
        _pump_events(app, pump_ms)
        _raise_callback_error(app, baseline_errors)
        return

    if action.kind == "combobox":
        values = list(action.details.get("values", []) or getattr(widget, "cget", lambda *_: ())("values") or ())
        for value in values[:1]:
            widget.set(value)
            widget.event_generate("<<ComboboxSelected>>")
            _pump_events(app, pump_ms)
            _raise_callback_error(app, baseline_errors)
        return

    raise ValueError(f"Unsupported action kind: {action.kind}")
