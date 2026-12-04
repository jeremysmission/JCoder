"""Model-server picker and connection test for the JCoder GUI.

Before this the window gave no way to see or change which model server a
command would use: that meant editing YAML, and a server that was down was
discovered only from the failed command's output.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, List, Optional

AS_CONFIGURED = "(as configured)"


def _default_profiles(config_dir: Optional[str]) -> List[str]:
    from core.providers import available_profiles

    return list(available_profiles(config_dir or None))


def _default_probe(name: Optional[str], config_dir: Optional[str]):
    from core.providers import probe

    # Reads the server's model list only; no generation request is sent, so
    # this is safe to press while the model is busy.
    return probe(name or None, config_dir or None, timeout=4.0)


def _default_attach(name: Optional[str], config_dir: Optional[str]):
    """Attach to ``name`` (or the last server / first one running) and check it."""
    from core import providers as pv

    cfg = config_dir or None
    target = name or pv.load_attachment(cfg).target
    if not target:
        found = pv.auto_detect(cfg)
        if found is None:
            return pv.ProbeResult(ok=False, error="no running model server was found")
        target = found.name
    return pv.attach_checked(target, cfg, timeout=4.0)


def _default_detach(config_dir: Optional[str]) -> None:
    from core.providers import detach

    detach(config_dir or None)


def _default_state(config_dir: Optional[str]) -> Dict[str, str]:
    from core.providers import attachment_summary

    return attachment_summary(config_dir or None)


def describe_state(summary: Dict[str, str]) -> str:
    """One line saying what JCoder is attached to."""
    if summary.get("state") == "detached":
        return "Detached: JCoder will not contact a model server"
    return f"Attached: {summary.get('target') or 'auto'}"


def describe_probe(result) -> str:
    """One line for the status label.  Never includes a key."""
    if getattr(result, "detached", False):
        return "Detached: JCoder will not contact a model server"
    if not result.ok:
        return f"Not reachable: {result.error or 'no answer'}"
    p = result.provider
    parts = [f"Connected: {p.name}", p.model or "no model listed"]
    if p.context_window:
        parts.append(f"{p.context_window:,} token context")
    parts.append(f"{result.latency_ms:.0f} ms")
    return "  |  ".join(parts)


class ProviderBar(ttk.Frame):
    """Combobox of provider profiles, a Test button and a status line."""

    def __init__(
        self,
        parent,
        theme: Dict[str, str],
        get_config_dir: Callable[[], str],
        on_change: Optional[Callable[[], None]] = None,
        probe_fn: Callable = _default_probe,
        profiles_fn: Callable = _default_profiles,
        attach_fn: Callable = _default_attach,
        detach_fn: Callable = _default_detach,
        state_fn: Callable = _default_state,
    ) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self._theme = theme
        self._get_config_dir = get_config_dir
        self._on_change = on_change
        self._probe_fn = probe_fn
        self._profiles_fn = profiles_fn
        self._attach_fn = attach_fn
        self._detach_fn = detach_fn
        self._state_fn = state_fn
        self._results: queue.Queue = queue.Queue()
        self._generation = 0
        self._busy = False

        self.choice_var = tk.StringVar(value=AS_CONFIGURED)
        self.status_var = tk.StringVar(value="Not tested")

        ttk.Label(self, text="Model Server", style="PanelSubtle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 4))
        self.combo = ttk.Combobox(self, textvariable=self.choice_var,
                                  state="readonly", width=24)
        self.combo.grid(row=1, column=0, sticky="w", padx=(0, 8))
        self.test_button = ttk.Button(self, text="Test Connection",
                                      style="Tertiary.TButton", command=self.test)
        self.test_button.grid(row=1, column=1, padx=(0, 6))
        # Attach makes the chosen server the one JCoder uses from now on;
        # Detach makes JCoder use none.  Neither touches the server itself.
        self.attach_button = ttk.Button(self, text="Attach",
                                        style="Tertiary.TButton", command=self.attach)
        self.attach_button.grid(row=1, column=2, padx=(0, 6))
        self.detach_button = ttk.Button(self, text="Detach",
                                        style="Tertiary.TButton", command=self.detach)
        self.detach_button.grid(row=1, column=3, padx=(0, 12))
        self.status_label = tk.Label(
            self, textvariable=self.status_var, anchor="w", justify=tk.LEFT,
            bg=theme["panel_bg"], fg=theme.get("muted_fg", theme["fg"]),
        )
        self.status_label.grid(row=1, column=4, sticky="ew")
        self.columnconfigure(4, weight=1)

        self.choice_var.trace_add("write", lambda *_: self._changed())
        self.refresh_profiles()
        self.show_state()

    # -- selection -------------------------------------------------------

    @property
    def selection(self) -> str:
        """Chosen profile name, or "" to leave the configuration alone."""
        value = self.choice_var.get().strip()
        return "" if value in ("", AS_CONFIGURED) else value

    def select(self, name: str) -> None:
        values = list(self.combo.cget("values"))
        self.choice_var.set(name if name in values else AS_CONFIGURED)

    def env(self) -> Dict[str, str]:
        """Environment for child commands; empty when nothing is chosen.

        While JCoder is detached nothing is passed, whatever the box shows:
        a name in the environment would override the saved state and send
        the command to that server after all.
        """
        if self.is_detached():
            return {}
        return {"JCODER_PROVIDER": self.selection} if self.selection else {}

    # -- attach / detach -------------------------------------------------

    def state(self) -> Dict[str, str]:
        try:
            return dict(self._state_fn(self._get_config_dir()))
        except Exception:
            return {}

    def is_detached(self) -> bool:
        return self.state().get("state") == "detached"

    def show_state(self) -> None:
        """Put the saved attach/detach state on the status line."""
        summary = self.state()
        if summary:
            detached = summary.get("state") == "detached"
            self._set_status(describe_state(summary), False if detached else None)

    def detach(self) -> None:
        """Stop using any model server.  Immediate; nothing is contacted."""
        self._generation += 1          # an in-flight test or attach is stale
        try:
            self._detach_fn(self._get_config_dir())
        except Exception as exc:
            self._set_status(f"Could not detach: {exc}", False)
            return
        self.show_state()
        if self._on_change:
            self._on_change()

    def attach(self) -> None:
        """Attach to the chosen server on a worker thread, then show it."""
        self._start(lambda name, config_dir: self._attach_fn(name, config_dir),
                    "Attaching...")

    def refresh_profiles(self) -> None:
        try:
            names = self._profiles_fn(self._get_config_dir())
        except Exception:
            names = []
        ordered = [AS_CONFIGURED]
        for name in ["auto", *sorted(n for n in names if n != "auto")]:
            if name not in ordered:
                ordered.append(name)
        self.combo.configure(values=ordered)
        if self.choice_var.get() not in ordered:
            self.choice_var.set(AS_CONFIGURED)

    def _changed(self) -> None:
        self._generation += 1          # an in-flight test is now stale
        self._set_status("Not tested", None)
        if self._on_change:
            self._on_change()

    # -- connection test -------------------------------------------------

    def test(self) -> None:
        """Probe the chosen server on a worker thread."""
        self._start(lambda name, config_dir: self._probe_fn(name, config_dir),
                    "Testing...")

    def _start(self, work_fn: Callable, label: str) -> None:
        if self._busy:
            return
        self._busy = True
        self._generation += 1
        generation = self._generation
        name, config_dir = self.selection, self._get_config_dir()
        for button in (self.test_button, self.attach_button):
            button.configure(state="disabled")
        self._set_status(label, None)

        def work() -> None:
            try:
                outcome = work_fn(name, config_dir)
            except Exception as exc:       # reported on the status line
                outcome = exc
            self._results.put((generation, outcome))

        threading.Thread(target=work, daemon=True).start()

    def poll(self) -> None:
        """Apply finished tests.  Call from the Tk thread."""
        while True:
            try:
                generation, outcome = self._results.get_nowait()
            except queue.Empty:
                return
            self._busy = False
            for button in (self.test_button, self.attach_button):
                button.configure(state="normal")
            if generation != self._generation:
                continue                   # selection changed meanwhile
            if isinstance(outcome, Exception):
                self._set_status(f"Not reachable: {outcome}", False)
            else:
                self._set_status(describe_probe(outcome), bool(outcome.ok))

    def _set_status(self, text: str, ok: Optional[bool]) -> None:
        theme = self._theme
        if ok is None:
            colour = theme.get("muted_fg", theme["fg"])
        elif ok:
            colour = theme.get("success", theme["fg"])
        else:
            colour = theme.get("danger", theme["fg"])
        self.status_var.set(text if len(text) <= 220 else text[:217] + "...")
        self.status_label.configure(fg=colour)
