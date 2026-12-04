"""Tkinter command center for JCoder."""

from __future__ import annotations

import os
import queue
import re
import shlex
import subprocess
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from gui.command_catalog import CommandSpec, ParamSpec, build_cli_args, build_command_catalog
from gui.provider_bar import ProviderBar
from gui.runner import CommandRunner
from gui.state import load_state, save_state
from gui.theme import DARK, FONT_MONO, FONT_SMALL, apply_ttk_styles

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_SIZE_RE = re.compile(r"^(\d{3,5})x(\d{3,5})")
_POLL_MS = 80
_MAX_EVENTS_PER_TICK = 2000      # bounded work per tick keeps the window responsive
_MAX_OUTPUT_LINES = 5000         # the output pane used to grow without limit
_BUSY_MESSAGE = "A command is already running. Stop it first."


def format_command(cli_args: list[str]) -> str:
    """The command as it can be pasted into a terminal in the checkout."""
    parts = ["python", "main.py", *cli_args]
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)


@dataclass
class _FieldHandle:
    spec: ParamSpec
    widget: Any
    getter: Callable[[], object]
    setter: Callable[[object], None]


class JCoderGuiApp(tk.Tk):
    """Main JCoder GUI window."""

    def __init__(self, repo_root: Path | None = None, root_cli: Any = None,
                 auto_probe: bool = False):
        super().__init__()
        if root_cli is None:
            # Imported here, not at module import, so a broken dependency
            # surfaces as an error dialog (see main) instead of nothing.
            from cli.commands import cli as root_cli
        self.repo_root = Path(repo_root or Path(__file__).resolve().parent.parent)
        self.theme = DARK
        self.catalog = build_command_catalog(root_cli)
        self.runner = CommandRunner(self.repo_root)
        self.command_lookup = {spec.command_id: spec for spec in self.catalog}
        self.filtered_ids = [spec.command_id for spec in self.catalog]
        self.selected_command: CommandSpec | None = None
        self.field_handles: dict[str, _FieldHandle] = {}
        self.output_text: tk.Text | None = None
        self.preview_text: tk.Text | None = None
        self._state = load_state()
        self._values_by_command: dict[str, dict[str, object]] = {}
        self._rendered_command_id: str | None = None
        self._wrap_labels: list[Any] = []
        self._poll_job: str | None = None
        self._closed = False

        self.search_var = tk.StringVar()
        self.config_dir_var = tk.StringVar(value=str(self._state.get("config_dir", "") or ""))
        self.mock_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Idle")

        self.title("JCoder Command Center")
        self.geometry(self._initial_geometry())
        self.minsize(960, 700)
        self.configure(bg=self.theme["bg"])
        apply_ttk_styles(self.theme)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_layout()
        self._bind_global_updates()
        self._bind_shortcuts()
        self._refresh_command_list()
        self._select_initial_command()
        self._poll_job = self.after(_POLL_MS, self._poll_runner)
        if auto_probe:
            self.after(400, self.provider_bar.test)

    def _initial_geometry(self) -> str:
        """Saved size if it still fits, else most of the screen."""
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        match = _SIZE_RE.match(str(self._state.get("geometry", "")))
        if match:
            width, height = int(match.group(1)), int(match.group(2))
            if 960 <= width <= screen_w and 700 <= height <= screen_h:
                return f"{width}x{height}"
        width = max(960, min(1440, screen_w - 80))
        height = max(700, min(920, screen_h - 120))
        return f"{width}x{height}"

    def _build_layout(self) -> None:
        header = ttk.Frame(self, padding=(16, 12, 16, 8))
        header.pack(fill=tk.X)
        ttk.Label(header, text="JCoder Command Center", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header,
            text="Generated from the live Click command tree. Standard commands stream output below.  "
                 "Ctrl+Enter or F5 runs, Esc stops, Ctrl+L clears, Ctrl+F searches.",
            style="Subtle.TLabel",
        ).pack(anchor=tk.W, pady=(4, 0))

        toolbar = ttk.Frame(self, style="Panel.TFrame", padding=(16, 12))
        toolbar.pack(fill=tk.X, padx=16, pady=(0, 12))
        ttk.Label(toolbar, text="Global Options", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(toolbar, text="Config Dir", style="PanelSubtle.TLabel").grid(row=1, column=0, sticky="w", pady=(10, 4))
        config_entry = ttk.Entry(toolbar, textvariable=self.config_dir_var, width=64)
        config_entry.grid(row=2, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(toolbar, text="Browse", command=self._browse_config_dir).grid(row=2, column=1, padx=(0, 12))
        ttk.Checkbutton(toolbar, text="Use Mock Backends", variable=self.mock_var).grid(row=2, column=2, sticky="w")
        self.provider_bar = ProviderBar(
            toolbar,
            self.theme,
            get_config_dir=lambda: self.config_dir_var.get().strip(),
        )
        self.provider_bar.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        self.provider_bar.select(str(self._state.get("provider", "") or ""))
        toolbar.columnconfigure(0, weight=1)

        body = ttk.Frame(self, padding=(16, 0, 16, 16))
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_nav_panel(body)
        self._build_main_panel(body)

    def _build_nav_panel(self, parent: ttk.Frame) -> None:
        nav = ttk.Frame(parent, style="Panel.TFrame", padding=16)
        nav.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        nav.rowconfigure(2, weight=1)
        nav.columnconfigure(0, weight=1)

        ttk.Label(nav, text="Commands", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
        self.search_entry = ttk.Entry(nav, textvariable=self.search_var)
        self.search_entry.grid(row=1, column=0, sticky="ew", pady=(14, 10))

        list_frame = tk.Frame(nav, bg=self.theme["panel_bg"], highlightbackground=self.theme["border"], highlightthickness=1)
        list_frame.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.command_list = tk.Listbox(
            list_frame,
            bg=self.theme["panel_bg"],
            fg=self.theme["fg"],
            selectbackground=self.theme["accent"],
            selectforeground=self.theme["accent_fg"],
            activestyle="none",
            relief="flat",
            borderwidth=0,
            font=FONT_SMALL,
            height=6,
            yscrollcommand=scrollbar.set,
            # Otherwise selecting text anywhere else clears the highlight.
            exportselection=False,
        )
        self.command_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.configure(command=self.command_list.yview)
        self.command_list.bind("<<ListboxSelect>>", self._on_command_select)

    def _build_main_panel(self, parent: ttk.Frame) -> None:
        main = ttk.Frame(parent)
        main.grid(row=0, column=1, sticky="nsew")
        main.rowconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)
        main.columnconfigure(0, weight=1)

        form_card = ttk.Frame(main, style="Panel.TFrame", padding=16)
        form_card.grid(row=0, column=0, sticky="nsew")
        form_card.columnconfigure(0, weight=1)
        form_card.rowconfigure(5, weight=1)
        ttk.Label(form_card, text="Command Details", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
        self.command_title = ttk.Label(form_card, text="", style="PanelTitle.TLabel")
        self.command_title.grid(row=1, column=0, sticky="w", pady=(12, 0))
        self.command_help = ttk.Label(form_card, text="", style="PanelSubtle.TLabel", wraplength=900, justify=tk.LEFT)
        self.command_help.grid(row=2, column=0, sticky="w", pady=(2, 12))

        ttk.Label(form_card, text="Command Preview", style="PanelSubtle.TLabel").grid(row=3, column=0, sticky="w", pady=(0, 4))
        self.preview_text = tk.Text(
            form_card,
            height=3,
            bg=self.theme["input_bg"],
            fg=self.theme["fg"],
            insertbackground=self.theme["fg"],
            relief="flat",
            borderwidth=0,
            font=FONT_MONO,
            wrap="word",
        )
        self.preview_text.grid(row=4, column=0, sticky="ew")
        self.preview_text.configure(state="disabled")

        form_container = ttk.Frame(form_card, style="Panel.TFrame")
        form_container.grid(row=5, column=0, sticky="nsew", pady=(12, 0))
        form_container.rowconfigure(0, weight=1)
        form_container.columnconfigure(0, weight=1)

        # Small requested sizes: the grid weights stretch these to fill the
        # window, while the defaults (a 24-line Text, a 7 cm canvas) made the
        # window ask for ~1300 px of height and clip on a laptop screen.
        self.form_canvas = tk.Canvas(
            form_container,
            bg=self.theme["panel_bg"],
            highlightthickness=0,
            borderwidth=0,
            height=110,
        )
        self.form_canvas.grid(row=0, column=0, sticky="nsew")
        form_scroll = ttk.Scrollbar(form_container, orient=tk.VERTICAL, command=self.form_canvas.yview)
        form_scroll.grid(row=0, column=1, sticky="ns")
        self.form_canvas.configure(yscrollcommand=form_scroll.set)
        self.form_frame = ttk.Frame(self.form_canvas, style="Panel.TFrame")
        self.form_frame.columnconfigure(0, weight=1)
        self.form_window = self.form_canvas.create_window((0, 0), window=self.form_frame, anchor="nw")
        self.form_frame.bind("<Configure>", self._sync_form_scrollregion)
        self.form_canvas.bind("<Configure>", self._sync_form_width)
        # The wheel only scrolled the form when the pointer was on the
        # scrollbar itself.
        self.form_canvas.bind("<Enter>", lambda _e: self.form_canvas.bind_all("<MouseWheel>", self._on_form_wheel))
        self.form_canvas.bind("<Leave>", lambda _e: self.form_canvas.unbind_all("<MouseWheel>"))

        action_bar = ttk.Frame(main, style="Panel.TFrame", padding=(16, 12))
        action_bar.grid(row=1, column=0, sticky="ew", pady=(12, 12))
        self.run_button = ttk.Button(action_bar, text="Run Command", style="Accent.TButton", command=self._run_selected_command)
        self.run_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(action_bar, text="Stop", style="Tertiary.TButton", command=self._stop_command, state="disabled")
        self.stop_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(action_bar, text="Clear Output", style="Tertiary.TButton", command=self._clear_output).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(action_bar, text="Copy Command", style="Tertiary.TButton", command=self._copy_preview).pack(side=tk.LEFT, padx=(8, 0))
        self.status_label = ttk.Label(action_bar, textvariable=self.status_var, style="PanelSubtle.TLabel")
        self.status_label.pack(side=tk.RIGHT)

        output_card = ttk.Frame(main, style="Panel.TFrame", padding=16)
        output_card.grid(row=2, column=0, sticky="nsew")
        output_card.rowconfigure(1, weight=1)
        output_card.columnconfigure(0, weight=1)
        ttk.Label(output_card, text="Command Output", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
        self.output_text = tk.Text(
            output_card,
            bg=self.theme["input_bg"],
            fg=self.theme["fg"],
            insertbackground=self.theme["fg"],
            relief="flat",
            borderwidth=0,
            # Tables and tracebacks are unreadable when re-wrapped.
            wrap="none",
            font=FONT_MONO,
            height=6,
            width=40,
        )
        self.output_text.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        output_scroll = ttk.Scrollbar(output_card, orient=tk.VERTICAL, command=self.output_text.yview)
        output_scroll.grid(row=1, column=1, sticky="ns", pady=(12, 0))
        output_xscroll = ttk.Scrollbar(output_card, orient=tk.HORIZONTAL, command=self.output_text.xview)
        output_xscroll.grid(row=2, column=0, sticky="ew")
        self.output_text.configure(yscrollcommand=output_scroll.set, xscrollcommand=output_xscroll.set)
        # Read-only, but still selectable and copyable.
        self.output_text.configure(state="disabled")

    def _bind_global_updates(self) -> None:
        self.search_var.trace_add("write", lambda *_: self._refresh_command_list())
        self.config_dir_var.trace_add("write", lambda *_: self._on_config_dir_change())
        self.mock_var.trace_add("write", lambda *_: self._update_preview())

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-Return>", lambda _e: self._run_selected_command())
        self.bind("<F5>", lambda _e: self._run_selected_command())
        self.bind("<Escape>", lambda _e: self._stop_command())
        self.bind("<Control-l>", lambda _e: self._clear_output())
        self.bind("<Control-f>", lambda _e: self.search_entry.focus_set())

    def _on_config_dir_change(self) -> None:
        self.provider_bar.refresh_profiles()
        self._update_preview()

    def _on_form_wheel(self, event) -> None:
        first, last = self.form_canvas.yview()
        if first <= 0.0 and last >= 1.0:
            return                       # everything is visible already
        self.form_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _sync_form_scrollregion(self, event=None) -> None:
        self.form_canvas.configure(scrollregion=self.form_canvas.bbox("all"))

    def _sync_form_width(self, event) -> None:
        self.form_canvas.itemconfigure(self.form_window, width=event.width)
        # Help text was wrapped at a fixed 880 px whatever the window size.
        wrap = max(320, event.width - 24)
        self.command_help.configure(wraplength=wrap)
        for label in self._wrap_labels:
            label.configure(wraplength=wrap)

    def _refresh_command_list(self) -> None:
        search_term = self.search_var.get().strip().lower()
        selected_command_id = self.selected_command.command_id if self.selected_command else None
        self.filtered_ids = []
        self.command_list.delete(0, tk.END)
        selected_index = None
        for spec in self.catalog:
            haystack = f"{spec.display_name} {spec.help_text} {spec.command_id}".lower()
            if search_term and search_term not in haystack:
                continue
            self.filtered_ids.append(spec.command_id)
            self.command_list.insert(tk.END, spec.display_name)
            if spec.command_id == selected_command_id:
                selected_index = len(self.filtered_ids) - 1
        if selected_index is not None:
            self.command_list.selection_set(selected_index)

    def _select_initial_command(self) -> None:
        if not self.filtered_ids:
            return
        wanted = str(self._state.get("last_command", "") or "")
        if wanted not in self.filtered_ids:
            wanted = "ask"
        initial_index = self.filtered_ids.index(wanted) if wanted in self.filtered_ids else 0
        self.command_list.selection_set(initial_index)
        self.command_list.see(initial_index)
        # Called directly: a generated <<ListboxSelect>> is not delivered
        # reliably to a window that has not been mapped yet.
        self._on_command_select()

    def _on_command_select(self, event=None) -> None:
        selection = self.command_list.curselection()
        if not selection:
            return
        command_id = self.filtered_ids[selection[0]]
        self.selected_command = self.command_lookup[command_id]
        self._render_selected_command()

    def _render_selected_command(self) -> None:
        if self.selected_command is None:
            return
        # Switching commands used to throw away everything typed so far.
        if self._rendered_command_id and self.field_handles:
            self._values_by_command[self._rendered_command_id] = self._collect_command_values()
        self.command_title.configure(text=self.selected_command.display_name)
        self.command_help.configure(text=self.selected_command.help_text or "No help text available.")
        for child in self.form_frame.winfo_children():
            child.destroy()
        self.field_handles.clear()
        self._wrap_labels.clear()
        self._rendered_command_id = self.selected_command.command_id

        for row, param in enumerate(self.selected_command.params):
            container = ttk.Frame(self.form_frame, style="Panel.TFrame")
            container.grid(row=row, column=0, sticky="ew", pady=(0, 12))
            container.columnconfigure(0, weight=1)

            label_text = param.label + (" *" if param.required else "")
            ttk.Label(container, text=label_text, style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
            widget_holder = ttk.Frame(container, style="Panel.TFrame")
            widget_holder.grid(row=1, column=0, sticky="ew", pady=(4, 0))
            widget_holder.columnconfigure(0, weight=1)
            handle = self._build_field(widget_holder, param)
            self.field_handles[param.name] = handle

            help_parts = []
            if param.help_text:
                help_parts.append(param.help_text)
            if param.option_strings and not param.is_argument:
                help_parts.append(", ".join(param.option_strings + param.secondary_option_strings))
            if help_parts:
                help_label = ttk.Label(
                    container,
                    text="  ".join(help_parts),
                    style="PanelSubtle.TLabel",
                    wraplength=max(320, self.form_canvas.winfo_width() - 24),
                    justify=tk.LEFT,
                )
                help_label.grid(row=2, column=0, sticky="w", pady=(4, 0))
                self._wrap_labels.append(help_label)

        for name, value in self._values_by_command.get(self._rendered_command_id, {}).items():
            handle = self.field_handles.get(name)
            if handle is not None and value not in (None, ""):
                try:
                    handle.setter(value)
                except (tk.TclError, ValueError):
                    pass

        action_text = "Launch Interactive Console" if self.selected_command.launch_mode == "external_console" else "Run Command"
        self.run_button.configure(text=action_text)
        self.form_canvas.yview_moveto(0.0)
        self._update_preview()

    def _build_field(self, parent: ttk.Frame, param: ParamSpec) -> _FieldHandle:
        default_value = "" if param.default in (None, "") else param.default
        if param.name == "working_dir" and str(default_value) == ".":
            # "." would be JCoder's own checkout (commands run from there),
            # so the agent's file and shell tools would default to editing
            # JCoder itself.  Make the user choose the project.
            default_value = str(self._state.get("working_dir", "") or "")

        if param.kind == "bool":
            variable = tk.BooleanVar(value=bool(param.default))
            widget = ttk.Checkbutton(parent, text=param.label, variable=variable)
            widget.grid(row=0, column=0, sticky="w")
            variable.trace_add("write", lambda *_: self._update_preview())
            return _FieldHandle(param, widget, variable.get, variable.set)

        if param.kind in {"choice", "flag_choice"}:
            initial = str(default_value)
            values = param.choices
            if param.kind == "flag_choice":
                values = ("",) + values
                initial = ""
            elif not param.required and param.default in (None, ""):
                values = ("",) + tuple(values)      # optional: allow "not set"
            variable = tk.StringVar(value=initial)
            widget = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly")
            widget.grid(row=0, column=0, sticky="ew")
            variable.trace_add("write", lambda *_: self._update_preview())
            return _FieldHandle(param, widget, variable.get, variable.set)

        if param.multiline:
            widget = tk.Text(
                parent,
                height=4,
                bg=self.theme["input_bg"],
                fg=self.theme["fg"],
                insertbackground=self.theme["fg"],
                relief="flat",
                borderwidth=0,
                wrap="word",
                font=FONT_MONO,
            )
            widget.grid(row=0, column=0, sticky="ew")
            if default_value:
                widget.insert("1.0", str(default_value))
            widget.bind("<KeyRelease>", lambda *_: self._update_preview())
            return _FieldHandle(
                param,
                widget,
                lambda w=widget: w.get("1.0", "end-1c").strip(),
                lambda value, w=widget: self._set_text_widget(w, value),
            )

        variable = tk.StringVar(value=str(default_value))
        widget = ttk.Entry(parent, textvariable=variable)
        widget.grid(row=0, column=0, sticky="ew")
        variable.trace_add("write", lambda *_: self._update_preview())
        if param.browse_kind:
            ttk.Button(
                parent,
                text="Browse",
                style="Tertiary.TButton",
                command=lambda p=param, v=variable: self._browse_for_param(p, v),
            ).grid(row=0, column=1, padx=(8, 0))
        return _FieldHandle(param, widget, variable.get, variable.set)

    def _set_text_widget(self, widget: tk.Text, value: object) -> None:
        widget.delete("1.0", tk.END)
        if value:
            widget.insert("1.0", str(value))
        self._update_preview()

    def _browse_config_dir(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self._browse_start_dir(self.config_dir_var.get()))
        if chosen:
            self.config_dir_var.set(chosen)

    def _browse_for_param(self, param: ParamSpec, variable: tk.StringVar) -> None:
        initial_dir = self._browse_start_dir(variable.get())
        if param.browse_kind == "file":
            chosen = filedialog.askopenfilename(initialdir=initial_dir)
        else:
            chosen = filedialog.askdirectory(initialdir=initial_dir)
        if chosen:
            variable.set(chosen)

    def _browse_start_dir(self, current_value: str) -> str:
        if current_value:
            path = Path(current_value)
            if path.exists():
                return str(path if path.is_dir() else path.parent)
        return str(self.repo_root)

    def _collect_command_values(self) -> dict[str, object]:
        values: dict[str, object] = {}
        for name, handle in self.field_handles.items():
            try:
                values[name] = handle.getter()
            except tk.TclError:
                continue                 # widget already destroyed
        return values

    def _current_cli_args(self) -> list[str]:
        return build_cli_args(
            self.selected_command,
            {"config_dir": self.config_dir_var.get(), "mock": self.mock_var.get()},
            self._collect_command_values(),
        )

    def _update_preview(self) -> None:
        if self.selected_command is None or self.preview_text is None:
            return
        try:
            preview = format_command(self._current_cli_args())
        except ValueError as exc:
            preview = f"Validation pending: {exc}"
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", tk.END)
        self.preview_text.insert("1.0", preview)
        self.preview_text.configure(state="disabled")

    def _copy_preview(self) -> None:
        if self.preview_text is None:
            return
        self.clipboard_clear()
        self.clipboard_append(self.preview_text.get("1.0", "end-1c"))
        self.status_var.set("Command copied")

    def _run_selected_command(self) -> None:
        if self.selected_command is None:
            return
        external = self.selected_command.launch_mode == "external_console"
        # Checked before anything is written: a second click used to log a
        # bogus "Launching:" line and grey out Stop for the run in progress.
        if not external and self.runner.is_running:
            messagebox.showwarning("Runner Busy", _BUSY_MESSAGE, parent=self)
            return
        try:
            cli_args = self._current_cli_args()
        except ValueError as exc:
            messagebox.showerror("Invalid Command", str(exc), parent=self)
            return

        working_dir = self.field_handles.get("working_dir")
        if working_dir is not None:
            chosen = str(working_dir.getter()).strip()
            if chosen in ("", "."):
                messagebox.showerror(
                    "Working directory",
                    "Choose the project folder the agent may read and modify.\n\n"
                    "Left empty it would be JCoder's own folder.",
                    parent=self,
                )
                return
            self._state["working_dir"] = chosen

        try:
            self.runner.start(cli_args, external_console=external, env=self.provider_bar.env())
        except RuntimeError as exc:
            messagebox.showwarning("Runner Busy", str(exc), parent=self)
            return
        except Exception as exc:
            self.status_var.set("Launch failed")
            messagebox.showerror("Launch Failed", str(exc), parent=self)
            return

        self._append_output("\n" + "=" * 80 + "\n")
        self._append_output("Launching: " + format_command(cli_args) + "\n")
        if self.provider_bar.selection:
            self._append_output(f"Model server: {self.provider_bar.selection}\n")
        if external:
            self.status_var.set("Interactive console launched")
            return
        self.status_var.set("Running")
        self.stop_button.configure(state="normal")
        self.run_button.configure(state="disabled")

    def _stop_command(self) -> None:
        if not self.runner.is_running:
            return
        self.runner.stop()
        self.status_var.set("Stopping")

    def _clear_output(self) -> None:
        if self.output_text is None:
            return
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", tk.END)
        self.output_text.configure(state="disabled")

    def _append_output(self, text: str) -> None:
        if self.output_text is None or not text:
            return
        self.output_text.configure(state="normal")
        self.output_text.insert(tk.END, text)
        extra = int(self.output_text.index("end-1c").split(".")[0]) - _MAX_OUTPUT_LINES
        if extra > 0:
            self.output_text.delete("1.0", f"{extra + 1}.0")
        self.output_text.configure(state="disabled")
        self.output_text.see(tk.END)

    def _poll_runner(self) -> None:
        self._poll_job = None
        if self._closed:
            return
        try:
            chunks: list[str] = []
            for _ in range(_MAX_EVENTS_PER_TICK):
                try:
                    event = self.runner.events.get_nowait()
                except queue.Empty:
                    break
                if event.get("type") == "output":
                    # One insert per tick instead of one per line.
                    chunks.append(_ANSI_RE.sub("", event.get("text", "")))
                    continue
                if chunks:
                    self._append_output("".join(chunks))
                    chunks = []
                self._handle_runner_event(event)
            if chunks:
                self._append_output("".join(chunks))
            self.provider_bar.poll()
        except tk.TclError:
            pass                         # the window is being torn down
        finally:
            # Re-armed even if a handler raised; polling used to stop for
            # good and the window went deaf to its own command.
            if not self._closed:
                try:
                    self._poll_job = self.after(_POLL_MS, self._poll_runner)
                except tk.TclError:
                    pass

    def _handle_runner_event(self, event: dict) -> None:
        event_type = event.get("type")
        if event_type == "started":
            self.status_var.set(f"Running PID {event['pid']}")
            return
        if event_type == "launched_external":
            self._append_output("Interactive session launched in a new console window.\n")
            return
        if event_type == "finished":
            code = event.get("return_code", 1)
            self.status_var.set("Completed" if code == 0 else f"Exited with code {code}")
            self.stop_button.configure(state="disabled")
            self.run_button.configure(state="normal")
            self._append_output(f"\n[process exited with code {code}]\n")
            return
        if event_type == "error":
            self.status_var.set("Execution failed")
            self.stop_button.configure(state="disabled")
            self.run_button.configure(state="normal")
            self._append_output(f"\n[runner error] {event.get('message', 'unknown error')}\n")

    def _remember(self) -> None:
        state = dict(self._state)
        try:
            state["geometry"] = self.winfo_geometry()
            state["config_dir"] = self.config_dir_var.get().strip()
            state["provider"] = self.provider_bar.selection
            if self.selected_command is not None:
                state["last_command"] = self.selected_command.command_id
        except tk.TclError:
            return
        save_state(state)

    def _on_close(self) -> None:
        if self.runner.is_running:
            if not messagebox.askyesno("Exit JCoder GUI", "A command is still running. Close anyway?", parent=self):
                return
            self.runner.stop()
        self._remember()
        self.destroy()

    def destroy(self) -> None:
        # A pending `after` callback outlives the window and fires into a
        # deleted Tcl command ("invalid command name ..._poll_runner").
        self._closed = True
        job, self._poll_job = self._poll_job, None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        super().destroy()


def _enable_dpi_awareness() -> None:
    """Crisp text on scaled Windows displays (a no-op elsewhere)."""
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def _report_startup_failure(detail: str) -> None:
    """The launchers use pythonw: without this a failed start shows nothing."""
    log_path = Path(__file__).resolve().parent.parent / "logs" / "gui_startup_error.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(detail, encoding="utf-8")
    except OSError:
        pass
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "JCoder GUI failed to start",
            detail[-1500:] + f"\n\nFull log: {log_path}",
        )
        root.destroy()
    except Exception:
        pass


def main() -> None:
    """Launch the JCoder GUI."""
    _enable_dpi_awareness()
    try:
        app = JCoderGuiApp(auto_probe=True)
    except Exception:
        import traceback

        _report_startup_failure(traceback.format_exc())
        raise SystemExit(1)
    app.mainloop()


if __name__ == "__main__":
    main()
