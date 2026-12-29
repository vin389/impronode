# base_node.py

import time
import tkinter as tk

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Callable, Any

from node_editor.pin_types import PinSchema, PinType
from node_editor.execution import ExecutionMode
from node_editor import recent_dirs


_NOT_SEEN = object()


class BaseNode(ABC):
    """
    Abstract base class for all nodes.

    Subclasses must implement:
        get_pin_schema()  - declare input / output pins
        build_body()      - create the node UI on the canvas
        compute()         - computation logic for SYNC / BACKGROUND nodes

    STREAMING subclasses should implement:
        start_stream()    - start producing data continuously
        stop_stream()     - stop streaming
    and call self.push_output() to deliver new data.
    """

    # ── Class attributes overridden by subclasses ──────────────────
    EXECUTION_MODE: ExecutionMode = ExecutionMode.SYNC
    NODE_TYPE:      str           = "base"    # Unique identifier used for serialization
    NODE_TYPE_ALIASES: tuple      = ()        # former NODE_TYPEs (renamed nodes still load old projects)
    INPUT_PIN_ALIASES: dict       = {}        # former input pin name -> current (None = pin removed)
    HIDDEN_IN_TOOLBOX: bool       = False     # still loads old projects, but is not offered for new graphs
    OUTPUT_PIN_ALIASES: dict      = {}        # former output pin name -> current (None = pin removed)
    DISPLAY_NAME:   str           = "Base"    # Displayed in the Toolbox and node title
    CATEGORY:       str           = "misc"    # "source" / "process" / "visualize"
    SEARCH_KEYWORDS: tuple[str, ...] = ()      # Optional toolbox-search aliases
    DELAYED_INPUT_PINS: tuple[str, ...] = ()   # Inputs that read cached upstream values from a previous pass

    # ── Default node appearance, overridable by subclasses ─────────
    NODE_WIDTH:  int = 140
    NODE_HEIGHT: int = 160
    MIN_WIDTH:   int = 80
    MIN_HEIGHT:  int = 60
    BODY_COLOR:  str = "#e1e1e1"
    TITLE_COLOR: str = "#333333"
    TITLE_EXTRA_HEIGHT: int = 20

    NODE_COLOR_STYLES: dict[str, tuple[str, str]] = {
        "red": ("#f7d7d7", "#6d1f1f"),
        "orange": ("#f7e2bf", "#7a4f16"),
        "yellow": ("#f7efb0", "#5e4e09"),
        "green": ("#d9f1d8", "#214d2d"),
        "blue": ("#dfeafc", "#234a7a"),
        "indigo": ("#e4e1ff", "#2d2c66"),
        "violet": ("#f0e0ff", "#553a72"),
        "gray": ("#e7e7ea", "#303642"),
        "dark_red": ("#8b2f2f", "#f8dfe0"),
        "dark_orange": ("#9b5b2a", "#fff2db"),
        "dark_yellow": ("#8f7a16", "#fff9d1"),
        "dark_green": ("#2f6b3b", "#eaf9ee"),
        "dark_blue": ("#1f4e8c", "#edf5ff"),
        "dark_indigo": ("#3a3d7a", "#eef0ff"),
        "dark_violet": ("#5c3e7e", "#f6edff"),
        "darker_gray": ("#3a3d42", "#f2f5f8"),
    }

    # ─────────────────────────────────────────────────────────────
    def __init__(self, node_id: str, canvas: tk.Canvas):
        self.node_id  = node_id          # Unique ID assigned by the editor
        self.canvas   = canvas

        # Callbacks injected by the engine (set by the engine, not called by subclasses)
        self._on_output_ready: Optional[Callable[[str, dict], None]] = None
        self._request_downstream: Optional[Callable[[str], None]]    = None

        # Execution state
        self._is_running: bool = False   # Used by STREAMING nodes

        # Canvas item IDs (filled in by build_body)
        self._canvas_items: list[int] = []   # All created canvas items
        self._body_rect:    Optional[int] = None
        self._title_item:   Optional[int] = None

        # Pin canvas item IDs (created by the editor after build_body and stored here)
        self.input_pin_items:  dict[str, int] = {}   # pin name -> canvas oval id
        self.output_pin_items: dict[str, int] = {}

        # Current node position (managed by the editor)
        self.x: int = 0
        self.y: int = 0
        self.width: int = self.NODE_WIDTH
        self.height: int = self.get_default_height()

        # Optional non-modal inspector window (Phase 1 infrastructure).
        self._inspector_win: Optional[tk.Toplevel] = None
        self._inspector_body: Optional[tk.Frame] = None

        self.node_style: str = "blue"
        self._last_compute_time: Optional[float] = None
        self._editor = None              # the NodeEditorApp (set by it); see spawn_node_near()

    # ══ 1. Abstract methods subclasses must implement ═════════════

    @abstractmethod
    def get_pin_schema(self) -> PinSchema:
        """
        Declare this node's input / output pins.
        The editor uses this information to draw pins and validate type compatibility.
        """
        ...

    @abstractmethod
    def build_body(self) -> None:
        """
        Create all widgets / canvas items for the node body on self.canvas.
        Positioning is based on self.x and self.y.
        Append every created canvas item id to self._canvas_items.
        """
        ...

    def build_inspector(self, parent: tk.Frame) -> None:
        """
        Build the full node UI in a non-modal popup window.
        Phase 1 default implementation shows a placeholder.
        Subclasses can override to provide rich controls.
        """
        tk.Label(
            parent,
            text="No inspector UI for this node yet.",
            anchor="w",
            justify="left",
            font=("Arial", 9),
        ).pack(fill="x")

    def get_inspector_title(self) -> str:
        node_name = getattr(self, "node_name", "")
        if isinstance(node_name, str) and node_name.strip():
            return node_name.strip()
        return self.DISPLAY_NAME

    def get_canvas_title(self) -> str:
        node_name = getattr(self, "node_name", "")
        if isinstance(node_name, str) and node_name.strip():
            return f"{self.DISPLAY_NAME}\n{node_name.strip()}"
        return self.DISPLAY_NAME

    def get_title_reserve_height(self) -> int:
        """Extra headroom reserved for the two-line node title.

        This keeps the title above pin labels and other body content even when a
        node is resized smaller than its default dimensions.
        """
        return max(0, int(getattr(self, "TITLE_EXTRA_HEIGHT", 20)))

    def get_min_resizable_height(self) -> int:
        """Minimum height that still leaves room for the node header region."""
        return max(self.MIN_HEIGHT, self.MIN_HEIGHT + self.get_title_reserve_height())

    def get_default_height(self) -> int:
        """Return a pin-aware default height so nodes start tall enough for their pin layout.

        The node title may render as two lines when both the node type and custom
        node name are shown, so reserve a little extra room at the top.
        """
        base_height = int(getattr(self, "NODE_HEIGHT", self.MIN_HEIGHT))
        title_extra = self.get_title_reserve_height()
        try:
            schema = self.get_pin_schema()
        except Exception:
            return max(self.MIN_HEIGHT, base_height + title_extra)

        pin_count = max(len(schema.inputs), len(schema.outputs), 0)
        extra = max(0, pin_count - 4) * 20
        return max(self.MIN_HEIGHT, base_height + title_extra + extra)

    def get_help_text(self) -> str:
        """Return Ctrl-H help, with a useful fallback for every node type."""
        explicit_help = getattr(self, "HELP_TEXT", "")
        if isinstance(explicit_help, str) and explicit_help.strip():
            return explicit_help.strip()

        description = ""
        for line in (self.__class__.__doc__ or "").splitlines():
            line = line.strip()
            if line:
                description = line
                break

        try:
            schema = self.get_pin_schema()
            inputs = list(schema.inputs)
            outputs = list(schema.outputs)
        except Exception:
            inputs = []
            outputs = []

        lines = [f"{self.DISPLAY_NAME} Help", ""]
        if description:
            lines.extend((description, ""))

        if inputs:
            lines.append("Inputs:")
            for pin in inputs:
                label = pin.label or pin.name
                optional = " (optional)" if pin.optional else ""
                lines.append(f"- {label}: {pin.type.name}{optional}")
            lines.append("")

        if outputs:
            lines.append("Outputs:")
            for pin in outputs:
                label = pin.label or pin.name
                lines.append(f"- {label}: {pin.type.name}")
            lines.append("")

        if self.CATEGORY == "source":
            usage = "Configure this source, then connect its output pins to downstream nodes."
        elif self.CATEGORY == "visualize":
            usage = "Connect data to this node to inspect or display it."
        else:
            usage = "Connect compatible input pins, configure any options, and use its outputs downstream."
        lines.extend((usage, "", "Double-click the node to open its inspector."))
        return "\n".join(lines)

    def is_inspector_open(self) -> bool:
        return self._inspector_win is not None and self._inspector_win.winfo_exists()

    def open_inspector(self) -> None:
        """Open (or focus) a non-modal inspector popup for this node."""
        if self.is_inspector_open():
            self._inspector_win.deiconify()
            self._inspector_win.lift()
            self._inspector_win.focus_force()
            return

        top = self.canvas.winfo_toplevel()
        win = tk.Toplevel(top)
        win.title(f"{self.get_inspector_title()} - Inspector")
        win.resizable(True, True)
        win.minsize(240, 120)

        try:
            px, py = self.canvas.winfo_pointerxy()
            win.geometry(f"+{px + 16}+{py + 16}")
        except Exception:
            pass

        body = tk.Frame(win, padx=8, pady=8)
        body.pack(fill="both", expand=True)

        self._inspector_win = win
        self._inspector_body = body

        try:
            self.build_inspector(body)
        except Exception as e:
            for child in body.winfo_children():
                child.destroy()
            tk.Label(
                body,
                text=f"Failed to build inspector UI: {e}",
                anchor="w",
                justify="left",
                fg="#aa0000",
                font=("Arial", 9),
            ).pack(fill="x")

        win.protocol("WM_DELETE_WINDOW", self.close_inspector)

    def close_inspector(self) -> None:
        if self._inspector_win is not None:
            try:
                if self._inspector_win.winfo_exists():
                    self._inspector_win.destroy()
            except Exception:
                pass
        self._inspector_win = None
        self._inspector_body = None

    # ══ 2. Implement this for SYNC / BACKGROUND nodes ══════════════

    def compute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Receive upstream data and return output data.
        inputs  key = PinDef.name of input pins
        outputs key = PinDef.name of output pins

        STREAMING nodes do not use this method and do not need to override it (default returns an empty dict).
        """
        return {}

    # ══ 3. STREAMING nodes implement these two methods ════════════

    def start_stream(self) -> None:
        """
        Start producing data continuously.
        Subclasses can start a thread here and call self.push_output() whenever new data is available.
        Default no-op implementation; SYNC / BACKGROUND nodes do not need to override it.
        """
        pass

    def stop_stream(self) -> None:
        """
        Stop data production and release resources (webcam, file handles, etc.).
        """
        pass

    def push_output(self, outputs: dict[str, Any]) -> None:
        """
        Call this method when a STREAMING node has new data.
        The engine takes over and safely drives downstream computation back on the main thread.
        Subclasses should not override this method.
        """
        if self._on_output_ready:
            self._on_output_ready(self.node_id, outputs)

    # ══ 4. UI status display (subclasses may override) ════════════

    @staticmethod
    def _contrast_text_color(bg_hex: str) -> str:
        try:
            bg_hex = bg_hex.strip().lstrip("#")
            if len(bg_hex) != 6:
                return "#1d2430"
            r = int(bg_hex[0:2], 16) / 255
            g = int(bg_hex[2:4], 16) / 255
            b = int(bg_hex[4:6], 16) / 255
            luminance = (0.2126 * r) + (0.7152 * g) + (0.0722 * b)
            return "#f4f7fb" if luminance < 0.5 else "#1d2430"
        except Exception:
            return "#1d2430"

    @staticmethod
    def format_time_ago(timestamp: Optional[float]) -> str:
        if timestamp is None:
            return "never"
        elapsed = max(0.0, time.time() - timestamp)
        if elapsed < 1.0:
            return "now"
        if elapsed < 60:
            return f"{elapsed:.0f}s ago"
        if elapsed < 3600:
            return f"{elapsed / 60:.0f}m ago"
        if elapsed < 86400:
            return f"{elapsed / 3600:.0f}h ago"
        return f"{elapsed / 86400:.0f}d ago"

    def set_style(self, style_name: str) -> None:
        style_name = style_name.lower()
        palette = self.NODE_COLOR_STYLES.get(style_name)
        if palette is None:
            style_name = "blue"
            palette = self.NODE_COLOR_STYLES[style_name]

        self.node_style = style_name
        self.BODY_COLOR, title_color = palette
        self.TITLE_COLOR = title_color if title_color is not None else self._contrast_text_color(self.BODY_COLOR)
        if getattr(self, "_body_rect", None) is not None:
            try:
                self.canvas.itemconfig(self._body_rect, fill=self.BODY_COLOR)
            except Exception:
                pass
        if getattr(self, "_title_item", None) is not None:
            try:
                self.canvas.itemconfig(self._title_item, fill=self.TITLE_COLOR)
            except Exception:
                pass

    # ── Trigger pins (node_editor/CONVENTIONS.md, "Triggers") ──────
    # A TRIGGER value is an EVENT NUMBER: a source counts its events 1, 2, 3 ...
    # (next_trigger) and never goes back to 0; a consumer reacts once per NEW
    # value (triggered). Old 1 -> 0 pulse sources still work: 0 is "no event".

    @staticmethod
    def trigger_is_on(value) -> bool:
        """A trigger value that can be an event: not None / 0 / False / '' / 'off'."""
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip().lower() not in ("", "0", "false", "no", "off", "none")
        try:
            return bool(float(value))
        except (TypeError, ValueError):
            try:
                return bool(value)
            except ValueError:                   # an array: any element set
                return bool(np.any(value))

    @classmethod
    def convert_legacy(cls, old_type: str, params: dict):
        """Settings saved by a RETIRED node type that now loads as this class
        (NODE_TYPE_ALIASES) -> (params for set_params, notes for the load
        report), or None when nothing has to be converted (a plain rename)."""
        return None

    def triggered(self, inputs: dict, pin: str) -> bool:
        """True once per trigger EVENT on input `pin`: its value is on
        (trigger_is_on) and differs from the value seen last time (any
        change, up or down -- event numbers only grow, a 1 / 0 pulse counts
        when it goes to 1). An unlinked pin (None) never fires."""
        value = inputs.get(pin)
        seen = self.__dict__.setdefault("_trigger_seen", {})
        last = seen.get(pin, _NOT_SEEN)
        seen[pin] = value
        if not self.trigger_is_on(value):
            return False
        if last is _NOT_SEEN:
            return True
        try:
            return bool(np.any(np.asarray(value) != np.asarray(last)))
        except (TypeError, ValueError):
            return value is not last

    def next_trigger(self, pin: str = "trigger") -> float:
        """The next event number of output `pin` (1, 2, 3 ...): put it in the
        output dict to fire the trigger once."""
        counts = self.__dict__.setdefault("_trigger_count", {})
        counts[pin] = counts.get(pin, 0) + 1
        return float(counts[pin])

    def last_trigger(self, pin: str = "trigger") -> float:
        """The event number last sent on output `pin` (0 = none yet) -- the
        value to output again when nothing new happened."""
        return float(self.__dict__.get("_trigger_count", {}).get(pin, 0))

    def record_compute_time(self) -> None:
        self._last_compute_time = time.time()

    def set_status(self, status: str, color: str = "#666666") -> None:
        """
        Display status text in the node body (for example "running" or "error: ...").
        The default implementation updates the title item's color; subclasses can override for richer UI.
        """
        if self._title_item:
            self.canvas.itemconfig(self._title_item, fill=color)

    def on_upstream_changed(self) -> None:
        """
        Called by the engine when upstream connections change (links added or removed).
        Subclasses can override this to update the UI, for example to show a "waiting for input" prompt.
        Default no-op implementation.
        """
        pass

    # ══ 5. Serialization interface ═════════════════════════════════

    def serialize(self) -> dict:
        """
        Return a JSON-serializable dict for saving.
        When overriding, subclasses should call super().serialize() first and then add their own fields.
        """
        return {
            "node_id":   self.node_id,
            "node_type": self.NODE_TYPE,
            "x":         self.x,
            "y":         self.y,
            "width":     self.width,
            "height":    self.height,
            "params":    self.params_with_recent_dirs(),
        }

    def params_with_recent_dirs(self) -> dict:
        """get_params() plus the remembered file-dialog folders (relative to
        the project folder when possible)."""
        params = self.get_params()
        dirs = recent_dirs.dirs_to_params(self)
        if dirs:
            params = dict(params or {})
            params[recent_dirs.PARAM_KEY] = dirs
        return params

    def set_params_with_recent_dirs(self, params: dict) -> None:
        """Restore the remembered file-dialog folders, then set_params() with
        the rest."""
        params = dict(params or {})
        recent_dirs.dirs_from_params(self, params.pop(recent_dirs.PARAM_KEY, None))
        if params:
            self.set_params(params)

    def deserialize(self, data: dict) -> None:
        """
        Restore node state from a dict (called when loading saved data).
        When overriding, subclasses should call super().deserialize(data) first.
        This method is called after build_body(), so the widgets already exist.
        """
        self.x = data.get("x", 0)
        self.y = data.get("y", 0)
        self.width = int(data.get("width", self.NODE_WIDTH))
        self.height = int(data.get("height", self.NODE_HEIGHT))
        self.set_params_with_recent_dirs(data.get("params", {}))

    def set_size(self, width: int, height: int) -> None:
        self.width = max(self.MIN_WIDTH, int(width))
        self.height = max(self.get_min_resizable_height(), int(height))

    def on_resize(self, old_width: int, old_height: int,
                  new_width: int, new_height: int) -> None:
        """
        Called after the editor updates the node size.
        Subclasses can override when they need to reposition custom canvas items.
        """
        pass

    def get_params(self) -> dict:
        """
        Return internal node parameters (Entry values, combobox selections, etc.).
        Used for serialization. Override in subclasses.
        """
        return {}

    def set_params(self, params: dict) -> None:
        """
        Restore internal node parameters from a dict.
        Used for deserialization. Override in subclasses.
        """
        pass

    # ══ Editor services ════════════════════════════════════════════
    def spawn_node_near(self, node_type: str, params: dict | None = None,
                        node_name: str = "") -> "BaseNode | None":
        """Create a new node of `node_type` (restored from `params`) on the
        canvas, in a free spot next to this node. None when there is no
        editor (e.g. in tests) or the type is unknown."""
        editor = getattr(self, "_editor", None)
        if editor is None:
            return None
        return editor.spawn_node_near(self, node_type, params or {}, node_name)

    # ══ File dialogs (remember the last load / save folder) ═════════
    # Use these instead of tkinter.filedialog.ask*: each node remembers its
    # last folder per kind ("load" / "save"), saved with the project.

    def ask_open_filename(self, kind: str = "load", **kwargs) -> str:
        return recent_dirs.ask_open_filename(self, kind, **kwargs)

    def ask_open_filenames(self, kind: str = "load", **kwargs):
        return recent_dirs.ask_open_filenames(self, kind, **kwargs)

    def ask_save_as_filename(self, kind: str = "save", **kwargs) -> str:
        return recent_dirs.ask_save_as_filename(self, kind, **kwargs)

    def ask_directory(self, kind: str = "load", **kwargs) -> str:
        return recent_dirs.ask_directory(self, kind, **kwargs)

    # ══ 6. Lifecycle ═══════════════════════════════════════════════

    def on_destroy(self) -> None:
        """
        Called when the node is deleted.
        Subclasses should release resources here: stop threads, close webcams, release file handles.
        The editor calls this before deleting canvas items.
        """
        self.close_inspector()
        if self.EXECUTION_MODE == ExecutionMode.STREAMING:
            self.stop_stream()

#    def on_move(self, dx: int, dy: int) -> None:
#        """
#        Repositions all create_window() items belonging to this node.
#        Works for most nodes automatically.
#        Override only if you need custom behaviour beyond this.
#        """
#        for item in self.canvas.find_withtag(self.node_id):
#            if self.canvas.type(item) == "window":
#                x, y = self.canvas.coords(item)
#                self.canvas.coords(item, x + dx, y + dy)
