# node_editor/nodes/motion_signal_node.py
"""
Motion Signal node.

The displacement of one box (a patch of the test specimen, e.g. the top of
a wall) in every photo of one camera: template matching against a
reference photo, sub-pixel, in full-photo pixels. Its `signal` (by default
mag = sqrt(u^2 + v^2)) is the motion a Common Timeline node uses to put
a camera that cannot see a clock on the common time axis.

Only the region = box + margin is read from every photo (at 1/2 .. 1/8
size), once, as a background job (progress, Cancel), cached in
<project folder>/.impronode_cache -- the same reading and cache as
Periodic ROI Sync. The box can then be moved inside the region without
reading again. Every change in the inspector is a preview until Apply.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from matplotlib.figure import Figure

from node_editor import motion_signal_engine as meng
from node_editor import periodic_roi_sync_engine as reng
from node_editor.base_node import BaseNode
from node_editor.job_progress import run_job
from node_editor.nodes.periodic_roi_sync_node import _cache_dir, _FigCanvas, _natural_key
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory, get_project_file_path
from node_editor.tooltip import add_tooltip, add_tooltips_by_text

_DEFAULT_PATTERN = "*.jpg;*.jpeg"

_HELP_TEXT = """
MOTION SIGNAL  --  displacement of the specimen in the photos of one camera

1. WHAT IT DOES
---------------
Follows one box -- a textured patch of the test specimen, e.g. the top of
the wall -- through all photos of one camera and gives its displacement
in image pixels: u (horizontal, + = right), v (vertical, + = down). The
chosen component is the `signal` output. Its main use: the motion of the
specimen is the same event for every camera, so a Common Timeline node can
place a camera that cannot see a clock by matching its signal to the
signals of cameras that can.

2. QUICK START
--------------
 1. Folder (or connect files) of the camera's photos.
 2. Pick box ...: drag a rectangle on a textured part of the specimen that
    moves with the load (for a wall under a lateral load: near the top,
    below the loading beam). Avoid cables, people and parts that move on
    their own.
 3. Margin: how far (full-photo pixels) the box may move; default 150.
 4. Read region (once; ~10 min for 4000 photos from a slow disk; cached).
 5. Check the Displacement plot (smooth cycles, few spikes) and the match
    score (high, no long dips); press Apply.

3. HOW IT WORKS
---------------
The box of the reference photo (default photo 0) is the template. In
every photo it is searched inside the region by normalized
cross-correlation (OpenCV TM_CCOEFF_NORMED); the best position is refined
to sub-pixel by a parabola through the neighbouring scores. Displacement =
position - position in the reference photo, times the decode factor
(1/4 decoding -> x 4). Photos whose best score is below "Min score" give
NaN (covered by a person, out of the region).

4. READING THE PLOTS
--------------------
  Displacement: u and v (px) over the photo index. A lateral test shows
      cycles of growing amplitude in u, holds as flat parts. Single-photo
      spikes = the box was covered for a moment (Common Timeline removes
      them with a running median); a drift that never returns = the box
      moved relative to the specimen (pick another box).
  Match score: 1 = identical to the reference. A slow decrease is normal
      (light, cracks); sudden dips = covered photos; a long low stretch =
      the box left the region (larger margin) or changed (another box).
  Click a plot to select a photo: the boxes below show the reference
  template and the matched box of that photo.

5. PARAMETERS
-------------
  Box x0 y0 x1 y1: full-photo pixels of the image as shown (EXIF rotation
      applied). Margin (px): added on every side for the region read.
  Decode: 1/1 .. 1/8; 1/4 (default) gives ~0.5 px (full-photo) precision.
  Reference photo: index of the template photo (default 0; -1 = middle).
  Component: mag = sqrt(u^2 + v^2) (default), u, or v. mag is never
      negative: a cyclic test that goes to both sides gives a folded
      curve (each zero crossing becomes a V), and near u = 0 it follows v.
      For a lateral test u follows the load best; projects made before
      this default keep the component they were saved with.
  Min score: matches below it -> NaN (default 0.4). The score drops as
      the specimen deforms and cracks (0924: a hold at -13 px scored
      ~0.47 for 170 photos); wrong matches (covered box) score < 0.3.
  Blur (px): Gaussian blur of the crops before matching (default 0).

6. OUTPUTS
----------
  signal   (N,) chosen component, NaN for poor matches.
  u, v     (N,) displacement in full-photo pixels.
  score    (N,) match score.

7. TROUBLESHOOTING
------------------
  * Many NaN: the box leaves the region -> larger margin, Read region again.
  * Noisy, jumpy u: too little texture in the box -> larger box or another
    place; or blur 1.
  * The signal of a camera seen from behind is mirrored: fine, Common
    Timeline allows any sign.
"""


class MotionSignalNode(BaseNode):
    """Displacement of a box on the specimen in every photo of one camera."""

    NODE_TYPE = "motion_signal"
    DISPLAY_NAME = "Motion Signal"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("motion", "displacement", "tracking", "template match", "signal", "specimen", "time sync")
    HELP_TEXT = _HELP_TEXT

    NODE_WIDTH = 170
    NODE_HEIGHT = 100

    TABS = ("Displacement", "Match score")
    _TAB_HOWTO = {
        "Displacement": "u (horizontal) and v (vertical) of the box, full-photo px; cycles = loading; single "
                        "spikes = covered for a moment.",
        "Match score": "1 = same as the reference; dips = covered photos; long low stretch = box left the region.",
    }

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._applied: dict = self._default_state()
        self._trial: dict = self._copy_state(self._applied)
        self._files_from_pin: list[str] | None = None
        self._crops = self._ok = self._done = None
        self._crop_key: dict | None = None
        self._track_cache: dict = {}
        self._result: meng.MotionResult | None = None
        self._preview: meng.MotionResult | None = None
        self._preview_error = ""
        self._preview_ms = 0.0
        self._selected: int | None = None
        self._last_outputs: dict = {}
        self._job_running = False
        self._status_item: int | None = None
        self._vars: dict = {}
        self._fig = self._ax = self._mpl = self._tabs = None
        self._howto_var: tk.StringVar | None = None
        self._pan: dict = {"active": False}
        self._extent = None
        self._box_labels: list = []
        self._box_images: list = []

    @staticmethod
    def _default_state() -> dict:
        return {"params": meng.MotionParams().to_dict(), "folder": "", "pattern": _DEFAULT_PATTERN,
                "box": [0, 0, 0, 0], "margin": 150.0, "reduce": 4, "region": [0, 0, 0, 0]}

    @staticmethod
    def _copy_state(s: dict) -> dict:
        def rect(v):
            v = list(v or [0, 0, 0, 0])
            return [float(x) for x in v[:4]] if len(v) >= 4 else [0.0, 0.0, 0.0, 0.0]
        return {"params": meng.MotionParams.from_dict(s.get("params")).to_dict(),
                "folder": str(s.get("folder", "") or ""), "pattern": str(s.get("pattern") or _DEFAULT_PATTERN),
                "box": rect(s.get("box")), "margin": float(s.get("margin", 150.0) or 0.0),
                "reduce": int(s.get("reduce", 4) or 4), "region": rect(s.get("region"))}

    # ══ Pins ════════════════════════════════════════════════════════

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("files", PinType.STRING, "files", optional=True)],
            outputs=[PinDef("signal", PinType.ARRAY, "signal", dtype="float64"),
                     PinDef("u", PinType.ARRAY, "u", dtype="float64"),
                     PinDef("v", PinType.ARRAY, "v", dtype="float64"),
                     PinDef("score", PinType.ARRAY, "score", dtype="float64")],
        )

    # ══ Files and region ════════════════════════════════════════════

    @staticmethod
    def _normalize_files(value) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value if str(v).strip()]
        if isinstance(value, np.ndarray):
            return [str(v) for v in value.ravel().tolist()]
        text = str(value).strip()
        return [p.strip() for p in re.split(r"[\r\n;]+", text) if p.strip()] or None

    @staticmethod
    def _resolve_folder(folder: str) -> str:
        if not folder:
            return ""
        p = Path(folder).expanduser()
        if not p.is_absolute():
            base = get_project_directory()
            if base is not None:
                p = Path(base) / p
        return str(p)

    def _folder_files(self, folder: str, pattern: str) -> list[str]:
        folder = self._resolve_folder(folder)
        if not folder or not os.path.isdir(folder):
            return []
        pats = [x.strip().lower() for x in (pattern or _DEFAULT_PATTERN).split(";") if x.strip()]
        names = [n for n in os.listdir(folder)
                 if any(fnmatch.fnmatch(n.lower(), pt) for pt in pats) and os.path.isfile(os.path.join(folder, n))]
        names.sort(key=_natural_key)
        return [os.path.join(folder, n) for n in names]

    def _file_list(self, state: dict) -> list[str]:
        files = self._files_from_pin
        if files is None:
            files = self._folder_files(state.get("folder", ""), state.get("pattern", ""))
        out: list[str] = []
        for f in files:
            out.extend(self._folder_files(f, state.get("pattern", "")) if os.path.isdir(f) else [f])
        return out

    def _cache_path(self, key: dict) -> str | None:
        d = _cache_dir()
        if d is None:
            return None
        stem = get_project_file_path().stem if get_project_file_path() is not None else "project"
        h = hashlib.sha1(repr(sorted(key.items())).encode("utf-8")).hexdigest()[:10]
        return str(d / f"{stem}__{self.node_id}__region_{h}.npz")

    @staticmethod
    def _inside(inner, outer) -> bool:
        i, o = reng.norm_rect(inner), reng.norm_rect(outer)
        return i[0] >= o[0] - 0.5 and i[1] >= o[1] - 0.5 and i[2] <= o[2] + 0.5 and i[3] <= o[3] + 0.5

    def _region_ok(self, state: dict) -> bool:
        reg = state.get("region")
        return reng.rect_valid(reg) and reng.rect_valid(state["box"]) and self._inside(state["box"], reg)

    def _crops_for(self, state: dict, files: list[str], load: bool = True) -> bool:
        if not files or not self._region_ok(state):
            return False
        key = reng.crop_cache_key(files, state["region"], state["reduce"])
        if self._crop_key == key and self._done is not None and self._done.all():
            return True
        if not load:
            return False
        got = reng.load_crops(self._cache_path(key) or "", key)
        if got is None:
            return False
        self._crops, self._ok, self._done = got
        self._crop_key = key
        self._track_cache = {}
        return bool(self._done.all())

    def _track(self, state: dict) -> meng.MotionResult:
        p = meng.MotionParams.from_dict(state["params"])
        box_r = reng.rect_in_region(state["box"], state["region"], int(state["reduce"]))
        k = (repr(sorted(self._crop_key.items())), tuple(box_r), repr(sorted(p.to_dict().items())))
        hit = self._track_cache.get(k)
        if hit is None:
            hit = meng.track(self._crops, self._ok, box_r, int(state["reduce"]), p)
            self._track_cache = {k: hit}
        return hit

    # ══ Compute ═════════════════════════════════════════════════════

    def compute(self, inputs: dict) -> dict:
        self._files_from_pin = self._normalize_files(inputs.get("files"))
        if self._job_running:
            return dict(self._last_outputs)
        files = self._file_list(self._applied)
        self._result = None
        if not files:
            self._set_status("no photos")
        elif not reng.rect_valid(self._applied["box"]):
            self._set_status("no box\n(open the inspector)")
        elif not self._crops_for(self._applied, files):
            self._set_status("region not read\n(inspector: Read region)")
        else:
            try:
                self._result = self._track(self._applied)
                self._set_status(self._status_text(self._result))
            except Exception as exc:
                self._set_status(f"error: {exc}")
        if self.is_inspector_open():
            self._refresh_preview()
        self._last_outputs = self._outputs(self._result)
        return dict(self._last_outputs)

    @staticmethod
    def _outputs(r: meng.MotionResult | None) -> dict:
        if r is None:
            return {}
        return {"signal": r.signal, "u": np.where(r.good, r.u, np.nan), "v": np.where(r.good, r.v, np.nan),
                "score": r.score}

    @staticmethod
    def _status_text(r: meng.MotionResult) -> str:
        g = r.good
        if not g.any():
            return "no photo matched"
        return f"{int(g.sum())}/{r.n} matched\nu {np.nanmin(r.u[g]):+.0f} .. {np.nanmax(r.u[g]):+.0f} px"

    # ══ Serialization ═══════════════════════════════════════════════

    def get_params(self) -> dict:
        return self._copy_state(self._applied)

    def set_params(self, params: dict) -> None:
        self._applied = self._copy_state(params or {})
        self._trial = self._copy_state(self._applied)

    # ══ Node face ═══════════════════════════════════════════════════

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(
            x, y, x + w, y + h, fill=self.BODY_COLOR, outline="#666666", width=1, tags=(self.node_id,))
        self._canvas_items.append(self._body_rect)
        self._title_item = self.canvas.create_text(
            x + w / 2, y + 13, text=self.get_canvas_title(), fill=self.TITLE_COLOR,
            font=("Arial", 9, "bold"), tags=(self.node_id,))
        self._canvas_items.append(self._title_item)
        self._status_item = self.canvas.create_text(
            x + w / 2, y + h - 22, text="not computed", fill="#555555", font=("Arial", 7),
            justify="center", tags=(self.node_id,))
        self._canvas_items.append(self._status_item)

    def on_resize(self, old_width, old_height, new_width, new_height) -> None:
        if self._status_item is not None:
            self.canvas.coords(self._status_item, self.x + new_width / 2, self.y + new_height - 22)

    def _set_status(self, text: str) -> None:
        if self._status_item is not None:
            try:
                self.canvas.itemconfig(self._status_item, text=text)
            except tk.TclError:
                pass

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

    def _warn(self, text: str) -> None:
        messagebox.showwarning(self.DISPLAY_NAME, text, parent=self._dlg_parent())

    # ══ Inspector ═══════════════════════════════════════════════════

    _SECTION_TIPS = {
        "Photos": "Which photos: connect 'files' or choose a folder. Photos are sorted by name.",
        "Box and region": "The box = the patch of the specimen that is followed. Read region reads box + margin "
                          "from every photo once (background job) and caches it.",
        "Tracking": "How the box is matched. Previewed at once.",
    }
    _LABEL_TIPS = {
        "Folder:": "Photo folder (used when the files pin is not connected).",
        "Pattern:": "Which files are photos, e.g. *.jpg;*.jpeg (separate with ';').",
        "Box x0 y0 x1 y1:": "The box: left, top, right, bottom in pixels of the full photo as shown (EXIF "
                            "rotation applied). Easiest with 'Pick box ...'.",
        "Margin (px):": "How far (full-photo pixels) the box may move: the region read is the box plus this "
                        "on every side. Default 150.",
        "Reference photo:": "Index of the photo whose box is the template (default 0; -1 = middle photo).",
        "Min score:": "Matches below this normalized correlation give NaN. Default 0.4 (a cracked specimen "
                      "still matches at ~0.45; wrong matches are below 0.3).",
        "Blur (px):": "Gaussian blur (sigma, crop pixels) before matching. Default 0.",
        "Component:": "Which displacement is the signal output: mag = sqrt(u^2 + v^2) (default), u "
                      "(horizontal), v (vertical).",
    }

    def build_inspector(self, parent: tk.Frame) -> None:
        win = self._inspector_win
        if win is not None:
            win.geometry("1240x820")
            for seq in ("<Control-h>", "<Control-H>"):
                win.bind(seq, lambda _e: self._open_help())
        self._trial = self._copy_state(self._applied)
        panes = tk.PanedWindow(parent, orient=tk.HORIZONTAL, sashwidth=6, sashrelief=tk.RAISED, showhandle=True)
        panes.pack(fill="both", expand=True)
        left = tk.Frame(panes, bg="#f7f7f7")
        right = tk.Frame(panes, bg="#ffffff")
        panes.add(left, width=390, minsize=300)
        panes.add(right, minsize=460)
        inner = tk.Frame(left)
        inner.pack(fill="both", expand=True)
        top = tk.Frame(inner)
        top.pack(fill="x", padx=6, pady=(6, 0))
        hb = tk.Button(top, text="Help (Ctrl+H)", command=self._open_help)
        hb.pack(side="left")
        qb = tk.Button(top, text="Quick start", command=lambda: self._open_help("2. QUICK START"))
        qb.pack(side="left", padx=(4, 0))
        add_tooltip(hb, "Open the full explanation: what the node does, how it works, how to read the plots, "
                        "parameters, outputs and troubleshooting.")
        add_tooltip(qb, "Open the help at the step-by-step quick start.")
        self._vars["badges"] = tk.StringVar(value="")
        tk.Label(inner, textvariable=self._vars["badges"], font=("Arial", 9, "bold"), fg="#1f4e8c",
                 justify="left", anchor="w", wraplength=360).pack(fill="x", padx=6, pady=(6, 2))
        self._build_source(inner)
        self._build_box(inner)
        self._build_params(inner)
        self._build_apply(inner)
        rp = tk.PanedWindow(right, orient=tk.VERTICAL, sashwidth=6, sashrelief=tk.RAISED, showhandle=True)
        rp.pack(fill="both", expand=True)
        pf = tk.LabelFrame(rp, text="Plots  (click = select photo, drag = pan, wheel = zoom, ctrl = X, "
                                    "shift = Y, double-click = reset)", font=("Arial", 9), padx=4, pady=4)
        rp.add(pf, minsize=300, stretch="always")
        self._build_plots(pf)
        bf = tk.LabelFrame(rp, text="Boxes  (reference template and the selected photo)", font=("Arial", 9),
                           padx=4, pady=4)
        rp.add(bf, minsize=170)
        self._build_boxes(bf)
        add_tooltips_by_text(inner, self._SECTION_TIPS, with_inputs=False)
        add_tooltips_by_text(inner, self._LABEL_TIPS, with_inputs=True)
        self._crops_for(self._trial, self._file_list(self._trial))
        self._refresh_preview()

    def _frame(self, parent, text: str) -> tk.LabelFrame:
        f = tk.LabelFrame(parent, text=text, font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=(6, 0))
        return f

    @staticmethod
    def _row(parent, label: str, width: int = 15) -> tk.Frame:
        row = tk.Frame(parent)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, width=width, anchor="w", font=("Arial", 9)).pack(side="left")
        return row

    def _entry(self, parent, key: str, value, width: int = 8, on_change=None) -> tk.Entry:
        v = tk.StringVar(value=str(value))
        self._vars[key] = v
        e = tk.Entry(parent, textvariable=v, width=width)
        e.pack(side="left")
        if on_change is not None:
            e.bind("<Return>", lambda _e: on_change())
            e.bind("<FocusOut>", lambda _e: on_change())
        return e

    def _build_source(self, parent) -> None:
        f = self._frame(parent, "Photos")
        row = self._row(f, "Folder:", 8)
        e = self._entry(row, "folder", self._trial["folder"], 28, self._on_source_changed)
        e.pack_configure(fill="x", expand=True)
        b = tk.Button(row, text="...", width=3, command=self._browse_folder)
        b.pack(side="left")
        add_tooltip(b, "Choose the photo folder.")
        row = self._row(f, "Pattern:", 8)
        self._entry(row, "pattern", self._trial["pattern"], 16, self._on_source_changed)
        self._vars["source_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["source_info"], font=("Arial", 8), fg="#555555", justify="left",
                 anchor="w").pack(fill="x")

    def _browse_folder(self) -> None:
        d = self.ask_directory(parent=self._inspector_win, title="Photo folder")
        if d:
            self._vars["folder"].set(d)
            self._on_source_changed()

    def _on_source_changed(self) -> None:
        self._trial["folder"] = self._vars["folder"].get().strip()
        self._trial["pattern"] = self._vars["pattern"].get().strip() or _DEFAULT_PATTERN
        self._crops_for(self._trial, self._file_list(self._trial))
        self._refresh_preview()

    _BOX_KEYS = ("box_x0", "box_y0", "box_x1", "box_y1")

    def _build_box(self, parent) -> None:
        f = self._frame(parent, "Box and region")
        row = self._row(f, "Box x0 y0 x1 y1:")
        for k, v in zip(self._BOX_KEYS, self._trial["box"]):
            self._entry(row, k, int(v), 6, self._on_box_changed)
        row = self._row(f, "Margin (px):")
        self._entry(row, "margin", int(self._trial["margin"]), 6, self._on_box_changed)
        tk.Label(row, text="Decode:", font=("Arial", 9)).pack(side="left", padx=(6, 2))
        self._vars["reduce"] = tk.StringVar(value=f"1/{self._trial['reduce']}")
        cb = ttk.Combobox(row, textvariable=self._vars["reduce"], values=["1/1", "1/2", "1/4", "1/8"],
                          width=5, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_box_changed())
        add_tooltip(cb, "JPEG decoded at 1/1 .. 1/8 size when reading the region. 1/4 (default): ~0.5 px "
                        "(full photo) precision; the time is mostly spent reading the files.")
        row = tk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        pb = tk.Button(row, text="Pick box ...", command=self._pick_box)
        pb.pack(side="left")
        rb = tk.Button(row, text="Read region", font=("Arial", 9, "bold"), command=self._read_region)
        rb.pack(side="left", padx=(6, 0))
        add_tooltip(pb, "Open the reference photo and drag a rectangle on a textured part of the specimen that "
                        "moves with the load (no cables, people or parts that move on their own).")
        add_tooltip(rb, "Read the region (box + margin) of every photo once: background job with progress and "
                        "Cancel (Cancel keeps what was read; press again to continue). Cached in <project "
                        "folder>/.impronode_cache.")
        self._vars["region_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["region_info"], font=("Arial", 8), fg="#555555", justify="left",
                 anchor="w", wraplength=360).pack(fill="x")

    def _on_box_changed(self) -> None:
        try:
            box = [float(self._vars[k].get()) for k in self._BOX_KEYS]
            margin = max(0.0, float(self._vars["margin"].get()))
        except ValueError:
            return
        box = reng.norm_rect(box) if reng.rect_valid(box) else [0.0, 0.0, 0.0, 0.0]
        red = int(self._vars["reduce"].get().split("/")[-1])
        new = (box, margin, red)
        if new == (self._trial["box"], self._trial["margin"], self._trial["reduce"]):
            return
        if red != self._trial["reduce"]:
            self._trial["region"] = [0, 0, 0, 0]
        self._trial["box"], self._trial["margin"], self._trial["reduce"] = new
        self._crops_for(self._trial, self._file_list(self._trial))
        self._refresh_preview()

    def _read_region(self) -> None:
        files = self._file_list(self._trial)
        if not files:
            self._warn("No photos: connect 'files' or choose a folder.")
            return
        if not reng.rect_valid(self._trial["box"]):
            self._warn("Choose the box first (Pick box ...).")
            return
        if not self._region_ok(self._trial):
            self._trial["region"] = meng.region_for(self._trial["box"], self._trial["margin"])
        state = self._copy_state(self._trial)
        region, red = state["region"], state["reduce"]
        key = reng.crop_cache_key(files, region, red)
        if self._crop_key != key:
            got = reng.load_crops(self._cache_path(key) or "", key)
            self._crops, self._ok, self._done = got if got is not None else (None, None, None)
            self._crop_key = key
            self._track_cache = {}
        if self._done is not None and self._done.all():
            self._refresh_preview()
            return
        path = self._cache_path(key)
        if self._crops is None:
            x0, y0, x1, y1 = reng.rect_in_reduced(region, red)
            self._crops = np.zeros((len(files), y1 - y0, x1 - x0), np.uint8)
            self._done = np.zeros(len(files), bool)
            self._ok = np.zeros(len(files), bool)
        crops, done = self._crops, self._done

        def work(job):
            def prog(dn, total, text):
                job.step(dn, total, text, text.split("(")[-1].rstrip(")") if "(" in text else None)
            try:
                return reng.read_crops(files, region, red, progress=prog, done=done, crops=crops)
            finally:
                if path:
                    try:
                        reng.save_crops(path, crops, crops.reshape(len(crops), -1).max(1) > 0, done, key)
                    except OSError:
                        pass

        def on_done(res):
            self._crops, self._ok, self._done = res
            self._track_cache = {}

        def on_finally():
            self._job_running = False
            if self._crop_key == key and self._ok is not None and not self._done.all():
                self._ok = self._done & (self._crops.reshape(len(self._crops), -1).max(1) > 0)
            self._refresh_preview()

        self._job_running = True
        run_job(self, "Motion Signal - reading the region", work, on_done, on_finally=on_finally)

    def _pick_box(self) -> None:
        files = self._file_list(self._trial)
        if not files:
            self._warn("No photos: connect 'files' or choose a folder.")
            return
        k = int(meng.MotionParams.from_dict(self._trial["params"]).ref_photo)
        k = k if 0 <= k < len(files) else 0
        path = files[k]
        from PIL import Image, ImageTk
        buf = np.fromfile(path, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_4) if buf.size else None
        if img is None:
            self._warn(f"Cannot read {path}")
            return
        full_w, full_h = img.shape[1] * 4, img.shape[0] * 4
        win = tk.Toplevel(self._inspector_win)
        win.title("Pick the box - " + os.path.basename(path))
        sw, sh = win.winfo_screenwidth() - 120, win.winfo_screenheight() - 220
        st = {"x0": None, "rect": None, "sel": None, "view": None, "scale": 1.0}
        tk.Label(win, text="Drag a rectangle on a textured part of the specimen that moves with the load.  "
                           "Right-drag = zoom into a part first; right-click = whole photo; OK = use it.",
                 font=("Arial", 9), anchor="w").pack(fill="x")
        cv = tk.Canvas(win, highlightthickness=0, cursor="crosshair")
        cv.pack()

        def show(view):
            vx0, vy0, vx1, vy1 = view
            sub = img[int(vy0 / 4):int(np.ceil(vy1 / 4)), int(vx0 / 4):int(np.ceil(vx1 / 4))]
            s = min(sw / sub.shape[1], sh / sub.shape[0], 4.0)
            disp = cv2.resize(sub, (max(1, int(sub.shape[1] * s)), max(1, int(sub.shape[0] * s))),
                              interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
            ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
            cv.delete("all")
            cv.configure(width=disp.shape[1], height=disp.shape[0])
            cv.create_image(0, 0, image=ph, anchor="nw")
            cv._photo = ph
            st["view"], st["scale"] = view, (vx1 - vx0) / disp.shape[1]
            for rect, color, dash in ((self._trial.get("region"), "#999999", (3, 3)),
                                      (self._trial["box"], "#ef4444", None), (st["sel"], "#facc15", None)):
                if rect is not None and reng.rect_valid(rect):
                    q = [(rect[0] - vx0) / st["scale"], (rect[1] - vy0) / st["scale"],
                         (rect[2] - vx0) / st["scale"], (rect[3] - vy0) / st["scale"]]
                    cv.create_rectangle(*q, outline=color, width=2, dash=dash)

        def to_full(x, y):
            vx0, vy0, _, _ = st["view"]
            return (min(full_w, max(0.0, vx0 + x * st["scale"])), min(full_h, max(0.0, vy0 + y * st["scale"])))

        def press(e, button):
            st["x0"], st["y0"], st["btn"] = e.x, e.y, button
            st["rect"] = cv.create_rectangle(e.x, e.y, e.x, e.y, outline="#facc15" if button == 1 else "#22c55e",
                                             width=2)

        def drag(e):
            if st["x0"] is not None and st["rect"] is not None:
                cv.coords(st["rect"], st["x0"], st["y0"], e.x, e.y)

        def release(e):
            if st["x0"] is None:
                return
            a = to_full(st["x0"], st["y0"])
            b = to_full(e.x, e.y)
            rect = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
            small = abs(e.x - st["x0"]) + abs(e.y - st["y0"]) < 6
            btn, st["x0"] = st["btn"], None
            if btn == 3:
                show([0, 0, full_w, full_h] if small else rect)
            elif not small:
                st["sel"] = rect
                show(st["view"])

        cv.bind("<ButtonPress-1>", lambda e: press(e, 1))
        cv.bind("<ButtonPress-3>", lambda e: press(e, 3))
        cv.bind("<B1-Motion>", drag)
        cv.bind("<B3-Motion>", drag)
        cv.bind("<ButtonRelease-1>", release)
        cv.bind("<ButtonRelease-3>", release)
        show([0, 0, full_w, full_h])

        def ok():
            if st["sel"] is not None and reng.rect_valid(st["sel"]):
                for k2, v in zip(self._BOX_KEYS, st["sel"]):
                    self._vars[k2].set(str(int(round(v))))
                self._on_box_changed()
            win.destroy()
        bar = tk.Frame(win)
        bar.pack(fill="x", pady=4)
        tk.Button(bar, text="OK", width=10, command=ok).pack(side="right", padx=6)
        tk.Button(bar, text="Cancel", width=10, command=win.destroy).pack(side="right")
        win.bind("<Escape>", lambda _e: win.destroy())

    def _build_params(self, parent) -> None:
        f = self._frame(parent, "Tracking (previewed)")
        p = self._trial["params"]
        for label, key in (("Reference photo:", "ref_photo"), ("Min score:", "min_score"), ("Blur (px):", "blur")):
            self._entry(self._row(f, label), key, p[key], 8, self._on_params_changed)
        row = self._row(f, "Component:")
        self._vars["component"] = tk.StringVar(value=p["component"])
        cb = ttk.Combobox(row, textvariable=self._vars["component"], values=("u", "v", "mag"), width=6,
                          state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_params_changed())

    def _on_params_changed(self) -> None:
        p = dict(self._trial["params"])
        try:
            p["ref_photo"] = int(float(self._vars["ref_photo"].get()))
            p["min_score"] = float(self._vars["min_score"].get())
            p["blur"] = max(0.0, float(self._vars["blur"].get()))
        except ValueError:
            return
        p["component"] = self._vars["component"].get()
        if p == self._trial["params"]:
            return
        self._trial["params"] = p
        self._refresh_preview()

    def _build_apply(self, parent) -> None:
        f = tk.Frame(parent)
        f.pack(fill="x", padx=6, pady=(10, 4))
        b = tk.Button(f, text="Apply", font=("Arial", 9, "bold"), width=12, command=self._on_apply_clicked)
        b.pack(side="left")
        add_tooltip(b, "Send the preview to the output pins. Until you press Apply, every change is only a "
                       "preview and downstream nodes keep the previous result.")
        self._vars["applied_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["applied_info"], font=("Arial", 8), fg="#555555").pack(
            side="left", padx=(8, 0))

    def _on_apply_clicked(self) -> None:
        self._applied = self._copy_state(self._trial)
        self._result = self._preview
        if self._result is not None:
            self._set_status(self._status_text(self._result))
        self._last_outputs = self._outputs(self._result)
        self._update_texts()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    # -- preview -----------------------------------------------------------

    def _refresh_preview(self) -> None:
        files = self._file_list(self._trial)
        self._preview, self._preview_error = None, ""
        if not files:
            self._preview_error = "No photos: connect 'files' or choose a folder."
        elif not reng.rect_valid(self._trial["box"]):
            self._preview_error = "No box yet: press 'Pick box ...'."
        elif not self._crops_for(self._trial, files, load=False):
            self._preview_error = "The region of the photos is not read yet: press 'Read region'."
        else:
            t0 = time.perf_counter()
            try:
                self._preview = self._track(self._trial)
            except Exception as exc:
                self._preview_error = f"{type(exc).__name__}: {exc}"
            self._preview_ms = (time.perf_counter() - t0) * 1000
        self._update_texts()
        self._redraw(keep_view=False)
        self._update_boxes()

    def _update_texts(self) -> None:
        if not self._vars:
            return
        files = self._file_list(self._trial)
        self._vars["source_info"].set(f"{len(files)} photos" + ("  (from the files pin)"
                                                                 if self._files_from_pin is not None else ""))
        if self._crops_for(self._trial, files, load=False):
            c = self._crops
            self._vars["region_info"].set(f"region read: {len(c)} photos, {c.shape[2]} x {c.shape[1]} px each "
                                          f"(at 1/{self._trial['reduce']}), {int((~self._ok).sum())} unreadable")
        else:
            self._vars["region_info"].set("region not read for this box / these photos: press Read region")
        r = self._preview
        self._vars["badges"].set(r.summary() + f"   ({self._preview_ms:.0f} ms)" if r is not None
                                 else self._preview_error)
        same = self._copy_state(self._trial) == self._copy_state(self._applied)
        self._vars["applied_info"].set("outputs = preview" if same and self._result is not None
                                       else "preview differs from the outputs: press Apply")

    # -- plots --------------------------------------------------------------

    def _build_plots(self, parent) -> None:
        self._tabs = ttk.Notebook(parent)
        self._tabs.pack(fill="x")
        for name in self.TABS:
            self._tabs.add(tk.Frame(self._tabs, height=1), text=name)
        self._tabs.bind("<<NotebookTabChanged>>", lambda _e: self._redraw(keep_view=False))
        bar = tk.Frame(parent)
        bar.pack(fill="x")
        self._howto_var = tk.StringVar(value="")
        tk.Label(bar, textvariable=self._howto_var, font=("Arial", 8), fg="#333333", anchor="w",
                 justify="left", wraplength=700).pack(side="left", fill="x", expand=True)
        hb = tk.Button(bar, text="? Reading the plots", font=("Arial", 8), relief=tk.FLAT, fg="#1f4e8c",
                       cursor="hand2", command=lambda: self._open_help("4. READING THE PLOTS"))
        hb.pack(side="right")
        add_tooltip(hb, "Open the help at 'Reading the plots': what every plot shows and what to look for.")
        self._fig = Figure(figsize=(5, 3), dpi=100)
        self._ax = self._fig.add_subplot(111)
        self._mpl = _FigCanvas(self._fig, master=parent)
        self._mpl.get_tk_widget().pack(fill="both", expand=True)
        self._mpl.mpl_connect("scroll_event", self._on_scroll)
        self._mpl.mpl_connect("button_press_event", self._on_press)
        self._mpl.mpl_connect("motion_notify_event", self._on_drag)
        self._mpl.mpl_connect("button_release_event", self._on_release)

    def _tab(self) -> str:
        if self._tabs is None:
            return self.TABS[0]
        try:
            return self._tabs.tab(self._tabs.select(), "text")
        except tk.TclError:
            return self.TABS[0]

    def _redraw(self, keep_view: bool = True) -> None:
        if self._mpl is None:
            return
        tab = self._tab()
        if self._howto_var is not None:
            self._howto_var.set(self._TAB_HOWTO.get(tab, ""))
        view = ((self._ax.get_xlim(), self._ax.get_ylim()) if keep_view and getattr(self, "_drawn_tab", None) == tab
                else None)
        self._fig.clf()
        ax = self._ax = self._fig.add_subplot(111)
        self._fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.12)
        r = self._preview
        if r is None:
            ax.text(0.5, 0.5, self._preview_error or "No preview.", ha="center", va="center",
                    transform=ax.transAxes, wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            self._drawn_tab = None
            self._mpl.draw_idle()
            return
        k = np.arange(r.n)
        if tab == "Displacement":
            ax.plot(k, np.where(r.good, r.u, np.nan), lw=0.7, label="u (horizontal)")
            ax.plot(k, np.where(r.good, r.v, np.nan), lw=0.7, label="v (vertical)")
            ax.set_ylabel("px (full photo)")
            ax.legend(fontsize=7, loc="upper left")
        else:
            ax.plot(k, r.score, lw=0.7, color="#2ca02c")
            ax.axhline(meng.MotionParams.from_dict(self._trial["params"]).min_score, color="#d62728", lw=0.8,
                       ls="--")
            ax.set_ylabel("match score")
        ax.axvline(r.ref, color="#888888", lw=0.6, ls=":")
        if self._selected is not None:
            ax.axvline(self._selected, color="#f59e0b", lw=1.0)
        ax.set_xlabel("photo index")
        self._extent = (ax.get_xlim(), ax.get_ylim())
        if view is not None:
            ax.set_xlim(view[0])
            ax.set_ylim(view[1])
        self._drawn_tab = tab
        self._mpl.draw_idle()

    def _on_scroll(self, event) -> None:
        ax = self._ax
        if event.inaxes is not ax or event.xdata is None:
            return
        f = 0.8 if event.button == "up" else 1.25
        key = (event.key or "").lower()
        if "shift" not in key:
            ax.set_xlim([event.xdata - (event.xdata - v) * f for v in ax.get_xlim()])
        if "control" not in key and "ctrl" not in key:
            ax.set_ylim([event.ydata - (event.ydata - v) * f for v in ax.get_ylim()])
        self._mpl.draw_idle()

    def _on_press(self, event) -> None:
        ax = self._ax
        if event.inaxes is not ax or event.button != 1:
            return
        if event.dblclick:
            if self._extent is not None:
                ax.set_xlim(self._extent[0])
                ax.set_ylim(self._extent[1])
                self._mpl.draw_idle()
            self._pan = {"active": False}
            return
        inv = ax.transData.inverted()
        self._pan = {"active": True, "inv": inv, "x0": event.x, "y0": event.y,
                     "d0": inv.transform((event.x, event.y)), "xlim0": ax.get_xlim(), "ylim0": ax.get_ylim(),
                     "moved": False}

    def _on_drag(self, event) -> None:
        st = self._pan
        if not st.get("active") or event.x is None:
            return
        if abs(event.x - st["x0"]) + abs(event.y - st["y0"]) > 3:
            st["moved"] = True
        if not st["moved"]:
            return
        d = st["inv"].transform((event.x, event.y))
        dx, dy = d[0] - st["d0"][0], d[1] - st["d0"][1]
        self._ax.set_xlim(st["xlim0"][0] - dx, st["xlim0"][1] - dx)
        self._ax.set_ylim(st["ylim0"][0] - dy, st["ylim0"][1] - dy)
        self._mpl.draw_idle()

    def _on_release(self, event) -> None:
        st = self._pan
        self._pan = {"active": False}
        if not st.get("active") or st.get("moved") or self._preview is None:
            return
        k = int(round(st["d0"][0]))
        if 0 <= k < self._preview.n:
            self._selected = k
            self._redraw()
            self._update_boxes()

    def _build_boxes(self, parent) -> None:
        row = tk.Frame(parent)
        row.pack(fill="x")
        self._box_labels = []
        for cap in ("reference (template)", "selected photo (matched box)"):
            col = tk.Frame(row)
            col.pack(side="left", padx=4, anchor="n")
            tk.Label(col, text=cap, font=("Arial", 8)).pack()
            lab = tk.Label(col, text="-", bg="#222222", fg="#dddddd", width=30, height=7)
            lab.pack()
            self._box_labels.append(lab)
        self._vars["box_info"] = tk.StringVar(value="Click a plot to select a photo.")
        tk.Label(row, textvariable=self._vars["box_info"], font=("Consolas", 8), justify="left", anchor="nw",
                 wraplength=360).pack(side="left", fill="both", expand=True, padx=6)

    def _update_boxes(self) -> None:
        r = self._preview
        if not self._box_labels or r is None or self._crops is None:
            return
        from PIL import Image, ImageTk
        a, c, b, d = reng.rect_in_region(self._trial["box"], self._trial["region"], int(self._trial["reduce"]))
        red = int(self._trial["reduce"])
        k = self._selected if self._selected is not None else r.ref
        self._box_images = []
        for lab, j, sh in ((self._box_labels[0], r.ref, (0.0, 0.0)),
                           (self._box_labels[1], k, (r.u[k], r.v[k]))):
            if not (0 <= j < len(self._crops)) or not np.isfinite(sh[0]):
                lab.configure(image="", text="not matched")
                continue
            dx, dy = int(round(sh[0] / red)), int(round(sh[1] / red))
            H, W = self._crops.shape[1:]
            y0, y1, x0, x1 = max(0, c + dy), min(H, d + dy), max(0, a + dx), min(W, b + dx)
            im = self._crops[j, y0:y1, x0:x1]
            if im.size == 0:
                lab.configure(image="", text="-")
                continue
            s = min(1.0, 240 / max(im.shape))
            im2 = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))))
            ph = ImageTk.PhotoImage(Image.fromarray(im2))
            self._box_images.append(ph)
            lab.configure(image=ph, text="", width=im2.shape[1], height=im2.shape[0])
        files = self._file_list(self._trial)
        name = os.path.basename(files[k]) if k < len(files) else ""
        self._vars["box_info"].set(f"photo {k}: {name}\nu = {r.u[k]:+.2f} px, v = {r.v[k]:+.2f} px\n"
                                   f"score {r.score[k]:.3f}{'' if r.good[k] else '  (below Min score)'}")

    def close_inspector(self) -> None:
        super().close_inspector()
        self._fig = self._ax = self._mpl = self._tabs = None
        self._howto_var = None
        self._box_labels, self._box_images = [], []
        self._vars = {}

    def _open_help(self, section: str | None = None) -> None:
        popup = getattr(self, "_help_popup", None)
        if popup is None or not popup.winfo_exists():
            popup = tk.Toplevel(self.canvas.winfo_toplevel())
            popup.title(f"{self.DISPLAY_NAME} - Help")
            popup.geometry("820x760")
            body = tk.Frame(popup, bg="#f8f8f8", padx=10, pady=8)
            body.pack(fill="both", expand=True)
            txt = tk.Text(body, font=("Courier", 9), bg="#f8f8f8", fg="#222222", wrap=tk.WORD, relief=tk.FLAT)
            vsb = ttk.Scrollbar(body, orient="vertical", command=txt.yview)
            txt.configure(yscrollcommand=vsb.set)
            vsb.pack(side="right", fill="y")
            txt.pack(fill="both", expand=True)
            txt.insert("1.0", _HELP_TEXT)
            txt.tag_configure("heading", font=("Courier", 10, "bold"), foreground="#1f4e8c")
            for m in re.finditer(r"^\d+\. [A-Z].*$", _HELP_TEXT, flags=re.M):
                txt.tag_add("heading", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
            txt.configure(state="disabled")
            tk.Button(body, text="Close", font=("Arial", 9), command=popup.destroy).pack(anchor="e", pady=(8, 0))
            popup.bind("<Escape>", lambda _e: popup.destroy())
            popup._help_text = txt
            self._help_popup = popup
        popup.deiconify()
        popup.lift()
        txt = popup._help_text
        if section:
            idx = txt.search(f"\n{section}", "1.0", stopindex="end")
            if idx:
                txt.yview(f"{idx}+1l")
        else:
            txt.yview("1.0")
