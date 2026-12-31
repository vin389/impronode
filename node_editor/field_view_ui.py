# node_editor/field_view_ui.py
"""
Common part of the nodes that draw values of mesh points over photos
(Tracking Error, Triangulation Error, Surface Fields): the settings and the
inspector (colour map, transparency, arrows, camera, time), the statistics
over time, pictures and videos. The drawing itself is in field_render.py.

A subclass gives the data:
    QUANTITIES             {key: Quantity}
    n_cams(), cam_names(), n_rows(c), row_time(c, k)
    mesh_shapes(), set_sizes()   the meshes, one after the other in all arrays
    values(cfg, k)         (values (N,), vectors (N, 2) or None) of cfg["quantity"]
                           for camera cfg["c"] at row k; vectors in photo pixels
                           (view 'photo') or flat units (view 'flat')
    photo_points(cfg, k)   (N, 2) pixels on the photo shown
    photo_file(cfg, k)     its path or None
    flat_points(cfg)       (N, 2) flat coordinates (view 'flat')
Everything a worker thread uses comes from cfg (a plain dict made by cfg() in
the Tk thread) and from data that is replaced, never changed, by compute().
"""

from __future__ import annotations

import csv
import os
import tkinter as tk
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np

from node_editor import field_render as fr
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.job_progress import run_job
from node_editor.mesh_tracking_engine import parse_frames
from node_editor.project_context import get_project_directory, get_project_file_path
from node_editor.i18n import insert_help
from node_editor.tooltip import add_tooltip
from node_editor.tracking_ui import Form, ZoomView, pin_table


@dataclass(frozen=True)
class Quantity:
    label: str                    # combo text and colour bar text
    unit: str = ""
    signed: bool = False          # colour range symmetric about 0
    vector: bool = False          # has arrows
    cmap: str = "viridis"         # used for colour map 'auto'
    tip: str = ""


STATS = ("this time", "RMS over time", "mean over time", "95 % over time", "max over time")
BACKGROUNDS = ("photo", "grey photo", "white", "black")

DEFAULTS = {
    "quantity": "", "stat": STATS[0], "camera": "1", "view": "photo", "style": "cells", "cmap": "auto",
    "vmin": "auto", "vmax": "auto", "alpha": "0.6", "background": "photo", "dim": "0.2", "roi": "auto",
    "arrow_scale": "auto", "arrow_every": "1", "arrow_color": "by value", "dot_size": "5", "width": "1000",
    "rows": "all", "fps": "15", "row": "1", "fig_width": "90", "fig_dpi": "600", "fig_font": "8",
    "fig_title": "0", "timeline_csv": "", "video_file": "",
}

TIPS = {
    "stat": "What the colours show: the values at the time of the slider, or one number per point over all rows "
            "selected in 'rows' (press Analyze first).\n"
            "Recommended: 'RMS over time' to find the points that are bad during the whole test, 'this time' to see "
            "how the error looks at one moment and for videos. 'mean over time' keeps the sign: a mean far from 0 is "
            "a systematic error, not noise.",
    "camera": "Camera whose photo and pixels are shown (1 = first row of camParams / of the track set).",
    "view": "photo: on the photo of the camera. flat: on the flattened surface; every mesh node is a fixed place, "
            "so different times and cameras can be compared directly.\n"
            "Recommended: photo to check where on the specimen something happens, flat for reports.",
    "style": "cells: one coloured cell per mesh node (like pcolor). dots: a coloured dot per point (also for points "
             "without a mesh). arrows: direction and size (like quiver); only for quantities with a direction.",
    "cmap": "Colour map (matplotlib names). auto = viridis or turbo for sizes, RdBu_r for values with a sign.\n"
            "Recommended: auto. For values with a sign use a map that is white in the middle (RdBu_r, coolwarm, "
            "seismic). viridis and cividis stay readable in grey print and for colour-blind readers.",
    "vmin": "Value of the lowest colour, or 'auto'. Smaller values get the lowest colour.\n"
            "Recommended: auto first; then type fixed numbers when several pictures or tests are compared.",
    "vmax": "Value of the highest colour, or 'auto' (98 % of the values in the selected rows lie below it; the same "
            "for the whole video).\n"
            "Too small: large areas saturate in the last colour.\nToo large: everything has nearly the same colour.",
    "alpha": "Opacity of the colours and arrows over the photo: 0 = invisible, 1 = the photo is covered.\n"
             "Recommended: 0.5-0.7.\nToo small: colours cannot be compared with the colour bar.\n"
             "Too large: the photo below cannot be seen.",
    "background": "What is behind the colours. Photos need the 'tracks' pin.\n"
                  "Recommended: 'grey photo' when the photo's own colours disturb the colour map.",
    "dim": "Fades the photo to white, 0 = as it is, 1 = white.\nRecommended: 0.2-0.4 with a dark photo.\n"
           "Too small: colours are hard to read on dark areas.\nToo large: the photo disappears.",
    "roi": "Part of the photo shown: 'auto' = around the points (with room for their motion), 'full' = the whole "
           "photo, or x0 y0 x1 y1 in photo pixels. Not used in the flat view.",
    "arrow_scale": "Length factor of the arrows, or 'auto'. In the photo an error of 1 px is drawn this many photo "
                   "pixels long. The factor is written in the title.\n"
                   "Recommended: auto (long arrows are about 1.5 node spacings).\n"
                   "Too small: arrows become dots.\nToo large: arrows cross each other.",
    "arrow_every": "Draw an arrow at every n-th row and column of the mesh.\nRecommended: 1-3.\n"
                   "Too small: arrows overlap.\nToo large: local errors are missed.",
    "arrow_color": "by value: colour of the arrow = its value on the colour bar. Or one colour, which is easier to "
                   "see over coloured cells.",
    "dot_size": "Diameter of the dots in the picture (px).\nRecommended: 4-8.\nToo small: colours cannot be read.\n"
                "Too large: neighbours cover each other.",
    "width": "Longer side of the picture (px), without title and colour bar.\n"
             "Recommended: 800-1200 for the preview, up to 1920 for a video.\nToo small: details are lost.\n"
             "Too large: slow, large video files.",
    "rows": "Rows (times) used by Analyze, the video and the automatic colour range, 1-based: 'all', '100:800', "
            "'1:2300:5' (every 5th), several ranges separated by spaces.\n"
            "Recommended: every 5th to 10th row for a first look, then 'all'.",
    "fps": "Pictures per second of the video. With photos 2 s apart, 15 fps shows the test 30 times faster (times "
           "the step in 'rows').\nRecommended: 10-30.\nToo small: jerky and long.\n"
           "Too large: fast load cycles cannot be followed.",
    "fig_width": "Printed width of 'Save figure' in mm. A tall surface gets narrower, so that it fits a page.\n"
                 "Recommended: 90 (one column) or 190 (two columns).\nToo small: details are lost.\n"
                 "Too large: the journal shrinks the figure and its text.",
    "fig_dpi": "Resolution of the photo and the colours in 'Save figure' (dots per inch); text and axes stay sharp in "
               "PDF and SVG.\nRecommended: 300 for photos, 600 for coloured cells and arrows.\n"
               "Too small: visibly coarse in print.\nToo large: large files.",
    "fig_font": "Text size of 'Save figure' in points.\nRecommended: 7-9 at the printed width.\n"
                "Too small: not readable in print.\nToo large: labels take the room of the picture.",
    "fig_title": "Writes the name of the quantity above the figure.\nRecommended: off for a paper (the caption says "
                 "it), on for slides.",
    "timeline_csv": "Optional: timeline CSV of Common Timeline ('Export CSV'), the same file as in Time Resample. "
                    "Gives the time of every photo, needed to show the right photo of each camera when the "
                    "photo_t / names pins are not connected.",
    "video_file": "Video file, .mp4 or .avi. Empty = <project>__<node>__<quantity>_cam<n>.mp4 next to the project.",
    "row": "Row (time) shown, 1 = first. The picture is drawn when the slider is released.",
}

COMMON_PINS = {
    "tracks": "Optional: track set, gives the photos behind the colours. Use tracks_out of Camera Motion Correction "
              "when the points come from it (the points are then moved back onto the shaking photo).",
    "photo_t": "Optional: (C, n) time of every photo of every camera, Common Timeline 't'. Or give the timeline CSV "
               "in the inspector.",
    "names": "Optional: camera names of the rows of photo_t, Common Timeline 'names'.",
}
ARROW_COLORS = {"by value": None, "white": (255, 255, 255), "black": (0, 0, 0), "red": (40, 40, 230),
                "yellow": (0, 230, 255), "cyan": (255, 230, 0)}


def clock(t) -> str:
    """Seconds as hh:mm:ss (from 1 h on) or 't = 12.3 s'."""
    if t is None or not np.isfinite(t):
        return ""
    t = float(t)
    if abs(t) < 3600:
        return f"t = {t:.1f} s"
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:04.1f}"


class FitView(ZoomView):
    """ZoomView that keeps showing the whole picture when the window changes its
    size, until the user zooms or pans. 'Fit' (key f) starts it again."""

    def __init__(self, *a, **kw):
        self._fitted = True
        super().__init__(*a, **kw)
        self.canvas.bind("<Configure>", lambda _e: self.fit() if self._fitted else self.redraw())

    def fit(self) -> None:
        self._fitted = True
        super().fit()

    def _wheel(self, e, delta=None):
        self._fitted = False
        super()._wheel(e, delta)

    def _pan_move(self, e):
        self._fitted = False
        super()._pan_move(e)


class ViewNode(BaseNode):
    """Node body, path helpers, form variables and picture view (no data)."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "base"                               # not a node by itself
    CATEGORY = "visualize"
    NODE_WIDTH = 230
    NODE_HEIGHT = 130
    MY_DEFAULTS: dict = {}
    MY_TIPS: dict = {}
    PATHS: tuple = ()                                # settings that are one file path
    PINS: list = []
    FILL, LINE, INK = "#fff6ea", "#b0793a", "#7a4f16"

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {k: tk.StringVar(value=v) for k, v in self.MY_DEFAULTS.items()}
        self._face_var = tk.StringVar(value="waiting for inputs")
        self._info_var = tk.StringVar(value="")
        self._texts: dict = {}
        self._view: ZoomView | None = None
        self._picture = None                         # last picture, BGR
        self._last_inputs: dict = {}

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill=self.FILL, outline=self.LINE,
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill=self.INK, tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg=self.FILL, fg=self.INK,
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

    @staticmethod
    def _abs(p: str) -> str:
        q = Path(str(p).strip().strip('"'))
        base = get_project_directory()
        if not q.is_absolute() and base is not None:
            q = Path(base) / q
        return os.path.normpath(str(q))

    @staticmethod
    def _rel(p: str) -> str:
        base = get_project_directory()
        if base is None:
            return p
        try:
            return os.path.relpath(p, base)
        except ValueError:
            return p

    def default_file(self, tail: str) -> str:
        proj = get_project_file_path()
        stem = Path(proj).stem if proj is not None else "project"
        name = (getattr(self, "node_name", "") or self.node_id).strip().replace(" ", "_")
        return os.path.join(str(get_project_directory() or Path.cwd()), f"{stem}__{name}__{tail}")

    def _error(self, e) -> None:
        self._face_var.set(f"error: {e}")
        self.set_status("error", "#cc0000")

    def _safe(self, fn) -> None:
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror(self.DISPLAY_NAME, str(e), parent=self._dlg_parent())

    def _sync_texts(self) -> None:
        for key, t in self._texts.items():
            try:
                if t.winfo_exists():
                    self._vars[key].set(t.get("1.0", "end").strip())
            except tk.TclError:
                pass

    def _push(self) -> None:
        """Send the outputs again (e.g. the new picture)."""
        if self._request_downstream:
            self._request_downstream(self.node_id)

    def _num(self, key: str, lo=None, hi=None, integer: bool = False):
        s = self._vars[key].get().strip()
        try:
            v = float(s)
        except ValueError:
            raise ValueError(f"{key}: '{s}' is not a number")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ValueError(f"{key}: {s} is outside {lo} .. {hi if hi is not None else ''}")
        return int(round(v)) if integer else v

    def get_params(self) -> dict:
        self._sync_texts()
        p = {k: v.get() for k, v in self._vars.items()}
        for k in self.PATHS:
            if p[k].strip():
                p[k] = "\n".join("-" if ln.strip() == "-" else self._rel(self._abs(ln))
                                 for ln in p[k].splitlines() if ln.strip())
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(str(v))

    # picture view
    def _make_view(self, parent) -> None:
        self._view = FitView(parent, width=900, height=720, on_click=self._clicked)
        self._view.canvas.pack(fill="both", expand=True)

    def _clicked(self, x: float, y: float, _e) -> None:
        pass

    def _show_picture(self, img) -> None:
        self._picture = img
        v = self._view
        try:
            if v is not None and v.canvas.winfo_exists():
                v.set_image(img)
        except tk.TclError:
            pass

    def picture_rgb(self):
        return None if self._picture is None else cv2.cvtColor(self._picture, cv2.COLOR_BGR2RGB)

    def _save_png(self) -> None:
        if self._picture is None:
            raise ValueError("no picture yet: press Draw")
        f = self.ask_save_as_filename("picture", parent=self._dlg_parent(), defaultextension=".png",
                                      filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if f:
            fr.save_png(f, self._picture)

    def _help(self) -> None:
        win = tk.Toplevel(self._dlg_parent())
        win.title(f"{self.DISPLAY_NAME} - Help")
        t = tk.Text(win, width=92, height=40, font=("Consolas", 9), wrap="word")
        sb = tk.Scrollbar(win, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(fill="both", expand=True)
        insert_help(t, self.HELP_TEXT, self.NODE_TYPE)
        t.configure(state="disabled")


class FieldViewNode(ViewNode):
    """Values of mesh points over photos; see the module text."""

    NODE_TYPE = "base"
    QUANTITIES: dict = {}
    VIEWS: tuple = ("photo", "flat")
    PATHS = ("timeline_csv", "video_file")
    FIRST = ""                                       # quantity shown first
    ROW_NAME = "time"

    def __init__(self, node_id: str, canvas: tk.Canvas):
        self.MY_DEFAULTS = {**DEFAULTS, "quantity": self.FIRST, **self.MY_DEFAULTS}
        self.MY_TIPS = {**TIPS, "quantity": self._quantity_tip(), **self.MY_TIPS}
        super().__init__(node_id, canvas)
        self._version = 0                            # grows with every new input: old results are then not used
        self._stats: dict = {}                       # result of Analyze
        self._cache: OrderedDict = OrderedDict()
        self._csv_cache = (None, None)
        self._slider = None
        self._cam_box = None

    def _quantity_tip(self) -> str:
        return "Quantity shown.\n" + "\n".join(f"{q.label}: {q.tip}" for q in self.QUANTITIES.values())

    # ── data: given by the subclass ───────────────────────────────────────
    def n_cams(self) -> int:
        return 0

    def cam_names(self) -> list:
        return [f"camera {c + 1}" for c in range(self.n_cams())]

    def n_rows(self, c: int) -> int:
        return 0

    def row_time(self, c: int, k: int):
        return None

    def mesh_shapes(self) -> list:
        return []

    def set_sizes(self) -> list:
        return []

    def values(self, cfg: dict, k: int):
        raise NotImplementedError

    def photo_points(self, cfg: dict, k: int):
        raise NotImplementedError

    def photo_file(self, cfg: dict, k: int):
        return None

    def flat_points(self, cfg: dict):
        raise NotImplementedError

    def flat_axes(self) -> tuple:
        """((axis label, sign), (axis label, sign)): the flat coordinates are sign x
        the labelled quantity."""
        return ("", 1), ("", 1)

    @staticmethod
    def axis_name(u, letter: str) -> str:
        """'X (mm)' when the surface direction u is an axis of the calibration, else 'u (mm)'."""
        i = int(np.argmax(np.abs(u)))
        return f"{'XYZ'[i] if u[i] > 0.998 else letter} (mm)"

    def extra_view(self, cfg: dict, k: int):
        """A view of the subclass (e.g. 3D) -> BGR picture."""
        raise ValueError(f"unknown view {cfg['view']}")

    def note(self, cfg: dict, k: int) -> str:
        return ""

    def build_extra(self, f: Form) -> None:
        pass

    def extra_buttons(self) -> list:
        return []

    def extra_cfg(self, cfg: dict) -> None:
        pass

    def same_for_all_cameras(self, key: str) -> bool:
        return False

    # ── common helpers ────────────────────────────────────────────────────
    def new_data(self) -> None:
        self._version += 1
        self._stats, self._cache = {}, OrderedDict()

    def cached(self, key, fn, keep: int = 24):
        """fn() remembered under key until the inputs change."""
        cache = self._cache
        if key in cache:
            return cache[key]
        v = fn()
        cache[key] = v
        while len(cache) > keep:
            cache.popitem(last=False)
        return v

    def photo_times(self, inputs: dict) -> dict | None:
        """{camera: photo times} from the photo_t / names pins or the timeline CSV."""
        t = inputs.get("photo_t")
        if t is not None:
            t = np.atleast_2d(np.asarray(t, float))
            names = inputs.get("names")
            nm = [s.strip() for s in (names.splitlines() if isinstance(names, str) else map(str, names or []))
                  if s.strip()]
            return dict(zip(nm if len(nm) == len(t) else [f"row {i + 1}" for i in range(len(t))], t))
        f = self._vars["timeline_csv"].get().strip()
        if not f:
            return None
        p = self._abs(f)
        if not os.path.isfile(p):
            raise ValueError(f"timeline CSV not found: {p}")
        key = (p, os.path.getmtime(p))
        if self._csv_cache[0] != key:
            from node_editor.nodes.time_resample_node import read_timeline_csv
            self._csv_cache = (key, read_timeline_csv(p))
        return self._csv_cache[1]

    def quantity_key(self) -> str:
        s = self._vars["quantity"].get()
        for k, q in self.QUANTITIES.items():
            if s in (k, q.label):
                return k
        raise ValueError(f"unknown quantity '{s}'")

    def cfg(self) -> dict:
        """All settings as plain values (Tk thread)."""
        self._sync_texts()
        g = {k: v.get().strip() for k, v in self._vars.items()}
        if self.n_cams() == 0:
            raise ValueError("no data yet: connect the inputs")
        c = self._num("camera", 1, integer=True) - 1
        if c >= self.n_cams():
            raise ValueError(f"camera {c + 1}: there are {self.n_cams()}")
        if g["style"] not in fr.STYLES or g["view"] not in self.VIEWS or g["stat"] not in STATS:
            raise ValueError("unknown style, view or statistic")
        cfg = dict(g, quantity=self.quantity_key(), c=c, alpha=self._num("alpha", 0, 1), dim=self._num("dim", 0, 1),
                   arrow_every=self._num("arrow_every", 1, integer=True), dot_size=self._num("dot_size", 1, 100),
                   width=self._num("width", 100, 8000, integer=True), fps=self._num("fps", 0.1, 240),
                   fig_width=self._num("fig_width", 20, 1000), fig_dpi=self._num("fig_dpi", 50, 2400, integer=True),
                   fig_font=self._num("fig_font", 3, 72), fig_title=g["fig_title"] not in ("0", ""),
                   names=self.cam_names(), version=self._version)
        for k in ("vmin", "vmax", "arrow_scale"):
            cfg[k] = None if g[k].lower() in ("", "auto") else self._num(k)
        if cfg["cmap"] != "auto" and cfg["cmap"] not in fr.COLORMAPS:
            raise ValueError(f"unknown colour map '{cfg['cmap']}'")
        self.extra_cfg(cfg)
        return cfg

    def rows_of(self, cfg: dict, c: int | None = None) -> list:
        return parse_frames(cfg["rows"], self.n_rows(cfg["c"] if c is None else c))

    def _samples(self, cfg: dict, n: int = 16) -> list:
        r = self.rows_of(cfg)
        return [r[i] for i in np.unique(np.linspace(0, len(r) - 1, min(n, len(r))).round().astype(int))]

    def data_key(self, cfg: dict) -> tuple:
        """What the values depend on (subclasses add their settings)."""
        return cfg["quantity"], cfg["version"]

    # ── colour range, arrows, region ──────────────────────────────────────
    def colour_range(self, cfg: dict) -> tuple:
        lo, hi = cfg["vmin"], cfg["vmax"]
        if lo is None or hi is None:
            q = self.QUANTITIES[cfg["quantity"]]

            def sample():
                if cfg["stat"] != STATS[0]:
                    v = self._stat_values(cfg)[0]
                else:
                    v = np.concatenate([self.values(cfg, k)[0] for k in self._samples(cfg)])
                return fr.auto_range(v, q.signed)
            a, b = self.cached(("range", self.data_key(cfg), cfg["c"], cfg["rows"], cfg["stat"]), sample)
            if lo is None and hi is None:
                lo, hi = a, b
            elif lo is None:
                lo = -hi if q.signed and hi > 0 else min(a, hi)
            else:
                hi = -lo if q.signed and lo < 0 else b
        if hi <= lo:
            hi = lo + max(abs(lo) * 1e-3, 1e-9)
        return float(lo), float(hi)

    def _spacing(self, P) -> float:
        """Typical distance of neighbouring mesh nodes."""
        d, e = [], 0
        for n, g in zip(self.set_sizes(), self.mesh_shapes()):
            if g is not None:
                q = P[e:e + n].reshape(g[0], g[1], 2)
                d += [np.linalg.norm(np.diff(q, axis=a), axis=2).ravel() for a in (0, 1)]
            e += n
        d = np.concatenate(d) if d else np.array([])
        d = d[np.isfinite(d)]
        if d.size:
            return float(np.median(d))
        ok = P[np.all(np.isfinite(P), 1)]
        return float(np.sqrt(np.prod(np.ptp(ok, axis=0)) / len(ok))) if len(ok) > 1 else 20.0

    def arrow_factor(self, cfg: dict) -> float:
        if cfg["arrow_scale"] is not None:
            return cfg["arrow_scale"]

        def auto():
            v, P = [], None
            for k in self._samples(cfg, 8):
                d = self.values(cfg, k)[1]
                if d is not None:
                    v.append(np.linalg.norm(d, axis=1))
                    P = self._positions(cfg, k) if P is None else P
            v = np.concatenate(v) if v else np.array([np.nan])
            v = v[np.isfinite(v)]
            if not v.size or P is None or np.percentile(v, 95) <= 0:
                return 1.0
            return fr.nice(1.5 * cfg["arrow_every"] * self._spacing(P) / float(np.percentile(v, 95)))
        return self.cached(("arrow", self.data_key(cfg), cfg["c"], cfg["rows"], cfg["view"], cfg["arrow_every"]), auto)

    def _positions(self, cfg: dict, k: int):
        return self.flat_points(cfg) if cfg["view"] == "flat" else self.photo_points(cfg, k)

    def region(self, cfg: dict) -> tuple:
        """Shown rectangle in photo pixels or flat units (the same for all rows)."""
        s = cfg["roi"].lower()
        if cfg["view"] != "flat" and s not in ("", "auto", "full"):
            try:
                r = tuple(float(v) for v in cfg["roi"].replace(",", " ").split())
                if len(r) != 4 or r[2] <= r[0] or r[3] <= r[1]:
                    raise ValueError
                return r
            except ValueError:
                raise ValueError("region: auto, full or x0 y0 x1 y1")
        if cfg["view"] != "flat" and s == "full":
            f = self.photo_file(cfg, self._samples(cfg)[0])
            size = fr.photo_size(f) if f else None
            if size is not None:
                return -0.5, -0.5, size[0] - 0.5, size[1] - 0.5

        def auto():
            P = [self._positions(cfg, k) for k in ([0] if cfg["view"] == "flat" else self._samples(cfg, 8))]
            P = np.concatenate(P)
            P = P[np.all(np.isfinite(P), 1)]
            if not len(P):
                raise ValueError("this camera has no points in the selected rows")
            a, b = P.min(0), P.max(0)
            m = np.maximum(0.04 * (b - a).max(), self._spacing(self._positions(cfg, 0)) * 0.75)
            return tuple(a - m) + tuple(b + m)
        return self.cached(("region", cfg["c"], cfg["rows"], cfg["view"], self.data_key(cfg)[1:]), auto)

    # ── drawing ───────────────────────────────────────────────────────────
    def render(self, cfg: dict, k: int) -> np.ndarray:
        """The picture of row k (BGR) with title, colour bar and time strip."""
        if cfg["view"] not in ("photo", "flat"):
            return self.extra_view(cfg, k)
        p = self.panel(cfg, k)
        img = p["img"]
        bar = fr.colour_bar(img.shape[0], p["lo"], p["hi"], p["cmap"], p["unit"])
        return fr.compose(img, p["head"], bar, self._strip(cfg, k, img.shape[1] + bar.shape[1]), p["sub"])

    def panel(self, cfg: dict, k: int) -> dict:
        """The picture alone (img, BGR) and what is needed to put axes and a colour
        bar around it: lo, hi, cmap, unit, head, sub, M (2 x 3: photo pixels or
        flat units -> picture pixels)."""
        q = self.QUANTITIES[cfg["quantity"]]
        file = self.photo_file(cfg, k) if cfg["background"] in BACKGROUNDS[:2] else None
        tone = {"grey photo": "grey"}.get(cfg["background"], cfg["background"])
        roi = self.region(cfg)
        shapes, sizes = self.mesh_shapes(), self.set_sizes()
        w = cfg["width"]
        if (roi[3] - roi[1]) > (roi[2] - roi[0]):                     # a tall region: the size is its height
            w = max(100, int(round(w * (roi[2] - roi[0]) / (roi[3] - roi[1]))))
        if cfg["view"] == "photo":
            img, M = fr.photo_view(file, roi, w, tone, cfg["dim"])
        else:
            img, M = fr.photo_view(None, roi, w, "black" if tone == "black" else "white")
            if file:
                self._flatten(cfg, k, file, img, M, tone)
        p = fr.apply(M, self._positions(cfg, k))
        val, vec = self._stat_values(cfg) if cfg["stat"] != STATS[0] else self.values(cfg, k)
        lo, hi = self.colour_range(cfg)
        cmap = q.cmap if cfg["cmap"] == "auto" else cfg["cmap"]
        col, ok = fr.colours(val, lo, hi, cmap), np.isfinite(val)
        over = img.copy()
        style = cfg["style"]
        arrows = "arrows" in style and vec is not None
        cells = "cells" in style or (style == "arrows" and vec is None)      # no direction: show the size at least
        e = 0
        every, pick = cfg["arrow_every"], np.zeros(len(p), bool)
        for n, g in zip(sizes, shapes):
            s = slice(e, e + n)
            if g is None:
                if cells or "dots" in style:
                    fr.draw_dots(over, p[s], col[s], ok[s], cfg["dot_size"] / 2)
                pick[s] = np.arange(n) % every == 0
            else:
                if cells:
                    fr.draw_cells(over, p[s].reshape(*g, 2), col[s].reshape(*g, 3), ok[s].reshape(g))
                elif "dots" in style:
                    fr.draw_dots(over, p[s], col[s], ok[s], cfg["dot_size"] / 2)
                i, j = np.indices(g)
                pick[s] = ((i % every == every // 2) & (j % every == every // 2)).ravel()
            e += n
        img = fr.blend(img, over, cfg["alpha"])
        tail = ""
        if arrows:
            f = self.arrow_factor(cfg)
            c1 = ARROW_COLORS.get(cfg["arrow_color"])
            acol = col if c1 is None else np.tile(np.array(c1), (len(p), 1))
            over = img.copy()
            fr.draw_arrows(over, p, vec * f * M[0, 0], acol, pick & ok, max(1, round(cfg["width"] / 1100)))
            img = fr.blend(img, over, max(cfg["alpha"], 0.85) if c1 is not None else cfg["alpha"])
            tail = f"arrows x{fr.number(f)}"
        head, sub = self.titles(cfg, k, tail)
        return {"img": img, "lo": lo, "hi": hi, "cmap": cmap, "unit": q.unit, "head": head, "sub": sub, "M": M}

    def _flatten(self, cfg, k, file, img, M, tone) -> None:
        P, UV = self.photo_points(cfg, k), self.flat_points(cfg)
        ok = np.all(np.isfinite(P), 1)
        if not ok.any():
            return
        a, b = P[ok].min(0) - 60, P[ok].max(0) + 60
        scale = min(1.0, 1.5 * self._spacing(UV) * M[0, 0] / max(self._spacing(P), 1e-9))
        ph, T = fr.photo_view(file, (*a, *b), max(50, int((b[0] - a[0]) * scale)), tone, cfg["dim"])
        e = 0
        for n, g in zip(self.set_sizes(), self.mesh_shapes()):
            if g is not None and np.isfinite(P[e:e + n]).any():
                fr.flatten_into(img, ph, fr.apply(T, P[e:e + n]).reshape(*g, 2), UV[e:e + n].reshape(*g, 2), M)
            e += n

    def titles(self, cfg: dict, k: int, tail: str = "") -> tuple:
        q, c = self.QUANTITIES[cfg["quantity"]], cfg["c"]
        head = f"{q.label}{' (' + q.unit + ')' if q.unit else ''}"
        if cfg["stat"] != STATS[0]:
            head += f", {cfg['stat']}"
            parts = [cfg["names"][c], f"rows {cfg['rows']}", tail]
        else:
            parts = [cfg["names"][c], f"{self.ROW_NAME} {k + 1}/{self.n_rows(c)}", clock(self.row_time(c, k)), tail,
                     self.note(cfg, k)]
        return head, "    ".join(p for p in parts if p)

    def _strip(self, cfg: dict, k: int, width: int):
        c = cfg["c"]
        if self.n_rows(c) < 2 or cfg["stat"] != STATS[0]:
            return None
        rows = np.array(self.rows_of(cfg))
        i = int(np.argmin(np.abs(rows - k)))
        st = self._stats if self._stats.get("key") == self._stats_key(cfg) else None
        x = np.array([np.nan if (t := self.row_time(c, r)) is None else t for r in rows], float)
        if not np.isfinite(x).all():
            x = rows.astype(float)
        if st is None:
            return fr.time_strip(width, x, None, i, height=26)
        return fr.time_strip(width, x, st["cams"][c]["rms"], i, "RMS of all points")

    # ── statistics over time ──────────────────────────────────────────────
    def _stats_key(self, cfg: dict) -> tuple:
        return self.data_key(cfg), cfg["rows"]

    def _stat_values(self, cfg: dict):
        st = self._stats
        if st.get("key") != self._stats_key(cfg):
            raise ValueError(f"'{cfg['stat']}': press Analyze first (quantity, rows or data changed)")
        a = st["cams"][cfg["c"]]
        vec = a["vec"] if cfg["stat"] == STATS[2] and cfg["view"] == st["view"] else None
        return a["maps"][cfg["stat"]], vec

    def analyze(self, cfg: dict, job=None) -> dict:
        """Values of the selected rows for every camera -> per point, per row and
        in total. Runs in a worker thread."""
        cams = list(range(self.n_cams()))
        alike = self.same_for_all_cameras(cfg["quantity"])
        rows = {c: self.rows_of(cfg, c) if self.n_rows(c) else [] for c in cams}
        order = sorted(((k, c) for c in (cams[:1] if alike else cams) for k in rows[c]))   # rows first: cached solves
        N = sum(self.set_sizes())
        V = {c: np.full((len(rows[c]), N), np.nan, np.float32) for c in cams if not (alike and c)}
        vs, vn = {c: np.zeros((N, 2)) for c in V}, {c: np.zeros(N) for c in V}
        at = {c: {k: i for i, k in enumerate(rows[c])} for c in cams}
        for i, (k, c) in enumerate(order):
            v, d = self.values(dict(cfg, c=c), k)
            V[c][at[c][k]] = v
            if d is not None:
                ok = np.all(np.isfinite(d), 1)
                vs[c][ok] += d[ok]
                vn[c] += ok
            if job is not None:
                job.step(i + 1, len(order), f"{cfg['names'][c]}, row {k + 1}")
        out = {}
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # points without any value
                for c, v in V.items():
                    a = np.abs(v)
                    ever = np.isfinite(v).any(0)
                    out[c] = {
                        "rows": rows[c],
                        "maps": {STATS[1]: np.sqrt(np.nanmean(v.astype(float) ** 2, 0)), STATS[2]: np.nanmean(v, 0),
                                 STATS[3]: np.nanpercentile(a, 95, axis=0) if a.size else np.full(N, np.nan),
                                 STATS[4]: np.nanmax(a, 0) if a.size else np.full(N, np.nan)},
                        "vec": np.where(vn[c][:, None] > 0, vs[c] / np.maximum(vn[c], 1)[:, None], np.nan),
                        "rms": np.sqrt(np.nanmean(v.astype(float) ** 2, 1)), "median": np.nanmedian(a, 1),
                        "p95": np.nanpercentile(a, 95, axis=1), "max": np.nanmax(a, 1),
                        "missing": 100 * (1 - np.isfinite(v[:, ever]).mean(1)) if ever.any() else np.full(len(v), 100.),
                        "total": tuple(float(x) for x in (
                            np.nanmedian(a), np.sqrt(np.nanmean(v.astype(float) ** 2)), np.nanpercentile(a, 95),
                            np.nanmax(a), 100 * (1 - np.isfinite(v[:, ever]).mean()))) if ever.any() else None}
        if alike:
            out = {c: out[0] for c in cams}
        return {"key": self._stats_key(cfg), "cams": out, "view": cfg["view"], "quantity": cfg["quantity"],
                "names": list(cfg["names"]), "alike": alike}

    def stats_text(self) -> str:
        st = self._stats
        if not st:
            return ""
        q = self.QUANTITIES[st["quantity"]]
        out = [f"{q.label}{' (' + q.unit + ')' if q.unit else ''}, sizes over the selected rows",
               f"{'camera':<18}{'median':>8}{'RMS':>8}{'95 %':>8}{'max':>8}{'no value':>9}"]
        for c, a in st["cams"].items():
            if a["total"] is None:
                out.append(f"{st['names'][c][:17]:<18}  no values")
            else:
                m = "".join(f"{fr.number(x):>8}" for x in a["total"][:4])
                out.append(f"{('all cameras' if st['alike'] else st['names'][c])[:17]:<18}{m}{a['total'][4]:>8.1f}%")
            if st["alike"]:
                break
        return "\n".join(out)

    def save_table(self, path: str) -> None:
        """CSV: one line per camera and row of the analysis."""
        st = self._stats
        if not st:
            raise ValueError("press Analyze first")
        q = self.QUANTITIES[st["quantity"]]
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["quantity", "unit", "camera", "row", "t_s", "median", "rms", "p95", "max", "missing_percent"])
            for c, a in st["cams"].items():
                for i, k in enumerate(a["rows"]):
                    t = self.row_time(c, k)
                    w.writerow([q.label, q.unit, "all" if st["alike"] else st["names"][c], k + 1,
                                "" if t is None else f"{t:.3f}"]
                               + [f"{a[n][i]:.6g}" for n in ("median", "rms", "p95", "max", "missing")])
                if st["alike"]:
                    break

    def run_analysis(self, headless: bool = False):
        cfg = self.cfg()

        def done(r):
            if cfg["version"] == self._version:
                self._stats = r
                self._info_var.set(self.stats_text())
                self.draw()
        if headless:
            self._stats = self.analyze(cfg)
            self._info_var.set(self.stats_text())
            return self._stats
        run_job(self, f"{self.DISPLAY_NAME}: analyze", lambda job: self.analyze(cfg, job), done)
        return None

    # ── video ─────────────────────────────────────────────────────────────
    def video_path(self, cfg: dict) -> str:
        f = cfg["video_file"]
        if f:
            return self._abs(f)
        tail = f"{cfg['quantity']}_cam{cfg['c'] + 1}" + ("" if cfg["view"] == "photo" else
                                                         "_" + cfg["view"].replace(" ", "_").replace("-", ""))
        return self.default_file(tail + ".mp4")

    def make_video(self, cfg: dict, path: str, job=None) -> int:
        """One picture per selected row. -> number of pictures. Worker thread."""
        if cfg["stat"] != STATS[0]:
            raise ValueError("a video shows the values along time: choose 'this time' under 'show'")
        rows = self.rows_of(cfg)
        if len(rows) < 2:
            raise ValueError("a video needs at least 2 rows")
        w, ok = fr.VideoWriter(path, cfg["fps"]), False
        try:
            for i, k in enumerate(rows):
                w.write(self.render(cfg, k))
                if job is not None:
                    job.step(i + 1, len(rows), f"picture {i + 1} of {len(rows)}\n{path}")
            ok = True
        finally:
            w.close(ok)
        return w.n

    def run_video(self, headless: bool = False):
        cfg = self.cfg()
        path = self.video_path(cfg)
        if headless:
            self.make_video(cfg, path)
            return path
        if os.path.isfile(path) and not messagebox.askyesno(
                self.DISPLAY_NAME, f"Replace the existing video?\n{path}", parent=self._dlg_parent()):
            return None
        run_job(self, f"{self.DISPLAY_NAME}: video", lambda job: self.make_video(cfg, path, job),
                lambda n: self._info_var.set(f"video: {n} pictures, {n / cfg['fps']:.1f} s\n{path}"))
        return None

    # ── figure for a paper ────────────────────────────────────────────────
    def figure(self, cfg: dict, k: int):
        """matplotlib Figure of row k for a publication: the picture at the printed
        resolution, with vector text, axes and colour bar."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        from matplotlib.figure import Figure
        W, fs, dpi = cfg["fig_width"] / 25.4, cfg["fig_font"], cfg["fig_dpi"]
        rc = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": fs,
              "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
              "svg.fonttype": "none"}
        import matplotlib
        with matplotlib.rc_context(rc):
            if cfg["view"] not in ("photo", "flat"):
                fig = Figure(figsize=(W, W * 0.75), dpi=dpi)
                FigureCanvasAgg(fig)
                self.plot_3d(fig, cfg, k)
                return fig
            left, right = (5.2 if cfg["view"] == "flat" else 0.6) * fs / 72, 6.2 * fs / 72
            top, bottom = (2.0 if cfg["fig_title"] else 0.6) * fs / 72, (3.4 if cfg["view"] == "flat" else 0.6) * fs / 72
            roi = self.region(cfg)
            asp = (roi[3] - roi[1]) / (roi[2] - roi[0])
            w = W - left - right
            h = min(w * asp, 230 / 25.4)                             # not higher than a page
            w = h / asp
            W = w + left + right
            H = h + top + bottom
            # sizes given in picture pixels keep their proportion to the picture
            px = max(200, int(round(max(w, h) * dpi)))
            big = px / cfg["width"]
            p = self.panel(dict(cfg, width=px, dot_size=cfg["dot_size"] * big), k)
            fig = Figure(figsize=(W, H), dpi=dpi)
            FigureCanvasAgg(fig)
            ax = fig.add_axes([left / W, bottom / H, w / W, h / H])
            M, img = p["M"], p["img"]
            x0, y0 = (-0.5 - M[0, 2]) / M[0, 0], (-0.5 - M[1, 2]) / M[1, 1]
            x1, y1 = x0 + img.shape[1] / M[0, 0], y0 + img.shape[0] / M[1, 1]
            ax.imshow(img[..., ::-1], extent=(x0, x1, y1, y0), interpolation="none", aspect="auto")
            if cfg["view"] == "flat":
                (lx, sx), (ly, sy) = self.flat_axes()
                ax.set_xlabel(lx)
                ax.set_ylabel(ly)
                for axis, sg in ((ax.xaxis, sx), (ax.yaxis, sy)):
                    axis.set_major_formatter(lambda v, _p, sg=sg: f"{sg * v + 0.0:g}")
            else:
                ax.set_xticks([])
                ax.set_yticks([])
            if cfg["fig_title"]:
                ax.set_title(p["head"], fontsize=fs * 1.1)
            q = self.QUANTITIES[cfg["quantity"]]
            cax = fig.add_axes([(left + w + 0.6 * fs / 72) / W, (bottom + 0.1 * h) / H, 0.9 * fs / 72 / W, 0.8 * h / H])
            fig.colorbar(ScalarMappable(Normalize(p["lo"], p["hi"]), p["cmap"]), cax=cax).set_label(
                f"{q.label[:1].upper()}{q.label[1:]}" + (f" ({q.unit})" if q.unit else ""))
            return fig

    def save_figure(self, path: str, cfg: dict | None = None, k: int | None = None) -> str:
        """Figure of the shown row -> .pdf, .svg, .tif or .png."""
        cfg = cfg or self.cfg()
        import matplotlib
        fig = self.figure(cfg, self.row(cfg["c"]) if k is None else k)
        if path.lower().endswith((".tif", ".tiff")):
            fig.canvas.draw()
            return fr.save_tiff(path, np.asarray(fig.canvas.buffer_rgba())[..., 2::-1], cfg["fig_dpi"])
        with matplotlib.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
            fig.savefig(path, dpi=cfg["fig_dpi"])
        return path

    def _ask_figure(self) -> None:
        p = self.ask_save_as_filename("figure", parent=self._dlg_parent(), defaultextension=".pdf", filetypes=[
            ("PDF", "*.pdf"), ("SVG", "*.svg"), ("TIFF", "*.tif"), ("PNG", "*.png")])
        if p:
            self._info_var.set("saved " + self.save_figure(p))

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        outer, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(outer, minsize=400)
        pane.add(right, minsize=400)
        left = self._scrolled(outer)
        T, V, f = self.MY_TIPS, self._vars, Form(left)
        for q in self.QUANTITIES.values():                           # old projects / scripts may hold the key
            if V["quantity"].get() in self.QUANTITIES:
                V["quantity"].set(self.QUANTITIES[V["quantity"].get()].label)
        f.section("What", "The quantity, the camera and the time shown.")
        f.combo("quantity", V["quantity"], [q.label for q in self.QUANTITIES.values()], T["quantity"],
                self.draw).configure(width=34)
        f.combo("show", V["stat"], STATS, T["stat"], self.draw).configure(width=18)
        self._cam_box = f.combo("camera", V["camera"], [str(c + 1) for c in range(self.n_cams())], T["camera"],
                                self._camera_changed)
        f.combo("view", V["view"], self.VIEWS, T["view"], self.draw).configure(width=18)
        self.build_extra(f)
        f.section("Colours", "How the values are drawn over the photo.")
        f.combo("style", V["style"], fr.STYLES, T["style"], self.draw).configure(width=18)
        f.combo("colour map", V["cmap"], ("auto",) + fr.COLORMAPS, T["cmap"], self.draw)
        for key, label in (("vmin", "lowest value"), ("vmax", "highest value"), ("alpha", "opacity 0..1")):
            f.entry(label, V[key], T[key], on_enter=self.draw)
        f.combo("background", V["background"], BACKGROUNDS, T["background"], self.draw)
        for key, label in (("dim", "fade photo 0..1"), ("roi", "region"), ("width", "picture size px"),
                           ("dot_size", "dot size px")):
            f.entry(label, V[key], T[key], on_enter=self.draw)
        f.section("Arrows", "For the styles with arrows.")
        f.entry("length factor", V["arrow_scale"], T["arrow_scale"], on_enter=self.draw)
        f.entry("every n-th node", V["arrow_every"], T["arrow_every"], on_enter=self.draw)
        f.combo("arrow colour", V["arrow_color"], tuple(ARROW_COLORS), T["arrow_color"], self.draw)
        f.section("Over time", "Statistics and video over the selected rows.")
        f.entry("rows", V["rows"], T["rows"], on_enter=self.draw)
        f.entry("video fps", V["fps"], T["fps"])
        f.entry("video file", V["video_file"], T["video_file"], width=30)
        f.entry("timeline CSV", V["timeline_csv"], T["timeline_csv"], width=30, on_enter=self._reload)
        f.buttons([("Draw", self.draw, "Draw the picture again with the settings above (Enter in a field does the "
                                       "same) and send it to the 'image' output."),
                   ("Analyze", lambda: self._safe(self.run_analysis),
                    "Compute the quantity for all selected rows and all cameras: fills the table below, the 'over "
                    "time' maps and the curve under the picture."),
                   ("Save video", lambda: self._safe(self.run_video),
                    "One picture per selected row, with the present settings, as a video.")])
        f.section("Figure for a paper", "Size and resolution of 'Save figure'.")
        for key, label in (("fig_width", "printed width mm"), ("fig_dpi", "resolution dpi"), ("fig_font", "text size pt")):
            f.entry(label, V[key], T[key])
        f.check("title above the figure", V["fig_title"], T["fig_title"])
        f.buttons([("Save figure ...", lambda: self._safe(self._ask_figure),
                    "The shown row as a figure for a publication: PDF, SVG, TIFF or PNG with sharp text, axes and "
                    "colour bar.")])
        f.buttons([("Save picture ...", lambda: self._safe(self._save_png), "Save the picture as PNG or JPEG."),
                   ("Save table ...", lambda: self._safe(self._ask_table),
                    "Save the result of Analyze as CSV: median, RMS, 95 % and maximum per camera and row.")]
                  + self.extra_buttons() + [("Help", self._help, "What the quantities mean and how to use the node.")])
        f.info(self._info_var, "Result of Analyze. Sizes = absolute values. no value = share of the points that this "
                               "camera has at some time but not at the row in question.", wrap=430)
        pin_table(left, self.PINS).grid(row=f.row, column=0, columnspan=3, sticky="we", pady=4)
        left.columnconfigure(1, weight=1)
        top = tk.Frame(right)
        top.pack(fill="x")
        lb = tk.Label(top, text=self.ROW_NAME, font=("Arial", 8))
        lb.pack(side="left")
        # a slider sets its variable to the nearest value it can show: give it its range at once
        rows = max([self.n_rows(c) for c in range(self.n_cams())] + [self.row_wanted()])
        self._slider = tk.Scale(top, from_=1, to=max(rows, 1), orient="horizontal", variable=V["row"], showvalue=True,
                                font=("Arial", 7))
        self._slider.pack(side="left", fill="x", expand=True, padx=4)
        self._slider.bind("<ButtonRelease-1>", lambda _e: self.draw())
        self._slider.bind("<KeyRelease>", lambda _e: self.draw())
        add_tooltip(lb, T["row"])
        add_tooltip(self._slider, T["row"])
        self._make_view(right)
        self._view.canvas.after(100, self.draw)

    @staticmethod
    def _scrolled(outer) -> tk.Frame:
        cv = tk.Canvas(outer, highlightthickness=0, width=440, height=760)
        sb = tk.Scrollbar(outer, command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(cv)
        item = cv.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind("<Configure>", lambda e: cv.itemconfigure(item, width=e.width))
        return inner

    def _ask_table(self) -> None:
        if not self._stats:
            raise ValueError("press Analyze first")
        p = self.ask_save_as_filename("table", parent=self._dlg_parent(), defaultextension=".csv",
                                      filetypes=[("CSV", "*.csv")])
        if p:
            self.save_table(p)

    def _camera_changed(self) -> None:
        self.draw()

    def _reload(self) -> None:
        self.compute(self._last_inputs)
        self.draw()

    def row_wanted(self) -> int:
        """The row in the settings, 1 = first."""
        try:
            return max(int(float(self._vars["row"].get())), 1)
        except ValueError:
            return 1

    def row(self, c: int) -> int:
        return min(self.row_wanted() - 1, max(self.n_rows(c) - 1, 0))

    def draw(self) -> None:
        """Draw the chosen row in the inspector (Tk thread)."""
        try:
            cfg = self.cfg()
            n = self.n_rows(cfg["c"])
            if n == 0:
                raise ValueError(f"{cfg['names'][cfg['c']]}: no data")
            if self.is_inspector_open() and self._slider is not None:
                self._slider.configure(to=max(1, n))
                self._cam_box.configure(values=[str(c + 1) for c in range(self.n_cams())])
            img = self.render(cfg, self.row(cfg["c"]))
        except Exception as e:                                       # noqa: BLE001
            img = np.full((120, 900, 3), 255, np.uint8)
            fr.text(img, str(e)[:110], 12, 60, 0.5, (0, 0, 190))
            self._show_picture(img)
            self._picture = None
            return
        self._show_picture(img)
        self._push()
