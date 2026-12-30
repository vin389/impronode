# node_editor/pnp_views_ui.py
"""
Right half of the Solve PnP inspector: the same seven tabs as Camera
Calibration 2 (Image, Errors, 3D, Undistort, Sensitivity, Runs, Matches),
for poses with fixed intrinsics. PnpViews is a mixin of SolvePnPNode; it reads
self._res (see SolvePnPNode.compute) and never changes it.
"""

from __future__ import annotations

import json
import math
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

from node_editor import pnp_engine as pe
from node_editor.calib_detect_ui import DetectMixin
from node_editor.nodes.camera_calibration2_node import CAMERA_COLORS
from node_editor.nodes.camera_calibration_node import (
    ERROR_GAINS, PROJ_COLOR, SELECT_COLOR, CameraCalibrationNode, ImageView, View3D, axes_lines, frustum_lines,
    project_in_front)
from node_editor.tooltip import add_tooltip

USED, OFF = "#3ddc84", "#ff4030"
AXIS_COLORS = (("X", "#d62728"), ("Y", "#2ca02c"), ("Z", "#1f77b4"))
RUN_KEYS = ("table", "sheet", "cameras", "leave_out", "max_err")       # what 'Restore' brings back
SHOWS = {"image": ("points", "left out", "names", "projections", "axes"),
         "3d": ("points", "left out", "names", "rays", "axes"),
         "undistort": ("points", "left out", "names", "projections", "axes"),
         "matches": ("points", "left out", "names", "projections")}
SHOW_OFF = {("3d", "rays"), ("matches", "projections")}
SHOW_TIPS = {
    "points": "Show the points used for the poses (green).",
    "left out": "Show the points that are not used: in 'leave out', or dropped by 'max error' (red).",
    "names": "Show the names of the shown points.",
    "projections": "Show where the solved pose projects each surveyed point (magenta o) and the line from the picked "
                   "point to it, magnified by 'Error x' of the Image tab.",
    "axes": "Show the world axes at the world origin: X red, Y green, Z blue.",
    "rays": "Show a line from each camera to every point it sees.",
}


class PairView(DetectMixin):
    """The Matches view of Camera Calibration 2 on the points of a Solve PnP node, for looking only."""

    MATCH_EDIT = False

    def __init__(self, node):
        self._node = node
        self._det_init()
        self._grids = []
        self._cams = [{"name": n["name"]} for n in node._res["lines"]]

    def _cam_image(self, k: int):
        return self._node._photo(k)

    def _shows(self, _view: str, key: str) -> bool:
        return self._node._shows("matches", key)

    def _view_checks(self, _view: str) -> list:
        return self._node._view_checks("matches")

    _pack_view_checks = CameraCalibrationNode._pack_view_checks

    def _row_shown(self, r: dict, _view: str = "matches") -> bool:
        return self._shows("matches", "points" if r["src"] == "used" else "left out")

    def _gain(self) -> float:
        return self._node._gain_value()

    def _cam_attr(self, k: int, _name: str) -> list:
        r = self._node._res
        return [{"id": i, "name": n, "u": float(r["img"][k, i, 0]), "v": float(r["img"][k, i, 1]),
                 "src": "used" if r["use"][i] else "left out"} for i, n in enumerate(r["names"])]

    @property
    def rows(self) -> list:
        return self._cam_attr(0, "rows")

    def _cam_view_data(self, k: int) -> dict:
        r = self._node._res
        ok = np.isfinite(r["proj"][k]).all(1)
        return {"K": r["K"][k], "D": r["D"][k], "pose": (r["cams"][k]["rvec"], r["cams"][k]["tvec"]),
                "size": r["size"][k], "proj": {int(i): r["proj"][k, i] for i in np.flatnonzero(ok)}, "obj": {}}


class PnpViews:
    """The seven tabs; self._tree (the point table on the left) holds the selected point."""

    def _views_init(self) -> None:
        self._cam_var = tk.StringVar(value="")
        self._gain = tk.StringVar(value="10")
        self._vshow = {v: {k: tk.BooleanVar(value=(v, k) not in SHOW_OFF) for k in keys} for v, keys in SHOWS.items()}
        self._all_var = tk.BooleanVar(value=False)
        self._alpha_var = tk.DoubleVar(value=0.0)
        self._persp_var, self._size_var = tk.DoubleVar(value=0.3), tk.DoubleVar(value=0.15)
        self._runs: list = []
        self._loo: list = []
        self._loo_sort = ("obj", True)
        self._photos: dict = {}
        self._und: dict = {}
        self._views_clear()

    def _views_clear(self) -> None:
        self._nb = self._iv = self._und_iv = self._v3 = self._err_canvas = None
        self._loo_tree = self._runs_tree = self._pair = self._cam_box = None
        self._bars: list = []
        self._photos, self._und = {}, {}

    # ── state ─────────────────────────────────────────────────────────────
    def _shows(self, view: str, key: str) -> bool:
        var = self._vshow[view].get(key)
        return var is not None and bool(var.get())

    def _view_checks(self, view: str) -> list:
        return [[("  show:", None, "What this view draws. Each view has its own checkboxes.")]
                + [(k, self._vshow[view][k], SHOW_TIPS[k]) for k in SHOWS[view]]]

    _pack_view_checks = CameraCalibrationNode._pack_view_checks

    def _gain_value(self) -> float:
        try:
            return float(self._gain.get())
        except ValueError:
            return 1.0

    def _cam(self) -> int:
        names = [ln["name"] for ln in self._res["lines"]]
        return names.index(self._cam_var.get()) if self._cam_var.get() in names else 0

    def _selected_point(self) -> int | None:
        sel = self._tree.selection() if self._tree is not None else ()
        return int(sel[0]) if sel else None

    def _photo(self, k: int):
        """Colour photo of camera k (RGB), or None; the ones in use are kept while the inspector is open."""
        name = self._res["lines"][k]["photo"]
        if not name:
            return None
        p = self._abs(name)
        if p not in self._photos:
            data = np.fromfile(p, np.uint8) if os.path.isfile(p) else np.zeros(0, np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            while len(self._photos) >= 4:
                self._photos.pop(next(iter(self._photos)))
            self._photos[p] = None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self._photos[p]

    def _shown_points(self, view: str) -> list:
        r = self._res
        return [i for i in range(len(r["names"])) if self._shows(view, "points" if r["use"][i] else "left out")]

    # ── building ──────────────────────────────────────────────────────────
    def _build_views(self, right) -> None:
        bar = tk.Frame(right)
        bar.pack(fill="x")
        lbl = tk.Label(bar, text="camera", font=("Arial", 8))
        lbl.pack(side="left")
        self._cam_box = ttk.Combobox(bar, textvariable=self._cam_var, width=18, state="readonly")
        self._cam_box.pack(side="left", padx=3)
        self._cam_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_view())
        tip = "Camera shown in the Image, Errors and Undistort tabs, drawn thick in the 3D tab."
        add_tooltip(lbl, tip)
        add_tooltip(self._cam_box, tip)
        self._nb = nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        for title, build in (("Image", self._build_image), ("Errors", self._build_errors), ("3D", self._build_3d),
                             ("Undistort", self._build_undistort), ("Sensitivity", self._build_loo),
                             ("Runs", self._build_runs), ("Matches", None)):
            tab = tk.Frame(nb)
            nb.add(tab, text=title)
            if build is None:
                self._pair_tab = tab
            else:
                build(tab)
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._refresh_view())

    def _tab(self) -> str:
        return self._nb.tab(self._nb.select(), "text") if self._nb is not None and self._nb.select() else ""

    def _result_changed(self) -> None:
        """A new solve: lists that belong to the old one are emptied."""
        if self._cam_box is None:
            return
        names = [ln["name"] for ln in self._res["lines"]] if self._res else []
        self._cam_box["values"] = names
        if self._cam_var.get() not in names:
            self._cam_var.set(names[0] if names else "")
        self._pair = None
        for w in self._pair_tab.winfo_children():
            w.destroy()
        self._refresh_loo()
        self._refresh_runs()
        self._refresh_view()

    def _refresh_view(self) -> None:
        tab = self._tab()
        if tab == "Image":
            self._iv.set_image(self._photo(self._cam()) if self._res else None)
            self._iv.render(self._res["size"][self._cam()] if self._res else None)
        elif tab == "Errors":
            self._draw_errors()
        elif tab == "3D":
            self._update_3d()
        elif tab == "Undistort":
            self._update_undistort()
        elif tab == "Matches":
            if self._pair is None and self._res is not None:
                self._pair = PairView(self)
                self._pair._build_matches_view(self._pair_tab)
            elif self._pair is not None:
                self._pair._match_draw()

    def _point_selected(self) -> None:
        i = self._selected_point()
        if i is None or self._res is None:
            return
        if self._tab() == "Image":
            p = self._res["img"][self._cam(), i]
            p = p if np.isfinite(p).all() else self._res["proj"][self._cam(), i]
            if np.isfinite(p).all():
                self._iv.ensure_visible(*p)
        self._refresh_view()

    def _select(self, i: int) -> None:
        if self._tree is not None and self._tree.exists(str(i)):
            self._tree.selection_set(str(i))
            self._tree.see(str(i))

    # ── Image ─────────────────────────────────────────────────────────────
    def _build_image(self, tab) -> None:
        bar = tk.Frame(tab)
        bar.pack(fill="x")
        b = tk.Button(bar, text="Fit", font=("Arial", 8), command=lambda: self._iv.fit())
        b.pack(side="left")
        add_tooltip(b, "Show the whole photo.")
        row = self._pack_view_checks(tab, bar, "image", self._refresh_view)
        lbl = tk.Label(row, text="  Error x", font=("Arial", 8))
        lbl.pack(side="left")
        g = ttk.Combobox(row, textvariable=self._gain, values=ERROR_GAINS, width=4)
        g.pack(side="left")
        for ev in ("<<ComboboxSelected>>", "<Return>"):
            g.bind(ev, lambda _e: self._refresh_view())
        tip = "The error lines are drawn this many times longer, in all tabs."
        add_tooltip(lbl, tip)
        add_tooltip(g, tip)
        pos = tk.StringVar()
        self._iv = ImageView(tab, self._image_click, lambda *_a: None,
                             lambda u, v: pos.set(f"u {u:9.2f}   v {v:9.2f}"))
        self._iv.canvas.pack(fill="both", expand=True)
        self._iv.draw_overlay = self._overlay
        self._iv.empty_text = "No photo: add it as the 4th field of the camera's line."
        add_tooltip(self._iv.canvas, "wheel = zoom, left-drag = pan, click a point = select it in the table. + picked "
                                     "point, o surveyed point projected with the solved pose. The points themselves "
                                     "are changed in the table file.")
        tk.Label(tab, textvariable=pos, font=("Consolas", 8), fg="#555555", anchor="w").pack(fill="x")

    def _image_click(self, u: float, v: float, _hit) -> None:
        if self._res is None:
            return
        d = np.linalg.norm(self._res["img"][self._cam()] - [u, v], axis=1) * self._iv.view[2]
        d[[i for i in range(len(d)) if i not in self._shown_points("image")]] = np.nan
        if np.isfinite(d).any() and np.nanmin(d) < 14:
            self._select(int(np.nanargmin(d)))

    def _draw_points(self, iv, view: str, K, D, warp) -> None:
        """Picked and projected points and the world axes; warp: pixels of the photo -> pixels of the view."""
        r, k, c, sel = self._res, self._cam(), iv.canvas, self._selected_point()
        g = self._gain_value()
        for i in self._shown_points(view):
            a, b = r["img"][k, i], r["proj"][k, i]
            if not np.isfinite(a).all():
                continue
            col = USED if r["use"][i] else OFF
            a = warp(a)
            x, y = iv.to_screen(*a)
            if self._shows(view, "projections") and np.isfinite(b).all():
                b = warp(b)
                p, q = iv.to_screen(*(a + g * (b - a)))
                c.create_line(x, y, p, q, fill=PROJ_COLOR, width=2, tags="ov")
                p, q = iv.to_screen(*b)
                c.create_oval(p - 4, q - 4, p + 4, q + 4, outline=PROJ_COLOR, tags="ov")
            c.create_line(x - 6, y, x + 7, y, fill=col, tags="ov")
            c.create_line(x, y - 6, x, y + 7, fill=col, tags="ov")
            if i == sel:
                c.create_oval(x - 10, y - 10, x + 10, y + 10, outline=SELECT_COLOR, width=2, tags="ov")
            if self._shows(view, "names"):
                c.create_text(x + 8, y - 8, text=r["names"][i], fill=col, anchor="w", font=("Arial", 9, "bold"),
                              tags="ov")
        if self._shows(view, "axes"):
            pose = r["cams"][k]
            for j, (name, col) in enumerate(AXIS_COLORS):
                seg = np.zeros((20, 3))
                seg[:, j] = np.linspace(0, 0.15 * self._extent(), 20)
                px = project_in_front(seg, pose["rvec"], pose["tvec"], K, D)
                if px is None:
                    continue
                xy = [iv.to_screen(*p) for p in px]
                c.create_line(*[q for p in xy for q in p], fill=col, width=3, tags="ov")
                c.create_text(*xy[-1], text=name, fill=col, anchor="sw", font=("Arial", 9, "bold"), tags="ov")

    def _overlay(self, iv) -> None:
        if self._res is not None and iv.view is not None:
            k = self._cam()
            self._draw_points(iv, "image", self._res["K"][k], self._res["D"][k], lambda p: np.asarray(p, float))

    def _extent(self) -> float:
        o = self._res["obj"]
        o = o[np.isfinite(o).all(1)]
        return float(np.ptp(o, axis=0).max()) or 1.0

    # ── Errors ────────────────────────────────────────────────────────────
    def _build_errors(self, tab) -> None:
        tk.Label(tab, font=("Arial", 8), fg="#4a5568", anchor="w", justify="left", wraplength=640, text=(
            "Top: error of every point, in table order; red = not used; dashed line = RMS of the used points. Click a "
            "bar to select the point. Bottom: every error vector (projected minus picked, px) around (0, 0); circles "
            "= 1 x and 3 x the RMS. Vectors to one side, or growing towards one end of the wall, mean a wrong "
            "coordinate or intrinsics rather than careless picking.")).pack(fill="x")
        ch = tk.Checkbutton(tab, text="all cameras", variable=self._all_var, font=("Arial", 8),
                            command=self._draw_errors)
        ch.pack(anchor="w")
        add_tooltip(ch, "One bar per point and camera, coloured by camera, instead of the selected camera only.")
        self._err_canvas = c = tk.Canvas(tab, bg="#ffffff", highlightthickness=0)
        c.pack(fill="both", expand=True)
        text = tk.StringVar()
        tk.Label(tab, textvariable=text, font=("Consolas", 8), fg="#555555", anchor="w").pack(fill="x")

        def bar(e):
            return next((b for b in self._bars if b[0] <= e.x < b[1] and e.y < 0.6 * c.winfo_height()), None)

        def motion(e):
            b = bar(e)
            text.set("" if b is None else f"{b[2]}: {b[3]:.2f} px  (click to select)")

        def click(e):
            b = bar(e)
            if b is not None:
                self._select(b[4])
        c.bind("<Configure>", lambda _e: self._draw_errors())
        c.bind("<Motion>", motion)
        c.bind("<ButtonRelease-1>", click)
        add_tooltip(c, "Errors of the selected camera, or of all cameras.")

    def _draw_errors(self) -> None:
        c, r = self._err_canvas, self._res
        if c is None:
            return
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        self._bars = []
        if w < 60 or h < 60:
            return
        if r is None:
            c.create_text(w / 2, h / 2, text="No result yet.", fill="#888888")
            return
        many = bool(self._all_var.get())
        ks = range(len(r["lines"])) if many else [self._cam()]
        items = [(i, k) for i in range(len(r["names"])) for k in ks if np.isfinite(r["err"][k, i])]
        if not items:
            return

        def colour(i, k):
            return OFF if not r["use"][i] else CAMERA_COLORS[(k + 1) % len(CAMERA_COLORS)] if many else "#2a9d5c"
        used = [r["err"][k, i] for i, k in items if r["use"][i]]
        rms = float(np.sqrt(np.mean(np.square(used)))) if used else math.nan
        top, bot, left, right = 18, int(h * 0.5), 46, w - 10
        vmax = 1.1 * max(r["err"][k, i] for i, k in items) or 1.0
        bw = (right - left) / len(items)
        c.create_line(left, top, left, bot, right, bot, fill="#888888")
        for f in (0.0, 0.5, 1.0):
            c.create_text(left - 4, bot - f * (bot - top), text=f"{f * vmax:.3g}", anchor="e", font=("Arial", 7))
        c.create_text(left, 7, text="error (px)", anchor="w", font=("Arial", 7))
        sel, last = self._selected_point(), None
        for j, (i, k) in enumerate(items):
            x, e = left + j * bw, float(r["err"][k, i])
            c.create_rectangle(x + 0.1 * bw, bot - e / vmax * (bot - top), x + 0.9 * bw, bot, fill=colour(i, k),
                               outline="#000000" if i == sel else "", width=2 if i == sel else 0)
            self._bars.append((x, x + bw, f"{r['names'][i]} {r['lines'][k]['name']}", e, i))
            if i != last and bw * (len(ks) if many else 1) >= 13:
                c.create_text(x + bw / 2, bot + 4, text=r["names"][i], anchor="n", font=("Arial", 7))
            last = i
        if many:
            x = left + 70
            for k in ks:
                t = c.create_text(x, 7, text=r["lines"][k]["name"], anchor="w", fill=colour(int(np.argmax(r["use"])), k),
                                  font=("Arial", 8, "bold"))
                x = c.bbox(t)[2] + 12
        if not math.isfinite(rms):
            return
        y = bot - rms / vmax * (bot - top)
        c.create_line(left, y, right, y, fill="#d00000", dash=(4, 3))
        c.create_text(right, y - 2, text=f"RMS {rms:.2f}", anchor="se", font=("Arial", 7), fill="#d00000")
        cx, cy, size = w / 2, bot + 20 + (h - bot - 20) / 2, min(w - 20, h - bot - 40) / 2
        if size < 20:
            return
        d = {(i, k): r["cams"][k]["err"][i] for i, k in items}
        lim = max(1.1 * max(float(np.abs(v).max()) for v in d.values()), 3 * rms, 1e-6)
        s = size / lim
        c.create_line(cx - size, cy, cx + size, cy, fill="#cccccc")
        c.create_line(cx, cy - size, cx, cy + size, fill="#cccccc")
        for f, dash in ((1, None), (3, (3, 3))):
            c.create_oval(cx - f * rms * s, cy - f * rms * s, cx + f * rms * s, cy + f * rms * s, outline="#d00000",
                          dash=dash)
        for (i, k), (dx, dy) in d.items():
            q = 5 if i == sel else 3
            c.create_oval(cx + dx * s - q, cy + dy * s - q, cx + dx * s + q, cy + dy * s + q, fill=colour(i, k),
                          outline="#000000" if i == sel else "")
        c.create_text(cx + size, cy + 2, text=f"{lim:.3g} px", anchor="ne", font=("Arial", 7), fill="#555555")

    # ── 3D ────────────────────────────────────────────────────────────────
    def _build_3d(self, tab) -> None:
        bar = tk.Frame(tab)
        bar.pack(fill="x")
        for text, var, lo, cmd, tip in (
                ("perspective", self._persp_var, 0.0, lambda _v: self._v3 and self._v3.draw(),
                 "0 = parallel projection, 1 = strong perspective."),
                ("  camera size", self._size_var, 0.05, lambda _v: self._update_3d(),
                 "Size of the drawn cameras, relative to the scene.")):
            lbl = tk.Label(bar, text=text, font=("Arial", 8))
            lbl.pack(side="left")
            sc = tk.Scale(bar, from_=lo, to=1.0, resolution=0.05, orient=tk.HORIZONTAL, length=90, variable=var,
                          showvalue=False, command=cmd)
            sc.pack(side="left")
            add_tooltip(lbl, tip)
            add_tooltip(sc, tip)
        b = tk.Button(bar, text="Reset view", font=("Arial", 8), command=lambda: self._v3.reset())
        b.pack(side="left", padx=8)
        add_tooltip(b, "Back to the first direction and zoom, fitted to the scene.")
        row = tk.Frame(tab)
        row.pack(fill="x")
        self._pack_view_checks(tab, row, "3d", self._update_3d)
        self._v3 = View3D(tab, self._persp_var)
        self._v3.canvas.pack(fill="both", expand=True)
        add_tooltip(self._v3.canvas, "All cameras and surveyed points in the world frame. left-drag = rotate, "
                                     "right-drag = pan, wheel = zoom. The tip of a pyramid is the camera, its "
                                     "rectangle the image (small triangle = top of the image).")

    def _update_3d(self) -> None:
        if self._v3 is None:
            return
        r, scene = self._res, []
        self._v3.empty_text = "No result yet."
        if r is not None:
            sel = self._selected_point()
            ids = [i for i in self._shown_points("3d") if np.isfinite(r["obj"][i]).all()]
            for flag, col in ((True, "#2a9d5c"), (False, OFF)):
                p = [r["obj"][i] for i in ids if bool(r["use"][i]) == flag]
                if p:
                    scene.append(("dot", np.array(p), col, 3))
            if sel in ids:
                scene.append(("dot", r["obj"][sel][None], "#e0a000", 6))
            if self._shows("3d", "names"):
                scene += [("text", r["obj"][i], r["names"][i], "#555555") for i in ids]
            both = np.vstack([r["obj"][np.isfinite(r["obj"]).all(1)]] + [c["centre"][None] for c in r["cams"]])
            ext = float(np.ptp(both, axis=0).max()) or 1.0
            if self._shows("3d", "axes"):
                scene += axes_lines(np.zeros(3), 0.12 * ext)
            for k, (ln, c) in enumerate(zip(r["lines"], r["cams"])):
                col = CAMERA_COLORS[k % len(CAMERA_COLORS)]
                if self._shows("3d", "rays"):
                    scene += [("line", np.array([c["centre"], r["obj"][i]]), col, 1) for i in ids if c["seen"][i]]
                scene += frustum_lines(cv2.Rodrigues(c["rvec"])[0], c["tvec"], r["K"][k], r["size"][k],
                                       float(self._size_var.get()) * ext, col, 3 if k == self._cam() else 1)
                scene.append(("text", c["centre"], ln["name"], col))
        self._v3.set_scene(scene)

    # ── Undistort ─────────────────────────────────────────────────────────
    def _build_undistort(self, tab) -> None:
        bar = tk.Frame(tab)
        bar.pack(fill="x")
        lbl = tk.Label(bar, text="alpha", font=("Arial", 8))
        lbl.pack(side="left")
        sc = tk.Scale(bar, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL, length=110,
                      variable=self._alpha_var)
        sc.pack(side="left")
        sc.bind("<ButtonRelease-1>", lambda _e: self._update_undistort())
        tip = "0 = zoom in until no black border is left, 1 = keep every pixel of the photo. Applied on release."
        add_tooltip(lbl, tip)
        add_tooltip(sc, tip)
        self._pack_view_checks(tab, bar, "undistort", self._refresh_view)
        info = tk.Label(tab, font=("Arial", 8), fg="#4a5568", anchor="w", justify="left", wraplength=640, text=(
            "The photo without lens distortion, with the intrinsics from cam_params. Straight edges of the specimen "
            "must be straight here; if not, the intrinsics are wrong, and no pose can repair that."))
        info.pack(fill="x")
        self._und_iv = ImageView(tab, lambda *_a: None, lambda *_a: None, lambda *_a: None)
        self._und_iv.canvas.pack(fill="both", expand=True)
        self._und_iv.draw_overlay = self._und_overlay
        self._und_iv.empty_text = "No photo: add it as the 4th field of the camera's line."
        add_tooltip(self._und_iv.canvas, "wheel = zoom, left-drag = pan.")

    def _update_undistort(self) -> None:
        if self._und_iv is None:
            return
        img = self._photo(self._cam()) if self._res else None
        if img is None:
            self._und = {}
            self._und_iv.set_image(None)
            self._und_iv.render()
            return
        k = self._cam()
        K, D = self._res["K"][k], self._res["D"][k]
        size = (img.shape[1], img.shape[0])
        key = (id(img), K.tobytes(), D.tobytes(), round(float(self._alpha_var.get()), 3))
        if self._und.get("key") != key:
            new, _roi = cv2.getOptimalNewCameraMatrix(K, D, size, key[3], size)
            self._und = {"key": key, "K": new, "img": cv2.undistort(img, K, D, None, new)}
            self._und_iv.set_image(self._und["img"])
        self._und_iv.render()

    def _und_overlay(self, iv) -> None:
        if self._res is None or not self._und or iv.view is None:
            return
        k, new = self._cam(), self._und["K"]
        K, D = self._res["K"][k], self._res["D"][k]

        def warp(p):
            return cv2.undistortPointsIter(np.asarray(p, float).reshape(1, 1, 2), K, D, None, new,
                                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)).ravel()
        self._draw_points(iv, "undistort", new, np.zeros(5), warp)

    # ── lists: Sensitivity and Runs ───────────────────────────────────────
    @staticmethod
    def _list(tab, tip: str) -> ttk.Treeview:
        f = tk.Frame(tab)
        f.pack(fill="both", expand=True)
        tree = ttk.Treeview(f, show="headings", selectmode="browse")
        vsb = ttk.Scrollbar(f, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(f, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)
        add_tooltip(tree, tip)
        return tree

    def _build_loo(self, tab) -> None:
        tk.Label(tab, font=("Arial", 8), fg="#4a5568", anchor="w", justify="left", wraplength=640, text=(
            "Leave one out: every camera is solved again without ONE used point at a time, the other settings "
            "unchanged ('max error' does not drop further points). A point that changes the result much is either "
            "wrong or the only one in its part of the picture. The three strongest are shaded. Click a title to "
            "sort, double-click a row to select the point.")).pack(fill="x")
        b = tk.Button(tab, text="Run", font=("Arial", 8, "bold"), width=8, command=self._run_loo)
        b.pack(anchor="w", pady=2)
        add_tooltip(b, "Solve without each used point in turn. Takes a second or less for some tens of points.")
        self._loo_tree = self._list(tab, (
            "points: RMS move of the other points, triangulated from the new poses (world unit); the best measure of "
            "what the point does to the results. own px: error of the left-out point itself, largest camera; a "
            "large value means it disagrees with the others. d <camera>: move of that camera (world unit). turn: "
            "largest rotation of a camera (degree)."))
        self._loo_tree.tag_configure("strong", background="#ffe3e3")
        self._loo_tree.bind("<Double-Button-1>", lambda e: self._loo_tree.identify_row(e.y)
                            and self._select(int(self._loo_tree.identify_row(e.y))))

    def _run_loo(self) -> None:
        r = self._res
        if r is None:
            return
        self._loo = pe.leave_one_out(list(zip(r["K"], r["D"])), r["obj"], list(r["img"]), r["use"], r["cams"])
        self._refresh_loo()

    def _refresh_loo(self) -> None:
        t = self._loo_tree
        if t is None:
            return
        t.delete(*t.get_children())
        names = [ln["name"] for ln in self._res["lines"]] if self._res else []
        cols = [("point", "left out", 70), ("obj", "points", 64), ("own", "own px", 60)]
        cols += [(f"c{k}", f"d {n}", 116) for k, n in enumerate(names)] + [("turn", "turn", 60), ("note", "note", 160)]
        t["displaycolumns"] = "#all"
        t.configure(columns=[c[0] for c in cols])
        for c, title, w in cols:
            t.heading(c, text=title, command=lambda c=c: self._sort_loo(c))
            t.column(c, width=w, stretch=c == "note", anchor="w" if c in ("point", "note") else "e")
        rows = []
        for q in self._loo:
            v = {"point": self._res["names"][q["i"]], "note": q["error"]}
            if not q["error"]:
                v.update(obj=q["obj"], own=float(np.nanmax(q["own"])), turn=float(q["turn"].max()),
                         **{f"c{k}": float(s) for k, s in enumerate(q["shift"])})
            rows.append((q["i"], v))
        strong = sorted((v.get("obj", 0.0) for _i, v in rows), reverse=True)[:3]
        col, desc = self._loo_sort
        if col in ("point", "note"):
            rows.sort(key=lambda x: x[0], reverse=desc)
        else:
            rows.sort(key=lambda x: x[1].get(col, -1.0), reverse=desc)
        for i, v in rows:
            t.insert("", "end", iid=str(i), tags=("strong",) if v.get("obj", -1.0) in strong else (), values=[
                v.get(c, "") if not isinstance(v.get(c), float) else f"{v[c]:.{3 if c == 'turn' else 2}f}"
                for c, _t, _w in cols])

    def _sort_loo(self, col: str) -> None:
        self._loo_sort = (col, not self._loo_sort[1] if self._loo_sort[0] == col else col != "point")
        self._refresh_loo()

    def _build_runs(self, tab) -> None:
        tk.Label(tab, font=("Arial", 8), fg="#4a5568", anchor="w", justify="left", wraplength=640, text=(
            "Every solve with a new result is listed here (the last 30, saved with the project), to compare "
            "settings. 'Restore' brings back the settings of a run (table, cameras, leave out, max error) and "
            "solves again. An RMS from fewer points is not better by itself.")).pack(fill="x")
        bar = tk.Frame(tab)
        bar.pack(fill="x", pady=2)
        for text, cmd, tip in (("Restore", self._run_restore, "Use the settings of the selected run and solve."),
                               ("Delete", self._run_delete, "Remove the selected run from the list."),
                               ("Clear all", self._runs_clear, "Remove all runs from the list.")):
            b = tk.Button(bar, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)
        self._runs_tree = self._list(tab, "Per camera: RMS (px) and position X Y Z (world unit). Double-click = "
                                          "Restore.")
        self._runs_tree.bind("<Double-Button-1>", lambda _e: self._run_restore())

    def _add_run(self) -> None:
        """Keep the present result in the list, unless it is the last one again."""
        r = self._res
        sets = {k: self._vars[k].get() for k in RUN_KEYS}
        if sets["table"].strip():
            sets["table"] = self._rel(self._abs(sets["table"]))
        run = {"set": sets, "used": int(r["use"].sum()),
               "dropped": [r["names"][i] for i in r["dropped"]],
               "cams": [{"name": ln["name"], "rms": round(float(c["rms"]), 4), "n": int(c["used"].sum()),
                         "at": [round(float(v), 3) for v in c["centre"]]} for ln, c in zip(r["lines"], r["cams"])]}
        if self._runs and all(self._runs[-1].get(k) == run[k] for k in run):
            return
        run["n"] = self._runs[-1]["n"] + 1 if self._runs else 1
        run["time"] = time.strftime("%m-%d %H:%M")
        self._runs.append(run)
        del self._runs[:-30]

    def _runs_load(self, text: str) -> None:
        try:
            runs = json.loads(text or "[]")
            self._runs = [r for r in runs if {"n", "set", "used", "dropped", "cams"} <= set(r)]
        except (ValueError, TypeError):
            self._runs = []

    def _refresh_runs(self) -> None:
        t = self._runs_tree
        if t is None:
            return
        t.delete(*t.get_children())
        names = list(dict.fromkeys(c["name"] for r in self._runs for c in r["cams"]))
        cols = [("n", "#", 30), ("time", "time", 96), ("used", "points", 54), ("out", "left out", 130),
                ("max", "max error", 74), ("drop", "dropped", 80)] + [(f"c{k}", n, 190) for k, n in enumerate(names)]
        t["displaycolumns"] = "#all"
        t.configure(columns=[c[0] for c in cols])
        for c, title, w in cols:
            t.heading(c, text=title)
            t.column(c, width=w, stretch=False, anchor="w")
        for j, r in enumerate(self._runs):
            by = {c["name"]: f"{c['rms']:.2f} px  ({c['at'][0]:.0f}, {c['at'][1]:.0f}, {c['at'][2]:.0f})"
                  for c in r["cams"]}
            t.insert("", "end", iid=str(j), values=[r["n"], r.get("time", ""), r["used"], r["set"].get("leave_out", ""),
                                                    r["set"].get("max_err", ""), " ".join(r["dropped"]),
                                                    *(by.get(n, "") for n in names)])
        if self._runs:
            t.see(str(len(self._runs) - 1))

    def _run_restore(self) -> None:
        sel = self._runs_tree.selection()
        if not sel:
            return
        s = self._runs[int(sel[0])]["set"]
        for k in RUN_KEYS:
            if k in s:
                self._vars[k].set(s[k])
        for k, w in self._texts.items():
            w.delete("1.0", "end")
            w.insert("1.0", self._vars[k].get())
        self._recompute()

    def _run_delete(self) -> None:
        sel = self._runs_tree.selection()
        if sel:
            del self._runs[int(sel[0])]
            self._refresh_runs()

    def _runs_clear(self) -> None:
        if self._runs and messagebox.askyesno("Runs", f"Remove all {len(self._runs)} runs from the list?",
                                              parent=self._runs_tree.winfo_toplevel()):
            self._runs = []
            self._refresh_runs()
