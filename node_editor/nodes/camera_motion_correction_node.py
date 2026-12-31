# node_editor/nodes/camera_motion_correction_node.py
"""
Camera Motion Correction node: measures the small motion of every camera
during a long test from FIXED reference points (picked by the user, or found
automatically in regions the user draws), and corrects the tracked points of
a track set so that one calibration serves every photo. See HELP_TEXT and
node_editor/mesh_tracking_engine.py.
"""

from __future__ import annotations

import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from node_editor import cam_params as cp
from node_editor import mesh_tracking_engine as mt
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory, get_project_file_path
from node_editor.node_help import show_node_help
from node_editor.tooltip import add_tooltip
from node_editor.tracking_ui import Form, ZoomView, pin_table

HELP_TEXT = """\
Camera Motion Correction
========================
During a long test a camera can turn very slightly (mount creep, heat) and a
lens can change its focal length slightly (focus breathing). A turn of
0.01 deg moves the image ~0.5 px - as much as the measurement resolution.
This node measures that motion from FIXED points (things that do not move
in the test, e.g. the bolt holes of the reaction structure) and corrects the
tracked points.

INPUT PINS
  tracks      track set from Surface Mesh Tracker (per camera tracked photos
              and points)
  cam_params  (C, 17 + n) calibration, one row per camera (intrinsics and
              distortion are used: the model works on undistorted points)
OUTPUT PINS
  tracks_out  the track set with every point corrected to where the camera
              of the reference photo would have seen it (so the constant
              calibration fits every photo); 'corrected' = True
  motion      list per camera, (S, 5): rx ry rz (rad), scale - 1, fit RMS px

FIXED POINTS (per camera, on its reference photo)
  Modes (left click in the image):
    pick point      a point; it snaps to the centre of a dark round hole
                    within 40 px, else stays where clicked
    include region  polygon corners; right click or double click closes it.
                    'Auto points' then finds holes and textured patches inside
    exclude region  a polygon whose inside is never used (cables, people,
                    parts that move with the load)
    toggle use      click a point: use / do not use it
    delete point    click a point: remove it
  Wheel = zoom, middle drag or Shift + drag = pan, 'f' = fit.
  Choose things that really do not move: NOT the base beam, the platen, the
  floor in front or instruments on them (they move with the load).

TRACK / FIT
  'Track fixed points' tracks the fixed points of every camera through the
  same photos as the track set (background job, saved to the fixed-point
  file). The model is then fitted for every photo (robust: points whose
  residual is above max(min residual, 3 x MAD) are left out of that photo):
    none   no correction
    dR     rotation of the camera about its centre (3 parameters)
    dR+s   rotation + focal scale (4 parameters)  <- default
  Translation is not solved: with fixed points at one depth it cannot be
  told from a rotation. A small translation is absorbed at the fixed
  points' depth and leaves ~ f t (1/Z_surface - 1/Z_fixed) on the surface.
  Flags after the fit: 'moves with load' (residual follows the measured
  motion), 'inconsistent' (residual far above the others), 'lost' (rarely
  tracked). 'Drop flagged' stops using them.

PLOT
  Fit RMS per photo (chosen model and 'none' = raw motion of the fixed
  points), rotation (millidegrees) and scale (ppm) per photo.
"""

DEFAULTS = {"points": "{}", "regions": "{}", "model": "dR+s", "template": "81", "search": "14",
            "first_search": "96", "levels": "2", "first_levels": "4", "min_cc": "0.7", "min_thr": "0.4",
            "fixed_file": ""}

TIPS = {
    "model": "Camera-motion model fitted to the fixed points per photo. dR+s (default): rotation + focal scale, "
             "4 parameters, recommended (the 0924 pilot needed the scale for all 3 cameras). dR: rotation only. "
             "none: no correction (outputs the tracks unchanged).",
    "template": "Template size (pixels) for tracking the fixed points; odd. Larger than for the mesh: a hole of "
                "40-50 px with some concrete around it: 61-101. Suggested 81.",
    "search": "Largest motion (+- px) of a fixed point between two consecutive photos. Fixed points move "
              "very little: 8-14.",
    "first_search": "Search range (+- px) for the first tracked photo, from the reference photo. 30-96.",
    "levels": "Pyramid levels for consecutive photos. 1-2.",
    "first_levels": "Pyramid levels for the first photo. 3-4.",
    "min_cc": "Match quality (ZNCC) needed for a fixed point; below it the point is not used in that photo. "
              "0.6-0.8; higher = only clean matches.",
    "min_thr": "Smallest residual (px) at which a fixed point is left out of a photo's fit (the limit is "
               "max(this, 3 x MAD of the residuals)). 0.3-0.6. Lower = stricter.",
    "fixed_file": "File (.npz) the tracked fixed points are saved to and loaded from. Empty = "
                  "<project>__<node>__fixed.npz next to the project.",
}

PINS = [("in", "tracks", "Track set from Surface Mesh Tracker: per camera the tracked photos and mesh points."),
        ("in", "cam_params", "Calibration (C, 17 + n), one row per camera in the order of the track set. "
                             "Intrinsics and distortion are used (the model works on undistorted points)."),
        ("out", "tracks_out", "The track set with every point corrected to the camera as it was in the reference "
                              "photo. Connect to Time Resample."),
        ("out", "motion", "List per camera of (S, 5): rotation rx ry rz (rad), focal scale - 1, fit RMS (px) "
                          "per photo. None for a camera without fixed points.")]

MODES = ("pick point", "include region", "exclude region", "toggle use", "delete point")
MODE_TIPS = {
    "pick point": "Left click: add a fixed point; it snaps to a dark round hole within 40 px.",
    "include region": "Left click: polygon corners; right click / double click closes. 'Auto points' finds "
                      "holes and textured patches inside the include regions.",
    "exclude region": "Left click: polygon corners; right click / double click closes. Points inside are never "
                      "used (also by 'Auto points').",
    "toggle use": "Left click on a point: use it / do not use it.",
    "delete point": "Left click on a point: remove it.",
}


class CameraMotionCorrectionNode(BaseNode):
    """Corrects tracked points for small camera rotation / focal change measured on fixed points."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "camera_motion_correction"
    DISPLAY_NAME = "Camera Motion Correction"
    SEARCH_KEYWORDS = ("camera motion", "camera drift", "fixed points", "reference points", "stabilize",
                       "rotation", "focal", "homography", "correction")
    CATEGORY = "process"
    NODE_WIDTH = 250
    NODE_HEIGHT = 130
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {k: tk.StringVar(value=v) for k, v in DEFAULTS.items()}
        self._face_var = tk.StringVar(value="no fixed points yet")
        self._info_var = tk.StringVar(value="")
        self._last_inputs: dict = {}
        self._fixed: dict | None = None          # {c: {"xy0": (M,2), "pts": (S,M,2), "frames": (S,)}}
        self._fits: dict = {}                     # c -> fit dict (cache)
        self._fit_keys: dict = {}
        self._mode = tk.StringVar(value=MODES[0])
        self._prev_cam = tk.IntVar(value=1)
        self._poly: list = []
        self._view: ZoomView | None = None
        self._img = None
        self._img_cam = None
        self._fig = self._figcanvas = None

    # ── pins ──────────────────────────────────────────────────────────────
    def get_pin_schema(self) -> PinSchema:
        return PinSchema(inputs=[PinDef("tracks", PinType.ANY, "tracks"),
                                 PinDef("cam_params", PinType.ARRAY, "cam_params")],
                         outputs=[PinDef("tracks_out", PinType.ANY, "tracks_out"),
                                  PinDef("motion", PinType.ANY, "motion")])

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#fbf3ea", outline="#9a6f4f",
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill="#7b4f2f", tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg="#fbf3ea", fg="#5f3f2f",
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

    # ── state ─────────────────────────────────────────────────────────────
    def points(self) -> dict:
        try:
            d = json.loads(self._vars["points"].get() or "{}")
        except json.JSONDecodeError:
            d = {}
        return {int(k): v for k, v in d.items()}

    def set_points(self, d: dict) -> None:
        self._vars["points"].set(json.dumps({str(k): v for k, v in d.items()}))

    def regions(self) -> dict:
        try:
            d = json.loads(self._vars["regions"].get() or "{}")
        except json.JSONDecodeError:
            d = {}
        return {int(k): v for k, v in d.items()}

    def set_regions(self, d: dict) -> None:
        self._vars["regions"].set(json.dumps({str(k): v for k, v in d.items()}))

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

    def fixed_path(self) -> str:
        f = self._vars["fixed_file"].get().strip()
        if f:
            return self._abs(f)
        proj = get_project_file_path()
        stem = Path(proj).stem if proj is not None else "project"
        base = get_project_directory() or Path.cwd()
        name = (getattr(self, "node_name", "") or self.node_id).strip().replace(" ", "_")
        return os.path.join(str(base), f"{stem}__{name}__fixed.npz")

    def _load_fixed(self) -> None:
        p = self.fixed_path()
        if self._fixed is None and os.path.isfile(p):
            z = np.load(p)
            self._fixed = {}
            for k in z.files:
                if k.endswith("_xy0"):
                    c = int(k[1:-4])
                    self._fixed[c] = {"xy0": z[f"c{c}_xy0"], "pts": z[f"c{c}_pts"], "frames": z[f"c{c}_frames"]}

    def _save_fixed(self) -> None:
        arr = {}
        for c, d in (self._fixed or {}).items():
            for k, v in d.items():
                arr[f"c{c}_{k}"] = np.asarray(v)
        p = self.fixed_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".part"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arr)
        os.replace(tmp, p)

    # ── compute ───────────────────────────────────────────────────────────
    def _cams(self, inputs):
        rows = cp.split(inputs.get("cam_params"))
        out = []
        for r in rows:
            c = None if r is None else cp.unpack(r)
            out.append(None if c is None else (np.asarray(c["K"], float), np.asarray(c["D"], float)))
        return out

    def _fit(self, c: int, ts: dict, cams, model: str):
        """Fit the model of camera c (cached). Returns fit dict or None (no usable fixed points)."""
        self._load_fixed()
        pts_l = self.points().get(c, [])
        fx = (self._fixed or {}).get(c)
        cam = ts["cams"][c]
        if fx is None or cam is None or c >= len(cams) or cams[c] is None or not pts_l:
            return None
        xy = np.array([[p["x"], p["y"]] for p in pts_l], float)
        if fx["xy0"].shape != xy.shape or not np.allclose(fx["xy0"], xy, atol=1e-6) or \
                len(fx["frames"]) != len(cam["frames"]) or not np.array_equal(fx["frames"], cam["frames"]):
            return "stale"
        use = np.array([bool(p.get("use", True)) for p in pts_l])
        key = (model, tuple(use.tolist()), self._vars["min_thr"].get(), id(cam["pts"]))
        if self._fit_keys.get(c) == key and c in self._fits:
            return self._fits[c]
        K, D = cams[c]
        sel = np.where(use)[0]
        if len(sel) < 4 and model != "none":
            return None
        thr = float(self._vars["min_thr"].get() or 0.4)
        fit = mt.fit_motion(K, D, xy[sel], fx["pts"][:, sel], model, thr)
        raw = mt.fit_motion(K, D, xy[sel], fx["pts"][:, sel], "none", thr)
        resid = np.full((len(cam["frames"]), len(xy)), np.nan)
        resid[:, sel] = fit["resid"]
        # residual of unused points too (for their flags): with the same parameters
        n0 = mt.undistort(K, D, xy)
        nk = mt.undistort(K, D, fx["pts"])
        f = K[0, 0]
        for k in range(len(nk)):
            ok = np.all(np.isfinite(nk[k]), 1)
            if ok.any():
                resid[k, ok] = np.linalg.norm(mt.apply_model(fit["params"][k], n0[ok]) - nk[k, ok], axis=1) * f
        valid = np.all(np.isfinite(ts["p0"][c]), 1)
        disp = cam["pts"][:, valid, 0] - ts["p0"][c][valid, 0]
        sig = np.nanmedian(disp, axis=1) if disp.size else None
        flags = mt.flag_fixed_points(resid, np.isfinite(resid), sig)
        fit.update(resid_all=resid, flags=flags, raw_rms=raw["rms"], K=K, D=D)
        self._fits[c], self._fit_keys[c] = fit, key
        changed = False
        for p, fl in zip(pts_l, flags):
            if p.get("flag", "") != fl:
                p["flag"] = fl
                changed = True
        if changed:
            d = self.points()
            d[c] = pts_l
            self.set_points(d)
        return fit

    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        ts = inputs.get("tracks")
        if not isinstance(ts, dict) or "cams" not in ts:
            self._face_var.set("connect tracks (Surface Mesh Tracker)")
            self.set_status("idle", "#888888")
            return {}
        model = self._vars["model"].get()
        if model == "none":
            out = dict(ts, corrected=False, motion=[None] * len(ts["cams"]))
            self._face_var.set("model 'none': tracks passed on unchanged")
            self.set_status("ok", "#888888")
            return {"tracks_out": out, "motion": out["motion"]}
        try:
            cams = self._cams(inputs)
        except Exception as e:                                       # noqa: BLE001
            self._face_var.set(f"cam_params: {e}")
            self.set_status("error", "#cc0000")
            return {}
        new_cams, motion, lines, missing = [], [], [], []
        for c, cam in enumerate(ts["cams"]):
            name = ts["names"][c] if c < len(ts["names"]) else f"camera {c + 1}"
            if cam is None:
                new_cams.append(None)
                motion.append(None)
                continue
            fit = self._fit(c, ts, cams, model)
            if fit is None or fit == "stale":
                missing.append(name)
                new_cams.append(cam)
                motion.append(None)
                lines.append(f"{name}: {'fixed points changed: Track fixed points again' if fit == 'stale' else 'no fixed points tracked'}"
                             " -> NOT corrected")
                continue
            K, D = fit["K"], fit["D"]
            corr = mt.correct_points(K, D, fit["params"], cam["pts"])
            new_cams.append(dict(cam, pts=corr))
            m = np.c_[fit["params"][:, :3], np.expm1(fit["params"][:, 3]), fit["rms"]]
            motion.append(m)
            nfl = sum(1 for fl in fit["flags"] if fl)
            lines.append(f"{name}: fit RMS median {np.nanmedian(fit['rms']):.3f} px (raw {np.nanmedian(fit['raw_rms']):.3f}),"
                         f" scale {np.nanmedian(m[:, 3]) * 1e6:+.0f} ppm, max rotation "
                         f"{np.degrees(np.nanmax(np.abs(m[:, :3]))) * 1000:.1f} mdeg, flagged {nfl}")
        self._info_var.set("\n".join(lines))
        if missing:
            self._face_var.set(f"{model}: NOT corrected: {', '.join(missing)}")
            self.set_status("partial", "#cc8800")
        else:
            self._face_var.set(f"{model}: {len(new_cams) - new_cams.count(None)} cameras corrected")
            self.set_status("ok", "#2f6b3b")
        out = dict(ts, cams=new_cams, corrected=not missing, motion=motion)
        self._draw_plot()
        return {"tracks_out": out, "motion": motion}

    def _recompute(self) -> None:
        if self._request_downstream:
            self._request_downstream(self.node_id)
        else:
            self.compute(self._last_inputs)

    # ── tracking the fixed points ─────────────────────────────────────────
    def track_fixed(self, headless: bool = False, log=None):
        ts = self._last_inputs.get("tracks")
        if not isinstance(ts, dict):
            raise ValueError("connect tracks (Surface Mesh Tracker) and let it compute first")
        pts = self.points()
        g = {k: v.get().strip() for k, v in self._vars.items()}
        s = mt.TrackSettings(template=int(g["template"]), search=int(g["search"]),
                             first_search=int(g["first_search"]), levels=int(g["levels"]),
                             first_levels=int(g["first_levels"]), min_cc=float(g["min_cc"]), neighbor_tol=0)
        jobs = []
        for c, cam in enumerate(ts["cams"]):
            lst = pts.get(c, [])
            if cam is None or not lst:
                jobs.append(None)
                continue
            jobs.append({"files": cam["files"], "frames": list(range(len(cam["files"]))),
                         "p0": np.array([[p["x"], p["y"]] for p in lst], float), "ref_file": cam["ref_file"],
                         "frames_out": np.asarray(cam["frames"])})
        if not any(jobs):
            raise ValueError("no camera has fixed points: pick points or draw regions + Auto points first")

        def work(job):
            total = sum(len(j["files"]) for j in jobs if j)
            dn = [0] * len(jobs)

            def prog(c, d, n):
                dn[c] = d
                if job is not None:
                    job.done, job.total = sum(dn), total
                    job.text = f"fixed points: {sum(dn)}/{total} photos"
                elif log is not None and d % 50 == 0:
                    log(f"fixed points: camera {c + 1} {d}/{n}")
            res = mt.track_all(jobs, s, None, prog, job.cancel if job is not None else None)
            fixed = {}
            for c, (j, r) in enumerate(zip(jobs, res)):
                if j is not None and r is not None:
                    fixed[c] = {"xy0": j["p0"], "pts": r["pts"], "frames": j["frames_out"]}
            return fixed

        def done(fixed):
            self._fixed = fixed
            self._fits.clear()
            self._fit_keys.clear()
            self._save_fixed()
            self._vars["fixed_file"].set(self._rel(self.fixed_path()))
            self._recompute()
            self._draw()

        if headless:
            done(work(None))
            return self._fixed
        run_job(self, "Camera Motion Correction", work, done)
        return None

    # ── params ────────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        p = {k: v.get() for k, v in self._vars.items()}
        if p["fixed_file"].strip():
            p["fixed_file"] = self._rel(self._abs(p["fixed_file"]))
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(v if isinstance(v, str) else json.dumps(v))
        self._fixed = None
        self._fits.clear()
        self._fit_keys.clear()

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(left, minsize=340)
        pane.add(right, minsize=420)
        f = Form(left)
        f.section("Model", "How the camera motion is described per photo.")
        f.combo("model", self._vars["model"], ("dR+s", "dR", "none"), TIPS["model"], on_change=self._recompute)
        f.entry("min residual px", self._vars["min_thr"], TIPS["min_thr"], on_enter=self._recompute)
        f.section("Tracking the fixed points", "Settings for tracking the fixed points (pixels, full resolution).")
        for key, label in (("template", "template px"), ("search", "search +- px"),
                           ("first_search", "first search +- px"), ("levels", "pyramid levels"),
                           ("first_levels", "first levels"), ("min_cc", "min ZNCC")):
            f.entry(label, self._vars[key], TIPS[key])
        f.entry("fixed-point file", self._vars["fixed_file"], TIPS["fixed_file"], width=30)
        f.section("Fixed points of the shown camera")
        f.buttons([("Auto points", self._auto, "Find dark round holes and textured patches inside the include "
                                               "regions of this camera (outside the exclude regions); adds them "
                                               "to its points. Up to 80, at least 60 px apart."),
                   ("Drop flagged", self._drop_flagged, "Stop using every point of this camera that has a flag "
                                                         "(moves with load, inconsistent, lost)."),
                   ("Clear points", self._clear_points, "Remove all fixed points of this camera."),
                   ("Clear regions", self._clear_regions, "Remove all regions of this camera.")])
        f.buttons([("Track fixed points", lambda: self._safe(self.track_fixed),
                    "Track the fixed points of every camera through the photos of the track set (background "
                    "job), then fit the model. Needed again after points are added, moved or removed."),
                   ("Fit / apply", self._recompute, "Fit the model again and send the corrected tracks on "
                                                     "(after changing the model, 'use' or min residual)."),
                   ("Help", lambda: show_node_help(parent, self),
                    "How the node works.")])
        f.info(self._info_var, "Per camera: median fit RMS of the chosen model (raw = fixed-point motion without "
                               "correction), median focal scale, largest rotation and the number of flagged points.")
        pin_table(left, PINS).grid(row=f.row, column=0, columnspan=3, sticky="we", pady=4)
        left.columnconfigure(1, weight=1)
        top = tk.Frame(right)
        top.pack(fill="x")
        lb = tk.Label(top, text="camera", font=("Arial", 8))
        lb.pack(side="left")
        sp = tk.Spinbox(top, from_=1, to=16, width=3, textvariable=self._prev_cam,
                        command=lambda: (self._poly.clear(), self._draw(), self._draw_plot()))
        sp.pack(side="left")
        for w in (lb, sp):
            add_tooltip(w, "Camera whose reference photo, fixed points and regions are shown and edited.")
        for m in MODES:
            rb = tk.Radiobutton(top, text=m, value=m, variable=self._mode, font=("Arial", 8),
                                command=lambda: self._poly.clear())
            rb.pack(side="left")
            add_tooltip(rb, MODE_TIPS[m])
        leg = tk.Label(right, text="green used, red flagged, grey not used; cyan include, magenta exclude region",
                       font=("Arial", 7), fg="#555555")
        leg.pack(anchor="w")
        self._view = ZoomView(right, height=470, draw_overlay=self._overlay, on_click=self._click,
                              on_right=self._close_poly, on_double=self._close_poly)
        self._view.canvas.pack(fill="both", expand=True)
        self._view.canvas.bind("<Escape>", lambda _e: (self._poly.clear(), self._view.redraw()))
        self._fig = Figure(figsize=(5.4, 2.3), dpi=90)
        self._figcanvas = FigureCanvasTkAgg(self._fig, master=right)
        self._figcanvas.get_tk_widget().pack(fill="x")
        add_tooltip(self._figcanvas.get_tk_widget(),
                    "Top: fit RMS of the fixed points per photo (px) for the chosen model and for 'none' (their raw "
                    "motion). Bottom: camera rotation per photo (millidegrees, rx ry rz) and focal scale (ppm, "
                    "right axis). A sudden jump = the camera was bumped.")
        self._draw()
        self._draw_plot()

    def _safe(self, fn):
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Camera Motion Correction", str(e), parent=self._dlg_parent())

    def _cam(self) -> int:
        return max(0, int(self._prev_cam.get() or 1) - 1)

    def _ref_image(self):
        c = self._cam()
        ts = self._last_inputs.get("tracks")
        if not isinstance(ts, dict) or c >= len(ts["cams"]) or ts["cams"][c] is None:
            return None
        if self._img_cam != (c, ts["cams"][c]["ref_file"]):
            self._img = mt.read_gray(ts["cams"][c]["ref_file"])
            self._img_cam = (c, ts["cams"][c]["ref_file"])
        return self._img

    def _draw(self) -> None:
        if self._view is None:
            return
        try:
            if not self._view.canvas.winfo_exists():
                return
        except tk.TclError:
            return
        self._view.set_image(self._ref_image())

    def _overlay(self, v: ZoomView) -> None:
        c = self._cam()
        cv = v.canvas
        for r in self.regions().get(c, []):
            xs, ys = v.to_canvas(np.array([p[0] for p in r["poly"]]), np.array([p[1] for p in r["poly"]]))
            col = "#00e0ff" if r["kind"] == "include" else "#ff40ff"
            cv.create_polygon(*np.c_[xs, ys].ravel().tolist(), outline=col, fill="", width=2)
        if self._poly:
            xs, ys = v.to_canvas(np.array([p[0] for p in self._poly]), np.array([p[1] for p in self._poly]))
            if len(self._poly) > 1:
                cv.create_line(*np.c_[xs, ys].ravel().tolist(), fill="#ffffff", dash=(3, 2))
            for x, y in zip(xs, ys):
                cv.create_rectangle(x - 2, y - 2, x + 2, y + 2, outline="#ffffff")
        r0 = max(4.0, min(14.0, 22 * v.scale))
        for i, p in enumerate(self.points().get(c, [])):
            x, y = v.to_canvas(p["x"], p["y"])
            col = "#9a9a9a" if not p.get("use", True) else ("#ff3030" if p.get("flag") else "#00e000")
            cv.create_oval(x - r0, y - r0, x + r0, y + r0, outline=col, width=2)
            lab = str(i + 1) + (f" {p['flag']}" if p.get("flag") else "")
            cv.create_text(x + r0 + 2, y - r0, text=lab, anchor="sw", fill=col, font=("Arial", 8))

    def _nearest(self, x, y, c):
        pts = self.points().get(c, [])
        if not pts or self._view is None:
            return None
        d = [np.hypot(p["x"] - x, p["y"] - y) for p in pts]
        i = int(np.argmin(d))
        return i if d[i] * self._view.scale < 15 else None

    def _click(self, x, y, _e) -> None:
        c = self._cam()
        m = self._mode.get()
        d = self.points()
        lst = d.get(c, [])
        if m == "pick point":
            img = self._ref_image()
            if img is None:
                return
            px, py, kind = mt.refine_pick(img, x, y)
            lst.append({"x": px, "y": py, "kind": kind, "use": True, "flag": ""})
        elif m in ("include region", "exclude region"):
            self._poly.append([float(x), float(y)])
            self._view.redraw()
            return
        elif m in ("toggle use", "delete point"):
            i = self._nearest(x, y, c)
            if i is None:
                return
            if m == "toggle use":
                lst[i]["use"] = not lst[i].get("use", True)
            else:
                lst.pop(i)
        d[c] = lst
        self.set_points(d)
        self._view.redraw()

    def _close_poly(self, _x=None, _y=None, _e=None) -> None:
        m = self._mode.get()
        if m not in ("include region", "exclude region") or len(self._poly) < 3:
            return
        d = self.regions()
        d.setdefault(self._cam(), []).append({"kind": m.split()[0], "poly": [list(p) for p in self._poly]})
        self.set_regions(d)
        self._poly.clear()
        self._view.redraw()

    def _auto(self) -> None:
        img = self._ref_image()
        c = self._cam()
        regs = self.regions().get(c, [])
        if img is None or not any(r["kind"] == "include" for r in regs):
            messagebox.showinfo("Auto points", "Draw an include region on this camera first.",
                                parent=self._dlg_parent())
            return
        d = self.points()
        lst = d.get(c, [])
        new = mt.auto_points(img, regs)
        new = [p for p in new if all(np.hypot(p["x"] - q["x"], p["y"] - q["y"]) >= 30 for q in lst)]
        d[c] = lst + new
        self.set_points(d)
        self._info_var.set(f"camera {c + 1}: {len(new)} points added ({sum(p['kind'] == 'hole' for p in new)} "
                           f"holes); Track fixed points next")
        self._view.redraw()

    def _drop_flagged(self) -> None:
        d = self.points()
        c = self._cam()
        for p in d.get(c, []):
            if p.get("flag"):
                p["use"] = False
        self.set_points(d)
        self._recompute()
        self._view.redraw()

    def _clear_points(self) -> None:
        d = self.points()
        d[self._cam()] = []
        self.set_points(d)
        self._view.redraw()

    def _clear_regions(self) -> None:
        d = self.regions()
        d[self._cam()] = []
        self.set_regions(d)
        self._poly.clear()
        self._view.redraw()

    def _draw_plot(self) -> None:
        if self._fig is None:
            return
        try:
            if not self._figcanvas.get_tk_widget().winfo_exists():
                return
        except tk.TclError:
            return
        self._fig.clear()
        fit = self._fits.get(self._cam())
        ax1 = self._fig.add_subplot(211)
        ax2 = self._fig.add_subplot(212, sharex=ax1)
        if isinstance(fit, dict):
            k = np.arange(1, len(fit["rms"]) + 1)
            ax1.semilogy(k, fit["raw_rms"], color="#888888", lw=0.8, label="none (raw)")
            ax1.semilogy(k, fit["rms"], color="#1f6fd1", lw=0.9, label=fit["model"])
            ax1.set_ylabel("fit RMS px", fontsize=7)
            ax1.legend(fontsize=6, loc="upper right")
            p = fit["params"]
            for j, (nm, col) in enumerate((("rx", "#d62728"), ("ry", "#2ca02c"), ("rz", "#9467bd"))):
                ax2.plot(k, np.degrees(p[:, j]) * 1000, color=col, lw=0.8, label=nm)
            ax2.set_ylabel("mdeg", fontsize=7)
            ax2.set_xlabel("photo (1 = first tracked)", fontsize=7)
            a3 = ax2.twinx()
            a3.plot(k, np.expm1(p[:, 3]) * 1e6, color="#ff7f0e", lw=0.8)
            a3.set_ylabel("scale ppm", fontsize=7, color="#ff7f0e")
            a3.tick_params(labelsize=6)
            ax2.legend(fontsize=6, loc="upper left", ncol=3)
        else:
            ax1.text(0.02, 0.5, "no fit yet: fixed points, Track fixed points", transform=ax1.transAxes, fontsize=8)
        for a in (ax1, ax2):
            a.tick_params(labelsize=6)
        self._fig.tight_layout()
        self._figcanvas.draw_idle()
