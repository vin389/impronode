# node_editor/nodes/surface_mesh_matcher_node.py
"""
Surface Mesh Matcher: a regular mesh on one measured surface (a nominal plane
of the world), its image points in every calibrated camera -- found by
template matching (ZNCC) on plane-induced ortho images -- ready for the
Triangulation node (img_pts (C, N, 2), NaN = not seen) and, through it, for
the Structural Mesh Viewer (Triangulation's xw_grid).

The method is in node_editor/surface_mesh_engine.py (module doc).
"""

from __future__ import annotations

import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np

from node_editor import cam_params as cp
from node_editor import surface_mesh_engine as se
from node_editor.base_node import BaseNode
from node_editor.chessboard_detect import _read_gray
from node_editor.execution import ExecutionMode
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory
from node_editor.node_help import show_node_help
from node_editor.tooltip import add_tooltip

HELP_TEXT = """\
Surface Mesh Matcher
====================
One measured SURFACE (e.g. a column face, a wall face): a regular mesh of
nodes on its nominal plane, and the image point of every node in every
calibrated camera, found automatically. Connect:

  Camera Calibration 2 'camParams' -> camParams
  imgPts -> Triangulation 'imgPts' (with the same camParams)
  gridShape -> Triangulation 'gridShape';  Triangulation 'xwGrid' ->
  Structural Mesh Viewer 'pts'

INPUT PINS
  camParams   (C, 17 + n) one row per camera (pose in the world frame).
  images      optional: C images (a list), e.g. from Image Sequence nodes --
              for a time series later. Without it the node reads the files
              of the 'Photos' box (one path per camera, in camParams order).
  files       optional: C file paths (a list), instead of the Photos box.

SURFACE (plane, in the world unit, e.g. mm)
  origin O, axes e_u, e_v (e_v is made perpendicular to e_u). A point of the
  plane: O + u e_u + v e_v; e_n = e_u x e_v; w = offset along e_n.
  Default: e_u = world X, e_v = world Z, so u = x, v = z and the plane is
  y = O_y (then w = -(y - O_y)).
  u range, v range, step: the mesh (rows = v, columns = u). Keep the mesh
  inside the flat part (rounded corners, steps between faces out).

MATCHING (see node_editor/surface_mesh_engine.py)
  Every camera's photo is resampled on the plane (ortho image, 'res' world
  units per pixel): points ON the plane coincide in all cameras, points off
  it are shifted a little. A template ('template' wide) around each node in
  the reference camera is searched in the others within +- 'search' (set it
  to the expected offset of the real surface from the nominal plane plus a
  margin, e.g. 20 + 10). ZNCC >= 'min ZNCC' is accepted (sub-pixel peak).
  'refine plane': a plane w = a u + b v + c is fitted to the first result and
  the matching done again on it (recommended).
  Reference camera: the first of 'reference order' (camera numbers from 1,
  e.g. '3 1 2') that sees the node unmasked and textured.
  Robust: a camera whose reprojection error > 'max reproj' px is dropped
  (worst first, while 3 or more remain); a 2-camera node with a large error
  is dropped.

KEEP START POINTS (after a change of the calibration)
  The matching needs the camera parameters, so a new calibration moves
  imgPts by a pixel or so, and a finished tracking (Surface Mesh Tracker)
  no longer belongs to them, although the old points still are the same
  material points in all cameras. Tick 'keep start points' BEFORE you change
  the calibration: the node remembers the present camParams (saved in the
  project) and goes on matching with them, so imgPts stay as they are and
  the tracking remains valid. The new camParams are used for xw and by all
  nodes after the tracker (camera motion, fine sync, triangulation, fields).
  Calibration already changed? Connect the old one again, tick, then connect
  the new one.
  uv and objPts stay those of the remembered calibration. Mesh, plane,
  matching settings, masks and photos still act: changing them moves the
  points, and the tracking must be run again. Untick to match with the
  present calibration (nodes that failed before may then be found), and
  track again.

MASKS
  Surface masks (move WITH the surface, e.g. bolts mounted on it), in u, v:
      circle u v r
      rect u0 u1 v0 v1
  Static masks (fixed in the image, e.g. prestressing rods / bearing plates
  in front of the surface, which do not move with it): polygons in a
  camera's pixels, one per line:   <camera>: x1 y1 x2 y2 x3 y3 ...
  Draw them in the preview: 'Draw static mask', click the corners in the
  image, right-click to close the polygon. A node whose image point falls in
  a static mask of a camera is matched without that camera.
  Unmasked occlusions usually show as 'no match' (low ZNCC).

OUTPUT PINS
  imgPts     (C, N, 2) image points, NaN = not used / not seen
  gridShape  (2,) = [rows, cols] of the mesh (N = rows x cols, row-major,
             rows = v ascending, columns = u ascending)
  uv         (N, 2) the nodes' plane coordinates
  objPts     (N, 3) the nodes on the (refined) nominal plane, world frame
  conf       (C, N) ZNCC of each camera (1 = the reference camera)
  status     (N,) number of cameras used; 0 = no match, -1 = surface mask,
             -2 = no camera sees it with texture
  xw         (N, 3) the node's own triangulation (a check; the Triangulation
             node gives the same from imgPts)
"""

DEFAULTS = {
    "origin": "0 0 0", "e_u": "1 0 0", "e_v": "0 0 1",
    "u_range": "0 250", "v_range": "0 2050", "step": "25",
    "template": "41", "search": "30", "res": "1", "min_cc": "0.6", "min_std": "8", "max_reproj": "3",
    "refine": True, "ref_order": "", "files": "", "surface_masks": "", "static_masks": "",
    "keep_points": False,
    "kept_cam_params": "",               # JSON rows of camParams, while keep_points is on
}
STATUS_COLORS = {"3": "#00d000", "2": "#ffd000", "0": "#ff3030", "-1": "#a0a0a0", "-2": "#606060"}


def _nums(text: str, n: int | None = None, name: str = "") -> list:
    try:
        vals = [float(t) for t in str(text).replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"{name}: numbers expected, got {text!r}")
    if n is not None and len(vals) != n:
        raise ValueError(f"{name}: {n} numbers expected, got {text!r}")
    return vals


class SurfaceMeshMatcherNode(BaseNode):
    """A regular mesh on a measured surface, matched in every camera (ortho images + ZNCC)."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "surface_mesh_matcher"
    DISPLAY_NAME = "Surface Mesh Matcher"
    SEARCH_KEYWORDS = ("surface", "mesh", "regular mesh", "multi camera", "matching", "ZNCC", "ortho",
                       "rectification", "triangulation", "DIC")
    CATEGORY = "process"
    NODE_WIDTH = 240
    NODE_HEIGHT = 120
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {}
        for k, v in DEFAULTS.items():
            self._vars[k] = tk.BooleanVar(value=v) if isinstance(v, bool) else tk.StringVar(value=v)
        self._face_var = tk.StringVar(value="no result yet")
        self._result = None
        self._cams = None
        self._grays = None
        self._img_cache = {}                 # path -> (mtime, grey image)
        self._last_inputs = {}
        self._preview = None
        self._prev_cam = tk.IntVar(value=1)
        self._drawing = []                   # static mask polygon being drawn (image px)
        self._draw_mode = tk.BooleanVar(value=False)
        self._info_var = tk.StringVar(value="")

    # ── pins ───────────────────────────────────────────────────────────────
    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("cam_params", PinType.ARRAY, "camParams"),
                    PinDef("images", PinType.ANY, "images", optional=True),
                    PinDef("files", PinType.ANY, "files", optional=True)],
            outputs=[PinDef("img_pts", PinType.ARRAY, "imgPts"),
                     PinDef("grid_shape", PinType.ARRAY, "gridShape"),
                     PinDef("uv", PinType.ARRAY, "uv"),
                     PinDef("obj_pts", PinType.ARRAY, "objPts"),
                     PinDef("conf", PinType.ARRAY, "conf"),
                     PinDef("status", PinType.ARRAY, "status"),
                     PinDef("xw", PinType.ARRAY, "xw")])

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#eef7ee", outline="#4f8a5b",
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill="#2f6b3b", tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg="#eef7ee", fg="#2f5f3f",
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    # ── settings ───────────────────────────────────────────────────────────
    def _settings(self, n_cams: int) -> tuple[se.Plane, se.MatchSettings]:
        g = {k: v.get() for k, v in self._vars.items()}
        plane = se.Plane(origin=_nums(g["origin"], 3, "origin"), e_u=_nums(g["e_u"], 3, "e_u"),
                         e_v=_nums(g["e_v"], 3, "e_v"))
        ur, vr = _nums(g["u_range"], 2, "u range"), _nums(g["v_range"], 2, "v range")
        ref = [int(v) - 1 for v in _nums(g["ref_order"], None, "reference order")]
        if any(not 0 <= r < n_cams for r in ref):
            raise ValueError(f"reference order: camera numbers 1 .. {n_cams}")
        s = se.MatchSettings(u_range=tuple(sorted(ur)), v_range=tuple(sorted(vr)),
                             step=_nums(g["step"], 1, "step")[0], template=_nums(g["template"], 1, "template")[0],
                             search=_nums(g["search"], 1, "search")[0], res=_nums(g["res"], 1, "res")[0],
                             min_cc=_nums(g["min_cc"], 1, "min ZNCC")[0], min_std=_nums(g["min_std"], 1, "min std")[0],
                             max_reproj=_nums(g["max_reproj"], 1, "max reproj")[0], refine=bool(g["refine"]),
                             ref_order=tuple(ref), surface_masks=se.parse_surface_masks(g["surface_masks"]),
                             static_masks=se.parse_static_masks(g["static_masks"]))
        if s.step <= 0 or s.res <= 0 or s.template <= 2 * s.res or s.search < s.res:
            raise ValueError("step, res > 0; template > 2 res; search >= res")
        return plane, s

    def _abs(self, p: str) -> str:
        q = Path(str(p).strip().strip('"'))
        base = get_project_directory()
        if not q.is_absolute() and base is not None:
            q = Path(base) / q
        return os.path.normpath(str(q))

    def _rel(self, p: str) -> str:
        base = get_project_directory()
        if base is None:
            return p
        try:
            return os.path.relpath(p, base)
        except ValueError:
            return p

    def _read(self, path: str):
        path = self._abs(path)
        try:
            mt = os.path.getmtime(path)
        except OSError:
            raise ValueError(f"photo not found: {path}")
        hit = self._img_cache.get(path)
        if hit is not None and hit[0] == mt:
            return hit[1]
        g = _read_gray(path)
        if g is None:
            raise ValueError(f"cannot read the photo: {path}")
        self._img_cache = {path: (mt, g), **{k: v for k, v in list(self._img_cache.items())[-5:]}}
        return g

    # ── compute ────────────────────────────────────────────────────────────
    @staticmethod
    def _cameras(cam_params) -> list:
        rows = cp.split(cam_params)
        if not rows:
            raise ValueError("connect camParams (one row per camera)")
        cams = []
        for k, r in enumerate(rows):
            c = None if r is None else cp.unpack(r)
            if c is None or c["rvec"] is None or c["tvec"] is None:
                raise ValueError(f"camera {k + 1}: no parameters / no pose in camParams")
            cams.append(se.Camera(c["K"], c["D"], c["rvec"], c["tvec"], c.get("size")))
        return cams

    def _matching_cameras(self, cam_params, cams: list) -> list:
        """The cameras to match with: `cams` itself, or the remembered ones ('keep start points')."""
        if not self._vars["keep_points"].get():
            return cams
        now = np.atleast_2d(np.asarray(cam_params, float))
        text = self._vars["kept_cam_params"].get()
        if not text:                                                  # just ticked: remember the present ones
            self._vars["kept_cam_params"].set(json.dumps(now.tolist()))
            return cams
        kept = np.asarray(json.loads(text), float)
        if kept.shape == now.shape and np.array_equal(kept, now, equal_nan=True):
            return cams
        old = self._cameras(kept)
        if len(old) != len(cams):
            raise ValueError(f"'keep start points' remembers {len(old)} cameras, camParams has {len(cams)}: untick it")
        return old

    def _on_keep_points(self) -> None:
        if not self._vars["keep_points"].get() and self._vars["kept_cam_params"].get():
            if not messagebox.askyesno(
                    "Keep start points", "Forget the remembered calibration?\n\nThe start points are then matched with "
                    "the present camParams. If these differ, a finished tracking no longer fits and must be run again.",
                    parent=self._keep_box):
                self._vars["keep_points"].set(True)
                return
            self._vars["kept_cam_params"].set("")
        self._recompute()

    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        try:
            cams = self._cameras(inputs.get("cam_params"))
            images = inputs.get("images")
            files = inputs.get("files")
            if images is not None:
                imgs = list(images) if isinstance(images, (list, tuple)) or getattr(images, "ndim", 0) == 4 \
                    else [images]
                grays = [None if im is None else (cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
                                                  if np.asarray(im).ndim == 3 else np.asarray(im)) for im in imgs]
            else:
                if files is not None:
                    paths = [str(f) for f in (files if isinstance(files, (list, tuple)) else [files])]
                else:
                    paths = [ln for ln in self._vars["files"].get().splitlines() if ln.strip()]
                grays = [self._read(p) if p.strip() not in ("", "-") else None for p in paths]
            grays += [None] * (len(cams) - len(grays))
            grays = grays[:len(cams)]
            if sum(g is not None for g in grays) < 2:
                raise ValueError("photos of 2 or more cameras needed (Photos box, 'files' or 'images')")
            plane, s = self._settings(len(cams))
            match_cams = self._matching_cameras(inputs.get("cam_params"), cams)
            res = se.match_mesh(grays, match_cams, plane, s)
            if match_cams is not cams:                                # same image points, present calibration
                res["xw"], err = se.triangulate(cams, res["img_pts"])
                res["info"] += (f"\nstart points kept from an earlier calibration; median reprojection error "
                                f"with the present one {np.nanmedian(err):.2f} px")
        except Exception as e:                                       # noqa: BLE001
            self._face_var.set(f"error: {e}")
            self._info_var.set(f"error: {e}")
            self.set_status("error", "#cc0000")
            self._result = None
            return {}
        self._result, self._cams, self._grays = res, match_cams, grays
        w = res["offset"]
        obj = plane.point(res["uv"][:, 0], res["uv"][:, 1], w[0] * res["uv"][:, 0] + w[1] * res["uv"][:, 1] + w[2])
        st = res["status"]
        self._face_var.set(f"{int(res['grid_shape'][0])} x {int(res['grid_shape'][1])} nodes, "
                           f"{int((st >= 2).sum())} matched\n{int((st >= 3).sum())} by 3+ cameras"
                           + ("\nstart points kept" if match_cams is not cams else ""))
        self._info_var.set(res["info"])
        self.set_status("ok", "#2f6b3b")
        self._draw_preview()
        return {"img_pts": res["img_pts"], "grid_shape": res["grid_shape"], "uv": res["uv"], "obj_pts": obj,
                "conf": res["conf"], "status": res["status"], "xw": res["xw"]}

    def _recompute(self) -> None:
        if self._request_downstream:
            self._request_downstream(self.node_id)
        else:
            self.compute(self._last_inputs)

    # ── params ─────────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        p = {k: v.get() for k, v in self._vars.items()}
        p["files"] = "\n".join(self._rel(self._abs(f)) for f in p["files"].splitlines() if f.strip())
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(bool(v) if isinstance(DEFAULTS[k], bool) else str(v))

    # ── inspector ──────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left = tk.Frame(pane)
        right = tk.Frame(pane)
        pane.add(left, minsize=330)
        pane.add(right, minsize=300)
        row = 0

        def entry(label, key, tip, width=18):
            nonlocal row
            lb = tk.Label(left, text=label, font=("Arial", 8), anchor="w")
            lb.grid(row=row, column=0, sticky="w")
            e = tk.Entry(left, textvariable=self._vars[key], width=width, font=("Arial", 9))
            e.grid(row=row, column=1, sticky="we", pady=1)
            e.bind("<Return>", lambda _e: self._recompute())
            add_tooltip(lb, tip)
            add_tooltip(e, tip)
            row += 1

        def section(text):
            nonlocal row
            tk.Label(left, text=text, font=("Arial", 9, "bold"), anchor="w").grid(row=row, column=0, columnspan=2,
                                                                                  sticky="w", pady=(6, 1))
            row += 1

        section("Surface (world unit, e.g. mm)")
        entry("origin O", "origin", "A point of the nominal plane, world x y z. E.g. a wall set back 51 mm: '0 51 0'.")
        entry("axis e_u", "e_u", "In-plane direction of u (world). Default world X.")
        entry("axis e_v", "e_v", "In-plane direction of v (world). Default world Z (up).")
        entry("u range", "u_range", "Mesh from u0 to u1, e.g. '15 235' (keep rounded corners out).")
        entry("v range", "v_range", "Mesh from v0 to v1, e.g. '25 2025'.")
        entry("step", "step", "Distance between mesh nodes (world unit).")
        section("Matching")
        entry("template", "template", "Template width (world unit) around each node. 30-60 mm for speckle like "
                                       "the 0924 specimens.")
        entry("search +-", "search", "Search radius (world unit): expected offset of the real surface from "
                                     "the plane (e.g. 20) plus a margin.")
        entry("res", "res", "World units per ortho-image pixel. About the photos' resolution on the surface "
                            "(1 mm/px for the 0924 cameras).")
        entry("min ZNCC", "min_cc", "A match is accepted when its ZNCC is at least this (0.6 - 0.8).")
        entry("min std", "min_std", "A template needs this grey-level standard deviation (texture).")
        entry("max reproj px", "max_reproj", "A camera with a larger reprojection error is dropped for that node.")
        entry("reference order", "ref_order", "Camera numbers (from 1), e.g. '3 1 2': the first that sees a node "
                                              "is its reference. Empty = 1, 2, 3 ... A camera with wide baselines "
                                              "to the others is a good first choice.")
        cb = tk.Checkbutton(left, text="refine plane (fit w = a u + b v + c, match again)",
                            variable=self._vars["refine"], font=("Arial", 8), command=self._recompute)
        cb.grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        self._keep_box = tk.Checkbutton(left, text="keep start points (when the calibration changes)",
                                        variable=self._vars["keep_points"], font=("Arial", 8),
                                        command=self._on_keep_points)
        self._keep_box.grid(row=row, column=0, columnspan=2, sticky="w")
        add_tooltip(self._keep_box,
                        "Tick this BEFORE you change the calibration. The node remembers the present camParams "
                        "and keeps matching with them, so the start points do not move and a finished tracking "
                        "stays valid. The new calibration is still used after the tracker. Untick to match with "
                        "the present calibration; tracking must then be run again.")
        row += 1
        for key, title, h, tip in (
                ("files", "Photos (one path per camera, camParams order)", 3,
                 "Used when the 'images' and 'files' pins are not connected. Relative paths: to the project folder."),
                ("surface_masks", "Surface masks (u, v): circle u v r / rect u0 u1 v0 v1", 3,
                 "Areas ON the surface not to measure (they move with it): bolts, holes, labels."),
                ("static_masks", "Static masks (pixels): <camera>: x1 y1 x2 y2 x3 y3 ...", 3,
                 "Things in front of the surface that do not move with it (rods, plates), per camera. Draw them "
                 "in the preview.")):
            section(title)
            t = tk.Text(left, height=h, width=44, font=("Consolas", 8), wrap="none")
            t.insert("1.0", self._vars[key].get())
            t.grid(row=row, column=0, columnspan=2, sticky="we")
            add_tooltip(t, tip)
            t.bind("<FocusOut>", lambda _e, k=key, w=t: self._vars[k].set(w.get("1.0", "end").strip()))
            setattr(self, f"_text_{key}", t)
            row += 1
        bar = tk.Frame(left)
        bar.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
        row += 1
        tk.Button(bar, text="Run", command=self._on_run).pack(side="left")
        tk.Button(bar, text="Help", command=lambda: show_node_help(parent, self)).pack(side="left", padx=4)
        tk.Label(left, textvariable=self._info_var, font=("Arial", 8), justify="left", anchor="w",
                 wraplength=330, fg="#334466").grid(row=row, column=0, columnspan=2, sticky="we")
        left.columnconfigure(1, weight=1)
        # preview
        top = tk.Frame(right)
        top.pack(fill="x")
        tk.Label(top, text="camera", font=("Arial", 8)).pack(side="left")
        sp = tk.Spinbox(top, from_=1, to=16, width=3, textvariable=self._prev_cam, command=self._draw_preview)
        sp.pack(side="left")
        dm = tk.Checkbutton(top, text="Draw static mask", variable=self._draw_mode, font=("Arial", 8),
                            command=lambda: self._drawing.clear())
        dm.pack(side="left", padx=6)
        add_tooltip(dm, "Click the corners of a polygon in the image; right-click closes it and adds it to the "
                        "static masks of this camera.")
        tk.Label(top, text="green 3+ cams, yellow 2, red not matched here, grey masked", font=("Arial", 7),
                 fg="#555555").pack(side="left", padx=6)
        self._preview = tk.Canvas(right, width=520, height=640, bg="#202020", highlightthickness=0)
        self._preview.pack(fill="both", expand=True)
        self._preview.bind("<Configure>", lambda _e: self._draw_preview())
        self._preview.bind("<Button-1>", self._on_preview_click)
        self._preview.bind("<Button-3>", self._on_preview_close)
        self._draw_preview()

    def _sync_texts(self) -> None:
        for key in ("files", "surface_masks", "static_masks"):
            t = getattr(self, f"_text_{key}", None)
            try:
                if t is not None and t.winfo_exists():
                    self._vars[key].set(t.get("1.0", "end").strip())
            except tk.TclError:
                pass

    def _on_run(self) -> None:
        self._sync_texts()
        self._recompute()

    # preview: the camera's photo around the mesh, nodes coloured by status
    def _view(self):
        if self._result is None or self._grays is None:
            return None
        c = max(0, min(int(self._prev_cam.get() or 1) - 1, len(self._grays) - 1))
        g = self._grays[c]
        if g is None:
            return None
        allp = self._cams[c].project(self._nominal_points())
        allp = allp[np.all(np.isfinite(allp), axis=1)]
        if not len(allp):
            allp = np.array([[0, 0], [g.shape[1], g.shape[0]]])
        x0, y0 = np.maximum(allp.min(0) - 150, 0)
        x1, y1 = np.minimum(allp.max(0) + 150, [g.shape[1] - 1, g.shape[0] - 1])
        return c, g, int(x0), int(y0), int(x1), int(y1)

    def _draw_preview(self) -> None:
        cv = self._preview
        try:
            if cv is None or not cv.winfo_exists():
                return
        except tk.TclError:
            return
        cv.delete("all")
        v = self._view()
        if v is None:
            cv.create_text(10, 10, anchor="nw", fill="#dddddd", text="Run first (camParams + photos).")
            return
        c, g, x0, y0, x1, y1 = v
        W, H = max(cv.winfo_width(), 50), max(cv.winfo_height(), 50)
        sc = min(W / (x1 - x0 + 1), H / (y1 - y0 + 1))
        crop = cv2.resize(g[y0:y1 + 1, x0:x1 + 1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", crop)
        self._photo = tk.PhotoImage(data=buf.tobytes()) if ok else None
        if self._photo is not None:
            cv.create_image(0, 0, anchor="nw", image=self._photo)
        self._pv = (x0, y0, sc, c)
        res = self._result
        st = res["status"]
        nominal = self._cams[c].project(self._nominal_points())
        for n in range(len(st)):
            p = res["img_pts"][c, n]
            used = np.all(np.isfinite(p))
            q = p if used else nominal[n]
            if not np.all(np.isfinite(q)):
                continue
            if used:
                col = STATUS_COLORS["3"] if st[n] >= 3 else STATUS_COLORS["2"]
            elif st[n] < 0:
                col = STATUS_COLORS[str(int(st[n]))]
            else:
                col = STATUS_COLORS["0"]                          # no match / not used by this camera
            X, Y = (q[0] - x0) * sc, (q[1] - y0) * sc
            r = 2
            cv.create_oval(X - r, Y - r, X + r, Y + r, fill=col, outline="")
        for poly in se.parse_static_masks(self._vars["static_masks"].get()).get(c, []):
            xy = [((x - x0) * sc, (y - y0) * sc) for x, y in poly]
            cv.create_polygon(*[t for p in xy for t in p], outline="#ff00ff", fill="", width=2)
        if self._drawing:
            xy = [((x - x0) * sc, (y - y0) * sc) for x, y in self._drawing]
            if len(xy) > 1:
                cv.create_line(*[t for p in xy for t in p], fill="#ff00ff", width=2)
            for X, Y in xy:
                cv.create_oval(X - 3, Y - 3, X + 3, Y + 3, outline="#ff00ff")

    def _nominal_points(self) -> np.ndarray:
        plane, _s = self._settings(len(self._cams))
        uv = self._result["uv"]
        w = self._result["offset"]
        return plane.point(uv[:, 0], uv[:, 1], w[0] * uv[:, 0] + w[1] * uv[:, 1] + w[2])

    def _on_preview_click(self, e) -> None:
        if not self._draw_mode.get() or getattr(self, "_pv", None) is None:
            return
        x0, y0, sc, _c = self._pv
        self._drawing.append((x0 + e.x / sc, y0 + e.y / sc))
        self._draw_preview()

    def _on_preview_close(self, _e) -> None:
        if not self._draw_mode.get() or len(self._drawing) < 3 or getattr(self, "_pv", None) is None:
            return
        self._sync_texts()
        c = self._pv[3]
        masks = se.parse_static_masks(self._vars["static_masks"].get())
        masks.setdefault(c, []).append(np.array(self._drawing))
        self._drawing = []
        self._vars["static_masks"].set(se.format_static_masks(masks))
        t = getattr(self, "_text_static_masks", None)
        if t is not None:
            t.delete("1.0", "end")
            t.insert("1.0", self._vars["static_masks"].get())
        self._recompute()
