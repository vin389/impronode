# node_editor/nodes/metric_rectification_node.py
"""
Metric Rectification node: images of a measured SURFACE (plane, cylinder)
with a constant density (pixels per unit length) and fixed axes, from
calibrated photos -- for displacement / strain fields (Mesh Template Track
on the rectified images, then a strain node). The geometry is in
node_editor/rectify_engine.py (method, formulas); this file is the node, its
inspector and the batch run in worker processes.
"""

from __future__ import annotations

import math
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

from node_editor import calib_engine as ce
from node_editor import cam_params as cp
from node_editor import rectify_engine as re_
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.nodes.camera_calibration_node import ImageView, View3D, axes_lines, frustum_lines
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory
from node_editor.tooltip import add_tooltip

HELP_TEXT = """\
METRIC RECTIFICATION
Images of a surface -- a PLANE or a CYLINDER (the L-shape follows) -- with
a constant density and fixed axes, sampled from calibrated photos: the
perspective and the lens distortion are removed, so that displacements
measured in them (Mesh Template Track) are in length units: 1 pixel =
1 / ppx.

THE SURFACE MOVES WITH ITS POINTS. Its position is computed for EVERY
photo from that photo's 3D points (e.g. control points P1, P2, P3 ...
tracked in two cameras and triangulated), so every photo has its own map.
Its SHAPE is fixed. Fixed for the whole sequence (decided on the
REFERENCE photo):
  - the shape: plane, or cylinder (radius and axis, fitted to the points
    of the reference photo or radius given),
  - the density ppx (pixels per unit length) = factor x the estimated
    density of the photos (short steps over the area projected into ALL
    cameras of cam_params; the finest one) -- the same whichever cameras
    are rectified, so their rectified images are comparable,
  - the area: the points' extent in surface coordinates + 'expand' on
    every side (0.1 = 10 %, room for the deformed shape), or typed ranges,
  - the rectified image size W x H,
  - the ANCHOR point: it is always at the same pixel of every rectified
    image. Displacements measured in them are relative to the anchor (and
    to the surface axes): it is the origin of the displacement field.

THE SURFACE FRAME OF A PHOTO: origin = the anchor's 3D position in that
photo; axes x, y, z (z = x cross y) found in one of two ways ('pose of a
photo'):
  axes (default)  the PRIMARY axis (x, or y) goes exactly through two
      points you choose (P_i -> P_j), two more points give the direction of
      the other axis; the two measured directions are made perpendicular:
      keep the primary axis, keep the other one, or turn both by half the
      angle ('split'). Simple and as in the earlier wall-monitor programs,
      but the chosen points' own movement (a crack next to P3, its tracking
      noise) turns the whole surface frame.
  anchored rigid fit  the reference photo fixes every point's position in
      the surface frame (a rigid 'plate' carrying the points); in a photo
      the plate is moved so that the anchor matches exactly and turned so
      that all other points match best (least squares, Kabsch / Umeyama:
      SVD of the 3 x 3 correlation matrix). One point's movement only adds
      its share to the rotation; steadier with 4 or more spread points.

CYLINDER. Surface coordinates: ARC LENGTH around the axis (s = R theta,
theta = 0 at the anchor) and HEIGHT along the axis (h = 0 at the anchor):
unrolling keeps lengths, so the rectified pixels are square and strains are
circumferential / axial. 'axis along y' (a column): s to the right, h up;
'along x' (a beam): h to the right, s up. Fit: least squares of (distance
to the axis - R) over the reference photo's points; unknowns: axis tilt
from the frame's axis (2, optional), axis position (2), radius (1, unless
given) -- at least that many points. If the points cannot tell on which
side the axis is (e.g. 3 points, two on one generator line), 'convex'
(the axis behind the surface, a column seen from outside) or 'concave'
(inside a pipe) decides.

BAD POINTS. Points come from tracking + triangulation; a tracking failure
gives one far-off point. A point's residual = its distance to where the
anchored rigid fit of the points puts it. While the largest residual is
above 'leave out above' (length unit; 0 = never) and more than 'min points'
remain, that point is left out. If a left-out point defines an axis (or
the anchor), the photo is FLAGGED: warned about, or -- with 'fallback' --
its axes come from the anchored rigid fit of the remaining points.

THE ASSUMPTION: the measured material lies ON the surface defined by the
points of that photo (no deformation out of the surface).

Image orientation: x to the right, y up, seen from the +z side (plane:
z = x cross y; cylinder: the outward or inward normal at the anchor, from
the same rule). If a camera is on the other side, its image is MIRRORED:
the report says so -- swap the points of the two axes.

RECTIFY ALL PHOTOS runs in the background in worker processes (one photo
per process at a time; with one set of points for all photos, a process
computes the map once for its share of photos). The node shows the
progress; you can go on working, or Cancel.

INPUT PINS
  cam_params   cameras (C rows, CONVENTIONS.md)
  points       3D points (N, 3) -- one set for every photo -- or (S, N, 3),
               one set per photo (e.g. Triangulation of tracked points)
  frame        the shown photo (1 = first), e.g. Image Sequence frame_index
  image        the shown photo of the PREVIEW camera -> image_out
  files        photo files: a list (camera 1) or a list per camera
OUTPUT PINS
  image_out    the rectified shown photo
  map1, map2   its remap maps (float32 x / y; -1 = outside the photo)
  rect_params  [shape (0 plane, 1 cylinder), ppx, W, H, col0, row0, radius]:
               pixel (j, i) = surface point ((j - col0) / ppx, (row0 - i) / ppx)
  pose         (S, 4, 4) surface frame -> world of every photo
  residual     (S, N) distance of every point to the surface pose
  flags        (S,) 1 = flagged photo
  files        the rectified files ('Rectify all photos'), per camera
"""

FORMATS = ("png", "tiff", "jpg")
INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos4": cv2.INTER_LANCZOS4}

TIPS = {
    "shape": "The shape of the measured surface. It is FIXED for the whole sequence; only its position and "
             "direction follow the points of every photo.\nplane: a flat wall, slab, panel.\ncylinder: a column, "
             "pipe, tank -- unrolled by arc length, so lengths along the circumference are kept.",
    "anchor": "The point that is ALWAYS at the same pixel of every rectified image (shown in the Rectified tab). "
              "It is the origin of the displacement field: displacements measured in the rectified images are "
              "relative to this point (and to the surface axes).\nRecommended: a well-tracked point near a "
              "corner of the area, usually P1.",
    "primary": "The PRIMARY axis goes exactly through two points you choose, in every photo.\nx: the primary "
               "axis is x (to the right in the rectified image); y: it is y (up).\nFor a cylinder, choose the "
               "axis that runs along the cylinder axis as primary (y for a column, x for a beam).",
    "p_from": "Primary axis: from this point ...", "p_to": "... to this point (the axis points this way).",
    "s_from": "Other axis: from this point ...",
    "s_to": "... to this point. This pair only gives the DIRECTION of the other axis; it is made perpendicular "
            "to the primary one (see 'correction').",
    "correction": "Two measured directions are never exactly perpendicular. How to make them so:\n"
                  "keep primary: the primary axis stays exactly on its two points; the other axis is turned "
                  "(recommended).\nkeep the other: the other axis stays on its two points; the primary is "
                  "turned.\nsplit: both are turned by half the angle (each misses its points by the same "
                  "small angle).",
    "mode": "How the surface frame (axes) of EVERY photo is found. The origin is always the anchor.\n"
            "axes (default): the primary axis goes exactly through its two points in that photo, the other "
            "pair gives the second direction -- as in the earlier wall-monitor programs. Simple, but if one of "
            "these points moves by itself (a crack next to it, tracking noise), the whole rectified image "
            "turns with it and that movement is not seen.\n"
            "anchored rigid fit: the reference photo fixes where every point lies on the surface (like a "
            "rigid plate carrying all points). In each photo the plate is moved so the anchor matches "
            "exactly and turned so ALL other points match best (least squares). One point's own movement "
            "only adds its share to the rotation; steadier with 4 or more well spread points.",
    "threshold": "Points come from tracking + triangulation; a tracking failure gives one point far off. A "
                 "point whose residual (distance to where the rigid fit of the points puts it) is above this "
                 "value is LEFT OUT of that photo's computation -- as long as more than 'min points' remain. "
                 "Length unit of the calibration (e.g. mm); 0 = never.\nRecommended: 3-5 x the triangulation "
                 "accuracy, e.g. 2 mm.\nToo small: good points (on a slightly deforming specimen) are left out."
                 "\nToo large: a mistracked point bends the axes.",
    "min_points": "Points are left out only while MORE than this many remain.\nRecommended: 3 (plane, rigid "
                  "fit); more for a cylinder fit.\nToo small: the pose rests on too few points.\nToo large: bad "
                  "points are never left out.",
    "fallback": "If a point that DEFINES an axis (or the anchor) is left out as bad, the photo is flagged.\n"
                "Off (default): the photo still uses the chosen points for its axes; the report warns.\n"
                "On: that photo's axes come from the anchored rigid fit of the remaining points instead.",
    "cyl_axis": "Which axis of the surface frame runs (about) along the cylinder axis.\ny: e.g. a column -- "
                "the rectified image has the arc length to the right and the height up.\nx: e.g. a beam -- "
                "height (along the axis) to the right, arc length up.",
    "radius_mode": "fit: the radius is found with the axis from the points of the reference photo (needs at "
                   "least 5 points with the tilt fitted, 3 without).\ngiven: type the radius (e.g. the design "
                   "size of the specimen) -- fewer points are needed and a few noisy points cannot change it.",
    "radius": "The cylinder radius, in the length unit of the calibration (used with 'given').",
    "fit_tilt": "On: the cylinder axis may be tilted from the chosen frame axis (2 more unknowns; needs more "
                "points).\nOff: the axis is exactly along the frame axis (y or x) -- choose the primary axis "
                "points along the cylinder axis, e.g. two points on one vertical line of a column.",
    "convex": "Only used when the points cannot tell on which side of the surface the cylinder axis is (e.g. "
              "3 points, two on one line along the axis).\nconvex: the axis is behind the surface as seen from "
              "the cameras -- a column or pipe seen from outside.\nconcave: the axis is in front -- the inside "
              "of a pipe or tank.",
    "ref": "The photo that fixes the shape, the area, the density and the image size (1 = first).\n"
           "Recommended: 1, a photo before loading.",
    "range_mode": "auto: the area is the points' extent in surface coordinates + 'expand' on every side.\n"
                  "manual: type the ranges (from the anchor; a cylinder's arc in degrees, theta = 0 at the "
                  "anchor) -- e.g. to rectify exactly the same area in several tests.",
    "expand": "Extra area on every side, as a fraction of the points' extent (auto area). 0.1 = 10 % more on "
              "every side.\nRecommended: 0.1-0.2 (room for the deformed, moved specimen).\nToo small: parts "
              "of the specimen move out of the rectified image.\nToo large: big images, slow.",
    "factor": "The density of the rectified images: ppx (pixels per unit length) = this factor x the density "
              "of the photos (estimated over the area; shown in the report).\nRecommended: 1.0 (the detail "
              "the photos have) - 1.2.\nToo small: detail of the photos is lost.\nToo large: big images and "
              "no extra detail (the photos do not have it).",
    "cams": "The cameras whose photos are rectified by 'Rectify all photos'. All cameras are used for the "
            "density in any case, so their rectified images are comparable.",
    "preview_cam": "The camera shown in the Rectified / Photo tabs and given at image_out / map1 / map2 (row of "
                   "cam_params, 1 = first).",
    "folder": "Where 'Rectify all photos' writes: a sub-folder per camera (cam1, cam2 ...), files rectf_00001 "
              "... A relative folder is in the project folder.",
    "format": "png / tiff: lossless -- recommended for tracking and DIC.\njpg: small files, but its "
              "compression artefacts disturb sub-pixel tracking.",
    "interp": "How the photo is sampled at the rectified pixels.\nlanczos4: sharpest (recommended; as in the "
              "earlier programs).\ncubic: a little softer.\nlinear: fastest, softest.",
    "workers": "Worker processes for 'Rectify all photos' (each holds about 3 images in memory).\n"
               "Recommended: the number of CPU cores - 1 (computers with little memory: fewer).\nToo small: "
               "slow.\nToo large: no faster than the cores, and more memory.",
}


def _files_per_camera(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [[p for p in value.splitlines() if p.strip()]] if "\n" in value else [[value]]
    items = list(value)
    if items and all(isinstance(x, str) for x in items):
        return [items]
    return [list(x) if x is not None else [] for x in items]


class MetricRectificationNode(BaseNode):
    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "metric_rectification"
    DISPLAY_NAME = "Metric Rectification"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("rectification", "metric", "surface", "unwrap", "unroll", "flatten", "cylinder", "remap",
                       "DIC", "strain")
    NODE_WIDTH = 230
    NODE_HEIGHT = 120
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        V = tk.StringVar
        self._v = {"shape": V(value="plane"), "anchor": V(value="P1"), "primary": V(value="x"),
                   "p_from": V(value="P1"), "p_to": V(value="P3"), "s_from": V(value="P1"), "s_to": V(value="P2"),
                   "correction": V(value="keep primary"), "mode": V(value="axes"), "threshold": V(value="0"),
                   "min_points": V(value="3"), "cyl_axis": V(value="y"), "radius_mode": V(value="fit"),
                   "radius": V(value=""), "convex": V(value="convex"), "range_mode": V(value="auto"),
                   "r1a": V(value=""), "r1b": V(value=""), "r2a": V(value=""), "r2b": V(value=""),
                   "expand": V(value="0.1"), "factor": V(value="1.0"), "ref": V(value="1"),
                   "preview_cam": V(value="1"), "folder": V(value="rectified"), "format": V(value="png"),
                   "interp": V(value="lanczos4"), "workers": V(value=str(max(1, (os.cpu_count() or 2) - 1)))}
        self._fallback = tk.BooleanVar(value=False)
        self._fit_tilt = tk.BooleanVar(value=True)
        self._cam_on: dict = {}                       # camera index -> BooleanVar (rectify it)
        self._cams: list = []                         # (K, D, rvec, tvec, size)
        self._pts = None                              # (S, N, 3)
        self._frame = 0
        self._image = None
        self._files_in: list = []
        self._out_files: list = []
        self._geo = None                              # {ref, model, g, est, poses, ref_i}
        self._map_cache: dict = {}
        self._report = ""
        self._batch = None                            # the running 'Rectify all photos'
        self._status_var = tk.StringVar(value="connect cam_params and points")
        self._insp = {}

    # ── pins ──────────────────────────────────────────────────────────────
    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("cam_params", PinType.ARRAY, "camParams"),
                    PinDef("points", PinType.ARRAY, "points"),
                    PinDef("frame", PinType.SCALAR, "frame", optional=True),
                    PinDef("image", PinType.IMAGE, "image", optional=True),
                    PinDef("files", PinType.ANY, "files", optional=True)],
            outputs=[PinDef("image_out", PinType.IMAGE, "imageOut"),
                     PinDef("map1", PinType.ARRAY, "map1"), PinDef("map2", PinType.ARRAY, "map2"),
                     PinDef("rect_params", PinType.ARRAY, "rectParams"),
                     PinDef("pose", PinType.ARRAY, "pose"), PinDef("residual", PinType.ARRAY, "residual"),
                     PinDef("flags", PinType.ARRAY, "flags"), PinDef("files", PinType.ANY, "files")])

    def get_help_text(self) -> str:
        return HELP_TEXT

    # ── settings ──────────────────────────────────────────────────────────
    @staticmethod
    def _idx(text: str) -> int:
        return int(str(text).strip().lstrip("Pp")) - 1

    def _settings(self) -> dict:
        v = self._v
        corr = {"keep primary": "primary", "keep the other": "secondary", "split": "split"}[v["correction"].get()]
        return {"anchor": self._idx(v["anchor"].get()), "primary": v["primary"].get(),
                "ppair": (self._idx(v["p_from"].get()), self._idx(v["p_to"].get())),
                "spair": (self._idx(v["s_from"].get()), self._idx(v["s_to"].get())), "correction": corr}

    def _num(self, key, cast=float):
        return cast(float(self._v[key].get()))

    def _selected_cams(self) -> list:
        return [k for k in range(len(self._cams)) if self._cam_on.get(k) is None or self._cam_on[k].get()]

    def _range_labels(self) -> tuple:
        if self._v["shape"].get() != "cylinder":
            return ("x from", "to", "y from", "to")
        arc = ("theta from (deg)", "to")
        h = ("h from", "to")
        return arc + h if self._v["cyl_axis"].get() == "y" else h + arc

    # ── geometry ──────────────────────────────────────────────────────────
    def _model(self, ref) -> tuple:
        """(surface model, report lines) from the reference photo."""
        if self._v["shape"].get() != "cylinder":
            q = ref["q"]
            ok = np.all(np.isfinite(q), axis=1)
            off = np.abs(q[ok, 2])
            return re_.PlaneModel(), ([f"plane: points off the plane (reference photo) largest {off.max():.4g}"]
                                      if ok.sum() > 3 else [])
        radius = None
        if self._v["radius_mode"].get() == "given":
            radius = self._num("radius")
            if not radius > 0:
                raise ValueError("type the cylinder radius (more than 0), or choose 'fit'")
        m, rms = re_.fit_cylinder(ref["q"], self._v["cyl_axis"].get(), radius, bool(self._fit_tilt.get()),
                                  convex=self._v["convex"].get() == "convex")
        d = m.distance(ref["q"])
        return m, [f"{m.describe()}; fit rms {rms:.4g}, largest point distance {np.nanmax(d):.4g}"]

    def _roi(self, ref, model) -> tuple:
        if self._v["range_mode"].get() != "manual":
            return re_.roi_from_points(ref["q"], max(0.0, self._num("expand")), model)
        try:
            r = [float(self._v[k].get()) for k in ("r1a", "r1b", "r2a", "r2b")]
        except ValueError:
            raise ValueError("manual area: type all four range values (numbers)")
        if model.shape == "cylinder":                       # the arc range is in degrees
            arc = (0, 1) if model.axis_along == "y" else (2, 3)
            for k in arc:
                r[k] = math.radians(r[k]) * model.radius
        x0, x1, y0, y1 = r
        if not (x0 < x1 and y0 < y1):
            raise ValueError("manual area: each range needs 'from' < 'to'")
        return (min(x0, 0.0), max(x1, 0.0), min(y0, 0.0), max(y1, 0.0))   # the anchor is always inside

    def _build_geometry(self) -> None:
        """Reference setup, shape, area, density and the pose of every photo;
        the report. Raises ValueError with a message."""
        S, N = self._pts.shape[:2]
        st = self._settings()
        for k in [st["anchor"], *st["ppair"], *st["spair"]]:
            if not 0 <= k < N:
                raise ValueError(f"P{k + 1} does not exist: the points input has {N} points")
        ref_i = min(max(self._num("ref", int) - 1, 0), S - 1)
        ref = re_.setup_reference(self._pts[ref_i], st)
        model, mlines = self._model(ref)
        roi = self._roi(ref, model)
        O0 = self._pts[ref_i][st["anchor"]]
        # ALL cameras: the density must not depend on which ones are rectified (they must be comparable)
        est = re_.estimate_ppx(O0, ref["R0"], roi, [c[:4] for c in self._cams], model)
        ppx = est * max(self._num("factor"), 1e-6)
        g = re_.grid(roi, ppx)
        mode = "rigid" if self._v["mode"].get().startswith("anchored") else "axes"
        thr, mn = self._num("threshold"), self._num("min_points", int)
        poses = [re_.pose_for_photo(self._pts[s], ref, mode, thr, mn, bool(self._fallback.get())) for s in range(S)]
        lines = [f"reference photo {ref_i + 1}; " + mlines[0] if mlines else f"reference photo {ref_i + 1}",
                 f"estimated density {est:.4g} px per unit length; ppx = {ppx:.4g} (1 px = {1 / ppx:.4g} units)",
                 f"rectified image {g['W']} x {g['H']} px (~{g['W'] * g['H'] * 3 / 1e6:.0f} MB per colour image); "
                 f"anchor P{st['anchor'] + 1} at pixel ({g['col0']}, {g['row0']})",
                 f"area (surface coordinates from the anchor): {g['roi'][0]:.4g} .. {g['roi'][1]:.4g} by "
                 f"{g['roi'][2]:.4g} .. {g['roi'][3]:.4g}"]
        p0 = poses[ref_i]
        for k in self._selected_cams():
            if p0["R"] is not None and not re_.faces_camera(p0["O"], p0["R"], self._cams[k], model):
                lines.append(f"WARNING camera {k + 1} sees the surface from the other side: its image is MIRRORED "
                             f"-- swap the points of the two axes")
        for s, p in enumerate(poses):
            if p["excluded"] or p["warnings"]:
                ex = ", ".join(f"P{i + 1}" for i in p["excluded"])
                lines.append(f"photo {s + 1}: " + (f"left out {ex}; " if ex else "") + "; ".join(p["warnings"]))
        res = np.array([p["residual"] for p in poses])
        if np.any(np.isfinite(res)):
            lines.append(f"point residuals: largest {np.nanmax(res):.4g}, median {np.nanmedian(res):.3g}")
        self._geo = {"ref": ref, "model": model, "g": g, "est": est, "poses": poses, "ref_i": ref_i}
        self._map_cache = {}
        self._report = "\n".join(lines)

    def _maps(self, s: int, k: int):
        key = (s, k)
        if key not in self._map_cache:
            p = self._geo["poses"][s]
            if p["O"] is None:
                return None
            if len(self._map_cache) > 4:
                self._map_cache.clear()
            self._map_cache[key] = re_.remap_maps(p["O"], p["R"], self._geo["g"], self._cams[k],
                                                  model=self._geo["model"])
        return self._map_cache[key]

    def _photo_index(self) -> int:
        return min(max(self._frame, 0), len(self._pts) - 1) if self._pts is not None else 0

    # ── compute ───────────────────────────────────────────────────────────
    def compute(self, inputs: dict) -> dict:
        rows = cp.split(inputs.get("cam_params"))
        self._cams = [(c["K"], c["D"], c["rvec"], c["tvec"], c["size"]) for c in
                      (cp.unpack(r) if r is not None else None for r in rows) if c is not None
                      and c["rvec"] is not None]
        for k in range(len(self._cams)):
            self._cam_on.setdefault(k, tk.BooleanVar(value=(k == 0)))
        pts = inputs.get("points")
        self._pts = None if pts is None else np.asarray(pts, np.float64).reshape(-1, *np.shape(pts)[-2:])
        fr = inputs.get("frame")
        self._frame = 0 if fr is None else int(round(float(fr))) - 1
        self._image = inputs.get("image")
        self._files_in = _files_per_camera(inputs.get("files"))
        return self._recompute()

    def _recompute(self) -> dict:
        self._geo = None
        if not self._cams or self._pts is None or self._pts.shape[-1] != 3:
            self._status_var.set("connect cam_params (with poses) and points (N, 3) / (S, N, 3)")
            self._report = ""
            self._refresh_views()
            return {}
        try:
            self._build_geometry()
        except (ValueError, KeyError, IndexError) as e:
            self._status_var.set(f"error: {e}")
            self._report = str(e)
            self._refresh_views()
            return {}
        g, poses, model = self._geo["g"], self._geo["poses"], self._geo["model"]
        out = {"rect_params": re_.rect_params(g, model.shape, model.radius),
               "pose": np.array([self._pose44(p) for p in poses]),
               "residual": np.array([p["residual"] for p in poses]),
               "flags": np.array([1.0 if p["flagged"] else 0.0 for p in poses])}
        s, k = self._photo_index(), self._preview_cam()
        if self._image is not None and k is not None:
            m = self._maps(s, k)
            if m is not None:
                out["map1"], out["map2"] = m
                out["image_out"] = cv2.remap(np.asarray(self._image), m[0], m[1], INTERP[self._v["interp"].get()])
        if self._out_files:
            out["files"] = self._out_files[0] if len(self._out_files) == 1 else self._out_files
        if self._batch is None:
            n_flag = int(out["flags"].sum())
            self._status_var.set(f"{model.shape}, {g['W']} x {g['H']} px, ppx {g['ppx']:.3g}, {len(poses)} "
                                 f"photo(s)" + (f", {n_flag} flagged" if n_flag else ""))
        self._refresh_views()
        return out

    @staticmethod
    def _pose44(p) -> np.ndarray:
        M = np.full((4, 4), np.nan)
        if p["O"] is not None:
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = p["R"], p["O"]
        return M

    def _preview_cam(self):
        try:
            k = self._num("preview_cam", int) - 1
        except ValueError:
            k = 0
        return k if 0 <= k < len(self._cams) else (0 if self._cams else None)

    # ── batch: rectify all photos (worker processes, in the background) ───
    def _on_rectify_all(self) -> None:
        if self._batch is not None:
            return
        if self._geo is None:
            messagebox.showinfo("Rectify all photos", "Connect cam_params and points first (see the report).",
                                parent=self._dlg_parent())
            return
        cams, files = self._selected_cams(), self._files_in
        if not cams or any(k >= len(files) or not files[k] for k in cams):
            messagebox.showinfo("Rectify all photos", "Tick the camera(s) to rectify and connect their photo files "
                                "('files': a list per camera, in camera order).", parent=self._dlg_parent())
            return
        S = len(self._geo["poses"])
        n = min(len(files[k]) for k in cams)
        if S not in (1, n):
            messagebox.showerror("Rectify all photos", f"{S} sets of points but {n} photos per camera: give one "
                                 f"set for all photos or one per photo.", parent=self._dlg_parent())
            return
        try:
            workers = max(1, self._num("workers", int))
        except ValueError:
            workers = max(1, (os.cpu_count() or 2) - 1)
        base = self._v["folder"].get().strip() or "rectified"
        proj = get_project_directory()
        folder = base if os.path.isabs(base) or proj is None else os.path.join(str(proj), base)
        fmt, interp = self._v["format"].get(), INTERP[self._v["interp"].get()]
        geo = self._geo
        tasks, slots = [], []
        for c, k in enumerate(cams):
            pairs = [(files[k][s], os.path.join(folder, f"cam{k + 1}", f"rectf_{s + 1:05d}.{fmt}")) for s in range(n)]
            if S == 1:                                 # one pose: a process computes the map once for its share
                chunk = max(1, math.ceil(n / max(1, workers // len(cams))))
                groups = [list(range(a, min(n, a + chunk))) for a in range(0, n, chunk)]
            else:
                groups = [[s] for s in range(n)]
            for grp in groups:
                p = geo["poses"][0 if S == 1 else grp[0]]
                if p["O"] is None:
                    continue
                tasks.append({"O": p["O"], "R": p["R"], "g": geo["g"], "cam": self._cams[k], "model": geo["model"],
                              "interp": interp, "pairs": [pairs[s] for s in grp]})
                slots.append((c, grp))
        pool, futures = ce.start_worker_pool(min(workers, len(tasks)) or 1, tasks, re_.rectify_task)
        self._batch = {"pool": pool, "futures": futures, "slots": slots, "cams": cams, "n": n,
                       "out": [[""] * n for _ in cams], "errors": [], "t0": time.monotonic(),
                       "total": sum(len(t["pairs"]) for t in tasks), "done": 0, "workers": min(workers, len(tasks))}
        self._set_batch_ui(True)
        self._poll_batch()

    def _poll_batch(self) -> None:
        b = self._batch
        if b is None:
            return
        for i, f in enumerate(b["futures"]):
            if f is None or not f.done():
                continue
            b["futures"][i] = None
            c, grp = b["slots"][i]
            try:
                for s, (path, err) in zip(grp, f.result()):
                    b["out"][c][s] = "" if err else path
                    if err:
                        b["errors"].append(f"camera {b['cams'][c] + 1}: {err}")
            except Exception as e:                       # a worker crashed (e.g. out of memory)
                b["errors"].append(f"{type(e).__name__}: {e}")
            b["done"] += len(grp)
        el = time.monotonic() - b["t0"]
        left = el / b["done"] * (b["total"] - b["done"]) if b["done"] else None
        text = (f"rectifying {b['done']} / {b['total']} photos ({b['workers']} processes), {el:.0f} s"
                + (f", ~{left:.0f} s left" if left is not None else ""))
        self._status_var.set(text)
        self._batch_progress(text)
        if any(f is not None for f in b["futures"]):
            try:
                self.canvas.after(300, self._poll_batch)
            except tk.TclError:
                pass
            return
        b["pool"].shutdown(wait=False)
        self._finish_batch(cancelled=False)

    def _on_cancel_batch(self) -> None:
        b = self._batch
        if b is None:
            return
        b["pool"].shutdown(wait=False, cancel_futures=True)
        self._finish_batch(cancelled=True)

    def _finish_batch(self, cancelled: bool) -> None:
        b, self._batch = self._batch, None
        self._out_files = [list(x) for x in b["out"]]
        el = time.monotonic() - b["t0"]
        msg = (f"{'cancelled after' if cancelled else 'done:'} {b['done']} / {b['total']} photos rectified in "
               f"{el:.0f} s" + (f"; {len(b['errors'])} failed" if b["errors"] else ""))
        self._report = msg + "".join(f"\n  {e}" for e in b["errors"][:20]) + "\n" + self._report
        self._status_var.set(msg)
        self._set_batch_ui(False)
        self._batch_progress(msg)
        self._refresh_views()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def _set_batch_ui(self, running: bool) -> None:
        for key, state in (("run_btn", "disabled" if running else "normal"),
                           ("cancel_btn", "normal" if running else "disabled")):
            w = self._insp.get(key)
            if w is not None:
                try:
                    w.configure(state=state)
                except tk.TclError:
                    pass

    def _batch_progress(self, text: str) -> None:
        var = self._insp.get("batch_var")
        bar = self._insp.get("batch_bar")
        b = self._batch
        try:
            if var is not None:
                var.set(text)
            if bar is not None:
                bar.configure(maximum=max(1, b["total"]) if b else 1, value=b["done"] if b else 0)
        except tk.TclError:
            pass

    def on_destroy(self) -> None:
        if self._batch is not None:
            self._batch["pool"].shutdown(wait=False, cancel_futures=True)
            self._batch = None
        super().on_destroy()

    def _dlg_parent(self):
        w = getattr(self, "_inspector_win", None)
        try:
            if w is not None and w.winfo_exists():
                return w
        except tk.TclError:
            pass
        return self.canvas.winfo_toplevel()

    # ── node face ─────────────────────────────────────────────────────────
    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#eef6ff", outline="#3a6ea5",
                                                  width=2, tags=(self.node_id, "node_body"))
        self._title = self.canvas.create_text(x + w / 2, y + 14, text=self.DISPLAY_NAME, font=("Arial", 9, "bold"),
                                              tags=(self.node_id, "node_title"))
        self._face = self.canvas.create_text(x + w / 2, y + h / 2 + 8, text="", font=("Arial", 8), width=w - 16,
                                             tags=(self.node_id, "node_text"))
        self._status_var.trace_add("write", lambda *_a: self._update_face())

    def _update_face(self) -> None:
        try:
            self.canvas.itemconfigure(self._face, text=self._status_var.get())
        except (tk.TclError, AttributeError):
            pass

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        self._insp = {}
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left_outer, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(left_outer, width=470)
        pane.add(right)
        cv = tk.Canvas(left_outer, highlightthickness=0)
        sb = ttk.Scrollbar(left_outer, orient="vertical", command=cv.yview)
        left = tk.Frame(cv)
        left.bind("<Configure>", lambda _e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=left, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        v = self._v
        names = [f"P{i + 1}" for i in range(self._pts.shape[1] if self._pts is not None else 6)]

        def row(parent_, label, key):
            f = tk.Frame(parent_)
            f.pack(fill="x", pady=1)
            lb = tk.Label(f, text=label, font=("Arial", 8), width=15, anchor="w")
            lb.pack(side="left")
            if key:
                add_tooltip(lb, TIPS[key])
            return f

        def combo(f, key, values, width, tip_key=None):
            c = ttk.Combobox(f, textvariable=v[key], values=values, width=width, state="readonly")
            c.pack(side="left", padx=1)
            c.bind("<<ComboboxSelected>>", lambda _e: self._on_setting())
            add_tooltip(c, TIPS[tip_key or key])
            return c

        def entry(f, key, width, tip_key=None):
            e = tk.Entry(f, textvariable=v[key], width=width, justify="right")
            e.pack(side="left", padx=1)
            e.bind("<Return>", lambda _e: self._on_setting())
            e.bind("<FocusOut>", lambda _e: self._on_setting())
            add_tooltip(e, TIPS[tip_key or key])
            return e

        def lab(f, text, key):
            w = tk.Label(f, text=text, font=("Arial", 8))
            w.pack(side="left")
            add_tooltip(w, TIPS[key])

        box = tk.LabelFrame(left, text="Surface and axes", font=("Arial", 8, "bold"), padx=4, pady=2)
        box.pack(fill="x", padx=4, pady=2)
        combo(row(box, "shape", "shape"), "shape", ("plane", "cylinder"), 10)
        combo(row(box, "anchor", "anchor"), "anchor", names, 5)
        f = row(box, "primary axis", "primary")
        combo(f, "primary", ("x", "y"), 3)
        lab(f, " from", "p_from")
        combo(f, "p_from", names, 4)
        lab(f, "to", "p_to")
        combo(f, "p_to", names, 4)
        f = row(box, "other axis", "s_to")
        lab(f, "      from", "s_from")
        combo(f, "s_from", names, 4)
        lab(f, "to", "s_to")
        combo(f, "s_to", names, 4)
        combo(row(box, "correction", "correction"), "correction", ("keep primary", "keep the other", "split"), 14)
        combo(row(box, "pose of a photo", "mode"), "mode", ("axes", "anchored rigid fit"), 18)
        f = row(box, "bad points", "threshold")
        lab(f, "leave out above", "threshold")
        entry(f, "threshold", 6)
        lab(f, " min points", "min_points")
        entry(f, "min_points", 3)
        cb = tk.Checkbutton(row(box, "", None), text="fallback: axis point left out -> anchored rigid fit",
                            variable=self._fallback, font=("Arial", 8), command=self._on_setting)
        cb.pack(side="left")
        add_tooltip(cb, TIPS["fallback"])

        box = tk.LabelFrame(left, text="Cylinder (shape = cylinder)", font=("Arial", 8, "bold"), padx=4, pady=2)
        box.pack(fill="x", padx=4, pady=2)
        combo(row(box, "axis along", "cyl_axis"), "cyl_axis", ("y", "x"), 3)
        f = row(box, "radius", "radius_mode")
        combo(f, "radius_mode", ("fit", "given"), 6)
        entry(f, "radius", 8)
        f = row(box, "", None)
        cb = tk.Checkbutton(f, text="fit the axis tilt", variable=self._fit_tilt, font=("Arial", 8),
                            command=self._on_setting)
        cb.pack(side="left")
        add_tooltip(cb, TIPS["fit_tilt"])
        combo(f, "convex", ("convex", "concave"), 8)

        box = tk.LabelFrame(left, text="Area and density (fixed for all photos)", font=("Arial", 8, "bold"),
                            padx=4, pady=2)
        box.pack(fill="x", padx=4, pady=2)
        entry(row(box, "reference photo", "ref"), "ref", 5)
        f = row(box, "area", "range_mode")
        combo(f, "range_mode", ("auto", "manual"), 7)
        lab(f, " expand", "expand")
        entry(f, "expand", 6)
        self._insp["range_labels"] = []
        for keys in (("r1a", "r1b"), ("r2a", "r2b")):
            f = row(box, "", None)
            for key in keys:
                lb = tk.Label(f, text="", font=("Arial", 8), width=15, anchor="e")
                lb.pack(side="left")
                add_tooltip(lb, TIPS["range_mode"])
                self._insp["range_labels"].append(lb)
                entry(f, key, 8, "range_mode")
        entry(row(box, "density factor", "factor"), "factor", 6)

        box = tk.LabelFrame(left, text="Cameras and output", font=("Arial", 8, "bold"), padx=4, pady=2)
        box.pack(fill="x", padx=4, pady=2)
        f = row(box, "rectify", "cams")
        for k in range(len(self._cams)):
            ch = tk.Checkbutton(f, text=f"camera {k + 1}", variable=self._cam_on[k], font=("Arial", 8),
                                command=self._on_setting)
            ch.pack(side="left")
            add_tooltip(ch, TIPS["cams"])
        entry(row(box, "preview camera", "preview_cam"), "preview_cam", 3)
        f = row(box, "folder / format", "folder")
        entry(f, "folder", 18)
        combo(f, "format", FORMATS, 5)
        f = row(box, "interpolation", "interp")
        combo(f, "interp", tuple(INTERP), 9)
        lab(f, "  processes", "workers")
        entry(f, "workers", 3)
        f = tk.Frame(box)
        f.pack(fill="x", pady=(4, 2))
        b = tk.Button(f, text="Rectify all photos", font=("Arial", 9, "bold"), bg="#dbeafe",
                      command=self._on_rectify_all)
        b.pack(side="left")
        add_tooltip(b, "Rectify every photo of the ticked cameras into the folder, in the BACKGROUND with worker "
                       "processes: the progress is shown here and on the node; you can go on working, close this "
                       "window or press Cancel. 'files' then gives the rectified files, e.g. to Mesh Template "
                       "Track.")
        self._insp["run_btn"] = b
        b = tk.Button(f, text="Cancel", font=("Arial", 8), command=self._on_cancel_batch, state="disabled")
        b.pack(side="left", padx=4)
        add_tooltip(b, "Stop 'Rectify all photos'; the photos finished so far are kept.")
        self._insp["cancel_btn"] = b
        self._insp["batch_var"] = tk.StringVar(value="")
        bar = ttk.Progressbar(box, length=300)
        bar.pack(fill="x")
        self._insp["batch_bar"] = bar
        tk.Label(box, textvariable=self._insp["batch_var"], font=("Arial", 8), fg="#334455", anchor="w").pack(fill="x")

        self._insp["report"] = tk.Text(left, height=12, width=60, font=("Consolas", 8), wrap="word")
        self._insp["report"].pack(fill="both", expand=True, padx=4, pady=2)
        add_tooltip(self._insp["report"], "The shape (radius, fit quality), the density, the image size, the "
                                          "anchor pixel, warnings and the points left out of each photo.")

        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        t3 = tk.Frame(nb)
        nb.add(t3, text="3D")
        self._persp = tk.DoubleVar(value=0.3)
        self._v3 = View3D(t3, self._persp)
        self._v3.canvas.pack(fill="both", expand=True)
        add_tooltip(self._v3.canvas, "The shown photo: its points (the anchor red), the surface axes (x red, y "
                                     "green, z blue) at the anchor, the area to rectify (orange; a cylinder with "
                                     "its lines) and the cameras. left-drag = rotate, right-drag = pan, wheel = zoom.")
        for title, key, tip in (("Rectified", "iv_rect", "The rectified shown photo of the preview camera; the "
                                 "anchor is circled (it stays on this pixel in every photo)."),
                                ("Photo", "iv_photo", "The shown photo of the preview camera with the points and "
                                 "the border of the area to rectify.")):
            t = tk.Frame(nb)
            nb.add(t, text=title)
            iv = ImageView(t, lambda *_a: None, lambda *_a: None, lambda *_a: None)
            iv.canvas.pack(fill="both", expand=True)
            add_tooltip(iv.canvas, tip + " wheel = zoom, drag = pan.")
            self._insp[key] = iv
        self._insp["iv_rect"].draw_overlay = self._draw_rect_overlay
        self._insp["iv_photo"].draw_overlay = self._draw_photo_overlay
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._refresh_views())
        self._insp["nb"] = nb
        self._set_batch_ui(self._batch is not None)
        self._refresh_views()

    def _on_setting(self) -> None:
        self._recompute()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def close_inspector(self) -> None:
        self._insp = {}
        self._v3 = None
        super().close_inspector()

    # ── previews ──────────────────────────────────────────────────────────
    def _refresh_views(self) -> None:
        if not self._insp:
            return
        try:
            for lb, text in zip(self._insp.get("range_labels", []), self._range_labels()):
                lb.configure(text=text)
            rep = self._insp["report"]
            rep.delete("1.0", tk.END)
            rep.insert("1.0", self._report or self._status_var.get())
            tab = self._insp["nb"].tab(self._insp["nb"].select(), "text")
        except tk.TclError:
            return
        if tab == "3D":
            self._v3.set_scene(self._scene(), refit=True)
        elif tab == "Rectified":
            self._insp["iv_rect"].set_image(self._rect_preview())
        else:
            self._insp["iv_photo"].set_image(self._shown_photo())

    def _scene(self) -> list:
        if self._geo is None:
            return []
        s = self._photo_index()
        X = self._pts[s]
        p, g, model = self._geo["poses"][s], self._geo["g"], self._geo["model"]
        ok = np.all(np.isfinite(X), axis=1)
        ext = float(np.ptp(X[ok], axis=0).max()) if ok.sum() > 1 else 1.0
        a = self._geo["ref"]["anchor"]
        scene = [("dot", X[ok], "#1f6fd6", 4), ("dot", X[a:a + 1], "#d62728", 6)]
        scene += [("text", X[i], f"P{i + 1}", "#333333") for i in range(len(X)) if ok[i]]
        if p["O"] is not None:
            scene += axes_lines(p["O"], 0.25 * ext, R=p["R"])
            scene.append(("line", re_.roi_outline(p["O"], p["R"], g["roi"], model), "#ff9f1a", 2))
            if model.shape == "cylinder":                  # a few lines of the surface
                x0, x1, y0, y1 = g["roi"]
                for t in np.linspace(0, 1, 5)[1:-1]:
                    for a1, a2 in ((np.linspace(x0, x1, 40), np.full(40, y0 + t * (y1 - y0))),
                                   (np.full(40, x0 + t * (x1 - x0)), np.linspace(y0, y1, 40))):
                        scene.append(("line", re_.to_world(p["O"], p["R"], model.local(a1, a2)), "#f6c58f", 1))
        for cam in self._cams:
            R, _ = cv2.Rodrigues(np.asarray(cam[2], float))
            if cam[4] is not None:
                scene += frustum_lines(R, cam[3], cam[0], cam[4], 0.3 * ext, "#6a3f9e", 1)
        return scene

    def _shown_photo(self):
        k, s = self._preview_cam(), self._photo_index()
        if self._image is not None:
            return np.asarray(self._image)
        if k is not None and k < len(self._files_in) and s < len(self._files_in[k]):
            img = cv2.imdecode(np.fromfile(self._files_in[k][s], np.uint8), cv2.IMREAD_COLOR)
            return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    def _rect_preview(self):
        img, k = self._shown_photo(), self._preview_cam()
        if self._geo is None or img is None or k is None:
            return None
        m = self._maps(self._photo_index(), k)
        return None if m is None else cv2.remap(img, m[0], m[1], cv2.INTER_LINEAR)

    def _draw_rect_overlay(self, iv) -> None:
        if self._geo is None or iv.view is None:
            return
        g = self._geo["g"]
        X, Y = iv.to_screen(g["col0"], g["row0"])
        iv.canvas.create_oval(X - 8, Y - 8, X + 8, Y + 8, outline="#ff3b30", width=2, tags="ov")
        iv.canvas.create_text(X + 10, Y - 10, text="anchor", anchor="sw", fill="#ff3b30", tags="ov")

    def _draw_photo_overlay(self, iv) -> None:
        k, s = self._preview_cam(), self._photo_index()
        if self._geo is None or iv.view is None or k is None:
            return
        p = self._geo["poses"][s]
        K, D, rv, tv, _sz = self._cams[k]
        rv, tv = np.asarray(rv, float), np.asarray(tv, float)
        if p["O"] is not None:
            line = re_.roi_outline(p["O"], p["R"], self._geo["g"]["roi"], self._geo["model"])
            uv, _ = cv2.projectPoints(line, rv, tv, K, D)
            pts = [iv.to_screen(*q) for q in uv.reshape(-1, 2)]
            iv.canvas.create_line(*[c for q in pts + pts[:1] for c in q], fill="#ff9f1a", width=2, tags="ov")
        P = self._pts[s]
        okp = np.all(np.isfinite(P), axis=1)
        if okp.any():
            uv, _ = cv2.projectPoints(P[okp], rv, tv, K, D)
            for i, q in zip(np.flatnonzero(okp), uv.reshape(-1, 2)):
                x, y = iv.to_screen(*q)
                iv.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#00e5ff", width=2, tags="ov")
                iv.canvas.create_text(x + 7, y - 7, text=f"P{i + 1}", anchor="sw", fill="#00e5ff", tags="ov")

    # ── project ───────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        return {"settings": {k: v.get() for k, v in self._v.items()}, "fallback": bool(self._fallback.get()),
                "fit_tilt": bool(self._fit_tilt.get()),
                "cameras": {str(k): bool(v.get()) for k, v in self._cam_on.items()},
                "out_files": self._out_files}

    def set_params(self, params: dict) -> None:
        for k, val in (params.get("settings") or {}).items():
            if k in self._v:
                self._v[k].set(str(val))
        self._fallback.set(bool(params.get("fallback", False)))
        self._fit_tilt.set(bool(params.get("fit_tilt", True)))
        for k, on in (params.get("cameras") or {}).items():
            self._cam_on[int(k)] = tk.BooleanVar(value=bool(on))
        self._out_files = [list(x) for x in params.get("out_files") or []]
