# node_editor/nodes/camera_calibration2_node.py
"""
Camera Calibration 2: the Camera Calibration node for SEVERAL cameras.

Why
---
Image measurement usually uses two or more cameras looking at the same
scene (stereo / multi-view triangulation). Each camera needs its own
intrinsics (camera matrix, distortion) and its own pose -- but all poses
must be given in ONE common world frame, and the control points that define
that frame (surveyed targets, a building's corners, ...) are the same for
every camera. With one Camera Calibration node per camera the point
coordinates had to be typed and kept in sync N times, and every camera
needed four links (cmat, dvec, rvec, tvec) to every downstream node.

What is shared, what is per camera
----------------------------------
  * Points table: a row WITH object coordinates (X / Y / Z) is a 3D point of
    the common world; its name and X, Y, Z are shared by all cameras (edit
    them in any camera). Its image point (u, v), 'line', 'weight' and 'use'
    belong to the camera: a point a camera does not see simply has no
    image point there. Rows WITHOUT X / Y / Z (image-only points of straight
    lines) belong to one camera only.
  * Grids are shared (the same world grid drawn into every camera).
  * The 3D view, 'points' mode, draws every camera that has a pose in the
    points (world) frame together, with all points.
  * Everything else -- the image, chessboard images and detections, solve
    settings, result, manual adjustment, undistortion, sensitivity runs and
    the run list -- is per camera: choose the camera with the selector at
    the top. Each camera is solved on its own (cameras are not coupled,
    except through the shared object coordinates).

Implementation: the node IS a CameraCalibrationNode whose per-camera state
(the attributes listed in _DATA_KEYS / _SETTING_KEYS) is swapped in and out
when the camera changes (_as_camera); the inspector is rebuilt for the
chosen camera. Background jobs (Solve, detection, sensitivity, settings
search) belong to the shown camera, so the camera cannot change while one
runs.

Pins: list inputs (one entry per camera, or one value for camera 1) and one
camera-parameter pin per node, 'camParams' (node_editor/cam_params.py):
[w, h, rvec(3), tvec(3), camera matrix(9, row-major), distortion(n)] per
camera, one row per camera.
"""

from __future__ import annotations

import contextlib
import math
import types
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
import numpy as np

from node_editor import cam_params as cp
from node_editor.calib_engine import run_plan
from node_editor.calib_detect_ui import DetectMixin
from node_editor.calib_network_ui import NetworkMixin
from node_editor.nodes.camera_calibration_node import (
    HELP_TEXT as HELP_TEXT_1, KIND_COLORS, CameraCalibrationNode, Sheet, axes_lines, axis_segment, classify_row,
    frustum_lines, new_row)
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.tooltip import add_tooltip

CAMERA_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf")

_V1_BODY = "QUICK START" + HELP_TEXT_1.split("QUICK START", 1)[1].split("INPUT PINS", 1)[0]

HELP_TEXT = """\
Camera Calibration 2 (several cameras)
======================================
The Camera Calibration node for a multi-camera measurement: one node holds
every camera. Choose the camera with the selector at the top of the
inspector; 'Add camera' / 'Remove' / 'Rename' manage the list.

SHARED BY ALL CAMERAS
  Points with X / Y / Z: name and X, Y, Z are the same in every camera --
    they are the world (global) coordinates. Add / delete / edit such a row
    in any camera and the others follow. u, v (the image point), line,
    weight and use are per camera: a point a camera does not see has no
    image point there (it is simply not used).
  Points WITHOUT X / Y / Z (image-only points of straight lines) belong to
    the camera they were made in.
  Grids (Grids tab).
  3D view, 'points image (object frame)': ALL cameras that have a pose in
    the points (world) frame, with all points; the selected camera thick.

PER CAMERA (selector at the top)
  Points (image points), Chessboard, Solve, Adjust, Image, Errors,
  Undistort, Sensitivity, Runs. Each camera is solved on its own;
  'Solve all' solves every camera, one after the other, with its settings.
  The camera cannot be changed while a Solve, detection, sensitivity run
  or settings search of the shown camera is running.

INPUT PINS (one value = camera 1; a list -- or an array with a leading
camera axis -- = one entry per camera; CONVENTIONS.md "Several cameras")
  images        image(s)
  obj_pts       object points (N, 3), NaN = unknown. ONE array is used for
                every camera (the shared points); a list gives one per camera.
  img_pts       image points (N, 2) per camera, e.g. (C, N, 2); NaN = not
                seen by that camera
                'From input pins' / 'Follow input pins': rows are matched by
                name P001, P002 ... (row k of the arrays); shared rows that
                are not in the arrays are kept as they are.
  files         chessboard image files: a list of paths (camera 1) or a list
                of such lists (one per camera)
  camParams in  initial cameras (camParams, see below), for 'Input
                cmat/dvec -> initial' in the Solve tab
  The camera list grows to the longest input list (it never shrinks by itself).

OUTPUT PINS
  camParams (n_cameras, 17 + n)   one row per camera:
     [0] w  [1] h  [2:5] rvec  [5:8] tvec  [8:17] camera matrix (row-major)
     [17:] distortion (zero-padded to the longest model of all cameras)
     rvec / tvec = the pose of each camera's world-frame view (OpenCV:
     X_camera = R(rvec) X_world + tvec). A NaN row = a camera without result.
     'Camera Params Convert' splits it into imgSize, rvec, tvec, cmat, dvec.
  RMS (n,), RMS types (n, 4)      per camera ([point, ?, line, chessboard])
  objPtss, imgPtss, prjPtss, ptErrs        lists, one entry per camera, as
  cbRvecs, cbTvecs, cbErrs,                the Camera Calibration node's
  cbObjPtss, cbImgPtss                     obj_pts ... cb_img_pts (None = none)

DETECT (common points found automatically; shared tab)
  ArUco markers: printed markers with an ID -- the same marker in every
    camera, never mismatched. 'Detect ArUco (all cameras)' looks for them in
    every camera's points image (dictionary as printed on the sheet); each
    marker's centre (diagonal intersection) or its 4 corners becomes a
    shared row ARUCO_4X4_50_ID7 (_C1 .. _C4) with X, Y, Z '? ? ?' (typed
    coordinates are kept). Detecting again updates the image points.
  Natural features: 'Find common features' matches SIFT features between
    every pair of cameras, keeps matches that fit the epipolar geometry, and
    joins them across cameras. The result are SUGGESTIONS, not rows: check
    them in the Matches view and accept the good ones (rows F0001 ..., X, Y,
    Z '? ? ?'). Each camera may have a box (zoom the Image view to the area,
    'Box = visible area') so that only the structure is used. Wide angles
    between cameras and repeated texture give wrong matches: always check.
  Checker targets: 2 x 2 black / white squares; the point is their centre
    (an X-corner). 'Find checker targets' finds them in every camera (inside
    its box, outside ArUco markers; 'square size' = one square in px) and maps
    them between cameras. All targets look alike, so a target is recognized
    by its surroundings ('context' x size) and by WHERE it must be: points
    already mapped in both cameras (ArUco, accepted features, clicked points)
    predict its position (within 'search radius') and its epipolar line --
    map some points FIRST. Suggestions are orange in the Matches view;
    accepted ones become rows CT001 ... (pink).
  Lines / edges: straight edges / lines of the scene, bent by the lens.
    'Detect lines (this camera)' finds segments (LSD, or Canny + Hough;
    'join pieces' joins pieces of one bent edge) in the shown camera; they
    are drawn orange in the Image view. 'Pick segments', click segments
    (yellow = selected), 'Add selected as line': 'points / segment' points
    are put along each segment -- each on the REAL edge, found across the
    segment within 'search' px, NOT on the straight segment (points on the
    straight segment would say 'no distortion'). kind: edge (a step) or the
    centre of a thin dark / bright line. They become line points of this
    camera (rows L1_01 ..., 'line' column L1, src 'line'); the same line
    name on several segments = pieces of one straight 3D line.
    METHOD (in detail in node_editor/lines_engine.py, with references):
      positions c_i along the segment (4 % in from its ends); at each, a
      grey-level profile ACROSS it (normal direction, +- search px, every
      0.25 px; image smoothed sigma 0.8 px; 3 parallel profiles 1 px apart
      averaged); edge: the centroid of the strongest step (its polarity
      kept along the segment), line: the centroid of the line's profile
      (its centre); positions without a clear step are dropped. The points
      follow the bent edge (0.2 px in the tests); in the solve each line's
      undistorted points are fitted with a straight line and their
      distances to it minimized (plumb-line method: Brown 1971; Devernay &
      Faugeras 2001). Detectors: LSD (von Gioi et al. 2010), Canny (1986) +
      progressive probabilistic Hough (Matas et al. 2000).
  Detect all (all cameras): ArUco -> checker targets (the markers just
    found help to predict the targets' positions) -> natural features ->
    line / edge segments, in one go with one progress window; then review
    the suggestions (Matches view), pick line segments, and follow 'Next
    steps' (what the Network solve still needs: images, common points per
    camera pair, suggestions to review, scale, datum, intrinsics).
  'show:' checkboxes of the Image, 3D, Undistort and Matches tabs (each tab
    has its own): points (typed / clicked / from the pins), checkers,
    arucos, features, lines (line points; in the Image tab also their fitted
    curves and the detected segments) choose which rows -- and detections --
    are drawn; names, projections, axes ('?' coordinates) apply to the shown
    rows; grids = the checked 'points' grids (the Grids tab's 'show grids'
    switches them off in every view). Projections: Image = projected point
    and magnified error vector; 3D = rays from each camera centre to the
    points it sees; Undistort / Matches = as in Image, in that view. In the
    Undistort view the grids and axes are straight (no distortion). Selected
    rows are always drawn in the Image tab.
  Long detections show a progress window after 0.5 s: what is being done,
    elapsed and remaining time, and a performance index (Mpx/s,
    keypoints/s, descriptor comparisons/s ...); Cancel stops them.
  Points tab 'src' column: aruco / feature / checker / line / (empty = by
    hand).
  Matches view (right): two cameras side by side, lines join the same
    point: yellow = suggestion, green = accepted feature, cyan = ArUco,
    white = by hand. Click a point to select it; a = accept, r / Delete =
    reject (a suggestion is forgotten, a row deleted in every camera). A
    wrong match usually shows as a line that does not run like its
    neighbours. Then: Network -> Solve network; wrong ones left show up in
    its 'Suspicious' list ('Delete point').

NETWORK (all cameras solved together)
  A self-calibrating BUNDLE ADJUSTMENT ('structure from motion' with
  scale bars): every camera's pose, the free intrinsics of every camera and
  every unknown coordinate are solved together from the shared points.
  Points: X / Y / Z known, partly '?', or all unknown ('? ? ?'); an unknown
    point must be seen by 2 or more cameras. Two cameras must share 6 or
    more points to start; every other camera must see 5 or more points the
    others see too.
  Scale bars: measured distances between two points (by name), with their
    accuracy (std). 'check only' = not used, only compared afterwards (an
    independent test). Without known points, at least one scale bar is
    needed: images alone fix only the SHAPE.
  Datum (where the result lies and how it is turned):
    known points  >= 3 rows with X, Y, Z known, not on one line: kept fixed
    3-2-1         origin = a point, X axis towards a 2nd point, XY plane
                  through a 3rd (+Y on its side)
    one camera    that camera's frame (X right, Y down, Z forward)
    automatic     known points if possible, else 3-2-1 if chosen, else the
                  first camera
  Intrinsics: a ticked camera keeps the camera matrix / distortion of its
    current result fixed (e.g. from a chessboard -- recommended whenever
    you can); otherwise its Solve tab decides (fixed parameters at their
    initial values, the others solved). With few cameras the intrinsics are
    weakly determined: solve few (e.g. only fx with 'Keep fy / fx'); the
    report warns when fx / fy are uncertain by more than 2 %.
  Image point accuracy: the clicking accuracy (px); sigma0 in the report
    is about 1 when it is right. Huber loss: robust against wrong clicks.
  Suspicious image points: errors above 3 x the RMS (and above the image
    point accuracy) -- usually a wrong click or the wrong point clicked in
    that camera. 'Don't use in that camera' unticks that row in that camera
    only; solve again.
  After a solve, the network is every camera's result: rows with '?' show
    their solved coordinates (in every camera they count as known points),
    and the 3D view shows all cameras with the points. Precision (std) of
    the intrinsics and points comes from the covariance of the solution,
    relative to the datum (3-2-1: including the datum points' own errors;
    one camera: relative to that camera).

========================================================================
PER-CAMERA FEATURES (the same as in the Camera Calibration node)
========================================================================
""" + _V1_BODY


# Per-camera state. Data: reset for a new camera. Settings (Tk variables):
# copied from the shown camera for a new camera.
def _fresh_data() -> dict:
    return {"rows": [], "_infos": [], "_res": None, "_eval": None, "_eval_map": None, "_cb_err": {},
            "_row_err": {}, "_eval_unknowns": {}, "_issues": [], "_pin_image": None, "_file_image": None,
            "_image_path": "", "_pin_obj": None, "_pin_img": None, "_pin_K": None, "_pin_D": None,
            "_gray": None, "_cb_pin_files": None, "_cb_manual_files": [], "_cb": None, "_cb_use": set(),
            "_world": "points", "_cb_state": None, "_cb_text": "", "_show": None, "_board_img": (None, None),
            "_adj_rows": [], "_und_cache": {}, "_und_text": "", "_loo_state": None, "_loo_rows": [],
            "_loo_base": None, "_loo_text": "", "_runs": [], "_search": None, "_solve_state": None}


_DATA_KEYS = tuple(_fresh_data())
_SETTING_KEYS = ("_model_var", "_fix_vars", "_init_vars", "_aspect_var", "_w_vars", "_loss_var", "_huber_var",
                 "_size_vars", "_det_vars", "_sel_vars", "_use_points_var", "_use_cb_var", "_combine_var",
                 "_force_lsq_var", "_und_alpha_var", "_loo_boards_var", "_loo_points_var", "_search_cfg")
_ROUTE_VARS = ("_force_lsq_var", "_loss_var", "_huber_var", "_aspect_var", "_use_points_var", "_use_cb_var",
               "_combine_var", "_model_var")


def _widget_keys() -> tuple:
    """Attributes that hold inspector widgets / their variables (set to None
    by CameraCalibrationNode._reset_widget_refs)."""
    probe = types.SimpleNamespace()
    CameraCalibrationNode._reset_widget_refs(probe)
    return tuple(vars(probe))


_WIDGET_KEYS = _widget_keys()


SHOW_KEYS = ("points", "checkers", "arucos", "features", "lines", "names", "projections", "axes", "grids")
SHOW_TIPS = {
    "points": "Show the points typed / clicked by hand or loaded from the input pins (not from a detection).",
    "checkers": "Show the checker target rows (src 'checker').",
    "arucos": "Show the ArUco rows (src 'aruco').",
    "features": "Show the natural feature rows (src 'feature').",
    "lines": "Show the straight-line rows (points with a line name).",
    "names": "Show the names of the shown points.",
    "projections": "Show where the result projects each shown point.",
    "axes": "For shown points with a '?' coordinate: the 3D line of all positions the point may have (dashed "
            "orange) -- the solved position is on it.",
    "grids": "Draw the checked grids of the Grids tab (also needs 'show grids' there, the switch of all views).",
}
VIEW_TIPS = {      # per view: the texts that differ from SHOW_TIPS
    "image": {
        "checkers": "Show the checker target rows (src 'checker') and the checker targets found but not in the "
                    "table.",
        "arucos": "Show the ArUco rows (src 'aruco') with their marker boxes.",
        "features": "Show the natural feature rows (src 'feature') and the feature suggestions.",
        "lines": "Show the straight-line rows (points with a line name), each line fitted to its points (blue "
                 "curve; curved by the lens distortion), every point's distance to it (magnified by 'Error x') "
                 "and the detected line / edge segments.",
        "projections": "Show where the result projects each shown object point (magenta o; clicked points are +) "
                       "and the error vector from the clicked point, magnified by 'Error x'.",
    },
    "3d": {
        "points": "Show the 3D points typed / clicked by hand or loaded from the input pins (not from a detection).",
        "lines": "Show the straight-line rows that have a 3D position.",
        "projections": "Show the projection rays: from each camera centre to every shown point that camera sees "
                       "(in the camera's colour).",
        "axes": "For shown points with a '?' coordinate: the 3D line of all positions the point may have "
                "(orange) -- the solved position is on it.",
    },
    "undistort": {
        "lines": "Show the straight-line rows without distortion and the straight line fitted through each line's "
                 "points (they should lie ON it); the largest distance is shown above the image.",
        "projections": "Show where the result projects each shown point (magenta o, without distortion) and the "
                       "error vector from the measured point, magnified by the Image tab's 'Error x'.",
        "axes": "For shown points with a '?' coordinate: the 3D line of all positions the point may have (dashed "
                "orange; straight here, as there is no distortion).",
        "grids": "Draw the checked 'points' grids of the Grids tab without distortion (straight lines; also needs "
                 "'show grids' there).",
    },
    "matches": {
        "points": "Show the rows typed / clicked by hand (white) that both cameras see.",
        "checkers": "Show the checker target rows (pink) and the checker suggestions (orange; with "
                    "'suggestions').",
        "arucos": "Show the ArUco rows (cyan).",
        "features": "Show the accepted feature rows (green) and the feature suggestions (yellow; with "
                    "'suggestions').",
        "lines": "Show the straight-line rows that both cameras see.",
        "names": "Show the names of the shown table rows in both images.",
        "projections": "Show, in each image, where that camera's result projects each shown point (magenta o) and "
                       "the error vector from the measured point, magnified by the Image tab's 'Error x'.",
        "axes": "For shown points with a '?' coordinate: the 3D line of all positions the point may have, in "
                "each image (dashed orange) -- the point must lie on it in both.",
        "grids": "Draw the checked 'points' grids of the Grids tab in each image, with each camera's result "
                 "(also needs 'show grids' there).",
    },
}


def row_kind(r: dict) -> str:
    """The Image tab's show group of a row: 'lines' (a point of a straight
    line), 'checkers', 'arucos', 'features' (by detection source) or 'points'
    (typed / clicked / from the pins)."""
    if r.get("line") or r.get("src") == "line":
        return "lines"
    return {"checker": "checkers", "aruco": "arucos", "feature": "features"}.get(r.get("src", ""), "points")


def is_shared_row(r: dict) -> bool:
    """A row with object coordinates is a world point, shared by all cameras."""
    return bool(r["X"] or r["Y"] or r["Z"])


def _shared_sig(rows: list) -> list:
    return [(r["id"], r["X"], r["Y"], r["Z"]) for r in rows if is_shared_row(r)]


def merge_shared_rows(src: list, dst: list) -> list:
    """dst (another camera's rows) after the shared rows of src changed:
    the shared rows in src's order with src's name / X / Y / Z and dst's own
    u, v, line, weight, use (new ones without an image point); shared rows
    that src no longer has are dropped; dst's camera-only rows stay after the
    shared row they followed."""
    shared = [r for r in src if is_shared_row(r)]
    ids = {r["id"] for r in shared}
    by_id = {r["id"]: r for r in dst}
    lead, after, anchor = [], {}, None
    for r in dst:
        if is_shared_row(r) or r["id"] in ids:
            anchor = r["id"]
        else:
            (lead if anchor is None else after.setdefault(anchor, [])).append(r)
    out = list(lead)
    for s in shared:
        o = by_id.get(s["id"])
        if o is None:
            o = new_row(s["id"], s["name"], s["X"], s["Y"], s["Z"])
            if "src" in s:
                o["src"] = s["src"]
        else:
            o = dict(o, name=s["name"], X=s["X"], Y=s["Y"], Z=s["Z"])
            if "src" in s:
                o["src"] = s["src"]
        out.append(o)
        out += after.pop(s["id"], [])
    for rest in after.values():                       # their anchor was deleted
        out += rest
    return out


def _split_list(value, item_ndim: int) -> list:
    """An input that is one item or a list of items -> list. A numpy array
    with item_ndim + 1 dimensions is a stack of items."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    a = np.asarray(value) if not isinstance(value, np.ndarray) else value
    if item_ndim and a.ndim == item_ndim + 1:
        return list(a)
    return [value]


def _split_files(value) -> list:
    """'files': a path, a list of paths (camera 1) or a list of lists."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, np.ndarray)):
        return [value]
    items = list(value)
    if any(isinstance(x, (list, tuple, np.ndarray)) for x in items):
        return items
    return [items]


# Points tab 'show' filter: label -> predicate(row)
ROW_FILTERS = {
    "all rows": None,
    "used (use ticked)": lambda r: r["use"],
    "with an image point here": lambda r: math.isfinite(r["u"]) and math.isfinite(r["v"]),
    "shared points (X, Y, Z)": lambda r: is_shared_row(r),
    "this camera only": lambda r: not is_shared_row(r),
    "typed / clicked by hand": lambda r: not r.get("src"),
    "ArUco": lambda r: r.get("src") == "aruco",
    "checker: matched (shared)": lambda r: r.get("src") == "checker" and is_shared_row(r),
    "checker: this camera only": lambda r: r.get("src") == "checker" and not is_shared_row(r),
    "features": lambda r: r.get("src") == "feature",
    "lines": lambda r: bool(r["line"]),
}


class PointSheet(Sheet):
    """The point table with a 'src' column (where a row came from)."""
    COLUMNS = Sheet.COLUMNS[:3] + (("src", "src", 54),) + Sheet.COLUMNS[3:]


class CameraCalibration2Node(DetectMixin, NetworkMixin, CameraCalibrationNode):
    """Camera Calibration for several cameras with shared world points."""

    NODE_TYPE = "camera_calibration2"
    NODE_TYPE_ALIASES = ()
    HIDDEN_IN_TOOLBOX = False
    INPUT_PIN_ALIASES = {"obj_ptss": "obj_pts", "img_ptss": "img_pts", "filess": "files"}   # former names
    OUTPUT_PIN_ALIASES: dict = {}
    DISPLAY_NAME = "Camera Calibration 2"
    SEARCH_KEYWORDS = CameraCalibrationNode.SEARCH_KEYWORDS + (
        "multi camera", "multiple cameras", "stereo", "camParams", "calibration 2")
    NODE_WIDTH = 240
    NODE_HEIGHT = 130
    HELP_TEXT = HELP_TEXT
    ROW_MOVE_BUTTONS = False            # Alt+Up / Alt+Down move rows
    SHEET_CLASS = PointSheet
    AUTO_USE_BY_IMAGE_POINT = True      # rows without a usable image point in a camera: 'use' off there

    def __init__(self, node_id: str, canvas: tk.Canvas):
        self._cams = [{"name": "Camera 1", "state": None}]   # state None = the shown camera (live attributes)
        self._cur = 0
        self._id_queue = None
        super().__init__(node_id, canvas)
        self._net_init()
        self._det_init()
        self._row_filter = tk.StringVar(value="all rows")
        self._cam_var = tk.StringVar(value="")
        self._init_view_shows()

    def _reset_widget_refs(self) -> None:
        super()._reset_widget_refs()
        self._cam_combo = None
        self._cam_info_var = None

    # ── camera state ───────────────────────────────────────────────────────
    def _store(self, k: int) -> None:
        self._cams[k]["state"] = {key: getattr(self, key) for key in _DATA_KEYS + _SETTING_KEYS}

    def _restore(self, k: int) -> None:
        for key, v in self._cams[k]["state"].items():
            setattr(self, key, v)
        self._cams[k]["state"] = None

    def _detach_ui(self) -> dict:
        ui = {key: getattr(self, key, None) for key in _WIDGET_KEYS + ("_cam_combo", "_cam_info_var")}
        for key in ui:
            setattr(self, key, {} if key == "_res_vars" else ([] if key == "_adj_widgets" else None))
        return ui

    def _attach_ui(self, ui: dict) -> None:
        for key, v in ui.items():
            setattr(self, key, v)

    @contextlib.contextmanager
    def _as_camera(self, k: int):
        """Run the block with camera k's state as the node's attributes and no
        inspector widgets (nothing is drawn); the shown camera comes back after."""
        if k == self._cur:
            yield
            return
        cur = self._cur
        ui = self._detach_ui()
        self._store(cur)
        self._restore(k)
        self._cur = k
        try:
            yield
        finally:
            self._store(k)
            self._restore(cur)
            self._cur = cur
            self._attach_ui(ui)

    def _cam_attr(self, k: int, key: str):
        return getattr(self, key) if k == self._cur else self._cams[k]["state"][key]

    def _clone_settings(self) -> dict:
        """New Tk variables with the shown camera's settings (for a new camera)."""
        def clone(v):
            return type(v)(value=v.get())
        st = {}
        for key in _SETTING_KEYS:
            val = getattr(self, key)
            if isinstance(val, tk.Variable):
                st[key] = clone(val)
            elif isinstance(val, tuple):
                st[key] = tuple(clone(v) for v in val)
            elif key == "_search_cfg":
                st[key] = dict(val)
            else:
                st[key] = {n: clone(v) for n, v in val.items()}
        for v in list(st["_init_vars"].values()) + list(st["_size_vars"]):
            v.set("")                                          # another camera: automatic start values
        st["_det_vars"]["square"].trace_add("write", lambda *_a: self._on_square_changed())
        st["_det_vars"]["square_y"].trace_add("write", lambda *_a: self._on_square_changed())
        st["_det_vars"]["video_step"].trace_add("write", lambda *_a: self._update_cb_files_label())
        for var in ([st[k] for k in _ROUTE_VARS] + list(st["_w_vars"].values())
                    + list(st["_init_vars"].values()) + list(st["_fix_vars"].values())):
            var.trace_add("write", lambda *_a: self._schedule_route_text())
        return st

    def _new_camera_state(self) -> dict:
        st = _fresh_data()
        st.update(self._clone_settings())
        st["rows"] = [new_row(r["id"], r["name"], r["X"], r["Y"], r["Z"]) for r in self.rows if is_shared_row(r)]
        return st

    def _add_camera(self, name: str | None = None) -> int:
        self._cams.append({"name": name or self._unique_name(), "state": self._new_camera_state()})
        return len(self._cams) - 1

    def _unique_name(self) -> str:
        names = {c["name"] for c in self._cams}
        k = len(self._cams) + 1
        while f"Camera {k}" in names:
            k += 1
        return f"Camera {k}"

    def _ensure_cameras(self, n: int) -> None:
        added = False
        while len(self._cams) < n:
            self._add_camera()
            added = True
        if added:
            self._update_cam_combo()

    def _busy(self) -> str:
        """What of the shown camera is running ('' = nothing)."""
        if self._net_busy():
            return "a network solve"
        if self._feat_busy():
            return "a feature search"
        if self._solve_state is not None and not self._solve_state["finished"]:
            return "a Solve"
        if self._cb_state is not None and not self._cb_state["finished"]:
            return "a chessboard detection"
        if self._loo_state is not None and not self._loo_state["finished"]:
            return "a sensitivity run"
        if self._search is not None and not self._search["state"]["finished"]:
            return "a settings search"
        return ""

    def _switch_camera(self, k: int) -> bool:
        if k == self._cur or not 0 <= k < len(self._cams):
            return True
        busy = self._busy()
        if busy:
            messagebox.showinfo("Camera", f"{busy.capitalize()} of {self._cams[self._cur]['name']} is running: "
                                          f"wait for it or stop it first.", parent=self._dlg_parent())
            self._update_cam_combo()
            return False
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        self._on_search_close()
        self._store(self._cur)
        self._restore(k)
        self._cur = k
        self._infos = self._classify_all(self.rows)
        self._rebuild_inspector()
        self._update_face()
        return True

    # ── shared rows ────────────────────────────────────────────────────────
    def _sync_shared_rows(self) -> None:
        """Copy the shown camera's shared rows (name, X, Y, Z; added / deleted
        / moved) to the other cameras; their results become out of date when
        their object coordinates changed."""
        for k in range(len(self._cams)):
            if k == self._cur:
                continue
            st = self._cams[k]["state"]
            old = st["rows"]
            new = merge_shared_rows(self.rows, old)
            if [(r["id"], r["name"]) for r in new] == [(r["id"], r["name"]) for r in old] and \
                    _shared_sig(new) == _shared_sig(old):
                continue
            stale = _shared_sig(new) != _shared_sig(old)
            with self._as_camera(k):
                self.rows = new
                if stale and self._res is not None:
                    self._res["stale"] = True
                self._refresh_all()                    # re-evaluate (row indices changed); no widgets

    def _unify_names(self, prefer: int | None = None) -> None:
        """The same NAME in several cameras is the same 3D point: rows with that
        name become one shared point (one id, the same X / Y / Z) in every
        camera; each camera keeps its own image point, line, weight and use.
        The X / Y / Z (and id) come from camera `prefer` (default: the shown
        one, i.e. the one being edited) when its row has them, else from the
        first camera whose row has them. A point of one camera only (no X, Y,
        Z) renamed like a shared point of that camera is merged into it, and
        points of single cameras with one name in 2+ cameras become one shared
        point ('? ? ?'). Line points (L1_01 ...) stay per camera; a camera
        with two rows of one name otherwise is left alone (ambiguous)."""
        prefer = self._cur if prefer is None else prefer
        n = len(self._cams)
        order = [prefer] + [k for k in range(n) if k != prefer]
        rows = {k: self._cam_attr(k, "rows") for k in range(n)}
        touched = set()

        def local(r):                                    # a point of one camera (not a line point)
            return not is_shared_row(r) and not r["line"]
        # 1. In one camera, a point of that camera only named like a shared point
        #    (e.g. renamed by the user to match it) IS that point: its image point,
        #    use and weight go to the shared row, the extra row goes.
        for k in range(n):
            groups = {}
            for r in rows[k]:
                groups.setdefault(r["name"], []).append(r)
            for g in groups.values():
                sh, lo = [r for r in g if is_shared_row(r)], [r for r in g if local(r)]
                if len(sh) == 1 and len(lo) == 1 and len(g) == 2:
                    s_, l_ = sh[0], lo[0]
                    s_["u"], s_["v"], s_["use"], s_["weight"] = l_["u"], l_["v"], l_["use"], l_["weight"]
                    for f in ("use_by_hand", "auto_off"):
                        if f in l_:
                            s_[f] = l_[f]
                        else:
                            s_.pop(f, None)
                    rows[k].remove(l_)
                    touched.add(k)
        # 2. Points of single cameras with the same name in 2+ cameras: one
        #    shared point (X, Y, Z '? ? ?'), present in every camera.
        shared_names = {r["name"] for k in range(n) for r in rows[k] if is_shared_row(r)}
        cand = {}
        for k in order:
            names_k = [r["name"] for r in rows[k] if local(r)]
            for r in rows[k]:
                if local(r) and r["name"] and r["name"] not in shared_names and names_k.count(r["name"]) == 1:
                    cand.setdefault(r["name"], []).append((k, r))
        for name, lst in cand.items():
            if len(lst) < 2:
                continue
            rid = lst[0][1]["id"]
            src = lst[0][1].get("src")
            have = set()
            for k, r in lst:
                r["id"], r["X"], r["Y"], r["Z"] = rid, "?", "?", "?"
                have.add(k)
                touched.add(k)
            for k in range(n):
                if k not in have:
                    nr = new_row(rid, name, "?", "?", "?")
                    if src:
                        nr["src"] = src
                    rows[k].append(nr)
                    touched.add(k)
        canon = {}
        for k in order:
            for r in rows[k]:
                if is_shared_row(r) and r["name"] and r["name"] not in canon:
                    canon[r["name"]] = (r["id"], r["X"], r["Y"], r["Z"])
        for k in range(n):
            counts = {}
            for r in rows[k]:
                counts[r["name"]] = counts.get(r["name"], 0) + 1
            changed = xyz_changed = False
            for r in rows[k]:
                c = canon.get(r["name"])
                if c is None or counts[r["name"]] > 1:
                    continue
                if r["id"] != c[0]:
                    r["id"] = c[0]
                    changed = True
                if (r["X"], r["Y"], r["Z"]) != c[1:]:
                    r["X"], r["Y"], r["Z"] = c[1:]
                    changed = xyz_changed = True
            if (changed or k in touched) and k != self._cur:
                with self._as_camera(k):
                    if xyz_changed and self._res is not None:
                        self._res["stale"] = True
                    self._refresh_all()

    def _changed(self, mark_stale: bool = True, push: bool = True) -> None:
        self._unify_names()
        self._sync_shared_rows()
        super()._changed(mark_stale, push)

    def _new_id(self) -> int:
        if self._id_queue is not None:
            try:
                rid = int(next(self._id_queue))
                self._next_id = max(self._next_id, rid + 1)
                return rid
            except (StopIteration, TypeError, ValueError):
                self._id_queue = None
        return super()._new_id()

    def _delete_question(self, sel: list) -> str:
        text = super()._delete_question(sel)
        n_sh = sum(1 for i in sel if is_shared_row(self.rows[i]))
        if n_sh and len(self._cams) > 1:
            text += (f"\n\n{n_sh} of them have X / Y / Z: they are shared and are deleted in EVERY camera "
                     f"(with their image points there). To stop using a point in this camera only, untick "
                     f"its 'use' instead.")
        return text

    # ── Points tab: filter, use of several rows, unlink ─────────────────────
    def _build_points_tab(self, tab) -> None:
        super()._build_points_tab(tab)
        bar = tk.Frame(tab)
        bar.pack(fill="x", pady=(0, 2), before=self._sheet.frame)
        lbl = tk.Label(bar, text="show", font=("Arial", 8))
        lbl.pack(side="left")
        cb = ttk.Combobox(bar, textvariable=self._row_filter, values=list(ROW_FILTERS), state="readonly", width=24)
        cb.pack(side="left", padx=(2, 8))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._sheet is not None and self._sheet.redraw())
        tip = ("Which rows the table shows (only the display: hidden rows still count). E.g. 'checker: this camera "
               "only' = checker targets not matched with another camera yet; 'with an image point here' = rows "
               "clicked / detected in this camera.\nRecommended: all rows; a filter to work on one kind.")
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)
        for text, cmd, tip in (
                ("Use selected", lambda: self._use_selected(True),
                 "Tick 'use' of the selected rows (click, Ctrl+click, Shift+click to select several)."),
                ("Don't use selected", lambda: self._use_selected(False), "Untick 'use' of the selected rows."),
                ("Unlink in this camera", self._unlink_selected,
                 "The selected shared points were matched WRONGLY in this camera: their image point here becomes a "
                 "separate point of this camera only (named like '<name>_C2'); the shared point keeps its other "
                 "cameras and has no image point here any more. To match it again, rename it back.")):
            b = tk.Button(bar, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)

    def visible_rows(self):
        pred = ROW_FILTERS.get(self._row_filter.get())
        if pred is None:
            return None
        return [i for i, r in enumerate(self.rows) if pred(r)]

    def row_menu_items(self) -> list:
        return [("Use selected", lambda: self._use_selected(True)),
                ("Don't use selected", lambda: self._use_selected(False)),
                ("Unlink in this camera", self._unlink_selected)]

    def _use_selected(self, on: bool) -> None:
        sel = self._sheet.selected if self._sheet else []
        if not sel:
            messagebox.showinfo("Use", "Select rows first (click, Ctrl+click, Shift+click).", parent=self._dlg_parent())
            return
        for i in sel:
            r = self.rows[i]
            r["use"], r["use_by_hand"] = bool(on), True
            r.pop("auto_off", None)
        self._changed()

    def _unlink_selected(self) -> None:
        """Selected shared points: their image point in THIS camera becomes a
        separate point of this camera only; the shared point stays (other
        cameras unchanged) without an image point here."""
        sel = sorted(self._sheet.selected if self._sheet else [])
        names = {r["name"] for k in range(len(self._cams)) for r in self._cam_attr(k, "rows")}
        done = 0
        for i in reversed(sel):
            r = self.rows[i]
            if not is_shared_row(r) or not (math.isfinite(r["u"]) and math.isfinite(r["v"])):
                continue
            base = f"{r['name']}_C{self._cur + 1}"
            name, k = base, 2
            while name in names:
                name, k = f"{base}_{k}", k + 1
            names.add(name)
            loc = new_row(self._new_id(), name, u=r["u"], v=r["v"], weight=r["weight"], use=r["use"])
            if r.get("src"):
                loc["src"] = r["src"]
            r["u"] = r["v"] = math.nan
            self.rows.insert(i + 1, loc)
            done += 1
        if not done:
            messagebox.showinfo("Unlink", "Select shared points (with X, Y, Z) that have an image point in this "
                                          "camera.", parent=self._dlg_parent())
            return
        self._changed()
        if self._sheet is not None:
            self._sheet.select([])

    def _solve_where(self) -> str:
        return f" in {self._cams[self._cur]['name']}"

    def cell(self, i: int, key: str):
        if key == "src":
            src = self.rows[i].get("src", "")
            return src, {"aruco": "#007a99", "feature": "#1a7f37", "checker": "#b0308a",
                         "line": "#0b6e99"}.get(src, "#777777"), "#ffffff"
        return super().cell(i, key)

    def _refresh_right(self) -> None:
        if self._right_tab() == "Matches":
            self._match_draw()
        else:
            super()._refresh_right()

    def _on_image_click(self, u: float, v: float, hit) -> None:
        if self._seg_pick and self._show is None:            # Detect tab: picking line / edge segments
            self._ln_click(u, v)
            return
        super()._on_image_click(u, v, hit)

    def _hit_point(self, x: float, y: float):
        return None if self._seg_pick else super()._hit_point(x, y)

    def _draw_overlay(self, iv) -> None:
        super()._draw_overlay(iv)
        self._draw_detect_overlay(iv)

    # What each view draws: the show checkboxes of the Image, 3D, Undistort and Matches tabs
    def _init_view_shows(self) -> None:
        """One set of show variables per view (independent of each other). The
        Image view's are the Camera Calibration ones (its drawing code reads them)."""
        img = dict(self._show_cat_vars, lines=self._show_lines_var, names=self._show_names_var,
                   projections=self._show_proj_var, axes=self._show_axes_var, grids=tk.BooleanVar(value=True))
        self._vshow = {"image": img}
        for view, off in (("3d", ("projections",)), ("undistort", ()),
                          ("matches", ("points", "names", "projections", "axes", "grids"))):
            self._vshow[view] = {k: tk.BooleanVar(value=k not in off) for k in SHOW_KEYS}

    def _view_checks(self, view: str) -> list:
        if view not in VIEW_TIPS:
            return []
        cv, tips = self._vshow[view], VIEW_TIPS[view]
        return [[("  show:", None, "Which kinds of table rows (and detections) this view draws -- each view has "
                                   "its own checkboxes." + (" Selected rows are always drawn." if view == "image"
                                                            else ""))]
                + [(k, cv[k], tips.get(k, SHOW_TIPS[k])) for k in SHOW_KEYS[:5]],
                [(k, cv[k], tips.get(k, SHOW_TIPS[k])) for k in SHOW_KEYS[5:]]]

    def _shows(self, view: str, key: str) -> bool:
        var = self._vshow.get(view, {}).get(key)
        if var is None:
            return True
        on = bool(var.get())
        return on and bool(self._grids_on_var.get()) if key == "grids" else on

    def _show_kind(self, kind: str) -> bool:
        """kind: 'points', 'checkers', 'arucos', 'features' or 'lines' (Image view)."""
        return self._shows("image", kind)

    def _row_shown(self, r: dict, view: str = "image") -> bool:
        return self._shows(view, row_kind(r))

    def _view_show_params(self) -> dict:
        return {view: {k: bool(v.get()) for k, v in d.items()} for view, d in self._vshow.items()}

    def _view_show_load(self, saved) -> None:
        if not isinstance(saved, dict):
            return
        for view, d in self._vshow.items():
            got = saved.get(view)
            if isinstance(got, dict):
                for k, v in d.items():
                    if k in got:
                        v.set(bool(got[k]))

    def _cam_view_data(self, k: int):
        """Camera k's result in the points (world) frame for drawing: dict with
        K, D, pose (rvec, tvec), size, proj {row id: projected pixel} and obj
        {row id: (solved 3D point, '?' axis or None, name, show kind)}; None
        without a pose."""
        with self._as_camera(k):
            res, em, ev = self._res, self._eval_map, self._eval
            if res is None or res.get("points_pose") is None:
                return None
            out = {"K": np.asarray(res["K"], float), "D": np.asarray(res["D"], float),
                   "pose": tuple(np.asarray(a, float).reshape(3) for a in res["points_pose"]),
                   "size": self._image_size() or (1000, 1000), "proj": {}, "obj": {}}
            if ev is not None and em is not None and em["pi"] is not None:
                for j, i in enumerate(em["pt_rows"]):
                    r = self.rows[i]
                    pr = np.asarray(ev.projected[em["pi"]][j], float)
                    if np.all(np.isfinite(pr)):
                        out["proj"][r["id"]] = pr
                    out["obj"][r["id"]] = (np.asarray(self._solved_obj(i), float), self._infos[i]["axis"],
                                           r["name"], row_kind(r))
            return out

    def _solved_value(self, r: dict, axis: int):
        if r.get("net") is not None:
            return r["net"][axis]
        return super()._solved_value(r, axis)

    def _next_name(self, prefix: str = "P") -> str:
        used = {r["name"] for k in range(len(self._cams)) for r in self._cam_attr(k, "rows")}
        k = 1
        while f"{prefix}{k:03d}" in used:
            k += 1
        return f"{prefix}{k:03d}"

    def _update_issues(self) -> None:
        super()._update_issues()
        unseen = [m for m in self._issues if "no image point yet" in m]
        self._issues = [m for m in self._issues if "no image point yet" not in m]
        if self._issues_var is not None:
            more = f"\n... and {len(self._issues) - 6} more" if len(self._issues) > 6 else ""
            text = "\n".join(self._issues[:6]) + more
            if unseen:
                text += (("\n" if text else "") + f"({len(unseen)} row(s) without an image point in this camera: "
                         f"not used here -- fine for points this camera does not see)")
            self._issues_var.set(text)

    def _load_from_pins(self, quiet: bool, push: bool = True) -> bool:
        """Rows P001, P002 ... from the objPts / imgPts of this camera, matched
        by name with the existing rows (so shared rows keep their identity);
        a NaN image point = not seen. Shared rows that are not in the arrays
        stay as they are (e.g. clicked by hand)."""
        obj, img = self._pin_obj, self._pin_img
        msg = None
        if obj is None or img is None:
            msg = "Connect both 'objPtss' (N, 3) and 'imgPtss' (N, 2) for this camera and run the graph."
        else:
            obj = obj.reshape(-1, 3) if obj.size % 3 == 0 else None
            img = img.reshape(-1, 2) if img.size % 2 == 0 else None
            if obj is None or img is None or len(obj) != len(img):
                msg = "objPts must be (N, 3) and imgPts (N, 2) with the same N."
        if msg:
            if not quiet:
                messagebox.showerror("From input pins", msg, parent=self._dlg_parent())
            return False
        old = {r["name"]: r for r in self.rows}
        rows, names = [], set()
        for k, (o, p) in enumerate(zip(obj, img)):
            name = f"P{k + 1:03d}"
            names.add(name)
            cells = ["?" if not math.isfinite(c) else repr(float(c)) for c in o]
            prev = old.get(name)
            # 'use' kept only when YOU set it (else the automatic rule decides, see _auto_use)
            keep = prev is not None and (prev.get("use_by_hand") or not self.AUTO_USE_BY_IMAGE_POINT)
            rows.append(new_row(prev["id"] if prev else self._new_id(), name, *cells, p[0], p[1],
                                weight=prev["weight"] if prev else 1.0, use=prev["use"] if keep else True))
            if prev is not None and prev.get("use_by_hand"):   # your own use choice is kept
                rows[-1]["use_by_hand"] = True
        rows += [r for r in self.rows if is_shared_row(r) and r["name"] not in names]
        self.rows = rows
        self._changed(push=push)
        return True

    # ── pins ───────────────────────────────────────────────────────────────
    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("images", PinType.ANY, "images", optional=True),
                    PinDef("obj_pts", PinType.ANY, "objPts", optional=True),
                    PinDef("img_pts", PinType.ANY, "imgPts", optional=True),
                    PinDef("cam_params_in", PinType.ARRAY, "camParams in", optional=True),
                    PinDef("files", PinType.ANY, "files", optional=True)],
            outputs=[PinDef("cam_params", PinType.ARRAY, "camParams"),
                     PinDef("rms", PinType.ARRAY, "RMS"),
                     PinDef("rms_types", PinType.ARRAY, "RMS types"),
                     PinDef("obj_pts", PinType.ANY, "objPtss"),
                     PinDef("img_pts", PinType.ANY, "imgPtss"),
                     PinDef("proj_pts", PinType.ANY, "prjPtss"),
                     PinDef("pt_err", PinType.ANY, "ptErrs"),
                     PinDef("rvecs", PinType.ANY, "cbRvecs"),
                     PinDef("tvecs", PinType.ANY, "cbTvecs"),
                     PinDef("cb_err", PinType.ANY, "cbErrs"),
                     PinDef("cb_obj_pts", PinType.ANY, "cbObjPtss"),
                     PinDef("cb_img_pts", PinType.ANY, "cbImgPtss")])

    def compute(self, inputs: dict) -> dict:
        images = _split_list(inputs.get("images"), 3)
        objs = _split_list(inputs.get("obj_pts"), 2)
        imgs = _split_list(inputs.get("img_pts"), 2)
        files = _split_files(inputs.get("files"))
        cams = cp.split(inputs.get("cam_params_in"))
        self._ensure_cameras(max(len(images), len(objs), len(imgs), len(files), len(cams), 1))
        shared_obj = objs[0] if len(objs) == 1 else None          # one objPts array: every camera's points
        for k in range(len(self._cams)):
            cam = cp.unpack(cams[k]) if k < len(cams) and cams[k] is not None else None
            sub = {"image": images[k] if k < len(images) else None,
                   "obj_pts": shared_obj if shared_obj is not None and k < len(imgs) else
                   (objs[k] if k < len(objs) else None),
                   "img_pts": imgs[k] if k < len(imgs) else None,
                   "files": files[k] if k < len(files) else None,
                   "cmat_in": None if cam is None else cam["K"], "dvec_in": None if cam is None else cam["D"]}
            with self._as_camera(k):
                CameraCalibrationNode.compute(self, sub)
        if self.is_inspector_open():
            self._refresh_all()
        self._update_face()
        return self._outputs_all()

    def _outputs_all(self) -> dict:
        """The output pins of all cameras (camParams rows, lists per camera)."""
        per = []
        for k in range(len(self._cams)):
            with self._as_camera(k):
                per.append(self._outputs())
        vecs = []
        for o in per:
            if "cmat" not in o:
                vecs.append(None)
                continue
            size = tuple(o["img_size"]) if "img_size" in o and np.all(np.asarray(o["img_size"]) > 0) else None
            vecs.append(cp.pack(size, o.get("rvec"), o.get("tvec"), o["cmat"], o["dvec"]))
        if all(v is None for v in vecs):
            return {}
        out = {"cam_params": cp.stack(vecs),
               "rms": np.array([o.get("rms", math.nan) for o in per], dtype=np.float64),
               "rms_types": np.array([o["rms_types"] if "rms_types" in o else np.full(4, math.nan) for o in per],
                                     dtype=np.float64)}
        for key in ("obj_pts", "img_pts", "proj_pts", "pt_err", "rvecs", "tvecs", "cb_err", "cb_obj_pts",
                    "cb_img_pts"):
            out[key] = [o.get(key) for o in per]
        return out

    # ── node face ──────────────────────────────────────────────────────────
    def _update_face(self) -> None:
        parts, n_res = [], 0
        for k in range(len(self._cams)):
            ev, res = self._cam_attr(k, "_eval"), self._cam_attr(k, "_res")
            if res is None or ev is None:
                parts.append("-")
                continue
            n_res += 1
            parts.append(f"{ev.rms.get('all', math.nan):.2f}" + ("*" if res.get("stale") else ""))
        head = f"{len(self._cams)} camera{'s' if len(self._cams) > 1 else ''}, {n_res} solved"
        self._face_var.set(head + ("\nRMS px: " + " / ".join(parts) if n_res else "\nno result yet"))

    # ── inspector ──────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        bar = tk.Frame(parent, bg="#e8eef8", highlightthickness=1, highlightbackground="#b8c4da")
        bar.pack(side="top", fill="x", pady=(0, 4))
        content = tk.Frame(parent)
        content.pack(fill="both", expand=True)
        super().build_inspector(content)
        left = self._notebooks(content)[:1]
        if left:                                     # shared Detect and Network tabs after Grids
            tab = tk.Frame(left[0], padx=4, pady=4)
            left[0].add(tab, text="Detect")
            self._build_detect_tab(tab)
            tab = tk.Frame(left[0], padx=4, pady=4)
            left[0].add(tab, text="Network")
            self._build_network_tab(tab)
        if self._rnb is not None:                    # shared Matches view
            tab = tk.Frame(self._rnb)
            self._rnb.add(tab, text="Matches")
            self._build_matches_view(tab)
        self._build_camera_bar(bar)

    def _build_camera_bar(self, bar) -> None:
        bg = "#e8eef8"
        lbl = tk.Label(bar, text="Camera:", font=("Arial", 9, "bold"), bg=bg)
        lbl.pack(side="left", padx=(6, 2), pady=3)
        self._cam_combo = ttk.Combobox(bar, textvariable=self._cam_var, state="readonly", width=22)
        self._cam_combo.pack(side="left", pady=3)
        self._cam_combo.bind("<<ComboboxSelected>>", lambda _e: self._switch_camera(self._cam_combo.current()))
        tip = ("The camera shown in the tabs Points (image points), Chessboard, Solve, Adjust, Image, Errors, "
               "Undistort, Sensitivity and Runs.\nShared by all cameras: the points' name and X, Y, Z, the "
               "Grids, and the 3D view ('points' mode shows every camera).\n"
               "Recommended: one camera per physical camera / lens setting.")
        add_tooltip(lbl, tip)
        add_tooltip(self._cam_combo, tip)
        for text, cmd, tip in (
                ("Add camera", self._on_add_camera,
                 "Add a camera: it gets the shared points (without image points) and a copy of this camera's "
                 "solve / chessboard settings (initial values and image size automatic)."),
                ("Remove", self._on_remove_camera, "Remove the shown camera and everything of it (asks first)."),
                ("Rename...", self._on_rename_camera, "Give the shown camera a name (e.g. 'left', 'C2 north')."),
                ("Solve all", self._on_solve_all,
                 "Solve every camera, one after the other, each with its own settings (the window waits). "
                 "Cameras that cannot be solved are reported.")):
            b = tk.Button(bar, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(6 if text == "Add camera" else 2, 0), pady=3)
            add_tooltip(b, tip)
        self._cam_info_var = tk.StringVar()
        info = tk.Label(bar, textvariable=self._cam_info_var, font=("Arial", 8), fg="#334466", bg=bg, anchor="w")
        info.pack(side="left", padx=8, fill="x", expand=True)
        add_tooltip(info, "Rows with X / Y / Z are shared by all cameras (name, X, Y, Z); u, v, line, weight and "
                          "use are per camera. Rows without X / Y / Z belong to this camera only.")
        self._update_cam_combo()

    def _update_cam_combo(self) -> None:
        labels = [f"{k + 1}: {c['name']}" for k, c in enumerate(self._cams)]
        self._cam_var.set(labels[self._cur])
        if self._cam_combo is not None:
            try:
                self._cam_combo.configure(values=labels)
            except tk.TclError:
                self._cam_combo = None
        if self._cam_info_var is not None:
            n_sh = sum(1 for r in self.rows if is_shared_row(r))
            self._cam_info_var.set(f"{len(self._cams)} camera(s); {n_sh} shared point(s), "
                                   f"{len(self.rows) - n_sh} row(s) of this camera only")

    def _refresh_all(self) -> None:
        self._apply_net(self.rows)                   # rows with '?' get the network's coordinates
        super()._refresh_all()
        if self._cam_info_var is not None:
            self._update_cam_combo()

    def _rebuild_inspector(self) -> None:
        """Build the inspector again for the shown camera, keeping the window,
        the selected tabs, the pane sash and the 3D view direction."""
        if not self.is_inspector_open():
            return
        body, win = self._inspector_body, self._inspector_win
        keep = {"geom": win.geometry(), "v3": None, "tabs": [], "sash": None}
        for nb in self._notebooks(body):
            try:
                keep["tabs"].append(nb.index(nb.select()))
            except tk.TclError:
                keep["tabs"].append(0)
        if self._v3 is not None:
            v = self._v3
            keep["v3"] = (v.yaw, v.pitch, v.zoom, v.target.copy(), v.radius, v.fitted)
        panes = self._find(body, tk.PanedWindow)
        if panes:
            try:
                keep["sash"] = panes[0].sash_coord(0)
            except tk.TclError:
                pass
        help_popup = self._help_popup
        for w in body.winfo_children():
            w.destroy()
        self.build_inspector(body)
        self._help_popup = help_popup
        win.geometry(keep["geom"])
        if keep["sash"] is not None:
            panes = self._find(body, tk.PanedWindow)
            if panes:
                try:
                    win.update_idletasks()
                    panes[0].sash_place(0, *keep["sash"])
                except tk.TclError:
                    pass
        for nb, idx in zip(self._notebooks(body), keep["tabs"]):
            try:
                nb.select(idx)
            except tk.TclError:
                pass
        if keep["v3"] is not None and self._v3 is not None:
            v = self._v3
            v.yaw, v.pitch, v.zoom, v.target, v.radius, v.fitted = keep["v3"]
        self._refresh_right()

    @staticmethod
    def _find(widget, cls) -> list:
        out, todo = [], [widget]
        while todo:
            w = todo.pop(0)
            for c in w.winfo_children():
                if isinstance(c, cls):
                    out.append(c)
                todo.append(c)
        return out

    def _notebooks(self, body) -> list:
        """[left notebook, right notebook] (the order they were built in)."""
        nbs = self._find(body, ttk.Notebook)
        right = [nb for nb in nbs if nb is self._rnb]
        return [nb for nb in nbs if nb is not self._rnb][:1] + right

    def _on_add_camera(self) -> None:
        k = self._add_camera()
        self._update_cam_combo()
        self._switch_camera(k)

    def _on_remove_camera(self) -> None:
        if len(self._cams) <= 1:
            messagebox.showinfo("Remove camera", "The node needs at least one camera.", parent=self._dlg_parent())
            return
        busy = self._busy()
        if busy:
            messagebox.showinfo("Remove camera", f"{busy.capitalize()} is running: wait for it or stop it first.",
                                parent=self._dlg_parent())
            return
        name = self._cams[self._cur]["name"]
        if not messagebox.askyesno("Remove camera", f"Remove '{name}' with its image points, chessboard images, "
                                                    f"settings, result and runs?", parent=self._dlg_parent()):
            return
        self._on_search_close()
        gone = self._cur
        nxt = gone - 1 if gone > 0 else 1
        self._restore(nxt)                      # the shown camera's live state is dropped
        del self._cams[gone]
        self._feat_drop_camera(gone)
        self._cur = nxt if nxt < gone else 0
        self._infos = self._classify_all(self.rows)
        self._rebuild_inspector()
        self._update_face()
        self._push()

    def _on_rename_camera(self) -> None:
        name = simpledialog.askstring("Rename camera", "Camera name:", initialvalue=self._cams[self._cur]["name"],
                                      parent=self._dlg_parent())
        if name and name.strip():
            self._cams[self._cur]["name"] = name.strip()
            self._update_cam_combo()
            self._refresh_right()

    def _on_solve_all(self) -> None:
        busy = self._busy()
        if busy:
            messagebox.showinfo("Solve all", f"{busy.capitalize()} is running: wait for it or stop it first.",
                                parent=self._dlg_parent())
            return
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        msgs = self._solve_all()
        self._refresh_all()
        self._sync_sliders()
        self._push()
        messagebox.showinfo("Solve all", "\n".join(msgs), parent=self._dlg_parent())

    def _solve_all(self) -> list:
        """Solve every camera with its settings; one message per camera."""
        win = self._inspector_win
        try:
            if win is not None:
                win.configure(cursor="watch")
                win.update_idletasks()
        except tk.TclError:
            win = None
        msgs = []
        try:
            for k in range(len(self._cams)):
                name = self._cams[k]["name"]
                with self._as_camera(k):
                    try:
                        plan = self._prepare_solve()
                        plan["force_lsq"] = bool(self._force_lsq_var.get())
                        out = run_plan(plan)
                        self._apply_result(out, plan, [dict(r) for r in self.rows], set(self._cb_use), push=False)
                        msgs.append(f"{name}: RMS {out['rms']:.3f} px" + ("" if out["success"] else " (NOT converged)"))
                    except Exception as e:
                        msgs.append(f"{name}: not solved -- {e}")
        finally:
            if win is not None:
                try:
                    win.configure(cursor="")
                except tk.TclError:
                    pass
        return msgs

    # ── 3D: all cameras ────────────────────────────────────────────────────
    def _build_3d_tab(self, tab) -> None:
        bar = tk.Frame(tab)
        bar.pack(fill="x")
        self._pack_view_checks(tab, bar, "3d", self._update_3d)
        super()._build_3d_tab(tab)
        note = tk.Label(tab, font=("Arial", 8), fg="#4a5568", anchor="w", justify="left", text=(
            "'points image (object frame)' = ALL cameras with a pose in the points (world) frame, with every "
            "point; the selected camera thick. The other modes show the selected camera."))
        note.pack(fill="x")
        note.bind("<Configure>", lambda e: note.configure(wraplength=max(200, e.width - 10)))

    def _camera_scene_data(self, k: int):
        """(K, size, (rvec, tvec), {row id: (point, unknown, name)}) of camera
        k in the points frame, or None."""
        with self._as_camera(k):
            res, em = self._res, self._eval_map
            if res is None or res.get("points_pose") is None:
                return None
            pts = {}
            if em is not None and em["pi"] is not None:
                for i in em["pt_rows"]:
                    o = self._solved_obj(i)
                    if np.all(np.isfinite(o)) and self._row_shown(self.rows[i], "3d"):
                        pts[self.rows[i]["id"]] = (np.asarray(o, float), self._infos[i]["axis"],
                                                   self.rows[i]["name"])
            return res["K"], self._image_size() or (1000, 1000), res["points_pose"], pts

    def _scene_3d(self) -> tuple:
        if not self._v3_mode_var.get().startswith("points"):
            return super()._scene_3d()
        cams = [(k, self._camera_scene_data(k)) for k in range(len(self._cams))]
        cams = [(k, d) for k, d in cams if d is not None]
        if not cams:
            return [], "No camera has a pose in the points (world) frame yet: Solve with the point table."
        pts = {}
        for k, d in sorted(cams, key=lambda t: t[0] == self._cur):     # the shown camera's '?' values win
            pts.update(d[3])
        # known shared points without a result in any camera are drawn too
        for r in self.rows:
            info = classify_row(r)
            if r["id"] not in pts and info["obj"] is not None and info["axis"] is None and is_shared_row(r) \
                    and self._row_shown(r, "3d"):
                pts[r["id"]] = (np.asarray(info["obj"], float), None, r["name"])
        try:
            cam = float(self._v3_cam_var.get())
        except (tk.TclError, ValueError):
            cam = 0.3
        centers = []
        for _k, d in cams:
            R, _ = cv2.Rodrigues(np.asarray(d[2][0], float))
            centers.append(-R.T @ np.asarray(d[2][1], float))
        allp = np.vstack([p for p, _u, _n in pts.values()] + [c[None] for c in centers]) if pts else np.vstack(centers)
        ext = float(np.max(np.ptp(allp, axis=0))) or 1.0
        scene = axes_lines(np.zeros(3), 0.15 * ext)
        known = [p for p, u, _n in pts.values() if u is None]
        unk = [p for p, u, _n in pts.values() if u is not None]
        if known:
            scene.append(("dot", np.array(known), KIND_COLORS["point"], 3))
        if unk:
            scene.append(("dot", np.array(unk), KIND_COLORS["unknown"], 4))
        if len(pts) <= 80 and self._shows("3d", "names"):
            scene += [("text", p, name, "#555555") for p, _u, name in pts.values()]
        if self._shows("3d", "axes") and unk:
            objs = np.array([p for p, _u, _n in pts.values()])
            for p, u, _n in pts.values():
                if u is not None:
                    seg = axis_segment(p, u, objs, n=2)
                    scene.append(("line", seg, KIND_COLORS["unknown"], 1))
        for (k, d), C in zip(cams, centers):
            R, _ = cv2.Rodrigues(np.asarray(d[2][0], float))
            col = CAMERA_COLORS[k % len(CAMERA_COLORS)]
            if self._shows("3d", "projections"):           # rays: camera centre -> the points it sees
                scene += [("line", np.array([C, pts[i][0]]), col, 1) for i in d[3] if i in pts]
            scene += frustum_lines(R, d[2][1], d[0], d[1], cam * ext, col, 3 if k == self._cur else 1)
            scene.append(("text", C, self._cams[k]["name"], col))
        scene += self._grid_scene("points")
        return scene, ""

    # ── project ────────────────────────────────────────────────────────────
    def _data_name(self, name: str) -> str:
        return f"cam{self._cur + 1}_{name}"

    def get_params(self) -> dict:
        cams = []
        for k in range(len(self._cams)):
            with self._as_camera(k):
                p = CameraCalibrationNode.get_params(self)
                p["row_ids"] = [r["id"] for r in self.rows]
                p["row_src"] = [r.get("src", "") for r in self.rows]
                p["row_use_state"] = ["auto_off" if r.get("auto_off") else ("hand" if r.get("use_by_hand") else "")
                                      for r in self.rows]
                cams.append(p)
        return {"cameras": cams, "camera_names": [c["name"] for c in self._cams], "current": self._cur,
                "camera_meta": [{"keep_intr": bool(c.get("keep_intr")), "feat_box": c.get("feat_box")}
                                for c in self._cams],
                "detect": self._det_params(),
                "network": self._net_params(),
                "view_show": self._view_show_params()}

    def set_params(self, params: dict) -> None:
        cam_params = params.get("cameras")
        if not isinstance(cam_params, list) or not cam_params:
            cam_params = [params]                        # a single-camera (Camera Calibration) params dict
        names = list(params.get("camera_names") or [])
        meta = list(params.get("camera_meta") or [])
        self._net_load(params.get("network"))        # before the rows are refreshed (their '?' solutions)
        self._det_load(params.get("detect"))
        self._on_search_close()
        ui = self._detach_ui()
        try:
            # fresh cameras: camera 0 in the live attributes, the others stored
            for key, v in _fresh_data().items():
                setattr(self, key, v)
            self._cams = [{"name": "", "state": None}]
            self._cur = 0
            for _k in range(1, len(cam_params)):
                self._cams.append({"name": "", "state": dict(_fresh_data(), **self._clone_settings())})
            max_id = 0
            for k, p in enumerate(cam_params):
                self._cams[k]["name"] = str(names[k]) if k < len(names) and names[k] else f"Camera {k + 1}"
                if k < len(meta) and isinstance(meta[k], dict):
                    self._cams[k]["keep_intr"] = bool(meta[k].get("keep_intr"))
                    if meta[k].get("feat_box"):
                        self._cams[k]["feat_box"] = [float(v) for v in meta[k]["feat_box"]]
                with self._as_camera(k):
                    self._id_queue = iter(p.get("row_ids") or [])
                    try:
                        CameraCalibrationNode.set_params(self, p)
                        for r, src in zip(self.rows, p.get("row_src") or []):
                            if src:
                                r["src"] = src
                        saved_use = [bool(rec[8]) if len(rec) > 8 and rec[8] is not None else True
                                     for rec in p.get("rows") or []]
                        for i, (r, st) in enumerate(zip(self.rows, p.get("row_use_state") or [])):
                            if st == "auto_off":
                                r["auto_off"] = True
                            elif st == "hand":                # the refresh above may have changed it: undo
                                r["use_by_hand"] = True
                                r.pop("auto_off", None)
                                if i < len(saved_use):
                                    r["use"] = saved_use[i]
                        self._refresh_all()
                    finally:
                        self._id_queue = None
                    max_id = max([max_id] + [r["id"] for r in self.rows])
            self._next_id = max_id + 1
            self._unify_names(prefer=0)                  # older projects: one point per name
            self._view_show_load(params.get("view_show"))
            cur = params.get("current", 0)
            cur = cur if isinstance(cur, int) and 0 <= cur < len(self._cams) else 0
            if cur != self._cur:
                self._store(self._cur)
                self._restore(cur)
                self._cur = cur
        finally:
            self._attach_ui(ui)
        if self.is_inspector_open():
            self._rebuild_inspector()
        else:
            self._refresh_all()
        self._update_face()
