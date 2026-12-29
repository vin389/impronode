# node_editor/legacy_calib.py
"""
Settings of the RETIRED calibration nodes -> Camera Calibration settings
(no Tk), so projects saved with them still open:

  camera_calib            (recycle_bin/node_editor/nodes/calib_nodes.py)
      'single' mode: 3D / 2D point texts of one image ('pts3d', 'pts2d'),
      the image size, a guess of cmat / dvec and 15 or 17 OpenCV calibration
      flags (CALIB_FLAG_ORDER); 'chessboard' mode: board size and files.
  chessboard_calibration  (recycle_bin/node_editor/nodes/chessboard_calibration_node.py)
      {'settings': {'detection', 'selection', 'calibration'}, 'result_file'}

convert(params) -> (params for CameraCalibrationNode.set_params, notes) when
`params` is in one of the old formats, else (params, []). The notes say
what could not be carried over; the node shows them in the load report.
The old nodes did not save their RESULT (they calibrated again on a
trigger), so a converted node solves once after loading (the node does it:
see CameraCalibrationNode.set_params).
"""

from __future__ import annotations

import math

import numpy as np

# The order of the old node's flag check boxes (its saved 'flag_values');
# projects from before the last two were added have the first 15.
CALIB_FLAG_ORDER = ("USE_INTRINSIC_GUESS", "FIX_ASPECT_RATIO", "FIX_PRINCIPAL_POINT", "ZERO_TANGENT_DIST",
                    "FIX_FOCAL_LENGTH", "FIX_K1", "FIX_K2", "FIX_K3", "FIX_K4", "FIX_K5", "FIX_K6",
                    "RATIONAL_MODEL", "THIN_PRISM_MODEL", "TILTED_MODEL", "FIX_TANGENT_DIST", "USE_LU", "USE_QR")

# Old output / input pin names -> Camera Calibration pin names (None = no
# such pin any more: the link is dropped and reported).
OUTPUT_PIN_MAP = {"imgsize": "img_size", "image_pts": "img_pts", "object_pts": "obj_pts", "proj_err": "pt_err",
                  "done": None,
                  # chessboard_calibration
                  "object_points": "cb_obj_pts", "image_points": "cb_img_pts", "per_image_error": "cb_err",
                  "rms_error": "rms", "sharpness": None, "source_index": None}
INPUT_PIN_MAP = {"images": "image", "trigger": None}


def is_camera_calib(params: dict) -> bool:
    return isinstance(params, dict) and ("pts3d" in params or "flag_values" in params) and "rows" not in params


def is_chessboard_calibration(params: dict) -> bool:
    s = params.get("settings") if isinstance(params, dict) else None
    return isinstance(s, dict) and "detection" in s and "rows" not in params


def convert(params: dict):
    if is_camera_calib(params):
        return convert_camera_calib(params)
    if is_chessboard_calibration(params):
        return convert_chessboard_calibration(params)
    return params, []


# ── helpers ───────────────────────────────────────────────────────────────

def _matrix(text, cols: int):
    """The old node's parser: numbers separated by spaces / tabs / commas,
    `cols` per row (a trailing comma is fine); None if it cannot be read."""
    try:
        nums = [float(t) for t in str(text or "").replace(",", " ").replace("\t", " ").split() if t.strip()]
        if not nums or len(nums) % cols:
            return None
        return np.array(nums, dtype=np.float64).reshape(-1, cols)
    except ValueError:
        return None


def _num(v) -> str:
    """A table cell: the number as text (whole numbers without '.0')."""
    v = float(v)
    return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)


def _flags(values) -> set:
    out = set()
    for name, v in zip(CALIB_FLAG_ORDER, list(values or [])):
        try:
            if int(v):
                out.add(name)
        except (TypeError, ValueError):
            pass
    return out


def _model(rational: bool, thin_prism: bool, tilted: bool) -> str:
    return "tilted" if tilted else "thin_prism" if thin_prism else "rational" if rational else "simple"


def _intrinsics(flags: set, K, D, size) -> tuple:
    """(fixed parameter names, initial values {name: text}, fix_aspect)
    from OpenCV calibration flags, a guess K (3x3 or None) and D."""
    fixed, init = set(), {}
    guess = "USE_INTRINSIC_GUESS" in flags and K is not None
    if guess:
        init.update(fx=_num(K[0, 0]), fy=_num(K[1, 1]), cx=_num(K[0, 2]), cy=_num(K[1, 2]))
    if "FIX_FOCAL_LENGTH" in flags:
        fixed |= {"fx", "fy"}
    if "FIX_PRINCIPAL_POINT" in flags:
        fixed |= {"cx", "cy"}
        if not guess and size:                         # OpenCV: the image centre
            init.update(cx=_num((size[0] - 1) / 2.0), cy=_num((size[1] - 1) / 2.0))
    d = list(np.ravel(D)) if (guess and D is not None) else []
    names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "taux", "tauy")
    for n, v in zip(names, d):
        init[n] = _num(v)
    for k in range(1, 7):
        if f"FIX_K{k}" in flags:
            fixed.add(f"k{k}")
    if "ZERO_TANGENT_DIST" in flags or "FIX_TANGENT_DIST" in flags:
        fixed |= {"p1", "p2"}
        if "ZERO_TANGENT_DIST" in flags:
            init.update(p1="0", p2="0")
    return fixed, init, "FIX_ASPECT_RATIO" in flags


# ── camera_calib ──────────────────────────────────────────────────────────

def convert_camera_calib(p: dict):
    notes = []
    try:
        size = (int(p.get("img_w", 0)), int(p.get("img_h", 0)))
    except (TypeError, ValueError):
        size = None
    size = size if size and size[0] > 0 and size[1] > 0 else None
    p3, p2 = _matrix(p.get("pts3d"), 3), _matrix(p.get("pts2d"), 2)
    rows = []
    if p3 is not None or p2 is not None:
        n = max(len(p3) if p3 is not None else 0, len(p2) if p2 is not None else 0)
        if p3 is not None and p2 is not None and len(p3) != len(p2):
            notes.append(f"{len(p3)} 3D points but {len(p2)} image points: the rows without both are kept "
                         f"without the missing part.")
        for k in range(n):
            xyz = [_num(v) if math.isfinite(v) else "" for v in p3[k]] if p3 is not None and k < len(p3) \
                else ["", "", ""]
            uv = [float(v) for v in p2[k]] if p2 is not None and k < len(p2) else [math.nan, math.nan]
            uv = [v if math.isfinite(v) else None for v in uv]
            rows.append([f"P{k + 1:03d}", *xyz, uv[0], uv[1], "", 1.0, None])
    elif str(p.get("pts3d", "")).strip() or str(p.get("pts2d", "")).strip():
        notes.append("the 3D / 2D point texts could not be read; the point table is empty.")
    flags = _flags(p.get("flag_values"))
    K = _matrix(p.get("cmat_guess"), 3)
    K = K if K is not None and K.shape == (3, 3) else None
    D = _matrix(p.get("dvec_guess"), 1)
    fixed, init, aspect = _intrinsics(flags, K, D, size)
    out = {"model": _model("RATIONAL_MODEL" in flags, "THIN_PRISM_MODEL" in flags, "TILTED_MODEL" in flags),
           "fixed": sorted(fixed), "initial": init, "fix_aspect": aspect,
           "image_size": [str(size[0]), str(size[1])] if size else ["", ""],
           "rows": rows, "legacy_solve": bool(rows)}
    xs, ys, zs = (str(p.get(k, "") or "").strip() for k in ("grid_xs", "grid_ys", "grid_zs"))
    if xs or ys:
        out["grids"] = [{"on": True, "name": "grid", "xs": xs or "0", "ys": ys or "0", "zs": zs or "0",
                         "frame": "points", "color": "cyan"}]
    if p.get("mode") == "chessboard":
        files = [f.strip() for f in str(p.get("cb_files", "")).splitlines() if f.strip()]
        out["cb_settings"] = {"det": {"ncol": str(p.get("cb_nx", 7)), "nrow": str(p.get("cb_ny", 7)),
                                      "square": str(p.get("cb_dx", 25.4)), "square_y": str(p.get("cb_dy", ""))},
                              "files": files, "use_points": False, "use_cb": True}
        out["legacy_solve"] = False
        notes.append("chessboard mode: press Detect in the Chessboard tab, then Solve (the old node did not "
                     "save its corners).")
    if p.get("undistort"):
        notes.append("the old 'undistort' view option is now the Undistort tab (or an Undistortion node).")
    return out, notes


# ── chessboard_calibration ────────────────────────────────────────────────

def convert_chessboard_calibration(p: dict):
    s = p.get("settings") or {}
    det, sel, cal = s.get("detection") or {}, s.get("selection") or {}, s.get("calibration") or {}
    flags = {name for name, key in (("USE_INTRINSIC_GUESS", "use_intrinsic_guess"),
                                    ("FIX_ASPECT_RATIO", "fix_aspect_ratio"),
                                    ("FIX_PRINCIPAL_POINT", "fix_principal_point"),
                                    ("FIX_FOCAL_LENGTH", "fix_focal_length"),
                                    ("ZERO_TANGENT_DIST", "zero_tangent_dist"))
             if cal.get(key)} | {f"FIX_K{k}" for k in range(1, 7) if cal.get(f"fix_k{k}")}
    K = None
    try:
        K = np.array([[float(cal["guess_fx"]), 0, float(cal["guess_cx"])],
                      [0, float(cal["guess_fy"]), float(cal["guess_cy"])], [0, 0, 1.0]])
    except (KeyError, TypeError, ValueError):
        pass
    fixed, init, aspect = _intrinsics(flags, K, None, None)
    if cal.get("fix_s1_s4"):
        fixed |= {"s1", "s2", "s3", "s4"}
    if cal.get("fix_taux_tauy"):
        fixed |= {"taux", "tauy"}
    out_det = {"ncol": str(det.get("ncol", "9")), "nrow": str(det.get("nrow", "6")),
               "square": str(det.get("square_size", "25")), "square_y": "",
               "max_width": str(det.get("max_width", "1200")), "threads": str(det.get("threads", "4")),
               "adaptive": bool(det.get("adaptive_thresh", True)), "normalize": bool(det.get("normalize_image", True)),
               "fast": bool(det.get("fast_check", True))}
    out_sel = {"target": str(sel.get("target_count", "20")), "min_sharp": str(sel.get("min_sharpness", "0")),
               "diversity": str(sel.get("diversity_threshold", "0.03"))}
    out = {"model": _model(bool(cal.get("rational_model")), bool(cal.get("thin_prism_model")),
                           bool(cal.get("tilted_model"))),
           "fixed": sorted(fixed), "initial": init, "fix_aspect": aspect, "rows": [],
           "cb_settings": {"det": out_det, "sel": out_sel, "use_points": False, "use_cb": True}}
    notes = ["press Detect in the Chessboard tab, then Solve (the old node kept its detections in a separate "
             "result file" + (f" '{p['result_file']}'" if p.get("result_file") else "") + ", not read here)."]
    return out, notes
