# node_editor/pnp_engine.py
"""
Poses of several cameras in one world frame from surveyed points (solvePnP),
with the intrinsics fixed. Plain functions, no Tk (used by the Solve PnP
node, node_editor/nodes/solve_pnp_node.py).

Model: X_cam = R(rvec) X_world + tvec, pixel = distort(K, D, X_cam). Only the
6 pose values of each camera are solved; K and D come from an earlier
calibration (e.g. chessboard photos).

solve_camera
    1. cv2.solvePnP with SOLVEPNP_SQPNP (Terzakis and Lourakis 2020; no
       initial value needed, planar and non-planar points) on the used points;
    2. cv2.solvePnPRefineLM: least squares of the reprojection error.
    The covariance of the pose is s^2 (J^T J)^-1 with s from the residuals.

solve_all: which points are wrong?
    A wrong SURVEYED coordinate is wrong in every camera, so it has to be left
    out of every camera, or the cameras end up in slightly different world
    frames and rays do not meet. Points are therefore judged together: all
    cameras are solved, each point gets the median over its cameras of its
    reprojection error, and while the worst point is above 'max_err' px it is
    dropped from all cameras and everything is solved again. Dropped points
    are still projected, and one whose error falls below the limit afterwards
    is taken back (once per point, so this ends).

check_points
    Independent of the survey: each point is triangulated from the solved
    cameras and compared with its surveyed coordinates (dX, dY, dZ). A large
    difference with a small triangulation error means the coordinate is wrong,
    not the picked pixel.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

MISSING = {"", "*", "nan", "none", "-1", "-1.0", "?"}


# ══ table of points ══════════════════════════════════════════════════════════

def _num(v) -> float:
    if v is None or str(v).strip().lower() in MISSING:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _coord(v) -> float:
    """A world coordinate: -1 is a valid value here."""
    if v is not None and str(v).strip() in ("-1", "-1.0"):
        return -1.0
    return _num(v)


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", re.sub(r"\(.*?\)", "", str(s or "")).lower())


def read_points_table(path: str, sheet: str = "") -> dict:
    """An .xlsx / .csv table with a header row: name, Xw, Yw, Zw and for each camera
    '<camera> Xi', '<camera> Yi' ('(mm)', '(pixel)', blanks and '__' do not matter).
    Image values -1, '*' and empty cells = not seen. Rows without a name are skipped.
    -> {"names": [N], "obj": (N, 3), "img": {camera: (N, 2)}}"""
    if str(path).lower().endswith(".csv"):
        import csv
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = [list(r) for r in csv.reader(fh)]
    else:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            if sheet and sheet not in wb.sheetnames:
                raise ValueError(f"no sheet '{sheet}' (there are: {', '.join(wb.sheetnames)})")
            rows = [list(r) for r in (wb[sheet] if sheet else wb.worksheets[0]).iter_rows(values_only=True)]
        finally:
            wb.close()
    if not rows:
        raise ValueError("the table is empty")
    head = [_norm(h) for h in rows[0]]

    def col(*names):
        return next((i for i, h in enumerate(head) if h in names), None)
    ix, iy, iz = col("xw", "x"), col("yw", "y"), col("zw", "z")
    if None in (ix, iy, iz):
        raise ValueError("the header row needs the columns Xw, Yw, Zw")
    iname = col("marker", "name", "pointname", "point", "id")
    iname = 0 if iname is None else iname
    cams = {}
    for i, h in enumerate(head):
        if h.endswith("xi") and len(h) > 2 and h[:-2] + "yi" in head:
            label = re.sub(r"[\s_]*xi\s*$", "", re.sub(r"\(.*?\)", "", str(rows[0][i])), flags=re.I).strip()
            cams[label] = (i, head.index(h[:-2] + "yi"))
    names, obj, img = [], [], {c: [] for c in cams}
    for r in rows[1:]:
        r = r + [None] * (len(head) - len(r))
        if r[iname] is None or not str(r[iname]).strip():
            continue
        n = r[iname]
        names.append(str(int(n)) if isinstance(n, float) and n.is_integer() else str(n).strip())
        obj.append([_coord(r[i]) for i in (ix, iy, iz)])
        for c, (a, b) in cams.items():
            uv = [_num(r[a]), _num(r[b])]
            img[c].append(uv if np.all(np.isfinite(uv)) else [np.nan, np.nan])
    return {"names": names, "obj": np.array(obj, float).reshape(-1, 3),
            "img": {c: np.array(v, float).reshape(-1, 2) for c, v in img.items()}}


# ══ poses ════════════════════════════════════════════════════════════════════

def project(K, D, rvec, tvec, X) -> np.ndarray:
    X = np.asarray(X, float).reshape(-1, 3)
    out = np.full((len(X), 2), np.nan)
    ok = np.all(np.isfinite(X), 1)
    if ok.any():
        out[ok] = cv2.projectPoints(X[ok], np.asarray(rvec, float), np.asarray(tvec, float), np.asarray(K, float),
                                    np.asarray(D, float))[0].reshape(-1, 2)
    return out


def solve_camera(K, D, obj, img, use) -> dict:
    """Pose of one camera from the points `use` that it sees; see the module doc."""
    obj, img = np.asarray(obj, float), np.asarray(img, float)
    seen = np.all(np.isfinite(obj), 1) & np.all(np.isfinite(img), 1)
    ok = seen & np.asarray(use, bool)
    if ok.sum() < 4:
        raise ValueError(f"only {int(ok.sum())} usable points (4 or more needed, 6 or more advised)")
    K, D = np.asarray(K, float), np.asarray(D, float)
    good, rv, tv = cv2.solvePnP(obj[ok], img[ok], K, D, flags=cv2.SOLVEPNP_SQPNP)
    if not good:
        raise ValueError("solvePnP found no pose")
    rv, tv = cv2.solvePnPRefineLM(obj[ok], img[ok], K, D, rv, tv,
                                  (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-12))
    prj, J = cv2.projectPoints(obj[ok], rv, tv, K, D)
    r = (prj.reshape(-1, 2) - img[ok]).ravel()
    J = J[:, :6]
    dof = max(1, len(r) - 6)
    s2 = float(r @ r) / dof
    R = cv2.Rodrigues(rv)[0]
    err = project(K, D, rv, tv, obj) - img                          # NaN where not seen
    return {"rvec": rv.reshape(3), "tvec": tv.reshape(3), "centre": (-R.T @ tv).reshape(3), "err": err,
            "used": ok, "seen": seen, "rms": float(np.sqrt(np.mean(r ** 2) * 2)),
            "std": np.sqrt(np.diag(s2 * np.linalg.pinv(J.T @ J)))}


def solve_all(cams: list, obj, imgs: list, use=None, max_err: float = 0.0) -> dict:
    """cams [(K, D)], imgs [(N, 2)] of C cameras. max_err > 0: drop wrong points
    from every camera (module doc). -> {"cams": [result], "use": (N,), "dropped": [index]}"""
    obj = np.asarray(obj, float)
    use = np.ones(len(obj), bool) if use is None else np.asarray(use, bool).copy()
    allowed, back = use.copy(), set()

    def run():
        res = [solve_camera(K, D, obj, im, use) for (K, D), im in zip(cams, imgs)]
        e = np.array([np.linalg.norm(r["err"], axis=1) for r in res])
        with np.errstate(all="ignore"):
            score = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in e.T])
        return res, score
    res, score = run()
    while max_err > 0:
        s = np.where(use & np.isfinite(score), score, -1.0)
        if s.max() > max_err and use.sum() > 6:
            use[int(np.argmax(s))] = False
        else:
            ret = [i for i in np.flatnonzero(allowed & ~use & np.isfinite(score))
                   if score[i] <= max_err and i not in back]
            if not ret:
                break
            i = min(ret, key=lambda q: score[q])
            use[i] = True
            back.add(i)
        res, score = run()
    return {"cams": res, "use": use, "dropped": [int(i) for i in np.flatnonzero(allowed & ~use)], "score": score}


def check_points(cams: list, poses: list, obj, imgs: list) -> tuple[np.ndarray, np.ndarray]:
    """Points triangulated from the solved cameras minus the surveyed ones (N, 3), and the
    RMS reprojection error of that triangulation (N,) px; NaN when fewer than 2 cameras see it."""
    from node_editor.nodes.stereo_triangulation_node import triangulate_views
    x, _r, e = triangulate_views([(K, D, p["rvec"], p["tvec"]) for (K, D), p in zip(cams, poses)], np.stack(imgs))
    n = np.isfinite(e[..., 0]).sum(0)
    with np.errstate(all="ignore"):
        rms = np.sqrt(np.nansum(e ** 2, axis=(0, 2)) / np.where(n > 0, n, np.nan))
    return x - np.asarray(obj, float), rms


def leave_one_out(cams: list, obj, imgs: list, use, base: list) -> list:
    """Solve every camera again without one used point at a time; `base` = the poses with
    all points of `use`. -> [{"i", "shift": (C,) move of each camera's centre (world unit),
    "turn": (C,) rotation (degree), "rms": (C,), "obj": RMS move of the points triangulated
    from the new poses, "own": error (px) of the left-out point in each camera, "error"}]"""
    obj, use = np.asarray(obj, float), np.asarray(use, bool)
    x0 = check_points(cams, base, obj, imgs)[0]
    out = []
    for i in np.flatnonzero(use):
        if not any(b["used"][i] for b in base):
            continue
        u = use.copy()
        u[i] = False
        row = {"i": int(i), "error": ""}
        try:
            r = [solve_camera(K, D, obj, im, u) if b["used"][i] else b for (K, D), im, b in zip(cams, imgs, base)]
        except (ValueError, cv2.error) as e:
            out.append(dict(row, error=str(e)))
            continue
        d = (check_points(cams, r, obj, imgs)[0] - x0)[u]
        d = d[np.isfinite(d).all(1)]
        turn = [np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(a["rvec"])[0] @ cv2.Rodrigues(b["rvec"])[0].T)[0]))
                for a, b in zip(r, base)]
        out.append(dict(row, shift=np.array([np.linalg.norm(a["centre"] - b["centre"]) for a, b in zip(r, base)]),
                        turn=np.array(turn), rms=np.array([a["rms"] for a in r]),
                        obj=float(np.sqrt(np.mean(np.sum(d ** 2, 1)))) if len(d) else np.nan,
                        own=np.array([np.linalg.norm(a["err"][i]) for a in r])))
    return out
