# node_editor/rectify_engine.py
"""
Metric rectification of a surface (no Tk): an image of the surface itself,
with a constant density (pixels per unit length) and fixed axes, sampled
from a calibrated camera photo -- the perspective and the lens distortion
are removed, so displacement and strain can be measured in length units.

Shape: PLANE (this module). Cylinder and L-shape (two planes, one rigid
motion each) follow the same scheme.

THE SURFACE MOVES. Its pose is computed for EVERY photo from that photo's
3D points (e.g. control points tracked in two cameras and triangulated),
so every photo has its own map. What is fixed (decided on the REFERENCE
photo, default the first) is the shape, the density, the rectified image
size and where the ANCHOR point lies in it:

  surface frame of a photo   origin O = the anchor point's 3D position;
                             axes R = [x y z] (columns), z = x cross y
  pixel (j, i) of the image  surface coordinates
                               a1 = (j - col0) / ppx     (along x)
                               a2 = (row0 - i) / ppx     (along y, image rows go DOWN)
                             3D point  X = O + a1 x + a2 y
                             -> projected into the camera (cv2.projectPoints,
                             full distortion) -> the remap position.
  The anchor is always at pixel (col0, row0): displacements measured in the
  rectified images are relative to the anchor (and to the surface frame).

AXES of a photo (pose 'axes', the default): the user's two points P_i -> P_j
give the PRIMARY axis exactly (x, or y if chosen); P_k -> P_l give the
direction of the other one; z = x cross y; then the other axis is made
orthogonal ('keep primary'), or the primary one ('keep secondary'), or both
are turned by half the angle ('split': the bisector of the two directions
is kept, x and y at +-45 deg from it).

ANCHORED RIGID FIT (pose 'rigid', or a fallback when an axis point failed):
the reference photo gives every point its surface coordinates q_i (fixed);
for a photo, O = the anchor's position exactly, and R minimises
sum |R (q_i - q_a) - (X_i - X_a)|^2 over the other points (Kabsch /
Umeyama: SVD of the 3 x 3 correlation matrix, reflection excluded).

OUTLIERS. The points come from tracking + triangulation; a tracking failure
gives one far-off point. The residual of a point is its distance to where
the anchored rigid fit of all points puts it. While the largest residual
exceeds the threshold and more than the minimum number of points are left,
that point is left out and the fit is repeated. A left-out point that
defines an axis (or the anchor) makes the photo FLAGGED: with 'axes' it is
warned about (or, with the fallback on, the photo's pose is the anchored
rigid fit of the remaining points).
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np

SHAPES = {"plane": 0, "cylinder": 1, "L": 2}


def _unit(v, what: str) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f"{what}: the two points are at the same place (or missing)")
    return v / n


def axes_frame(X, primary: str, ppair, spair, correction: str = "primary") -> np.ndarray:
    """(3, 3) rotation, columns x y z, from the points X (N, 3): the primary
    axis ('x' or 'y') along X[ppair[0]] -> X[ppair[1]], the other one towards
    X[spair[0]] -> X[spair[1]], corrected to be orthogonal ('primary' keeps
    the primary axis, 'secondary' keeps the other, 'split' turns both by
    half the angle). ValueError when the directions are parallel."""
    X = np.asarray(X, np.float64)
    p = _unit(X[ppair[1]] - X[ppair[0]], "primary axis")
    s = _unit(X[spair[1]] - X[spair[0]], "second axis")
    ex0, ey0 = (p, s) if primary == "x" else (s, p)
    z = np.cross(ex0, ey0)
    if np.linalg.norm(z) < 1e-6:
        raise ValueError("the two axes are parallel: choose other points")
    ez = z / np.linalg.norm(z)
    if correction == "split":
        u, w = _unit(ex0 + ey0, "axes"), _unit(ex0 - ey0, "axes")
        ex, ey = (u + w) / math.sqrt(2.0), (u - w) / math.sqrt(2.0)
    elif (correction == "primary") == (primary == "x"):
        ex, ey = ex0, np.cross(ez, ex0)                 # x kept, y made orthogonal
    else:
        ey, ex = ey0, np.cross(ey0, ez)                 # y kept, x made orthogonal
    return np.column_stack([ex, ey, np.cross(ex, ey)])


def rigid_anchored(q, X, anchor: int, use) -> np.ndarray:
    """Rotation R minimising sum |R (q_i - q_a) - (X_i - X_a)|^2 over the
    points in `use` (bool mask) other than the anchor a. q: (N, 3) surface
    coordinates (reference), X: (N, 3) this photo. ValueError with fewer than
    two usable non-collinear vectors."""
    q, X = np.asarray(q, np.float64), np.asarray(X, np.float64)
    m = np.asarray(use, bool).copy()
    m[anchor] = False
    a, b = q[m] - q[anchor], X[m] - X[anchor]
    if len(a) < 2:
        raise ValueError("the rigid fit needs the anchor and at least 2 more points")
    H = a.T @ b
    U, S, Vt = np.linalg.svd(H)
    if S[1] < 1e-9 * max(S[0], 1e-300):
        raise ValueError("the rigid fit points are on one line")
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def setup_reference(X0, settings: dict) -> dict:
    """The fixed part, from the reference photo's points X0 (N, 3) and the
    settings {anchor, primary, ppair, spair, correction}: R0, the surface
    coordinates q (N, 3) of every point (q = R0^T (X - X_anchor))."""
    X0 = np.asarray(X0, np.float64)
    a = int(settings["anchor"])
    if not np.all(np.isfinite(X0[a])):
        raise ValueError(f"the anchor P{a + 1} has no 3D position in the reference photo")
    R0 = axes_frame(X0, settings["primary"], settings["ppair"], settings["spair"], settings.get("correction", "primary"))
    q = (X0 - X0[a]) @ R0
    return {"R0": R0, "q": q, "anchor": a, "settings": dict(settings)}


# ── surface models (in the surface frame of the photo: the anchor at 0) ──

class PlaneModel:
    """The plane z = 0 of the surface frame: surface coordinates (a1, a2) =
    (x, y)."""
    shape, radius = "plane", 0.0

    def local(self, a1, a2):
        a1, a2 = np.broadcast_arrays(np.asarray(a1, np.float64), np.asarray(a2, np.float64))
        return np.stack([a1, a2, np.zeros_like(a1)], axis=-1)

    def params(self, q):
        q = np.asarray(q, np.float64)
        return q[..., :2].copy()

    def distance(self, q):
        return np.abs(np.asarray(q, np.float64)[..., 2])

    def describe(self) -> str:
        return "plane"


class CylinderModel:
    """A circular cylinder in the surface frame: axis direction u (unit),
    the axis point c nearest to the anchor (the anchor is at the origin, on
    the surface), radius rho. e_r = the direction from the axis to the
    anchor, e_t = the tangent there. Surface coordinates: ARC LENGTH along
    the circumference s = rho * theta (theta = 0 at the anchor) and HEIGHT h
    along the axis (h = 0 at the anchor) -- so the rectified pixels are square
    (unrolling a cylinder keeps lengths). axis_along: 'y' = the axis is
    (about) the frame's y: a1 = s, a2 = h (e.g. a column); 'x' = the axis is
    (about) x: a1 = h, a2 = s (e.g. a beam)."""
    shape = "cylinder"

    def __init__(self, c, u, rho: float, axis_along: str = "y"):
        u = np.asarray(u, np.float64) / np.linalg.norm(u)
        c = np.asarray(c, np.float64)
        c = c - (c @ u) * u                            # the axis point nearest to the anchor (origin)
        er = -c / np.linalg.norm(c)
        other = np.array([1.0, 0, 0]) if axis_along == "y" else np.array([0, 1.0, 0])
        if u @ (np.array([0, 1.0, 0]) if axis_along == "y" else np.array([1.0, 0, 0])) < 0:
            u = -u                                     # height grows along the frame's y (or x)
        et = np.cross(u, er)
        if et @ other < 0:
            et = -et                                   # arc length grows along the frame's x (or y)
        self.c, self.u, self.er, self.et = c, u, er, et
        self.radius = float(rho)
        self.axis_along = axis_along

    def _sh(self, a1, a2):
        return (a1, a2) if self.axis_along == "y" else (a2, a1)

    def local(self, a1, a2):
        a1, a2 = np.broadcast_arrays(np.asarray(a1, np.float64), np.asarray(a2, np.float64))
        s, h = self._sh(a1, a2)
        th = s / self.radius
        return (self.c + h[..., None] * self.u
                + self.radius * (np.cos(th)[..., None] * self.er + np.sin(th)[..., None] * self.et))

    def params(self, q):
        d = np.asarray(q, np.float64) - self.c
        h = d @ self.u
        r = d - h[..., None] * self.u
        s = self.radius * np.arctan2(r @ self.et, r @ self.er)
        return np.stack(self._sh(s, h), axis=-1)

    def distance(self, q):
        d = np.asarray(q, np.float64) - self.c
        r = d - (d @ self.u)[..., None] * self.u
        return np.abs(np.linalg.norm(r, axis=-1) - self.radius)

    def describe(self) -> str:
        tilt = math.degrees(math.acos(min(1.0, abs(self.u @ (np.array([0, 1.0, 0]) if self.axis_along == "y"
                                                            else np.array([1.0, 0, 0]))))))
        return f"cylinder, radius {self.radius:.6g}, axis {tilt:.3g} deg from the frame's {self.axis_along} axis"


def fit_cylinder(q, axis_along: str = "y", radius: float | None = None, fit_tilt: bool = True,
                 use=None, convex: bool = True) -> tuple:
    """Least-squares cylinder through the points q (N, 3) (surface frame of
    the reference photo, the anchor at the origin): residual of a point =
    its distance to the axis - radius. Unknowns: the axis tilt from the
    frame's axis_along axis (2, unless fit_tilt is False), the axis position
    (2) and the radius (1, unless given). Start: a circle fitted (Kasa) to
    the points projected along the frame axis. When the points do not tell
    on which side of the surface the axis is (e.g. 3 points, two of them on
    one generator line: two circles of the given radius fit), `convex`
    decides: True = the axis is on the -z side of the surface frame (seen
    from +z the surface bulges towards the viewer, e.g. a column seen from
    outside), False = on the +z side (e.g. inside a pipe). Returns
    (CylinderModel, rms of the distances). ValueError with too few points."""
    from scipy.optimize import least_squares
    q = np.asarray(q, np.float64)
    ok = np.all(np.isfinite(q), axis=1) if use is None else np.asarray(use, bool) & np.all(np.isfinite(q), axis=1)
    Q = q[ok]
    n_unk = 2 + (2 if fit_tilt else 0) + (0 if radius else 1)
    if len(Q) < max(3, n_unk):
        raise ValueError(f"the cylinder needs at least {max(3, n_unk)} points here ({len(Q)} given): "
                         f"give the radius and/or do not fit the axis tilt")
    a0 = np.array([0, 1.0, 0]) if axis_along == "y" else np.array([1.0, 0, 0])
    e1 = np.array([1.0, 0, 0]) if axis_along == "y" else np.array([0, 1.0, 0])
    e2 = np.array([0, 0, 1.0])
    P = np.column_stack([Q @ e1, Q @ e2])               # projected along the axis
    A = np.column_stack([2 * P, np.ones(len(P))])
    sol = np.linalg.lstsq(A, (P ** 2).sum(axis=1), rcond=None)[0]
    cx, cy = sol[0], sol[1]
    r0 = float(radius) if radius else math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-12))
    scale = max(float(np.ptp(P)), 1e-9)
    distinct = len(np.unique(np.round(P / (1e-6 * scale)), axis=0))
    if distinct < 3 or not np.isfinite(r0):
        if not radius:
            raise ValueError("the points do not determine the radius (fewer than 3 distinct positions around the "
                             "axis): give the radius")
        cx, cy, r0 = 0.0, (-1.0 if convex else 1.0) * float(radius), float(radius)

    def unpack(x):
        k = 0
        tx = ty = 0.0
        if fit_tilt:
            tx, ty, k = x[0], x[1], 2
        u = a0 + tx * e1 + ty * e2
        c = x[k] * e1 + x[k + 1] * e2
        rho = float(radius) if radius else x[k + 2]
        return c, u / np.linalg.norm(u), rho

    def res(x):
        c, u, rho = unpack(x)
        d = Q - c
        return np.linalg.norm(d - np.outer(d @ u, u), axis=1) - rho

    x0 = ([0.0, 0.0] if fit_tilt else []) + [cx, cy] + ([] if radius else [r0])
    sol = least_squares(res, np.array(x0, np.float64), method="lm" if len(Q) > len(x0) else "trf")
    c, u, rho = unpack(sol.x)
    if distinct < 3 and (c @ e2 < 0) != convex:
        raise ValueError("the cylinder fit went to the other side of the surface: check 'convex / concave'")
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("the cylinder fit failed (points nearly on a plane? give the radius)")
    m = CylinderModel(c, u, abs(rho), axis_along)
    return m, float(np.sqrt(np.mean(res(sol.x) ** 2)))


def roi_from_points(q, expand: float, model=None) -> tuple:
    """(a1_0, a1_1, a2_0, a2_1): the points' extent in surface coordinates
    (model.params; plane: x, y), widened by `expand` x the width / height on
    every side; it always contains the anchor (0, 0)."""
    model = model or PlaneModel()
    a = model.params(np.asarray(q, np.float64))
    ok = np.all(np.isfinite(a), axis=1)
    xs, ys = np.append(a[ok, 0], 0.0), np.append(a[ok, 1], 0.0)
    w, h = xs.max() - xs.min(), ys.max() - ys.min()
    return (xs.min() - expand * w, xs.max() + expand * w, ys.min() - expand * h, ys.max() + expand * h)


def roi_corners(O, R, roi, model=None) -> np.ndarray:
    x0, x1, y0, y1 = roi
    s = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    return to_world(O, R, (model or PlaneModel()).local(s[:, 0], s[:, 1]))


def roi_outline(O, R, roi, model=None, n: int = 24) -> np.ndarray:
    """The border of the area in 3D, a closed polyline (curved on a cylinder)."""
    x0, x1, y0, y1 = roi
    t = np.linspace(0, 1, n)
    a1 = np.concatenate([x0 + (x1 - x0) * t, np.full(n, x1), x1 - (x1 - x0) * t, np.full(n, x0)])
    a2 = np.concatenate([np.full(n, y0), y0 + (y1 - y0) * t, np.full(n, y1), y1 - (y1 - y0) * t])
    return to_world(O, R, (model or PlaneModel()).local(a1, a2))


def to_world(O, R, local) -> np.ndarray:
    return np.asarray(O, np.float64) + np.asarray(local, np.float64) @ np.asarray(R, np.float64).T


def estimate_ppx(O, R, roi, cams: list, model=None) -> float:
    """Pixels per unit length of the photos over the area: at 5 x 5 places,
    short steps along both surface directions projected into every camera
    (K, D, rvec, tvec); pixel length / true length averaged per camera; the
    largest camera value (the finest photo sets the density)."""
    model = model or PlaneModel()
    x0, x1, y0, y1 = roi
    g1, g2 = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5))
    g1, g2 = g1.ravel(), g2.ravel()
    d = 0.01 * max(x1 - x0, y1 - y0, 1e-9)
    best = 0.0
    for K, D, rv, tv in cams:
        rv, tv = np.asarray(rv, np.float64), np.asarray(tv, np.float64)
        rates = []
        for da1, da2 in ((d, 0.0), (0.0, d)):
            A = to_world(O, R, model.local(g1, g2))
            B = to_world(O, R, model.local(g1 + da1, g2 + da2))
            pa = cv2.projectPoints(A, rv, tv, K, D)[0].reshape(-1, 2)
            pb = cv2.projectPoints(B, rv, tv, K, D)[0].reshape(-1, 2)
            rates.append(np.linalg.norm(pb - pa, axis=1) / np.linalg.norm(B - A, axis=1))
        best = max(best, float(np.mean(rates)))
    return best


def grid(roi, ppx: float) -> dict:
    """The rectified image: size and the anchor's pixel. The ROI is snapped
    so that the anchor (surface 0, 0) is exactly on pixel (col0, row0)."""
    x0, x1, y0, y1 = roi
    col0, row0 = int(round(-x0 * ppx)), int(round(y1 * ppx))
    W = col0 + int(round(x1 * ppx)) + 1
    H = row0 + int(round(-y0 * ppx)) + 1
    return {"ppx": float(ppx), "col0": col0, "row0": row0, "W": W, "H": H,
            "roi": (-col0 / ppx, (W - 1 - col0) / ppx, -(H - 1 - row0) / ppx, row0 / ppx)}


def rect_params(g: dict, shape: str = "plane", radius: float = 0.0) -> np.ndarray:
    """The rect_params pin: [shape code, ppx, W, H, col0, row0, radius]."""
    return np.array([SHAPES[shape], g["ppx"], g["W"], g["H"], g["col0"], g["row0"], radius], np.float64)


def pixel_to_surface(px, rp) -> np.ndarray:
    """Rectified pixels (..., 2) -> surface coordinates (a1, a2) (..., 2)."""
    px = np.asarray(px, np.float64)
    ppx, col0, row0 = rp[1], rp[4], rp[5]
    return np.stack([(px[..., 0] - col0) / ppx, (row0 - px[..., 1]) / ppx], axis=-1)


def pose_for_photo(X, ref: dict, mode: str = "axes", threshold: float = 0.0, min_points: int = 3,
                   fallback: bool = False) -> dict:
    """The surface pose of one photo from its points X (N, 3; NaN = not
    measured): {O, R, used (bool N), residual (N), excluded [indices],
    flagged (bool), method, warnings [text]}. See the module docstring."""
    X = np.asarray(X, np.float64)
    st, q, a = ref["settings"], ref["q"], ref["anchor"]
    N = len(X)
    fin = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(q), axis=1)
    out = {"O": None, "R": None, "used": fin.copy(), "residual": np.full(N, np.nan), "excluded": [],
           "flagged": False, "method": mode, "warnings": []}
    if not fin[a]:
        out["flagged"] = True
        out["warnings"].append(f"the anchor P{a + 1} has no 3D position: no pose")
        return out
    O = X[a].copy()
    use = fin.copy()
    Rr = None
    try:                                                    # robust anchored rigid fit (diagnostics + fallback)
        while True:
            Rr = rigid_anchored(q, X, a, use)
            res = np.linalg.norm(O + (q - q[a]) @ Rr.T - X, axis=1)
            cand = np.where(use & (np.arange(N) != a), res, -1.0)
            k = int(np.argmax(cand))
            if threshold > 0 and cand[k] > threshold and use.sum() - 1 >= max(3, int(min_points)):
                use[k] = False
                out["excluded"].append(k)
                continue
            break
    except ValueError as e:
        out["warnings"].append(f"rigid fit: {e}")
    axis_pts = {a, *st["ppair"], *st["spair"]}
    bad = sorted(p for p in axis_pts if not use[p])
    R = None
    if mode == "axes":
        if bad:
            out["flagged"] = True
            names = ", ".join(f"P{p + 1}" for p in bad)
            if fallback and Rr is not None:
                R, out["method"] = Rr, "rigid (fallback)"
                out["warnings"].append(f"axis point(s) {names} left out (tracking?): this photo uses the anchored "
                                       f"rigid fit of the other points")
            else:
                out["warnings"].append(f"axis point(s) {names} left out (tracking?): the axes may be wrong")
        if R is None:
            try:
                R = axes_frame(X, st["primary"], st["ppair"], st["spair"], st.get("correction", "primary"))
            except ValueError as e:
                out["flagged"] = True
                out["warnings"].append(str(e))
                R = Rr
    else:
        R = Rr
    if R is None:
        out["flagged"] = True
        return out
    out["O"], out["R"], out["used"] = O, R, use
    out["residual"] = np.where(fin, np.linalg.norm(O + (q - q[a]) @ R.T - X, axis=1), np.nan)
    return out


def remap_maps(O, R, g: dict, cam, rows_per_chunk: int = 256, model=None):
    """(map_x, map_y) float32 (H, W) of the rectified image in the photo of
    camera cam = (K, D, rvec, tvec, (w, h)); pixels whose surface point is
    behind the camera or outside the photo are -1 (remap gives the border
    value there)."""
    model = model or PlaneModel()
    K, D, rv, tv, size = cam
    H, W, ppx, col0, row0 = g["H"], g["W"], g["ppx"], g["col0"], g["row0"]
    a1 = (np.arange(W, dtype=np.float64) - col0) / ppx
    Rc, _ = cv2.Rodrigues(np.asarray(rv, np.float64))
    tc = np.asarray(tv, np.float64).reshape(3)
    mx = np.empty((H, W), np.float32)
    my = np.empty((H, W), np.float32)
    for r0 in range(0, H, rows_per_chunk):
        r1 = min(H, r0 + rows_per_chunk)
        a2 = (row0 - np.arange(r0, r1, dtype=np.float64)) / ppx
        A1, A2 = np.meshgrid(a1, a2)
        P = to_world(O, R, model.local(A1, A2)).reshape(-1, 3)
        p, _ = cv2.projectPoints(P, np.asarray(rv, np.float64), tc, K, D)
        p = p.reshape(r1 - r0, W, 2)
        bad = (P @ Rc.T + tc)[:, 2].reshape(r1 - r0, W) <= 0
        if size is not None:
            bad |= (p[..., 0] < -0.5) | (p[..., 1] < -0.5) | (p[..., 0] > size[0] - 0.5) | (p[..., 1] > size[1] - 0.5)
        p[bad] = -1.0
        mx[r0:r1], my[r0:r1] = p[..., 0], p[..., 1]
    return mx, my


def faces_camera(O, R, cam, model=None) -> bool:
    """True when the camera is on the side the rectified image is seen from
    (the +z side of the plane: z = x cross y; on a cylinder the normal
    d(point)/d(a1) cross d(point)/d(a2) at the anchor) -- the image is then
    as the camera sees the surface, not mirrored."""
    model = model or PlaneModel()
    e = 1e-3
    n_loc = np.cross(model.local(e, 0.0) - model.local(-e, 0.0), model.local(0.0, e) - model.local(0.0, -e))
    K, D, rv, tv, _size = cam
    Rc, _ = cv2.Rodrigues(np.asarray(rv, np.float64))
    C = -Rc.T @ np.asarray(tv, np.float64).reshape(3)
    return float(np.dot(np.asarray(R) @ n_loc, C - np.asarray(O))) > 0


# ── batch: many photos, in worker processes ───────────────────────────────

def rectify_task(task: dict) -> list:
    """Worker (a separate process): rectify the photos task['pairs'] =
    [(input path, output path)] of ONE camera with ONE surface pose (the maps
    are computed once per task). Returns [(output path, error or '')]."""
    maps = remap_maps(task["O"], task["R"], task["g"], task["cam"], model=task["model"])
    out = []
    for src, dst in task["pairs"]:
        try:
            img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError("cannot read the photo")
            r = cv2.remap(img, maps[0], maps[1], task["interp"])
            ok, buf = cv2.imencode(os.path.splitext(dst)[1], r)
            if not ok:
                raise ValueError("cannot encode the image")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            buf.tofile(dst)
            out.append((dst, ""))
        except Exception as e:                          # reported per photo
            out.append((dst, f"{os.path.basename(src)}: {e}"))
    return out
