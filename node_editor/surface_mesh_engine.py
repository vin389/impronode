# node_editor/surface_mesh_engine.py
"""
Surface Mesh Matcher engine (no Tk): a regular mesh on a nominal plane of
the world, matched between several calibrated cameras.

Method (plane-induced ortho images + ZNCC; see the node's help)
--------------------------------------------------------------
Plane      P(u, v, w) = O + u e_u + v e_v + w e_n, e_n = e_u x e_v (unit),
           u, v in-plane coordinates (the user's length unit, e.g. mm), w the
           offset from the nominal plane. The mesh: u = u0 .. u1, v = v0 .. v1,
           every `step`; node k = iv * n_u + iu (rows = v, columns = u).
Ortho      For each camera, its photo sampled on the plane: pixel (r, c) of
           the ortho image = the plane point u = u_min + c * res,
           v = v_max - r * res (v up), projected with cv2.projectPoints
           (distortion included) and read with cv2.remap. A surface point ON
           the plane has the same ortho position in every camera; a point at
           an offset w appears shifted in each camera by about
           w * (ray direction in the plane) -- a few mm for |w| ~ 20 mm.
           So the cameras' ortho images differ only by small shifts (and by
           lighting), and a template matching with a small search window is
           enough, even between cameras 1.5 - 2 m apart (perspective removed).
Matching   Reference camera = the first of `ref_order` that sees the node
           (not masked, inside its image, textured). Template TPL x TPL
           (in the plane unit) around the node in its ortho image, searched
           in every other camera's ortho image within +- `search`
           (cv2.TM_CCOEFF_NORMED = ZNCC); sub-pixel by a parabola through the
           peak and its neighbours, in both directions. Accepted when
           ZNCC >= min_cc. Image point of camera c = projection of the plane
           point (u + du_c, v + dv_c, w) -- where camera c sees the template.
Robustness Triangulation of every node (DLT, all cameras that matched);
           a camera whose reprojection error > max_reproj px is dropped (the
           worst one first, while 3 or more remain); a node left with 2
           cameras and a large error is dropped.
Refinement (refine = True) the offset w(u, v) = a u + b v + c is fitted to
           the triangulated nodes (least squares, 3 sigma outliers out) and
           the matching is done again on that plane: smaller shifts, less
           perspective difference between the templates, higher ZNCC.
Masks      Surface masks (shapes in u, v; move with the surface, e.g. bolts
           on it): 'circle u v r', 'rect u0 u1 v0 v1'. Static masks (fixed
           in the image, e.g. prestressing rods in front of the surface):
           polygons in a camera's pixel coordinates; a camera whose image
           point of a node falls inside one does not take part for that node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

STATUS_SURFACE_MASK = -1     # inside a surface mask
STATUS_NO_REFERENCE = -2     # no camera sees the node with texture
STATUS_NO_MATCH = 0          # only the reference camera (no match)
# status >= 2: the number of cameras used


@dataclass
class Plane:
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    e_u: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    e_v: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    def __post_init__(self):
        self.origin = np.asarray(self.origin, float).reshape(3)
        eu = np.asarray(self.e_u, float).reshape(3)
        ev = np.asarray(self.e_v, float).reshape(3)
        eu = eu / np.linalg.norm(eu)
        ev = ev - eu * (ev @ eu)                     # orthogonal to e_u
        self.e_u, self.e_v = eu, ev / np.linalg.norm(ev)
        self.e_n = np.cross(self.e_u, self.e_v)

    def point(self, u, v, w=0.0) -> np.ndarray:
        u, v, w = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(w, float))
        return (self.origin + u[..., None] * self.e_u + v[..., None] * self.e_v + w[..., None] * self.e_n)

    def local(self, X) -> np.ndarray:
        """World points (..., 3) -> (u, v, w)."""
        d = np.asarray(X, float) - self.origin
        return np.stack([d @ self.e_u, d @ self.e_v, d @ self.e_n], axis=-1)


@dataclass
class Camera:
    K: np.ndarray
    D: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    size: tuple | None = None          # (width, height)

    def project(self, X) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, 3)
        if len(X) == 0:
            return np.zeros((0, 2))
        p, _ = cv2.projectPoints(X, np.asarray(self.rvec, float).reshape(3), np.asarray(self.tvec, float).reshape(3),
                                 np.asarray(self.K, float), np.asarray(self.D, float))
        return p.reshape(-1, 2)


@dataclass
class MatchSettings:
    u_range: tuple = (0.0, 250.0)
    v_range: tuple = (0.0, 2050.0)
    step: float = 25.0
    template: float = 41.0              # plane unit
    search: float = 30.0                # plane unit (+-)
    res: float = 1.0                    # plane unit per ortho pixel
    min_cc: float = 0.6
    min_std: float = 8.0                # grey levels: template texture
    max_reproj: float = 3.0             # px
    refine: bool = True
    ref_order: tuple = ()               # camera indices; () = 0, 1, 2 ...
    surface_masks: list = field(default_factory=list)   # [('circle', u, v, r) | ('rect', u0, u1, v0, v1)]
    static_masks: dict = field(default_factory=dict)    # {camera index: [polygon (M, 2) px, ...]}


def mesh_uv(s: MatchSettings) -> tuple[np.ndarray, tuple]:
    """Mesh nodes (N, 2) as (u, v), rows = v ascending, columns = u ascending."""
    us = np.arange(s.u_range[0], s.u_range[1] + 1e-9 * abs(s.step) + 1e-9, s.step)
    vs = np.arange(s.v_range[0], s.v_range[1] + 1e-9 * abs(s.step) + 1e-9, s.step)
    U, V = np.meshgrid(us, vs)
    return np.stack([U.ravel(), V.ravel()], axis=1), (len(vs), len(us))


def parse_surface_masks(text: str) -> list:
    """'circle u v r' / 'rect u0 u1 v0 v1', one per line ('#' = comment)."""
    out = []
    for k, line in enumerate(str(text or "").splitlines(), 1):
        line = line.split("#", 1)[0].replace(",", " ").strip()
        if not line:
            continue
        parts = line.split()
        kind = parts[0].lower()
        try:
            vals = [float(p) for p in parts[1:]]
        except ValueError:
            raise ValueError(f"surface mask line {k}: numbers expected: {line!r}")
        if kind == "circle" and len(vals) == 3:
            out.append(("circle", *vals))
        elif kind == "rect" and len(vals) == 4:
            out.append(("rect", *vals))
        else:
            raise ValueError(f"surface mask line {k}: 'circle u v r' or 'rect u0 u1 v0 v1': {line!r}")
    return out


def parse_static_masks(text: str) -> dict:
    """'<camera number>: x1 y1 x2 y2 x3 y3 ...' (pixels, camera numbers from 1)
    one polygon per line -> {camera index: [polygon, ...]}."""
    out = {}
    for k, line in enumerate(str(text or "").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"static mask line {k}: '<camera>: x1 y1 x2 y2 x3 y3 ...': {line!r}")
        cam, pts = line.split(":", 1)
        try:
            c = int(cam.strip()) - 1
            vals = [float(p) for p in pts.replace(",", " ").split()]
        except ValueError:
            raise ValueError(f"static mask line {k}: numbers expected: {line!r}")
        if c < 0 or len(vals) < 6 or len(vals) % 2:
            raise ValueError(f"static mask line {k}: a camera number >= 1 and 3 or more x y pairs: {line!r}")
        out.setdefault(c, []).append(np.array(vals, float).reshape(-1, 2))
    return out


def format_static_masks(masks: dict) -> str:
    lines = []
    for c in sorted(masks):
        for poly in masks[c]:
            lines.append(f"{c + 1}: " + " ".join(f"{x:.0f} {y:.0f}" for x, y in np.asarray(poly).reshape(-1, 2)))
    return "\n".join(lines)


def surface_masked(uv: np.ndarray, masks: list) -> np.ndarray:
    m = np.zeros(len(uv), bool)
    for sh in masks:
        if sh[0] == "circle":
            _, u, v, r = sh
            m |= (uv[:, 0] - u) ** 2 + (uv[:, 1] - v) ** 2 <= r * r
        else:
            _, u0, u1, v0, v1 = sh
            m |= ((uv[:, 0] >= min(u0, u1)) & (uv[:, 0] <= max(u0, u1))
                  & (uv[:, 1] >= min(v0, v1)) & (uv[:, 1] <= max(v0, v1)))
    return m


def static_masked(px: np.ndarray, polys: list) -> np.ndarray:
    m = np.zeros(len(px), bool)
    for poly in polys or []:
        poly = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        for i, p in enumerate(px):
            if not m[i] and np.all(np.isfinite(p)) and cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0:
                m[i] = True
    return m


class Ortho:
    """The ortho image of one camera on the plane (offset w(u, v))."""

    def __init__(self, gray: np.ndarray, cam: Camera, plane: Plane, u_lim, v_lim, res, w_fn):
        self.u_min, self.v_max, self.res = float(u_lim[0]), float(v_lim[1]), float(res)
        nu = int(math.ceil((u_lim[1] - u_lim[0]) / res)) + 1
        nv = int(math.ceil((v_lim[1] - v_lim[0]) / res)) + 1
        us = self.u_min + np.arange(nu) * res
        vs = self.v_max - np.arange(nv) * res
        U, V = np.meshgrid(us, vs)
        P = cam.project(plane.point(U, V, w_fn(U, V)).reshape(-1, 3)).astype(np.float32).reshape(nv, nu, 2)
        h, w = gray.shape[:2]
        self.valid = ((P[..., 0] >= 0) & (P[..., 0] <= w - 1) & (P[..., 1] >= 0) & (P[..., 1] <= h - 1))
        self.img = cv2.remap(gray, P[..., 0], P[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0).astype(np.float32)

    def rc(self, u, v):
        return (self.v_max - v) / self.res, (u - self.u_min) / self.res


def _parabola(a, b, c):
    d = a - 2.0 * b + c
    return 0.0 if d >= 0 else 0.5 * (a - c) / d          # a maximum only


def _match(tpl, win):
    cc = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (j, i) = cv2.minMaxLoc(cc)
    di = _parabola(cc[i - 1, j], cc[i, j], cc[i + 1, j]) if 0 < i < cc.shape[0] - 1 else 0.0
    dj = _parabola(cc[i, j - 1], cc[i, j], cc[i, j + 1]) if 0 < j < cc.shape[1] - 1 else 0.0
    return float(mx), i + di, j + dj, (0 < i < cc.shape[0] - 1 and 0 < j < cc.shape[1] - 1)


def triangulate(cams: list, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DLT of (C, N, 2) image points (NaN = not used) -> xw (N, 3), reprojection error (C, N) px."""
    from node_editor.nodes.stereo_triangulation_node import triangulate_views
    xw, _reproj, err = triangulate_views([(c.K, c.D, c.rvec, c.tvec) for c in cams], pts)
    return xw, np.linalg.norm(err, axis=2)


def match_mesh(grays: list, cams: list, plane: Plane, s: MatchSettings, progress=None) -> dict:
    """The whole method (see the module doc). grays: one grey image per camera
    (None = camera not used). Returns dict with uv (N, 2), grid_shape,
    img_pts (C, N, 2), conf (C, N), status (N,), xw (N, 3), reproj_err (C, N),
    offset (a, b, c) of the plane used last, info (text)."""
    C = len(cams)
    uv, shape = mesh_uv(s)
    N = len(uv)
    order = list(s.ref_order) or list(range(C))
    order += [c for c in range(C) if c not in order]
    smask = surface_masked(uv, s.surface_masks)
    coef = np.zeros(3)
    passes = 2 if s.refine else 1
    out = None
    half = int(round(s.template / s.res / 2))
    srch = int(math.ceil(s.search / s.res))
    pad = (half + srch + 2) * s.res
    u_lim = (s.u_range[0] - pad, s.u_range[1] + pad)
    v_lim = (s.v_range[0] - pad, s.v_range[1] + pad)
    for it in range(passes):
        def w_fn(U, V, c=coef.copy()):
            return c[0] * U + c[1] * V + c[2]
        orthos = [None if g is None else Ortho(g, cams[k], plane, u_lim, v_lim, s.res, w_fn)
                  for k, g in enumerate(grays)]
        w0 = w_fn(uv[:, 0], uv[:, 1])
        nominal = plane.point(uv[:, 0], uv[:, 1], w0)
        px0 = [cams[c].project(nominal) if orthos[c] is not None else np.full((N, 2), np.nan) for c in range(C)]
        avail = np.zeros((C, N), bool)
        for c in range(C):
            if orthos[c] is None:
                continue
            p = px0[c]
            size = cams[c].size or grays[c].shape[1::-1]
            inside = (p[:, 0] >= 0) & (p[:, 0] <= size[0] - 1) & (p[:, 1] >= 0) & (p[:, 1] <= size[1] - 1)
            avail[c] = inside & ~static_masked(p, s.static_masks.get(c, []))
        img_pts = np.full((C, N, 2), np.nan)
        conf = np.full((C, N), np.nan)
        status = np.full(N, STATUS_NO_REFERENCE, int)
        status[smask] = STATUS_SURFACE_MASK
        for n in range(N):
            if progress is not None and n % 200 == 0:
                progress(it, passes, n, N)
            if smask[n]:
                continue
            ref = None
            for c in order:
                o = orthos[c]
                if o is None or not avail[c, n]:
                    continue
                r0, c0 = (int(round(x)) for x in o.rc(*uv[n]))
                tpl = o.img[r0 - half:r0 + half + 1, c0 - half:c0 + half + 1]
                ok = o.valid[r0 - half:r0 + half + 1, c0 - half:c0 + half + 1]
                if tpl.shape != (2 * half + 1, 2 * half + 1) or not ok.all() or tpl.std() < s.min_std:
                    continue
                ref = c
                break
            if ref is None:
                continue
            img_pts[ref, n] = px0[ref][n]
            conf[ref, n] = 1.0
            status[n] = STATUS_NO_MATCH
            for c in range(C):
                o = orthos[c]
                if c == ref or o is None or not avail[c, n]:
                    continue
                win = o.img[r0 - half - srch:r0 + half + srch + 1, c0 - half - srch:c0 + half + srch + 1]
                okw = o.valid[r0 - half - srch:r0 + half + srch + 1, c0 - half - srch:c0 + half + srch + 1]
                if win.shape != (2 * (half + srch) + 1,) * 2 or not okw.all():
                    continue
                cc, i, j, interior = _match(tpl, win)
                conf[c, n] = cc
                if cc < s.min_cc or not interior:
                    continue
                du, dv = (j - srch) * s.res, -(i - srch) * s.res
                img_pts[c, n] = cams[c].project(plane.point(uv[n, 0] + du, uv[n, 1] + dv, w0[n]))[0]
        # triangulation, robust: drop the worst camera while the error is large
        xw, err = triangulate(cams, img_pts)
        for _ in range(C):
            bad = np.nanmax(np.where(np.isfinite(err), err, -1), axis=0) > s.max_reproj
            if not bad.any():
                break
            for n in np.flatnonzero(bad):
                used = np.flatnonzero(np.all(np.isfinite(img_pts[:, n]), axis=1))
                if len(used) >= 3:
                    img_pts[int(used[np.nanargmax(err[used, n])]), n] = np.nan
                else:
                    img_pts[:, n] = np.nan
            xw, err = triangulate(cams, img_pts)
        n_used = np.all(np.isfinite(img_pts), axis=2).sum(axis=0)
        status = np.where(n_used >= 2, n_used, status)
        img_pts[:, n_used < 2] = np.nan
        xw[n_used < 2] = np.nan
        out = {"uv": uv, "grid_shape": np.array(shape, float), "img_pts": img_pts, "conf": conf,
               "status": status.astype(float), "xw": xw, "reproj_err": np.where(np.isfinite(err), err, np.nan),
               "offset": coef.copy()}
        if it + 1 < passes:                               # refit the offset plane w = a u + b v + c
            ok = np.all(np.isfinite(xw), axis=1)
            if ok.sum() >= 10:
                L = plane.local(xw[ok])
                A = np.c_[L[:, 0], L[:, 1], np.ones(ok.sum())]
                keep = np.ones(ok.sum(), bool)
                for _ in range(3):
                    sol, *_ = np.linalg.lstsq(A[keep], L[keep, 2], rcond=None)
                    r = L[:, 2] - A @ sol
                    sd = np.std(r[keep]) or 1.0
                    keep = np.abs(r) <= 3 * sd
                coef = sol
            else:
                break
    ok = np.all(np.isfinite(out["xw"]), axis=1)
    L = plane.local(out["xw"][ok]) if ok.any() else np.zeros((0, 3))
    st = out["status"]
    out["info"] = (f"{N} nodes ({shape[0]} x {shape[1]}): {int(ok.sum())} triangulated "
                   f"({int((st >= 3).sum())} by 3+ cameras), {int((st == STATUS_NO_MATCH).sum())} no match, "
                   f"{int((st == STATUS_NO_REFERENCE).sum())} not seen / no texture, "
                   f"{int((st == STATUS_SURFACE_MASK).sum())} masked"
                   + (f"\noffset w from the plane: mean {L[:, 2].mean():.2f}, std {L[:, 2].std():.2f}; plane "
                      f"w = {out['offset'][0]:.4f} u + {out['offset'][1]:.4f} v + {out['offset'][2]:.2f}; "
                      f"median reprojection error {np.nanmedian(out['reproj_err']):.2f} px" if len(L) else ""))
    return out
