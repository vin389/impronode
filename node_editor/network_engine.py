# node_editor/network_engine.py
"""
Joint calibration of several cameras: a SELF-CALIBRATING BUNDLE ADJUSTMENT
(photogrammetry; 'structure from motion' in computer vision) with scale
bars. No Tk; used by Camera Calibration 2 (Network tab).

Problem
    A few fixed cameras see the same points. For every point the user
    clicked its image point in some cameras (the shared point table); its
    3D position may be KNOWN (surveyed), partly known, or UNKNOWN ('? ? ?').
    Unknowns: every camera's pose (rvec, tvec), the free intrinsics and
    distortion of every camera (the others stay at their start values,
    e.g. from a chessboard calibration), and every unknown coordinate.

The datum (7 degrees of freedom: 3 shifts, 3 rotations, 1 scale)
    Images alone fix the shape of the point cloud and the cameras, not where
    it is, how it is turned, or how large it is. So:
      known   >= 3 points with known X, Y, Z (not on one line): their
              coordinates are kept fixed -- they define everything;
      321     no (or too few) known points: SCALE from the distances
              (scale bars) the user measured; ORIGIN = one point, X axis
              towards a second point, XY plane through a third (3-2-1);
      camera  as 321, but the frame of one camera (X right, Y down, Z along
              its optical axis) is the world.
    In 321 / camera the solution is computed with one camera's pose held
    fixed, then moved (rotation + shift, no scaling) into that frame.

Steps
    1. Normalise every image point with its camera's start K, D.
    2. Start: cameras that see >= 5 known points are placed by PnP;
       otherwise the two cameras with the most common points by the
       essential matrix (relative orientation), their common points
       triangulated; then repeatedly: every camera seeing >= 5 placed
       points is placed by PnP (RANSAC), every point seen by >= 2 placed
       cameras is triangulated.
    3. Scale / place the start: similarity fit to the known points, or the
       scale bars' median ratio.
    4. Bundle adjustment (scipy least_squares, sparse Jacobian): image
       residuals / sigma_px (weighted, linear or huber) and scale-bar
       residuals / their std.
    5. Datum, precision (covariance = sigma0^2 (J^T J)^-1), residual
       report: observations far above the RMS are listed as SUSPICIOUS
       (a wrong click, or the wrong point in that camera).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from node_editor.calib_engine import DIST_NAMES, INTR_NAMES, project

MIN_PNP = 5               # placed points a camera must see to be placed by PnP
MIN_PAIR = 6              # common points of the first camera pair (relative orientation)
SUSPICIOUS = 3.0          # an observation whose residual is > this x the overall RMS is listed
DENSE_LIMIT = 30_000_000  # residuals x unknowns up to this: dense Jacobian + exact solver (fast convergence)


class NetworkError(ValueError):
    """The network cannot be solved; the message says why (for the user)."""


@dataclass
class NetCamera:
    name: str
    size: tuple                               # (w, h)
    K: np.ndarray                             # start camera matrix (3, 3)
    D: np.ndarray                             # start distortion (n,)
    free: tuple = ()                          # free intrinsics / distortion names, e.g. ("fx", "fy", "k1")
    fix_aspect: bool = False                  # fy follows fx with the start ratio
    obs: dict = field(default_factory=dict)   # point id -> (u, v, weight)


@dataclass
class NetDistance:
    a: object
    b: object
    dist: float
    std: float = 1.0                          # length units
    check: bool = False                       # only compared, not used


@dataclass
class NetProblem:
    cams: list
    known: dict = field(default_factory=dict)      # point id -> (3,) coordinates, NaN = unknown axis
    distances: list = field(default_factory=list)
    datum: str = "auto"                             # auto | known | 321 | camera
    datum_pts: tuple = ()                           # 321: (origin, x-axis point, xy-plane point) ids
    ref_cam: int = 0                                # camera datum: this camera's frame is the world
    sigma_px: float = 1.0                           # image point accuracy (px)
    loss: str = "linear"                            # linear | huber
    huber: float = 3.0                              # huber threshold in sigmas


@dataclass
class NetResult:
    K: list
    D: list
    rvec: list
    tvec: list
    points: dict                                    # id -> (3,) coordinates
    point_std: dict                                 # id -> (3,) std (0 = fixed)
    cam_std: list                                   # per camera {name: std}
    cam_rms: list                                   # per camera RMS image residual (px)
    cam_n: list                                     # per camera observations used
    rms: float
    sigma0: float
    residuals: list                                 # (camera, id, du, dv, |r| px)
    suspicious: list                                # (camera, id, |r| px, |r| / RMS), worst first
    distances: list                                 # (a, b, given, network, network std, check)
    datum: str
    report: str
    success: bool
    unused_points: list = field(default_factory=list)


# ── geometry helpers ───────────────────────────────────────────────────────

def _normalized(cam: NetCamera) -> dict:
    ids = list(cam.obs)
    if not ids:
        return {}
    uv = np.array([cam.obs[i][:2] for i in ids], np.float64).reshape(-1, 1, 2)
    xy = cv2.undistortPointsIter(uv, cam.K, cam.D, None, None,
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)).reshape(-1, 2)
    return dict(zip(ids, xy))


def _triangulate(poses: dict, norm: list, pid) -> np.ndarray | None:
    """Linear (DLT) triangulation from every placed camera seeing pid;
    None if fewer than 2 or the point is behind a camera."""
    rows, used = [], []
    for c, (R, t) in poses.items():
        if pid in norm[c]:
            x, y = norm[c][pid]
            P = np.hstack([R, t.reshape(3, 1)])
            rows += [x * P[2] - P[0], y * P[2] - P[1]]
            used.append(c)
    if len(used) < 2:
        return None
    _u, _s, vt = np.linalg.svd(np.array(rows))
    X = vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    X = X[:3] / X[3]
    if any((poses[c][0] @ X + poses[c][1])[2] <= 0 for c in used):
        return None
    return X


def _pnp(norm_c: dict, pts: dict):
    ids = [i for i in norm_c if i in pts]
    if len(ids) < MIN_PNP:
        return None
    obj = np.array([pts[i] for i in ids], np.float64)
    img = np.array([norm_c[i] for i in ids], np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, np.eye(3), None, reprojectionError=0.01,
                                         iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < MIN_PNP:
        return None
    inl = inl.ravel()
    ok, rv, tv = cv2.solvePnP(obj[inl], img[inl], np.eye(3), None, rv, tv, useExtrinsicGuess=True,
                              flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rv)
    return R, tv.reshape(3)


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple:
    """(s, R, t) with dst ~ s R src + t (Umeyama, least squares)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.ones(3)
    if np.linalg.det(U @ Vt) < 0:
        d[2] = -1
    R = U @ np.diag(d) @ Vt
    var = (a ** 2).sum() / len(src)
    s = float((S * d).sum() / var) if var > 0 else 1.0
    return s, R, md - s * R @ ms


def frame_321(O, A, B) -> tuple:
    """(R, O): world -> new frame, P' = R (P - O); X towards A, Z = X x (B - O)."""
    O, A, B = (np.asarray(v, float) for v in (O, A, B))
    x = A - O
    if np.linalg.norm(x) < 1e-12:
        raise NetworkError("3-2-1 datum: the origin and the X-axis point are the same place")
    x /= np.linalg.norm(x)
    z = np.cross(x, B - O)
    if np.linalg.norm(z) < 1e-9 * max(1.0, np.linalg.norm(B - O)):
        raise NetworkError("3-2-1 datum: the three points lie on one line")
    z /= np.linalg.norm(z)
    return np.vstack([x, np.cross(z, x), z]), O


def _non_collinear(P: np.ndarray) -> bool:
    if len(P) < 3:
        return False
    c = P - P.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    return s[1] > 1e-6 * max(s[0], 1e-12)


# ── solving ────────────────────────────────────────────────────────────────

def _resolve_datum(prob: NetProblem) -> str:
    full = [i for i, v in prob.known.items() if np.all(np.isfinite(v))]
    if prob.datum == "auto":
        if len(full) >= 3 and _non_collinear(np.array([prob.known[i] for i in full])):
            return "known"
        return "321" if len(prob.datum_pts) == 3 and all(p is not None for p in prob.datum_pts) else "camera"
    return prob.datum


def _start(prob: NetProblem, mode: str, norm: list, log: list) -> tuple:
    """Start poses {c: (R, t)} and points {id: X} in the final frame (known)
    or a scaled free frame."""
    nc = len(prob.cams)
    known_full = {i: np.asarray(v, float) for i, v in prob.known.items() if np.all(np.isfinite(v))}
    poses, pts = {}, {}
    if mode == "known":
        for c in range(nc):
            p = _pnp(norm[c], known_full)
            if p is not None:
                poses[c] = p
        if len(poses) >= 1:
            pts.update({i: X for i, X in known_full.items()})
            log.append(f"start: {len(poses)} camera(s) placed by PnP on the known points")
    absolute = len(poses) >= 1 and mode == "known"
    if not absolute:
        poses, pts = {}, {}
        best = None
        for i in range(nc):
            for j in range(i + 1, nc):
                common = [p for p in norm[i] if p in norm[j]]
                if best is None or len(common) > len(best[2]):
                    best = (i, j, common)
        if best is None or len(best[2]) < MIN_PAIR:
            raise NetworkError(f"No two cameras share {MIN_PAIR} or more points with image points: the "
                               f"network cannot be started. Click more common points.")
        i, j, common = best
        a = np.array([norm[i][p] for p in common])
        b = np.array([norm[j][p] for p in common])
        f = np.mean([prob.cams[i].K[0, 0], prob.cams[j].K[0, 0]])
        E, mask = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC, prob=0.999,
                                       threshold=3.0 * prob.sigma_px / f)
        if E is None or E.shape != (3, 3):
            raise NetworkError(f"{prob.cams[i].name} / {prob.cams[j].name}: the relative orientation failed "
                               f"(points on one plane seen from the same side, or wrong correspondences?)")
        _n, R, t, _m = cv2.recoverPose(E, a, b, np.eye(3), mask=mask)
        poses = {i: (np.eye(3), np.zeros(3)), j: (R, t.reshape(3))}
        log.append(f"start: relative orientation of {prob.cams[i].name} and {prob.cams[j].name} "
                   f"({len(common)} common points)")
    changed = True
    while changed:
        changed = False
        ids = {p for c in poses for p in norm[c]}
        for pid in ids:
            if pid not in pts:
                X = _triangulate(poses, norm, pid)
                if X is not None:
                    pts[pid] = X
                    changed = True
        for c in range(nc):
            if c not in poses:
                p = _pnp(norm[c], pts)
                if p is not None:
                    poses[c] = p
                    changed = True
    missing = [prob.cams[c].name for c in range(nc) if c not in poses]
    if missing:
        raise NetworkError(f"{', '.join(missing)}: not connected -- such a camera must see at least {MIN_PNP} "
                           f"points that other cameras see too (or {MIN_PNP} known points).")
    if not absolute:
        if mode == "known":
            ids = [i for i in known_full if i in pts]
            s, R, t = similarity(np.array([pts[i] for i in ids]), np.array([known_full[i] for i in ids]))
        else:
            ratios = [d.dist / np.linalg.norm(pts[d.a] - pts[d.b]) for d in prob.distances
                      if not d.check and d.a in pts and d.b in pts and np.linalg.norm(pts[d.a] - pts[d.b]) > 0]
            if not ratios:
                raise NetworkError("No scale: give at least one distance (scale bar) between two points that are "
                                   "seen by two or more cameras, or three points with known X, Y, Z.")
            s, R, t = float(np.median(ratios)), np.eye(3), np.zeros(3)
        pts = {i: s * R @ X + t for i, X in pts.items()}
        poses = {c: (Rc @ R.T, s * tc - Rc @ R.T @ t) for c, (Rc, tc) in poses.items()}
    return poses, pts


def _grouped_jacobian(fun, S):
    """Dense forward-difference Jacobian using the sparsity S (csc): columns
    that touch no common residual are perturbed together. With the exact
    trust-region solver this converges in a few iterations, where scipy's
    sparse (lsmr) solver needs hundreds on these badly scaled problems
    (radians, px and mm side by side)."""
    n = S.shape[1]
    rows = [set(S.indices[S.indptr[j]:S.indptr[j + 1]].tolist()) for j in range(n)]
    groups, used = [], []
    for j in range(n):
        for g, u in zip(groups, used):
            if not (u & rows[j]):
                g.append(j)
                u |= rows[j]
                break
        else:
            groups.append([j])
            used.append(set(rows[j]))
    idx = [np.array(sorted(r), np.int64) for r in rows]

    def jac(x, *_a):
        f0 = fun(x)
        J = np.zeros((len(f0), n))
        for g in groups:
            h = 1.5e-8 * np.maximum(1.0, np.abs(x[g]))
            x1 = x.copy()
            x1[g] += h
            df = fun(x1) - f0
            for j, hj in zip(g, h):
                J[idx[j], j] = df[idx[j]] / hj
        return J
    return jac


def _covariance_321(P: dict, pcov: dict, cov: np.ndarray, pt_at: dict, dpts: tuple) -> dict:
    """Point covariances IN the 3-2-1 frame: P'_i = R(P0, P1, P2) (P_i - P0)
    depends on the three datum points' estimates too, so their errors (and
    correlations) are propagated (numerical Jacobian, 3 x 12 per point).
    The datum points themselves come out (nearly) exact in the directions
    they define (origin; Y, Z of the X-axis point; Z of the plane point)."""
    def idx(pid):
        at, axes = pt_at[pid]
        return [at + k for k in range(len(axes))] if len(axes) == 3 else None
    base = [idx(d) for d in dpts]
    if any(b is None for b in base):
        return pcov
    out = {}
    for pid, X in P.items():
        ii = idx(pid)
        if ii is None:
            out[pid] = pcov[pid]
            continue
        cols = ii + base[0] + base[1] + base[2]
        v0 = np.concatenate([X] + [P[d] for d in dpts])

        def f(v):
            R, O = frame_321(v[3:6], v[6:9], v[9:12])
            return R @ (v[0:3] - O)
        f0 = f(v0)
        J = np.zeros((3, 12))
        for j in range(12):
            h = 1e-6 * max(1.0, abs(v0[j]))
            v1 = v0.copy()
            v1[j] += h
            J[:, j] = (f(v1) - f0) / h
        out[pid] = J @ cov[np.ix_(cols, cols)] @ J.T
    return out


def solve_network(prob: NetProblem, cancel=None) -> NetResult:
    nc = len(prob.cams)
    if nc < 2:
        raise NetworkError("The network needs at least two cameras.")
    mode = _resolve_datum(prob)
    log = [f"datum: {mode}"]
    norm = [_normalized(cam) for cam in prob.cams]
    poses, pts = _start(prob, mode, norm, log)
    n_obs_id = {}
    for c in range(nc):
        for pid in prob.cams[c].obs:
            n_obs_id[pid] = n_obs_id.get(pid, 0) + 1
    unused = sorted((str(p) for p in n_obs_id if p not in pts), key=str)
    if mode != "known" and any(np.any(np.isfinite(v)) for v in prob.known.values()):
        log.append("known coordinates are not used by this datum (fewer than 3 fully known points): every "
                   "coordinate is solved")
    known = {i: np.asarray(v, float) for i, v in prob.known.items()} if mode == "known" else {}
    gauge = None if mode == "known" else (prob.ref_cam if mode == "camera" else min(poses))
    if mode == "camera" and not 0 <= prob.ref_cam < nc:
        raise NetworkError("camera datum: no such reference camera")
    if mode == "321":
        if len(prob.datum_pts) != 3 or any(p not in pts for p in prob.datum_pts):
            raise NetworkError("3-2-1 datum: choose three points (origin, X axis, XY plane) that are seen by two "
                               "or more cameras.")
    if mode != "known" and not any(not d.check and d.a in pts and d.b in pts for d in prob.distances):
        raise NetworkError("No scale: give at least one distance (scale bar) between two points seen by two or "
                           "more cameras.")

    # ── parameter layout ──
    pids = list(pts)
    layout, x0 = [], []                         # per camera: (intr names, dist idx, pose slice | None)
    for c, cam in enumerate(prob.cams):
        intr = [n for n in INTR_NAMES if n in cam.free and not (cam.fix_aspect and n == "fy")]
        dist = [j for j, n in enumerate(DIST_NAMES[:len(cam.D)]) if n in cam.free]
        start = len(x0)
        K = cam.K
        x0 += [{"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}[n] for n in intr]
        x0 += [float(cam.D[j]) for j in dist]
        pose_at = None
        if c != gauge:
            pose_at = len(x0)
            rv, _ = cv2.Rodrigues(poses[c][0])
            x0 += list(rv.ravel()) + list(poses[c][1])
        layout.append((intr, dist, start, pose_at))
    pt_at = {}
    for pid in pids:
        kv = known.get(pid, np.full(3, np.nan))
        axes = [a for a in range(3) if not np.isfinite(kv[a])]
        pt_at[pid] = (len(x0), axes)
        x0 += [float(pts[pid][a]) for a in axes]
    x0 = np.array(x0, np.float64)
    gauge_pose = None if gauge is None else (cv2.Rodrigues(poses[gauge][0])[0].ravel(), poses[gauge][1].copy())
    ratio = [cam.K[1, 1] / cam.K[0, 0] for cam in prob.cams]

    def unpack(x):
        Ks, Ds, rvs, tvs = [], [], [], []
        for c, cam in enumerate(prob.cams):
            intr, dist, start, pose_at = layout[c]
            vals = {"fx": cam.K[0, 0], "fy": cam.K[1, 1], "cx": cam.K[0, 2], "cy": cam.K[1, 2]}
            for k, n in enumerate(intr):
                vals[n] = x[start + k]
            if cam.fix_aspect:
                vals["fy"] = vals["fx"] * ratio[c]
            Ks.append(np.array([[vals["fx"], 0, vals["cx"]], [0, vals["fy"], vals["cy"]], [0, 0, 1.0]]))
            D = np.array(cam.D, np.float64).copy()
            for k, j in enumerate(dist):
                D[j] = x[start + len(intr) + k]
            Ds.append(D)
            if pose_at is None:
                rvs.append(gauge_pose[0])
                tvs.append(gauge_pose[1])
            else:
                rvs.append(x[pose_at:pose_at + 3])
                tvs.append(x[pose_at + 3:pose_at + 6])
        P = {}
        for pid in pids:
            at, axes = pt_at[pid]
            X = np.array(known[pid], float) if pid in known else np.zeros(3)
            for k, a in enumerate(axes):
                X[a] = x[at + k]
            P[pid] = X
        return Ks, Ds, rvs, tvs, P

    obs = []                                    # (camera, id, u, v, sqrt(w) / sigma)
    for c, cam in enumerate(prob.cams):
        for pid, (u, v, w) in cam.obs.items():
            if pid in pts and w > 0:
                obs.append((c, pid, u, v, math.sqrt(w) / prob.sigma_px))
    dists = [d for d in prob.distances if not d.check and d.a in pts and d.b in pts]
    by_cam = [[k for k, o in enumerate(obs) if o[0] == c] for c in range(nc)]

    def fun(x):
        if cancel is not None and cancel():
            raise NetworkError("cancelled")
        Ks, Ds, rvs, tvs, P = unpack(x)
        r = np.empty(2 * len(obs) + len(dists))
        for c in range(nc):
            ks = by_cam[c]
            if not ks:
                continue
            X = np.array([P[obs[k][1]] for k in ks])
            px = project(X, rvs[c], tvs[c], Ks[c], Ds[c])
            for m, k in enumerate(ks):
                s = obs[k][4]
                r[2 * k] = (px[m, 0] - obs[k][2]) * s
                r[2 * k + 1] = (px[m, 1] - obs[k][3]) * s
        base = 2 * len(obs)
        for m, d in enumerate(dists):
            r[base + m] = (np.linalg.norm(P[d.a] - P[d.b]) - d.dist) / max(d.std, 1e-12)
        return r

    S = lil_matrix((2 * len(obs) + len(dists), len(x0)), dtype=np.int8)
    for k, (c, pid, _u, _v, _s) in enumerate(obs):
        intr, dist, start, pose_at = layout[c]
        cols = list(range(start, start + len(intr) + len(dist)))
        if pose_at is not None:
            cols += list(range(pose_at, pose_at + 6))
        at, axes = pt_at[pid]
        cols += list(range(at, at + len(axes)))
        for col in cols:
            S[2 * k, col] = 1
            S[2 * k + 1, col] = 1
    for m, d in enumerate(dists):
        for pid in (d.a, d.b):
            at, axes = pt_at[pid]
            for col in range(at, at + len(axes)):
                S[2 * len(obs) + m, col] = 1
    if len(x0) == 0:
        raise NetworkError("Nothing to solve.")
    loss = "huber" if prob.loss == "huber" else "linear"
    if S.shape[0] * S.shape[1] <= DENSE_LIMIT:
        res = least_squares(fun, x0, jac=_grouped_jacobian(fun, S.tocsc()), method="trf", tr_solver="exact",
                            x_scale="jac", loss=loss, f_scale=prob.huber, max_nfev=200 * max(10, len(x0) // 10))
    else:                                        # very large: sparse (slower to converge, little memory)
        res = least_squares(fun, x0, jac_sparsity=S, method="trf", x_scale="jac", loss=loss, f_scale=prob.huber,
                            max_nfev=200 * max(10, len(x0) // 10))
    Ks, Ds, rvs, tvs, P = unpack(res.x)
    r = fun(res.x)

    # ── precision ──
    m, n = len(r), len(res.x)
    dof = m - n
    sigma0 = math.sqrt(float(r @ r) / dof) if dof > 0 else math.nan
    J = res.jac.toarray() if hasattr(res.jac, "toarray") else np.asarray(res.jac)
    # The unknowns have very different units (radians, px, mm): scale the
    # columns to unit length before inverting, else the pseudo-inverse drops
    # weak but real directions (e.g. focal length against distance) as
    # 'numerically zero' and their variance comes out far too small.
    cn = np.linalg.norm(J, axis=0)
    cn[cn == 0] = 1.0
    Jn = J / cn
    try:
        cov = np.linalg.pinv(Jn.T @ Jn, rcond=1e-12, hermitian=True) / np.outer(cn, cn)
        cov *= sigma0 ** 2 if np.isfinite(sigma0) else 1.0
    except np.linalg.LinAlgError:
        cov = np.full((n, n), np.nan)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None)) if n else np.zeros(0)
    cam_std = []
    for c, cam in enumerate(prob.cams):
        intr, dist, start, _p = layout[c]
        d = {nm: float(sd[start + k]) for k, nm in enumerate(intr)}
        d.update({DIST_NAMES[j]: float(sd[start + len(intr) + k]) for k, j in enumerate(dist)})
        cam_std.append(d)
    pcov = {}
    for pid in pids:
        at, axes = pt_at[pid]
        C3 = np.zeros((3, 3))
        for a1, i1 in zip(axes, range(at, at + len(axes))):
            for a2, i2 in zip(axes, range(at, at + len(axes))):
                C3[a1, a2] = cov[i1, i2]
        pcov[pid] = C3

    # distances (all, including checks), before the datum move (they do not depend on it)
    dist_out = []
    for d in prob.distances:
        if d.a not in P or d.b not in P:
            dist_out.append((d.a, d.b, d.dist, math.nan, math.nan, d.check))
            continue
        v = P[d.a] - P[d.b]
        L = float(np.linalg.norm(v))
        u = v / max(L, 1e-12)
        var = u @ (pcov[d.a] + pcov[d.b]) @ u
        at_a, ax_a = pt_at[d.a]
        at_b, ax_b = pt_at[d.b]
        for a1, i1 in zip(ax_a, range(at_a, at_a + len(ax_a))):
            for a2, i2 in zip(ax_b, range(at_b, at_b + len(ax_b))):
                var -= 2 * u[a1] * u[a2] * cov[i1, i2]
        dist_out.append((d.a, d.b, d.dist, L, math.sqrt(max(var, 0.0)), d.check))

    # ── datum move (321 / camera) ──
    Rw, Ow = None, None
    if mode == "321":
        Rw, Ow = frame_321(*(P[i] for i in prob.datum_pts))
        pcov = _covariance_321(P, pcov, cov, pt_at, prob.datum_pts)
    elif mode == "camera":
        Rr, _ = cv2.Rodrigues(np.asarray(rvs[prob.ref_cam], float))
        Rw, Ow = Rr, -Rr.T @ np.asarray(tvs[prob.ref_cam], float)
    if Rw is not None:
        P = {i: Rw @ (X - Ow) for i, X in P.items()}
        if mode == "camera":                      # the camera was held fixed: only a rotation of the frame
            pcov = {i: Rw @ C @ Rw.T for i, C in pcov.items()}
        for c in range(nc):
            Rc, _ = cv2.Rodrigues(np.asarray(rvs[c], float))
            Rn = Rc @ Rw.T
            tvs[c] = np.asarray(tvs[c], float) + Rc @ Ow
            rvs[c] = cv2.Rodrigues(Rn)[0].ravel()

    # ── residuals ──
    resid = []
    cam_rms, cam_n = [], []
    for c in range(nc):
        ks = by_cam[c]
        X = np.array([P[obs[k][1]] for k in ks]).reshape(-1, 3)
        px = project(X, rvs[c], tvs[c], Ks[c], Ds[c]) if len(ks) else np.zeros((0, 2))
        e2 = []
        for m_, k in enumerate(ks):
            du, dv = px[m_, 0] - obs[k][2], px[m_, 1] - obs[k][3]
            resid.append((c, obs[k][1], float(du), float(dv), float(math.hypot(du, dv))))
            e2.append(du * du + dv * dv)
        cam_rms.append(math.sqrt(sum(e2) / len(e2)) if e2 else math.nan)
        cam_n.append(len(ks))
    all_e = [q[4] for q in resid]
    rms = math.sqrt(sum(e * e for e in all_e) / len(all_e)) if all_e else math.nan
    # suspicious: far above the RMS -- and above the image point accuracy (a
    # nearly perfect fit has tiny residuals that only LOOK large next to its RMS)
    floor = SUSPICIOUS * max(rms, 0.5 * prob.sigma_px) if np.isfinite(rms) else math.inf
    sus = sorted(((q[0], q[1], q[4], q[4] / rms) for q in resid if q[4] > floor), key=lambda t: -t[2])
    log.append(f"{len(pids)} points, {len(obs)} image points, {len(dists)} scale bar(s) used; "
               f"{len(x0)} unknowns; least squares: {'converged' if res.success else 'NOT converged'} "
               f"({res.nfev} evaluations)")
    if unused:
        log.append(f"seen by one camera only (not used): {', '.join(unused[:20])}{' ...' if len(unused) > 20 else ''}")
    return NetResult(K=[k.tolist() for k in Ks], D=[d.tolist() for d in Ds],
                     rvec=[np.asarray(v, float).ravel().tolist() for v in rvs],
                     tvec=[np.asarray(v, float).ravel().tolist() for v in tvs],
                     points={i: X for i, X in P.items()},
                     point_std={i: np.sqrt(np.clip(np.diag(C), 0, None)) for i, C in pcov.items()},
                     cam_std=cam_std, cam_rms=cam_rms, cam_n=cam_n, rms=rms, sigma0=sigma0, residuals=resid,
                     suspicious=sus, distances=dist_out, datum=mode, report="\n".join(log),
                     success=bool(res.success), unused_points=unused)
