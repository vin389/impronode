# node_editor/surface_field_engine.py
"""
Errors of tracking and triangulation, and displacement / strain fields of
surface meshes. Plain numpy / OpenCV, no Tk (used by the Tracking Error,
Triangulation Error and Surface Fields nodes and by scripts).

Shapes: C cameras, N points of one mesh (N = R * K, R rows, K columns), S
times. Missing = NaN. Cameras are tuples (K, D, rvec, tvec) as in
stereo_triangulation_node.triangulate_views; see cams_of().

TRACKING ERROR (no ground truth is needed; each measure shows another kind)
    neighbour deviation : displacement of a point minus the plane fitted to
        the displacements of its (up to 8) mesh neighbours, the point itself
        left out. Smooth motion and uniform deformation give zero, a wrong or
        noisy match does not. Real local deformation (buckle, crack) also
        shows.
    time jitter         : d_k - (d_{k-1} + d_{k+1}) / 2, times sqrt(2/3), so
        that white noise of standard deviation s gives s. Zero for a motion
        at constant speed; real acceleration also shows.
    match quality       : ZNCC of the template match.

TRIANGULATION ERROR (triangulation_errors)
    The 3D point minimises the sum of squared reprojection errors (px) of
    all cameras that see it (at least 2).
    err       cv2.projectPoints(X) - measured, px, per camera
    miss      distance (length unit) between X and each camera's viewing ray:
              the rays do not meet in one point, this is by how much
    shift     how far X moves when that camera is left out (>= 3 cameras)
    sigma     1-sigma ellipsoid of X from the ray geometry:
              cov = s^2 (J^T J)^-1, s = pixel noise. With s = None the noise
              is taken from the residuals themselves, sqrt(sum r^2 / (2 n - 3)).
    angle     largest angle between two rays (deg); small = poor depth

DISPLACEMENT (displacement)
    Any 2 or more cameras. Each camera's residual in the initial state is
    removed first, so a camera that comes or goes does not make the point
    jump. With 3 or more cameras a camera more than `gate` px off is left out.

STRAIN (strain)
    Least-squares plane of the displacement over the (2 half + 1)^2 nodes
    around each node, in two orthogonal directions u (along the rows of the
    mesh) and v (along the columns) on the surface; then the Green-Lagrange
    strain, which a rigid rotation does not change.
        euu, evv normal; guv engineering shear (= 2 Euv); e1 >= e2 principal;
        gmax = e1 - e2; theta = angle of e1 from +u (deg);
        eeq = von Mises equivalent strain, with the strain through the
        thickness = -nu / (1 - nu) (euu + evv); nu = 0.5 (incompressible
        plastic flow) by default.

HELD LOAD (find_holds, hold_median)
    While the load is held many photos show the same state. The median over
    them takes out most of the random error; errors that all photos share
    (calibration, flattened buckles) stay.
"""

from __future__ import annotations

import cv2
import numpy as np

from node_editor import cam_params as cp

STRAINS = ("euu", "evv", "guv", "e1", "e2", "gmax", "eeq", "theta")


def cams_of(cam_params) -> list:
    """cam_params rows -> [(K, D, rvec, tvec)]; a camera without pose raises."""
    out = []
    for c, r in enumerate(cp.split(cam_params)):
        cam = None if r is None else cp.unpack(r)
        if cam is None or cam["rvec"] is None or cam["tvec"] is None:
            raise ValueError(f"camera {c + 1} has no parameters / no pose in cam_params")
        out.append((cam["K"], cam["D"], cam["rvec"], cam["tvec"]))
    return out


def undistort_all(cams, pts) -> np.ndarray:
    """pts (C, N, 2) px -> normalised coordinates."""
    from node_editor.mesh_tracking_engine import undistort
    return np.stack([undistort(K, D, pts[c]) for c, (K, D, _r, _t) in enumerate(cams)])


def project_all(cams, X) -> np.ndarray:
    """X (N, 3) -> (C, N, 2) px (NaN stays NaN)."""
    X = np.asarray(X, float).reshape(-1, 3)
    out = np.full((len(cams), len(X), 2), np.nan)
    ok = np.all(np.isfinite(X), 1)
    if ok.any():
        for c, (K, D, r, t) in enumerate(cams):
            out[c, ok] = cv2.projectPoints(X[ok], np.asarray(r, float), np.asarray(t, float), np.asarray(K, float),
                                           np.asarray(D, float))[0].reshape(-1, 2)
    return out


# ══ mesh fits ════════════════════════════════════════════════════════════════
def _shift(a, i, j):
    """a (..., R, K): value of the node i rows down and j columns right."""
    R, K = a.shape[-2:]
    o = np.full_like(a, np.nan)
    r0, r1, c0, c1 = max(0, -i), min(R, R - i), max(0, -j), min(K, K - j)
    if r1 > r0 and c1 > c0:
        o[..., r0:r1, c0:c1] = a[..., r0 + i:r1 + i, c0 + j:c1 + j]
    return o


def local_plane(U, D, half: int = 1, centre: bool = True, min_pts: int = 6):
    """Plane fitted to D around every node. U (R, K, 2) coordinates whose axes
    follow the mesh, D (..., R, K, m). centre=False leaves the node itself out.
    -> value at the node (..., R, K, m), gradient (..., R, K, m, 2); NaN where
    fewer than min_pts nodes are there or they do not span a plane."""
    U, D = np.asarray(U, float), np.asarray(D, float)
    m = D.shape[-1]
    with np.errstate(invalid="ignore"):
        su = _nanmedian(np.abs(np.diff(U[..., 0], axis=1)))
        sv = _nanmedian(np.abs(np.diff(U[..., 1], axis=0)))
    base = D.shape[:-1]
    n, a, b, aa, bb, ab = (np.zeros(base) for _ in range(6))
    s0, sa, sb = (np.zeros(D.shape) for _ in range(3))
    Dm = np.moveaxis(D, -1, 0)
    for i in range(-half, half + 1):
        for j in range(-half, half + 1):
            if not centre and i == 0 and j == 0:
                continue
            da, db = _shift(U[..., 0], i, j) - U[..., 0], _shift(U[..., 1], i, j) - U[..., 1]
            q = np.stack([_shift(Dm[k], i, j) for k in range(m)], -1)
            w = (np.all(np.isfinite(q), -1) & np.isfinite(da) & np.isfinite(db)).astype(float)
            da, db, q = np.nan_to_num(da), np.nan_to_num(db), np.nan_to_num(q)
            n += w
            a += w * da
            b += w * db
            aa += w * da * da
            bb += w * db * db
            ab += w * da * db
            s0 += w[..., None] * q
            sa += (w * da)[..., None] * q
            sb += (w * db)[..., None] * q
    nn = np.maximum(n, 1)
    A, B, AB = aa - a * a / nn, bb - b * b / nn, ab - a * b / nn
    det = A * B - AB * AB
    lim = 1.5 if centre else 0.7
    good = (n >= min_pts) & (A > lim * su ** 2) & (B > lim * sv ** 2) & (det > 0.3 * A * B)
    if centre:
        good &= np.all(np.isfinite(D), -1)
    det = np.where(good, det, np.nan)
    ya, yb = sa - s0 * (a / nn)[..., None], sb - s0 * (b / nn)[..., None]
    ga = (ya * B[..., None] - yb * AB[..., None]) / det[..., None]
    gb = (yb * A[..., None] - ya * AB[..., None]) / det[..., None]
    val = (s0 - ga * a[..., None] - gb * b[..., None]) / nn[..., None]
    return val, np.stack([ga, gb], -1)


def _nanmedian(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else 1.0


def index_grid(shape) -> np.ndarray:
    """(R, K, 2) column / row numbers of the nodes."""
    R, K = int(shape[0]), int(shape[1])
    j, i = np.meshgrid(np.arange(K, dtype=float), np.arange(R, dtype=float))
    return np.stack([j, i], -1)


# ══ tracking error ═══════════════════════════════════════════════════════════
def neighbour_deviation(disp, shape) -> np.ndarray:
    """disp (..., N, m) of one mesh (R, K) -> the same shape: displacement minus
    the plane through the neighbours (the point itself left out; >= 5 of them)."""
    disp = np.asarray(disp, float)
    R, K = int(shape[0]), int(shape[1])
    d = disp.reshape(disp.shape[:-2] + (R, K, disp.shape[-1]))
    val, _g = local_plane(index_grid((R, K)), d, 1, centre=False, min_pts=5)
    return (d - val).reshape(disp.shape)


def time_jitter(prev, cur, nxt) -> np.ndarray:
    return (np.asarray(cur, float) - (np.asarray(prev, float) + np.asarray(nxt, float)) / 2) * np.sqrt(2 / 3)


# ══ triangulation ════════════════════════════════════════════════════════════
def _normal_eq(cams, n, X, use):
    """Normal equations of the reprojection error (px, normalised coordinates
    times the focal length). n (C, N, 2), use (C, N). -> H, g, residual (C, N, 2)."""
    H, g = np.zeros((len(X), 3, 3)), np.zeros((len(X), 3))
    res = np.full(n.shape, np.nan)
    for c, (K, _D, r, t) in enumerate(cams):
        R = cv2.Rodrigues(np.asarray(r, float))[0]
        x = X @ R.T + np.asarray(t, float).ravel()
        z = np.where(np.abs(x[:, 2]) < 1e-12, 1e-12, x[:, 2])
        q = x[:, :2] / z[:, None]
        f = np.array([K[0, 0], K[1, 1]], float)
        e = np.where(use[c][:, None], (n[c] - q) * f, 0.0)
        res[c] = np.where(use[c][:, None], -e, np.nan)
        J = (R[None, :2] - q[:, :, None] * R[None, 2:3]) / z[:, None, None] * f[None, :, None]
        J = J * use[c][:, None, None]
        H += np.einsum("nia,nib->nab", J, J)
        g += np.einsum("nia,ni->na", J, e)
    return H, g, res


def solve_points(cams, n, use, X0=None, iterations: int = 6):
    """Least-squares 3D points from normalised coordinates n (C, N, 2), cameras
    use (C, N). X0: start (default: linear solution). -> X (N, 3), NaN where
    fewer than 2 cameras, residual (C, N, 2) px (projected - measured), H (N, 3, 3)."""
    n0 = np.nan_to_num(n)
    ok = use.sum(0) >= 2
    if X0 is None:
        A = np.zeros((n.shape[1], 2 * len(cams), 4))
        for c, (_K, _D, r, t) in enumerate(cams):
            P = np.hstack([cv2.Rodrigues(np.asarray(r, float))[0], np.asarray(t, float).reshape(3, 1)])
            w = use[c][:, None]
            A[:, 2 * c] = (n0[c, :, :1] * P[2] - P[0]) * w
            A[:, 2 * c + 1] = (n0[c, :, 1:] * P[2] - P[1]) * w
        X = np.zeros((n.shape[1], 3))
        if ok.any():
            v = np.linalg.svd(A[ok])[2][:, -1]
            X[ok] = v[:, :3] / np.where(np.abs(v[:, 3:]) < 1e-300, 1e-300, v[:, 3:])
    else:
        X = np.nan_to_num(np.array(X0, float))
    for k in range(iterations + 1):
        H, g, res = _normal_eq(cams, n0, X, use)
        if k == iterations or not ok.any():
            break
        reg = H[ok] + 1e-12 * np.trace(H[ok], axis1=1, axis2=2)[:, None, None] * np.eye(3)
        dx = np.linalg.solve(reg, g[ok][..., None])[..., 0]
        X[ok] += dx
        if np.abs(dx).max() < 1e-7:
            iterations = k + 1
    X[~ok] = np.nan
    res[:, ~ok] = np.nan
    return X, res, H


def camera_centres(cams) -> np.ndarray:
    return np.array([-cv2.Rodrigues(np.asarray(r, float))[0].T @ np.asarray(t, float).ravel() for _K, _D, r, t in cams])


def ray_directions(cams, n) -> np.ndarray:
    """Unit viewing directions (C, N, 3) in world axes of normalised points."""
    out = np.full(n.shape[:2] + (3,), np.nan)
    for c, (_K, _D, r, _t) in enumerate(cams):
        d = np.c_[n[c], np.ones(n.shape[1])] @ cv2.Rodrigues(np.asarray(r, float))[0]
        out[c] = d / np.linalg.norm(d, axis=1, keepdims=True)
    return out


def triangulation_errors(cams, pts, noise_px: float | None = None, err0=None, leave_out: bool = True) -> dict:
    """pts (C, N, 2) measured px (NaN = not seen). err0 (C, N, 2): reprojection
    error of the initial state to be removed first (a camera without it is not
    used for that point). -> dict: xw (N, 3), err (C, N, 2), miss (C, N),
    shift (C, N), cov (N, 3, 3), sigma (N,) largest axis, angle (N,), n_cam (N,),
    rms (N,) px, dirs (C, N, 3), centres (C, 3), foot (C, N, 3) = the point of
    each ray nearest to X, used (C, N, 2) = the pixels used."""
    pts = np.asarray(pts, float)
    if err0 is not None:
        pts = pts + np.asarray(err0, float)
    n = undistort_all(cams, pts)
    use = np.all(np.isfinite(n), 2)
    X, _res, H = solve_points(cams, n, use)
    C, N = use.shape
    ok = np.all(np.isfinite(X), 1)
    err = project_all(cams, X) - pts
    centres, dirs = camera_centres(cams), ray_directions(cams, n)
    v = X[None] - centres[:, None]
    foot = centres[:, None] + (v * dirs).sum(-1, keepdims=True) * dirs
    miss = np.linalg.norm(X[None] - foot, axis=2)
    nc = np.where(ok, use.sum(0), 0)
    ss = np.nansum(err ** 2, axis=(0, 2))
    rms = np.where(ok, np.sqrt(ss / np.maximum(nc, 1)), np.nan)
    s2 = np.full(N, float(noise_px) ** 2) if noise_px else ss / np.maximum(2 * nc - 3, 1)
    cov = np.full((N, 3, 3), np.nan)
    if ok.any():
        cov[ok] = np.linalg.pinv(H[ok]) * s2[ok, None, None]
    sigma = np.full(N, np.nan)
    if ok.any():
        sigma[ok] = np.sqrt(np.maximum(np.linalg.eigvalsh(cov[ok])[:, -1], 0))
    ang = np.full(N, np.nan)
    for a in range(C):
        for b in range(a + 1, C):
            w = np.degrees(np.arccos(np.clip((dirs[a] * dirs[b]).sum(1), -1, 1)))
            ang = np.fmax(ang, np.where(ok, w, np.nan))
    shift = np.full((C, N), np.nan)
    if leave_out:
        for c in range(C):
            u = use.copy()
            u[c] = False
            sel = use[c] & (u.sum(0) >= 2)
            if sel.any():
                Y, _r, _h = solve_points(cams, n[:, sel], u[:, sel], X[sel])
                shift[c, sel] = np.linalg.norm(Y - X[sel], axis=1)
    return {"xw": X, "err": err, "miss": miss, "shift": shift, "cov": cov, "sigma": sigma, "angle": ang,
            "n_cam": nc, "rms": rms, "dirs": dirs, "centres": centres, "foot": foot, "used": pts}


def pair_points(centres, dirs):
    """For every pair of rays (C, 3), (C, 3) of ONE point: the midpoint of their
    shortest connection and its length -> [(a, b, midpoint, distance)]."""
    out = []
    for a in range(len(centres)):
        for b in range(a + 1, len(centres)):
            if not (np.isfinite(dirs[a]).all() and np.isfinite(dirs[b]).all()):
                continue
            w, k = centres[a] - centres[b], float(dirs[a] @ dirs[b])
            den = 1 - k * k
            if den < 1e-12:
                continue
            p, q = float(dirs[a] @ w), float(dirs[b] @ w)
            pa = centres[a] + (k * q - p) / den * dirs[a]
            pb = centres[b] + (q - k * p) / den * dirs[b]
            out.append((a, b, (pa + pb) / 2, float(np.linalg.norm(pa - pb))))
    return out


# ══ displacement ═════════════════════════════════════════════════════════════
def displacement(cams, p0, pts, gate: float = 2.0, progress=None) -> dict:
    """p0 (C, N, 2) initial pixels, pts (S, C, N, 2) pixels at common times.
    -> X0 (N, 3), disp (S, N, 3), n_cam (S, N), resid_px (S, N) worst used
    camera, cam_bits (S, N). progress(done, total) after each time."""
    pts = np.asarray(pts, float)
    S, C, N = pts.shape[:3]
    n0 = undistort_all(cams, np.asarray(p0, float))
    X0, r0, _H = solve_points(cams, n0, np.all(np.isfinite(n0), 2), iterations=12)
    f = np.array([[K[0, 0], K[1, 1]] for K, _D, _r, _t in cams])[:, None]
    e0 = r0 / f                                     # normalised residual of the initial state
    disp = np.full((S, N, 3), np.nan, np.float32)
    nc, bits = np.zeros((S, N), np.uint8), np.zeros((S, N), np.uint16)
    worst = np.full((S, N), np.nan, np.float32)
    start = X0
    for k in range(S):
        n = undistort_all(cams, pts[k]) + e0
        use = np.all(np.isfinite(n), 2)
        X, r, _H = solve_points(cams, n, use, np.where(np.isfinite(start), start, X0), 5)
        for _ in range(C - 2):
            e = np.where(use, np.linalg.norm(np.nan_to_num(r), axis=2), -1.0)
            bad = (e.max(0) > gate) & (use.sum(0) >= 3)
            if not bad.any():
                break
            use[np.argmax(e, 0)[bad], np.where(bad)[0]] = False
            X[bad], r[:, bad], _H = solve_points(cams, n[:, bad], use[:, bad], X0[bad], 5)
        w = np.where(use, np.linalg.norm(np.nan_to_num(r), axis=2), -1.0).max(0)
        X[w > gate] = np.nan
        ok = np.all(np.isfinite(X), 1)
        disp[k] = X - X0
        nc[k] = np.where(ok, use.sum(0), 0)
        bits[k] = np.where(ok, (use * (1 << np.arange(C))[:, None]).sum(0), 0)
        worst[k] = np.where(ok, w, np.nan)
        start = X
        if progress is not None:
            progress(k + 1, S)
    return {"X0": X0, "disp": disp, "n_cam": nc, "resid_px": worst, "cam_bits": bits}


# ══ surface axes and strain ══════════════════════════════════════════════════
def surface_axes(X0g):
    """X0g (R, K, 3) -> origin and rows of A = unit vectors u (along the mesh
    rows), v (in the surface, towards higher row numbers), n = u x v."""
    X0g = np.asarray(X0g, float)
    ok = np.all(np.isfinite(X0g), 2)
    if ok.sum() < 3:
        raise ValueError("fewer than 3 points of the mesh have 3D coordinates")
    g = index_grid(X0g.shape[:2])
    M = np.c_[g[ok], np.ones(int(ok.sum()))]
    cf = np.linalg.lstsq(M, X0g[ok], rcond=None)[0]
    u = cf[0] / max(np.linalg.norm(cf[0]), 1e-300)
    v = cf[1] - (cf[1] @ u) * u
    v = v / max(np.linalg.norm(v), 1e-300)
    return cf[2], np.stack([u, v, np.cross(u, v)])


def strain(X0g, dg, half: int = 1, min_pts: int = 6, nu: float = 0.5, axes=None) -> dict:
    """X0g (R, K, 3) initial positions, dg (..., R, K, 3) displacements (same
    unit). -> dict of float32 (..., R, K), see STRAINS and the module text."""
    X0g = np.asarray(X0g, float)
    o, A = surface_axes(X0g) if axes is None else axes
    U = (X0g - o) @ A.T
    _val, g = local_plane(U[..., :2], np.asarray(dg, float) @ A.T, half, True, min_pts)
    gu, gv = g[..., 0], g[..., 1]                    # d(u, v, n displacement) / du, / dv
    euu = gu[..., 0] + 0.5 * (gu ** 2).sum(-1)
    evv = gv[..., 1] + 0.5 * (gv ** 2).sum(-1)
    guv = gv[..., 0] + gu[..., 1] + (gu * gv).sum(-1)
    return {k: np.asarray(v, np.float32) for k, v in derived_strains(euu, evv, guv, nu).items()}


def derived_strains(euu, evv, guv, nu: float = 0.5) -> dict:
    """Principal, maximum shear, equivalent strain and direction from euu, evv, guv."""
    euv = 0.5 * guv
    m, r = (euu + evv) / 2, np.hypot((euu - evv) / 2, euv)
    enn = -nu / (1 - nu) * (euu + evv)
    tr = (euu + evv + enn) / 3
    eeq = np.sqrt(2 / 3 * ((euu - tr) ** 2 + (evv - tr) ** 2 + (enn - tr) ** 2 + 2 * euv ** 2))
    vals = (euu, evv, 2 * euv, m + r, m - r, 2 * r, eeq, np.degrees(0.5 * np.arctan2(2 * euv, euu - evv)))
    return dict(zip(STRAINS, vals))


# ══ held load ════════════════════════════════════════════════════════════════
def motion_signal(disp) -> np.ndarray:
    """disp (S, N, 3) -> (S, 3): median displacement of the tenth of the nodes
    that move most (e.g. the loaded end); NaN where fewer than half of them
    have a value."""
    disp = np.asarray(disp)
    S, N = disp.shape[:2]
    d = np.asarray(disp[np.unique(np.linspace(0, S - 1, min(S, 400)).astype(int))], float)
    seen = np.isfinite(d[..., 0]).mean(0)
    cand = np.where(seen >= max(0.5 * seen.max(), 1e-9))[0]
    if not len(cand):
        raise ValueError("no displacements to find the holds from")
    lo, hi = np.nanpercentile(d[:, cand], [5, 95], axis=0)
    size = np.linalg.norm(hi - lo, axis=1)
    top = cand[np.argsort(-size)[:max(1, int(np.ceil(0.1 * len(cand))))]]
    d = np.asarray(disp[:, top], float)
    out = np.full((S, 3), np.nan)
    ok = np.isfinite(d[..., 0]).mean(1) >= 0.5
    if ok.any():
        out[ok] = np.nanmedian(d[ok], 1)
    return out


def find_holds(t, signal, min_photos: int = 8, tol: float = 0.4, max_gap: float = 6.0) -> list:
    """Runs of times during which the specimen stands still: signal (S, 3) stays
    within tol (all three directions together) of the median of the run so far,
    no pause longer than max_gap (t (S,), or None = not checked). A time without
    signal is left out and does not end the run. -> list of index arrays."""
    signal = np.asarray(signal, float)
    ok = np.all(np.isfinite(signal), 1)
    runs, cur = [], []
    for i in range(len(signal)):
        if not ok[i]:
            continue
        if cur and (t is None or t[i] - t[cur[-1]] <= max_gap) and \
                np.linalg.norm(signal[i] - np.median(signal[cur], 0)) < tol:
            cur.append(i)
            continue
        runs.append(cur)
        cur = [i]
    runs.append(cur)
    return [np.array(r) for r in runs if len(r) >= max(1, min_photos)]


def hold_median(disp, holds, min_share: float = 0.5) -> np.ndarray:
    """disp (S, ..., 3) -> (H, ..., 3) float32: median over the times of each
    hold; NaN where fewer than min_share of them have a value."""
    out = np.full((len(holds),) + disp.shape[1:], np.nan, np.float32)
    for k, h in enumerate(holds):
        d = np.asarray(disp[h], float)
        ok = np.isfinite(d[..., 0]).mean(0) >= min_share
        if ok.any():
            out[k][ok] = np.nanmedian(d[:, ok], 0)
    return out


def split_half_noise(a, b) -> float:
    """Standard deviation of a result over all photos, from the same result out
    of the odd (a) and the even (b) photos alone: their difference has twice
    that of the whole (independent errors, halves of equal size)."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    d = d[np.isfinite(d)]
    return 1.4826 * float(np.median(d)) / 2 if d.size else float("nan")


# ══ result files (one .npz per surface) ══════════════════════════════════════
def save_fields(path: str, t, f: dict) -> None:
    """f: X0 (R, K, 3), disp (S, R, K, 3), n_cam, resid_px, cam_bits (S, R, K)
    and the strains."""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        np.savez(fh, t=np.asarray(t, float), **f)
    os.replace(tmp, path)


class FieldFile:
    """Reads a result file; arrays are loaded when first used. Also accepts the
    names exx / ezz / gxz (strains along x and z), optionally with the gauge
    length, e.g. exx_50; e1 ... eeq are computed when the file has none."""

    ALIAS = {"euu": "exx", "evv": "ezz", "guv": "gxz"}

    def __init__(self, path: str):
        self.path = path
        self._z = np.load(path, allow_pickle=False)
        self.keys = list(self._z.files)
        if "X0" not in self.keys or "disp" not in self.keys:
            raise ValueError(f"{path}: not a field result (needs X0 and disp)")
        self._a: dict = {}
        self.X0 = np.asarray(self["X0"], float)
        self.shape = self.X0.shape[:2]
        self.t = np.asarray(self["t"], float) if "t" in self.keys else None

    def _find(self, key):
        for k in (key, self.ALIAS.get(key)):
            if k is None:
                continue
            if k in self.keys:
                return k
            more = sorted((q for q in self.keys if q.startswith(k + "_") and q[len(k) + 1:].isdigit()),
                          key=lambda q: -int(q.rsplit("_", 1)[1]))
            if more:
                return more[0]
        return None

    def __contains__(self, key) -> bool:
        return self._find(key) is not None

    def __getitem__(self, key):
        k = self._find(key)
        if k is None:
            raise KeyError(key)
        if k not in self._a:
            self._a[k] = self._z[k]
        return self._a[k]

    @property
    def S(self) -> int:
        return len(self["disp"])

    def close(self) -> None:
        self._z.close()


# ══ photos of a track set ════════════════════════════════════════════════════
class PhotoLookup:
    """The photo of camera c that belongs to a time, and where a point is on it.

    ts: track set (mesh_tracking_engine), or None. photo_times: {camera name:
    times of its photos by photo number} (a timeline), or None. Points of a
    motion-corrected track set are where the camera of the reference photo
    would see them; to_photo() moves them back onto the photo itself."""

    def __init__(self, ts=None, photo_times: dict | None = None):
        self.ts = ts
        self.times: list = []
        if ts is None:
            return
        low = {k.lower(): v for k, v in (photo_times or {}).items()}
        for c, cam in enumerate(ts["cams"]):
            name = str(ts["names"][c]).lower() if c < len(ts["names"]) else ""
            tl = low.get(name)
            if tl is None:
                cand = [v for k, v in low.items() if name and (k.startswith(name) or name.startswith(k))]
                tl = cand[0] if len(cand) == 1 else None
            if cam is None or tl is None:
                self.times.append(None)
                continue
            fr, tl = np.asarray(cam["frames"], int), np.asarray(tl, float)
            self.times.append(np.where(fr < len(tl), tl[np.minimum(fr, len(tl) - 1)], np.nan))

    def cam(self, c: int):
        return self.ts["cams"][c] if self.ts is not None and c < len(self.ts["cams"]) else None

    def index(self, c: int, t: float | None, k: int, S: int):
        """Number (in the track set) of the photo nearest to time t; without times
        row k when the camera has exactly S photos; -1 = the reference photo
        (S = 1, the initial state); None = unknown."""
        cam = self.cam(c)
        if cam is None:
            return None
        tm = self.times[c] if c < len(self.times) else None
        if t is not None and np.isfinite(t) and tm is not None and np.isfinite(tm).any():
            return int(np.nanargmin(np.abs(tm - t)))
        if S == 1:
            return -1
        return k if len(cam["files"]) == S else None

    def path(self, c: int, i):
        cam = self.cam(c)
        if cam is None or i is None:
            return None
        return str(cam["ref_file"]) if i < 0 else str(cam["files"][i])

    def to_photo(self, c: int, i, pts, cam_rcd) -> np.ndarray:
        """pts (N, 2) corrected pixels -> pixels of photo i. cam_rcd = (K, D, ...)."""
        pts = np.asarray(pts, float)
        if self.ts is None or i is None or i < 0 or not self.ts.get("corrected") or cam_rcd is None:
            return pts
        mo = (self.ts.get("motion") or [None] * (c + 1))[c]
        if mo is None or not np.all(np.isfinite(np.asarray(mo[i][:4], float))):
            return pts
        from node_editor.mesh_tracking_engine import apply_model, distort, undistort
        p = np.r_[np.asarray(mo[i][:3], float), np.log1p(float(mo[i][3]))]
        n = undistort(cam_rcd[0], cam_rcd[1], pts)
        out = np.full(pts.shape, np.nan)
        ok = np.all(np.isfinite(n), 1)
        if ok.any():
            out[ok] = distort(cam_rcd[0], cam_rcd[1], apply_model(p, n[ok]))
        return out


def first_complete(pts, share: float = 0.8) -> int:
    """pts (S, C, N, 2): the first time at which every camera sees at least
    `share` of the points it ever sees at once (0 when there is none). An initial
    state in which a camera has no photo would exclude that camera for good."""
    n = np.isfinite(np.asarray(pts)[..., 0]).sum(2)
    ok = np.all(n >= share * n.max(0), axis=1)
    return int(np.argmax(ok)) if ok.any() else 0


def flat_signs(cams, X0, A) -> tuple:
    """(+-1, +-1): directions of u and v (rows of A) that make the flat view look
    like the photos (not mirrored, not upside down): u to the right and v
    downwards in most cameras."""
    X = np.asarray(X0, float).reshape(-1, 3)
    c = np.nanmedian(X, 0)
    h = 0.02 * float(np.nanmax(np.nanmax(X, 0) - np.nanmin(X, 0)))
    if not cams or not h > 0:
        return 1, 1
    p = project_all(cams, np.stack([c - h * A[0], c + h * A[0], c - h * A[1], c + h * A[1]]))
    du, dv = p[:, 1] - p[:, 0], p[:, 3] - p[:, 2]
    size = np.linalg.norm(du, axis=1)
    return (1 if (du[:, 0] / size).sum() >= 0 else -1), (1 if (dv[:, 1] / size).sum() >= 0 else -1)


def flat_layout(X0, sizes, shapes, signs=(1, 1)) -> np.ndarray:
    """Flat coordinates (N, 2) of several meshes, in the unit of X0 (N, 3): x
    along the rows, y along the columns of the largest mesh, measured from the
    world origin and multiplied by signs (flat_signs). Meshes that face another
    way (more than 20 degrees, e.g. the other leg of an L) are unfolded and
    placed to the right."""
    X0 = np.asarray(X0, float)
    e = np.cumsum([0, *sizes])
    if not len(sizes) or any(g is None for g in shapes):
        raise ValueError("the flat view needs meshes (connect grid_shape)")
    ax = [surface_axes(X0[a:a + n].reshape(*g, 3)) for a, n, g in zip(e, sizes, shapes)]
    main = int(np.argmax(sizes))
    A = ax[main][1]
    out, apart = np.full((len(X0), 2), np.nan), []
    for i, (a, n, g) in enumerate(zip(e, sizes, shapes)):
        Ai = ax[i][1]
        same = Ai[2] @ A[2] > np.cos(np.radians(20)) and Ai[0] @ A[0] > np.cos(np.radians(20))
        AA = A if same else Ai
        P = (X0[a:a + n] @ AA[:2].T * signs).reshape(*g, 2)
        # regular positions: nodes without 3D coordinates are placed too
        ok = np.all(np.isfinite(P), 2)
        gr = index_grid(g)
        M = np.c_[gr[ok], np.ones(int(ok.sum()))]
        u = np.linalg.lstsq(M[:, [0, 2]], P[ok][:, 0], rcond=None)[0]
        v = np.linalg.lstsq(M[:, [1, 2]], P[ok][:, 1], rcond=None)[0]
        out[a:a + n] = np.stack([gr[..., 0] * u[0] + u[1], gr[..., 1] * v[0] + v[1]], -1).reshape(-1, 2)
        if not same:
            apart.append((a, n))
    for a, n in apart:
        rest = np.delete(out, np.s_[a:a + n], axis=0)
        gap = 0.05 * np.ptp(rest[:, 0])
        out[a:a + n, 0] += rest[:, 0].max() + gap - out[a:a + n, 0].min()
    return out
