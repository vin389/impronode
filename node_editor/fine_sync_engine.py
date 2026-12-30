# node_editor/fine_sync_engine.py
"""
Fine synchronization of cameras that follow the same moving points: find the
time corrections that make the rays of one point, seen by several cameras,
meet as well as possible (smallest triangulation reprojection error).
Plain functions, no Tk (used by nodes/fine_sync_node.py).

Principle
    A camera whose photo times are wrong by d sees a point moving at v (px/s)
    at a wrong place, by v d. The part of v d that no 3D position can explain
    is left over as reprojection error. With J the derivative of all
    projections of the point (2C x 3), that part is (I - J (J'J)^-1 J') v d,
    so the error is linear in d, and d follows from least squares over all
    points and times, for all cameras together, instead of from trying offsets
    one camera at a time.

Unknowns, per camera except the reference camera (correction added to its times)
    offset      one constant
    offset+rate constant + clock rate error x (t - middle of the record)
    and, for the cameras in 'seg_cams' only, one more constant per recording
    segment (the photos between two pauses): for cameras whose clock gives
    whole seconds, so that their time is known separately in every segment.
    Priors (0 +- 'prior' s for offset and rate, 0 +- 'seg_prior' s for the
    segment constants) keep a part of the record without motion from getting a
    wild value. Leave a camera with a good clock out of 'seg_cams': its offset
    and rate then tie all segments together.

What is not a time error is taken out first, for every point and image axis:
    a constant (calibration error, wrong match in the reference photo) and
    terms linear in the point's displacement (calibration error that changes
    along its way). A time error follows the VELOCITY instead.

What this method cannot see
    Motion along the epipolar lines of a pair of cameras gives no reprojection
    error, only a wrong depth. For cameras side by side and a wall moving
    sideways, a common shift of all other cameras against the reference is
    found from the (smaller) vertical motion only. 'sigma' says how well each
    correction and the common shift are known; it comes from the scatter
    between blocks of time, so slowly changing errors are included.
    depth_check gives an independent opinion: with a common shift s the
    out-of-plane coordinate gets a false part  g s (dx/dt); its size is found
    by regression on the in-plane velocity. A real out-of-plane motion that
    depends on the loading direction also enters there, so it is a check, not
    part of the solution.
"""

from __future__ import annotations

import warnings

import numpy as np

from node_editor import mesh_tracking_engine as mt

MODELS = ("offset", "offset+rate")
SEG_FLOOR = 0.02                           # s: smallest prior of a segment constant


# ══ geometry (undistorted pixels) ════════════════════════════════════════════

class Rig:
    """Pinhole cameras in undistorted pixels q = f (x/z, y/z)."""

    def __init__(self, cams):
        import cv2
        self.K = [np.asarray(c[0], float) for c in cams]
        self.D = [np.asarray(c[1], float) for c in cams]
        self.R = np.array([cv2.Rodrigues(np.asarray(c[2], float).reshape(3))[0] for c in cams])
        self.t = np.array([np.asarray(c[3], float).reshape(3) for c in cams])
        self.f = np.array([k[0, 0] for k in self.K])

    def undistort(self, c, px):
        return mt.undistort(self.K[c], self.D[c], px) * self.f[c]

    def project(self, X):
        """X (..., 3) -> q (..., C, 2), J (..., C, 2, 3)."""
        Y = np.einsum("cij,...j->...ci", self.R, X) + self.t
        z = Y[..., 2]
        q = Y[..., :2] / z[..., None] * self.f[:, None]
        s = (self.f / z)[..., None]
        J = s[..., None] * (self.R[:, :2, :] - (Y[..., :2] / z[..., None])[..., None] * self.R[:, 2:3, :])
        return q, J

    def triangulate(self, q, iterations: int = 3):
        """q (..., C, 2), NaN = not seen -> X (..., 3), error e (..., C, 2) (0 where not seen),
        P (..., 2C, 2C) = I - J (J'J)^-1 J' of the seen cameras, ok (...,) = seen by 2 or more."""
        lead = q.shape[:-2]
        C = q.shape[-2]
        seen = np.isfinite(q).all(-1)
        ok = seen.sum(-1) >= 2
        n = np.where(seen[..., None], q, 0.0) / self.f[:, None]
        A = n[..., None] * self.R[:, 2:3, :] - self.R[:, :2, :]              # (..., C, 2, 3)
        b = self.t[:, :2] - n * self.t[:, 2:3]
        A, b = A * seen[..., None, None], b * seen[..., None]
        eye = np.eye(3)

        def solve(A, b):
            A, b = A.reshape(*lead, 2 * C, 3), b.reshape(*lead, 2 * C)
            M = np.einsum("...ki,...kj->...ij", A, A)
            M = np.where(ok[..., None, None], M, eye)
            return np.linalg.solve(M, np.einsum("...ki,...k->...i", A, b)[..., None])[..., 0], M
        X, _M = solve(A, b)
        X = np.where(ok[..., None], X, 0.0)
        for _ in range(iterations):
            p, J = self.project(X)
            e = np.where(seen[..., None], q - p, 0.0)
            J = J * seen[..., None, None]
            X = X + solve(J, e)[0] * ok[..., None]
        p, J = self.project(X)
        e = np.where(seen[..., None], q - p, 0.0)
        J = (J * seen[..., None, None]).reshape(*lead, 2 * C, 3)
        M = np.where(ok[..., None, None], np.einsum("...ki,...kj->...ij", J, J), eye)
        H = np.einsum("...ij,...kj->...ik", J, np.linalg.solve(M, np.swapaxes(J, -1, -2)).swapaxes(-1, -2))
        P = np.einsum("...i,ij->...ij", np.repeat(seen, 2, -1).astype(float), np.eye(2 * C)) - H
        X = np.where(ok[..., None], X, np.nan)
        return X, e, P, ok


# ══ time correction model ════════════════════════════════════════════════════

def segments_of(t, gap: float = 4.0) -> np.ndarray:
    """Segment number of every photo (a new one after a pause longer than gap s)."""
    t = np.asarray(t, float)
    return np.r_[0, np.cumsum(np.diff(t) > gap)].astype(int) if len(t) else np.zeros(0, int)


def basis(model: str, t, t_ref_range, starts) -> np.ndarray:
    """(len(t), K) functions of time; the correction is basis @ parameters: constant, for 'offset+rate' a line
    that is 0 in the middle and 1 at the end of the record, and 0/1 for every segment. All parameters are seconds."""
    t = np.asarray(t, float)
    a, b = t_ref_range
    cols = [np.ones(len(t))]
    if model == "offset+rate":
        cols.append((t - 0.5 * (a + b)) / max(1e-9, 0.5 * (b - a)))
    elif model != "offset":
        raise ValueError(f"model: one of {', '.join(MODELS)}")
    k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(starts) - 1)
    return np.c_[np.stack(cols, 1), np.eye(len(starts))[k]]


def interpolate(t, x, T, max_gap: float):
    """Cubic Hermite interpolation of x (S, ...) at times t, with its time derivative: value and velocity at T.
    NaN outside the photos, across gaps > max_gap s and next to a missing sample. Whole array at once, so
    missing samples cost no time (Time Resample's PCHIP goes column by column there)."""
    t, T = np.asarray(t, float), np.asarray(T, float)
    x = np.asarray(x, float).reshape(len(t), -1)
    dt = np.diff(t)
    gap = (dt <= 0) | (dt > max_gap)
    d = np.diff(x, axis=0) / np.where(gap, np.nan, dt)[:, None]                  # slope of every interval
    a = np.vstack([np.full((1, x.shape[1]), np.nan), d])                          # before / after each photo
    b = np.vstack([d, np.full((1, x.shape[1]), np.nan)])
    ha, hb = np.r_[1.0, dt][:, None], np.r_[dt, 1.0][:, None]
    m = (a * hb + b * ha) / (ha + hb)
    m = np.where(np.isfinite(m), m, np.where(np.isfinite(a), a, b))
    j = np.clip(np.searchsorted(t, T, side="right") - 1, 0, len(t) - 2)
    h = dt[j][:, None]
    s = ((T - t[j]) / dt[j])[:, None]
    x0, x1, m0, m1, dj = x[j], x[j + 1], m[j], m[j + 1], d[j]
    v = x0 * (1 + 2 * s) * (1 - s) ** 2 + x1 * s * s * (3 - 2 * s) + h * (m0 * s * (1 - s) ** 2 - m1 * s * s * (1 - s))
    g = 6 * s * (1 - s) * dj + m0 * (1 - s) * (1 - 3 * s) + m1 * s * (3 * s - 2)
    out = (T < t[0]) | (T > t[-1])
    v[out], g[out] = np.nan, np.nan
    return v, g


def choose_points(pts_ref, seen_n, n_max: int, fast_share: float = 0.6) -> np.ndarray:
    """Points for the solution: seen by 2+ cameras most of the time, preferring the fast ones
    (they carry the information), the rest spread over all points."""
    ok = seen_n >= 0.8 * max(1e-9, np.nanmax(seen_n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # points this camera never sees
        sp = np.nanstd(np.diff(pts_ref, axis=0), axis=0).sum(-1)
    sp = np.where(ok & np.isfinite(sp), sp, -1)
    idx = np.where(sp >= 0)[0]
    if len(idx) <= n_max:
        return idx
    order = idx[np.argsort(-sp[idx], kind="stable")]
    pool = order[:max(n_max, len(order) // 2)]
    a = pool[np.unique(np.linspace(0, len(pool) - 1, int(fast_share * n_max)).astype(int))]
    rest = np.setdiff1d(idx, a)
    b = rest[np.unique(np.linspace(0, len(rest) - 1, n_max - len(a)).astype(int))]
    return np.sort(np.r_[a, b])


def solve(cams, pts, times, ref: int, model: str = "offset", seg_cams=(), max_points: int = 400, max_gap: float = 3.0,
          prior: float = 1.0, seg_prior: float = 0.3, seg_sigma=None, seg_gap: float = 4.0, iterations: int = 6, block: float = 120.0,
          max_times: int = 1600, progress=None, check=None) -> dict:
    """cams: [(K, D, rvec, tvec)]; pts: [(S_c, N, 2) or None] tracked pixels; times: [(S_c,) or None];
    ref: camera whose times stay; seg_sigma: {camera: (S_c,) accuracy (s) of its photo times against its own clock},
    a tighter prior for its segments where it is known better than seg_prior. Returns a dict, see the end of this function."""
    C = len(cams)
    use = [c for c in range(C) if pts[c] is not None and times[c] is not None]
    if ref not in use:
        raise ValueError("the reference camera has no tracked points or no times")
    if len(use) < 2:
        raise ValueError("tracked points and times of at least 2 cameras are needed")
    rig = Rig(cams)
    N = pts[ref].shape[1]
    t_ref = np.asarray(times[ref], float)
    rows = np.unique(np.linspace(0, len(t_ref) - 1, min(max_times, len(t_ref))).astype(int))
    T = t_ref[rows]
    seen_n = np.zeros(N)
    for c in use:
        seen_n += np.isfinite(pts[c][::max(1, len(pts[c]) // 60), :, 0]).mean(0)
    sel = choose_points(np.asarray(pts[ref][::max(1, len(t_ref) // 400)], float), seen_n, max_points)
    if len(sel) < 10:
        raise ValueError("fewer than 10 points are followed by two or more cameras")
    q = [None if c not in use else rig.undistort(c, np.asarray(pts[c], float)[:, sel]) for c in range(C)]
    movers = [c for c in use if c != ref]
    rng = (float(np.nanmin(t_ref)), float(np.nanmax(t_ref)))
    seg0 = segments_of(t_ref, seg_gap)
    starts = np.array([t_ref[np.argmax(seg0 == k)] for k in range(seg0.max() + 1)])
    starts = np.r_[-np.inf, starts[1:] - 0.5 * seg_gap]                      # the pause before the segment's first photo
    B = basis(model, T, rng, starts)
    K = B.shape[1]
    K0 = K - len(starts)                                              # offset (and rate)
    par = np.zeros((len(movers), K))
    active = np.array([[k < K0 or (c in seg_cams and len(starts) > 1) for k in range(K)] for c in movers])
    col_c, col_b = np.where(active)                                    # camera and time function of every unknown
    P_ = len(col_c)
    seg_sd = np.full((C, len(starts)), max(float(seg_prior), 1e-6))
    for c, sg in (seg_sigma or {}).items():                             # known accuracy of every photo time
        k = np.argmax(basis(model, times[c], rng, starts)[:, K0:], 1)
        for j in np.unique(k):
            m = np.median(np.asarray(sg, float)[k == j])
            if np.isfinite(m):
                seg_sd[c, j] = min(seg_sd[c, j], max(float(m), SEG_FLOOR))
    prior_v = np.array([max(prior, 1e-6) if b < K0 else seg_sd[movers[c], b - K0] for c, b in zip(col_c, col_b)]) ** 2
    S, n = len(T), len(sel)
    blocks = np.unique(((T - T[0]) // block).astype(int), return_inverse=True)[1]
    b_start = np.r_[0, np.where(np.diff(blocks) > 0)[0] + 1]

    def linearise(par):
        x = np.full((S, n, C, 2), np.nan)
        v = np.zeros((S, n, C, 2))
        for c in use:
            tc = np.asarray(times[c], float)
            if c in movers:
                tc = tc + basis(model, tc, rng, starts) @ par[movers.index(c)]
            if c == ref:
                x[:, :, c] = q[c][rows]
                continue
            a, b = interpolate(tc, q[c], T, max_gap)
            a, b = a.reshape(S, n, 2), b.reshape(S, n, 2)
            bad = ~(np.isfinite(a) & np.isfinite(b)).all(-1)
            a[bad], b[bad] = np.nan, 0.0
            x[:, :, c], v[:, :, c] = a, b
        X, e, P, ok = rig.triangulate(x)
        # a correction d of camera c moves its interpolated point by -v d
        A = np.stack([-np.einsum("snij,snj->sni", P[..., 2 * c:2 * c + 2], v[:, :, c]) for c in movers], -1)
        return X, e.reshape(S, n, 2 * C), A * ok[..., None, None], ok, v

    def normal(X, e, A, ok, w):
        """Weighted normal equations after taking the constant and the displacement terms out of every point."""
        M, g = np.zeros((P_, P_)), np.zeros(P_)
        G = np.zeros((len(b_start), P_))
        rr, aa = np.full(e.shape, np.nan), np.full(A.shape, np.nan)
        for i in range(n):
            m = ok[:, i] & (w[:, i] > 0)
            if m.sum() < 30:
                continue
            sw = np.sqrt(w[m, i])
            d = X[m, i] - np.nanmedian(X[m, i], 0)
            sd = np.maximum(d.std(0), 1e-9)
            Z = np.c_[np.ones(m.sum()), d / sd]
            ns = int(m.sum())
            Zw = Z * sw[:, None]
            pinv = np.linalg.solve(Zw.T @ Zw + 1e-9 * ns * np.eye(4), (Z * w[m, i][:, None]).T)

            def clean(Y):
                Y = Y.reshape(ns, -1)
                return Y - Z @ (pinv @ Y)
            r_ = clean(e[m, i])                                            # (s, 2C)
            rr[m, i] = r_
            aa[m, i] = clean(A[m, i]).reshape(ns, 2 * C, len(movers))       # for the curves of the inspector
            F = clean(A[m, i][:, :, col_c] * B[m][:, None, col_b]).reshape(ns, 2 * C, P_) * sw[:, None, None]
            r1 = r_ * sw[:, None]
            Fl = F.reshape(-1, P_)
            M += Fl.T @ Fl
            gs = np.einsum("sjp,sj->sp", F, r1)
            full = np.zeros((S, P_))
            full[m] = gs
            G += np.add.reduceat(full, b_start, axis=0)
            g += gs.sum(0)
        return M, g, G, rr, aa

    hist, w = [], None
    dof = max(1, 2 * len(use) - 3)
    for it in range(iterations + 1):
        if check is not None:
            check()
        X, e, A, ok, v = linearise(par)
        if w is None:
            w = ok.astype(float)
        for _ in range(2 if it == 0 else 1):                         # robust weights from the residuals (Huber)
            M, g, G, rr, aa = normal(X, e, A, ok, w)
            nr = np.sqrt(np.nansum(rr ** 2, -1))
            sc = 1.4826 * float(np.median(nr[ok])) / 1.18
            w = np.where(ok, np.minimum(1.0, 2.0 * sc / np.maximum(nr, 1e-9)), 0.0)
        M, g, G, rr, aa = normal(X, e, A, ok, w)
        nr = np.sqrt(np.nansum(rr ** 2, -1))
        rms, med = float(np.sqrt((w[ok] * nr[ok] ** 2).sum() / w[ok].sum() / dof)), float(np.median(nr[ok]))
        if it == 0:
            first = {"rms": rms, "median": med, "resid": rr, "aa": aa, "X": X, "ok": ok}
        hist.append({"rms": rms, "median": med, "par": par.copy()})
        if progress is not None:
            progress(it, iterations, med)
        # prior, relative to the real noise: neighbouring points and times have the same errors, so the scatter
        # of the blocks of time is 'deff' times larger than independent errors would give
        noise2 = max(rms ** 2, 1e-12)
        g0 = G - G.mean(0)
        deff = max(1.0, float(np.median((g0 ** 2).sum(0) / np.maximum(noise2 * np.diag(M), 1e-300))))
        Q = np.diag(noise2 * deff / prior_v)
        flat = par[col_c, col_b]
        lhs = M + Q
        if it == iterations:
            break
        step = -np.linalg.solve(lhs, g + Q @ flat)
        par = par.copy()
        par[col_c, col_b] += np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-3:
            iterations = it + 1
            X, e, A, ok, v = linearise(par)
            M, g, G, rr, aa = normal(X, e, A, ok, w)
            nr = np.sqrt(np.nansum(rr ** 2, -1))
            rms, med = float(np.sqrt((w[ok] * nr[ok] ** 2).sum() / w[ok].sum() / dof)), float(np.median(nr[ok]))
            hist.append({"rms": rms, "median": med, "par": par.copy()})
            lhs = M + Q
            break
    # covariance from the scatter of the blocks of time (sandwich); a parameter known by the prior only: the prior
    inv = np.linalg.inv(lhs)
    nb = len(b_start)
    cov = inv @ (G.T @ G * nb / max(1, nb - 1)) @ inv.T + (inv @ Q) @ np.diag(prior_v) @ (inv @ Q).T
    sigma = np.zeros(par.shape)
    sigma[col_c, col_b] = np.sqrt(np.diag(cov))
    sd = []                                                            # +- of the whole correction at the times T
    for k in range(len(movers)):
        L = B[:, col_b] * (col_c == k)
        sd.append(np.sqrt(np.einsum("tp,pq,tq->t", L, cov, L)))
    # common shift of all other cameras against the reference (offset and rate only)
    common = {}
    if len(movers) > 1:
        W = np.array([(col_b == b) / len(movers) for b in range(K0)])
        common = {"value": W @ par[col_c, col_b], "sigma": np.sqrt(np.diag(W @ cov @ W.T))}
    delta = [np.zeros_like(np.asarray(times[c], float)) if c in use else None for c in range(C)]
    for k, c in enumerate(movers):
        delta[c] = basis(model, times[c], rng, starts) @ par[k]
    sv = np.linalg.svd(M / np.sqrt(np.outer(np.diag(M), np.diag(M)).clip(1e-300)), compute_uv=False)
    return {"model": model, "ref": ref, "movers": movers, "par": par, "sigma": sigma, "cov": cov, "common": common, "n_main": K0, "sd": np.array(sd),
            "delta": delta, "new_times": [None if times[c] is None else np.asarray(times[c], float) + (
                delta[c] if delta[c] is not None else 0) for c in range(C)],
            "rms0": hist[0]["rms"], "rms1": hist[-1]["rms"], "median0": hist[0]["median"], "median1": hist[-1]["median"],
            "history": hist, "T": T, "sel": sel, "starts": starts, "range": rng, "cond": float(sv[0] / max(sv[-1], 1e-300)),
            "curves": curves(rr, aa, ok, movers), "resid0": first["resid"], "resid1": rr, "ok": ok, "X": X, "X0": first["X"],
            "gain": depth_gain(rig, X, use, ref)}


def curves(rr, aa, ok, movers, half: float = 0.5, n: int = 41) -> dict:
    """Median error (px) against an extra shift: each camera alone, and all of them together."""
    s = np.linspace(-half, half, n)
    pick = np.where(ok.ravel())[0]
    pick = pick[::max(1, len(pick) // 60000)]
    r = np.nan_to_num(rr.reshape(-1, rr.shape[-1])[pick])
    a = np.nan_to_num(aa.reshape(-1, *aa.shape[2:])[pick])
    sp = np.sqrt((a.sum(-1) ** 2).sum(-1) + (a ** 2).sum((1, 2)))
    fast = sp >= np.percentile(sp, 80)
    r, a = r[fast], a[fast]
    out = {"shift": s, "single": {}, "common": None}
    for k, c in enumerate(movers):
        out["single"][c] = np.array([np.median(np.linalg.norm(r + a[:, :, k] * x, axis=1)) for x in s])
    if len(movers) > 1:
        out["common"] = np.array([np.median(np.linalg.norm(r + a.sum(-1) * x, axis=1)) for x in s])
    return out


# ══ independent check on the depth ═══════════════════════════════════════════

def depth_gain(rig: Rig, X, use, ref) -> np.ndarray:
    """(3, 3): change of the triangulated position when the point as seen by all cameras except the
    reference is moved by 1 along X, Y, Z (columns), at the middle of the points."""
    x = np.nanmedian(X.reshape(-1, 3), 0)
    q0, _J = rig.project(x)
    out = np.zeros((3, 3))
    for a in range(3):
        d = np.zeros(3)
        d[a] = 1.0
        q1, _J = rig.project(x + d)
        q = np.full_like(q0, np.nan)
        for c in use:
            q[c] = q0[c] if c == ref else q1[c]
        out[:, a] = rig.triangulate(q[None])[0][0] - x
    return out


def depth_check(T, X, gain, axis: int = 1, block: float = 120.0, max_gap: float = 3.0) -> dict:
    """False depth from a common time shift s of all cameras but the reference: they show x(t + s), so the
    coordinate `axis` gets the false part  s (g_x dx/dt + g_z dz/dt).  X (S, N, 3) at times T. For every point,
    a constant and a slope per block of time (slow real motion) and terms in x, x^2, z (real motion that goes
    with the load) are taken out of the coordinate and of the false part; s is the slope between the rest.
    -> {"shift": s = correction (s) still missing in the times of those cameras, "sigma": from the blocks}."""
    T = np.asarray(T, float)
    dt = np.diff(T)
    good = (dt > 0) & (dt <= max_gap)
    V = np.full(X.shape, np.nan)
    both = np.where(good[:-1] & good[1:])[0] + 1
    V[both] = (X[both + 1] - X[both - 1]) / (T[both + 1] - T[both - 1])[:, None, None]
    others = [a for a in range(3) if a != axis]
    F = sum(gain[axis, a] * V[..., a] for a in others)
    blk = ((T - T[0]) // block).astype(int)
    nb = blk.max() + 1
    num, den = np.zeros(nb), np.zeros(nb)

    def detrend(v, b, w, tt):
        """Weighted constant and slope of every block taken out of the columns of v."""
        sw = np.maximum(np.bincount(b, w, nb), 1e-300)
        tm = tt - (np.bincount(b, w * tt, nb) / sw)[b]
        stt = np.maximum(np.bincount(b, w * tm * tm, nb), 1e-300)
        out = np.empty_like(v)
        for j in range(v.shape[1]):
            c = v[:, j] - (np.bincount(b, w * v[:, j], nb) / sw)[b]
            out[:, j] = c - (np.bincount(b, w * tm * c, nb) / stt)[b] * tm
        return out
    for i in range(X.shape[1]):
        m = np.isfinite(F[:, i]) & np.isfinite(X[:, i]).all(1)
        if m.sum() < 50:
            continue
        x0 = X[m, i, others[0]] - np.median(X[m, i, others[0]])
        z0 = X[m, i, others[1]] - np.median(X[m, i, others[1]])
        cols = np.c_[X[m, i, axis] - np.median(X[m, i, axis]), F[m, i], x0, x0 ** 2, z0]
        w = np.ones(m.sum())
        for _ in range(3):
            d = detrend(cols, blk[m], w, T[m])
            Z = d[:, 2:] / np.maximum(d[:, 2:].std(0), 1e-12)
            r = d[:, :2] - Z @ np.linalg.solve(Z.T @ (Z * w[:, None]) + 1e-6 * m.sum() * np.eye(3),
                                               Z.T @ (d[:, :2] * w[:, None]))
            k0 = (w * r[:, 0] * r[:, 1]).sum() / max((w * r[:, 1] ** 2).sum(), 1e-300)
            e = np.abs(r[:, 0] - k0 * r[:, 1])
            w = np.minimum(1.0, 2 * 1.4826 * np.median(e) / np.maximum(e, 1e-12))
        num += np.bincount(blk[m], w * r[:, 0] * r[:, 1], nb)
        den += np.bincount(blk[m], w * r[:, 1] ** 2, nb)
    if den.sum() <= 0:
        return {"shift": np.nan, "sigma": np.nan}
    k = num.sum() / den.sum()
    n = int((den > 0).sum())
    s = np.sqrt(((num - k * den) ** 2).sum() * n / max(1, n - 1)) / den.sum()
    return {"shift": float(k), "sigma": float(s)}
