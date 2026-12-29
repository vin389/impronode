# node_editor/subset_matching_engine.py
"""
Subset matching that follows the deformation of the surface (DIC), sub-pixel:
inverse-compositional Gauss-Newton with the ZNSSD criterion, compiled with
numba, bicubic (Keys) interpolation of the photo. Plain functions, no Tk; used
by mesh_tracking_engine (Surface Mesh Tracker, 'matching') and by scripts.
Needs numba; mesh_tracking_engine imports this module only when it is used.

    affine      first order: the subset may move, rotate, stretch and shear
                (Baker & Matthews 2004; Pan, Li & Tong 2013)
    quadratic   second order: it may also bend, as on a buckled plate
                (6 x 6 warp of Gao et al. 2015, ICGN2)

The affine subset takes a curved displacement field for a flat one and so
underestimates the top of a buckle, more with a larger subset; the quadratic
one hardly does, but is noisier where the field is not curved.

Warp parameters: u ux uy uxx/2 uxy uyy/2, v vx vy vxx/2 vxy vyy/2 (the
second-order ones as the factors of x2, xy, y2). Coordinates: OpenCV pixels.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

ORDERS = ("affine", "quadratic")


def prepare(gray: np.ndarray) -> np.ndarray:
    """uint8 photo -> uint16 with a light blur (less interpolation error)."""
    return cv2.GaussianBlur(gray.astype(np.uint16) * 200, (5, 5), 0.7)


def refine(ref: np.ndarray, img: np.ndarray, p0, start, size: int, order: str = "affine"):
    """ref, img: photos from prepare(). p0 (N, 2) positions in ref, start (N, 2)
    first guess in img, within about 3 px (e.g. from template matching); size:
    subset size in px. -> pts (N, 2), NaN = not converged, and ZNCC (N,).
    quadratic: starts from the affine result, which is kept at the points where
    the second order does not match better."""
    if order not in ORDERS:
        raise ValueError(f"unknown matching order '{order}'")
    p0, start = (np.ascontiguousarray(a, np.float64).reshape(-1, 2) for a in (p0, start))
    n, h = len(p0), int(size) // 2
    it = np.zeros(n, np.int64)
    pts, cc = np.full((n, 2), np.nan), np.zeros(n)
    _track_affine(ref, img, p0, start, h, 25, 2e-3, 4.0, pts, cc, np.zeros((n, 4)), it)
    if order == "affine":
        return pts, cc
    base = np.where(cc[:, None] >= 0.6, pts, np.nan)
    # the gradients at the point itself come from a small affine subset
    a, c, grad = np.full((n, 2), np.nan), np.zeros(n), np.zeros((n, 4))
    _track_affine(ref, img, p0, base, min(10, h), 12, 2e-2, 3.0, a, c, grad, it)
    grad[~np.isfinite(a[:, 0])] = 0
    q, c2 = np.full((n, 2), np.nan), np.zeros(n)
    _track_quadratic(ref, img, p0, np.where(np.isfinite(a), a, base), grad, h, 15, 1e-2, 3.0, q, c2,
                     np.zeros((n, 12)), it)
    better = c2 > cc
    return np.where(better[:, None], q, pts), np.where(better, c2, cc)


# ══ compiled kernels ═════════════════════════════════════════════════════════
@njit(fastmath={'reassoc', 'contract', 'arcp', 'nsz'}, cache=True)
def _cub(t, w):
    t2, t3 = t * t, t * t * t
    w[0] = -0.5 * t + t2 - 0.5 * t3
    w[1] = 1 - 2.5 * t2 + 1.5 * t3
    w[2] = 0.5 * t + 2 * t2 - 1.5 * t3
    w[3] = -0.5 * t2 + 0.5 * t3


@njit(cache=True)
def _solve6(H, b):
    """Cholesky; False when not positive definite"""
    n = 6
    L = np.zeros((6, 6))
    for i in range(n):
        for j in range(i + 1):
            s = H[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 1e-9 * H[i, i] or s <= 0:
                    return False
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * b[k]
        b[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s -= L[k, i] * b[k]
        b[i] = s / L[i, i]
    return True


@njit(fastmath={'reassoc', 'contract', 'arcp', 'nsz'}, nogil=True, cache=True)
def _track_affine(ref, img, p0, start, h, maxit, eps, lim, pts, cc, grad, iters):
    """ref, img (H, W) uint16; p0 position in ref, start first guess in img (N, 2). h half subset size (px).
    Results in place: pts (N, 2), cc (N,) ZNCC, grad (N, 4) = ux uy vx vy, iters (N,)."""
    Hh, W = ref.shape
    m = (2 * h + 1) ** 2
    f, gx, gy, X, Y, g = np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    wx, wy = np.empty(4), np.empty(4)
    for i in range(len(p0)):
        pts[i] = np.nan
        cc[i] = 0
        iters[i] = 0
        if not (np.isfinite(p0[i, 0]) and np.isfinite(start[i, 0])):
            continue
        cx, cy = int(np.rint(p0[i, 0])), int(np.rint(p0[i, 1]))
        if cx - h < 2 or cy - h < 2 or cx + h >= W - 2 or cy + h >= Hh - 2:
            continue
        k = 0
        fm = 0.0
        for y in range(cy - h, cy + h + 1):
            for x in range(cx - h, cx + h + 1):
                f[k] = ref[y, x]
                fm += f[k]
                gx[k] = (float(ref[y, x - 2]) - 8.0 * ref[y, x - 1] + 8.0 * ref[y, x + 1] - ref[y, x + 2]) / 12
                gy[k] = (float(ref[y - 2, x]) - 8.0 * ref[y - 1, x] + 8.0 * ref[y + 1, x] - ref[y + 2, x]) / 12
                X[k], Y[k] = x - p0[i, 0], y - p0[i, 1]
                k += 1
        fm /= m
        fn = 0.0
        H = np.zeros((6, 6))
        J = np.empty(6)
        for k in range(m):
            f[k] -= fm
            fn += f[k] * f[k]
            J[0], J[1], J[2] = gx[k], gx[k] * X[k], gx[k] * Y[k]
            J[3], J[4], J[5] = gy[k], gy[k] * X[k], gy[k] * Y[k]
            for a in range(6):
                for b in range(a + 1):
                    H[a, b] += J[a] * J[b]
        fn = np.sqrt(fn)
        if fn <= 0:
            continue
        u, v, ux, uy, vx, vy = start[i, 0] - p0[i, 0], start[i, 1] - p0[i, 1], 0.0, 0.0, 0.0, 0.0
        u0, v0 = u, v
        ok, best = False, 0.0
        for it in range(maxit):
            # subset in the photo
            ex = (1 + abs(ux) + abs(uy)) * (h + 1) + 3
            ey = (1 + abs(vx) + abs(vy)) * (h + 1) + 3
            qx, qy = p0[i, 0] + u, p0[i, 1] + v
            if not (qx - ex > 0 and qy - ey > 0 and qx + ex < W - 1 and qy + ey < Hh - 1):
                ok = False
                break
            gm = 0.0
            for k in range(m):
                x = qx + (1 + ux) * X[k] + uy * Y[k]
                y = qy + vx * X[k] + (1 + vy) * Y[k]
                ix, iy = int(np.floor(x)), int(np.floor(y))
                _cub(x - ix, wx)
                _cub(y - iy, wy)
                s = 0.0
                for b in range(4):
                    r = 0.0
                    for a in range(4):
                        r += wx[a] * img[iy + b - 1, ix + a - 1]
                    s += wy[b] * r
                g[k] = s
                gm += s
            gm /= m
            gn = 0.0
            fg = 0.0
            for k in range(m):
                g[k] -= gm
                gn += g[k] * g[k]
                fg += f[k] * g[k]
            gn = np.sqrt(gn)
            if gn <= 0:
                ok = False
                break
            best = fg / (fn * gn)
            iters[i] = it + 1
            if ok:                                       # converged in the step before: this was the last quality
                break
            b6 = np.zeros(6)
            q = fn / gn
            for k in range(m):
                e = q * g[k] - f[k]
                b6[0] += gx[k] * e
                b6[1] += gx[k] * X[k] * e
                b6[2] += gx[k] * Y[k] * e
                b6[3] += gy[k] * e
                b6[4] += gy[k] * X[k] * e
                b6[5] += gy[k] * Y[k] * e
            if not _solve6(H, b6):
                ok = False
                break
            # W(p) <- W(p) o W(dp)^-1
            a11, a12, a21, a22 = 1 + b6[1], b6[2], b6[4], 1 + b6[5]
            det = a11 * a22 - a12 * a21
            if abs(det) < 0.2:
                ok = False
                break
            i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
            tx, ty = -(i11 * b6[0] + i12 * b6[3]), -(i21 * b6[0] + i22 * b6[3])
            A11, A12, A21, A22 = 1 + ux, uy, vx, 1 + vy
            u += A11 * tx + A12 * ty
            v += A21 * tx + A22 * ty
            ux, uy = A11 * i11 + A12 * i21 - 1, A11 * i12 + A12 * i22
            vx, vy = A21 * i11 + A22 * i21, A21 * i12 + A22 * i22 - 1
            if abs(u - u0) > lim or abs(v - v0) > lim or max(abs(ux), abs(uy), abs(vx), abs(vy)) > 0.35:
                ok = False
                break
            d = b6[0] ** 2 + b6[3] ** 2 + (h * h / 3.0) * (b6[1] ** 2 + b6[2] ** 2 + b6[4] ** 2 + b6[5] ** 2)
            ok = d < eps * eps or it == maxit - 2        # the last pass only measures the quality
            if it == maxit - 2 and d > 0.05 ** 2:
                ok = False
                break
        if ok:
            pts[i, 0], pts[i, 1], cc[i] = p0[i, 0] + u, p0[i, 1] + v, best
            grad[i, 0], grad[i, 1], grad[i, 2], grad[i, 3] = ux, uy, vx, vy


@njit(cache=True)
def _warp6(p):
    """warp of [x2, xy, y2, x, y, 1]; p as above"""
    a = np.array([p[3], p[4], p[5], 1 + p[1], p[2], p[0]])
    b = np.array([p[9], p[10], p[11], p[7], 1 + p[8], p[6]])
    M = np.zeros((6, 6))

    def mul(r, s):                                                               # product of two rows, terms above order 2 left out
        x2, xy, y2, x, y, c = 0, 1, 2, 3, 4, 5
        o = np.empty(6)
        o[x2] = r[x2] * s[c] + r[c] * s[x2] + r[x] * s[x]
        o[xy] = r[xy] * s[c] + r[c] * s[xy] + r[x] * s[y] + r[y] * s[x]
        o[y2] = r[y2] * s[c] + r[c] * s[y2] + r[y] * s[y]
        o[x] = r[x] * s[c] + r[c] * s[x]
        o[y] = r[y] * s[c] + r[c] * s[y]
        o[c] = r[c] * s[c]
        return o
    M[0], M[1], M[2], M[3], M[4], M[5, 5] = mul(a, a), mul(a, b), mul(b, b), a, b, 1.0
    return M


@njit(fastmath={'reassoc', 'contract', 'arcp', 'nsz'}, nogil=True, cache=True)
def _track_quadratic(ref, img, p0, start, grad, h, maxit, eps, lim, pts, cc, par, iters):
    """as _track_affine, but started from the affine result: start (N, 2) px, grad (N, 4). par (N, 12) = solution."""
    Hh, W = ref.shape
    m = (2 * h + 1) ** 2
    f, g, B = np.empty(m), np.empty(m), np.empty((m, 6))
    J = np.empty((m, 12))
    wx, wy = np.empty(4), np.empty(4)
    sc = np.array([1.0, h, h, h * h, h * h, h * h])                              # makes the 12 parameters comparable (px at the edge)
    for i in range(len(p0)):
        pts[i] = np.nan
        cc[i] = 0
        iters[i] = 0
        if not (np.isfinite(p0[i, 0]) and np.isfinite(start[i, 0])):
            continue
        cx, cy = int(np.rint(p0[i, 0])), int(np.rint(p0[i, 1]))
        if cx - h < 2 or cy - h < 2 or cx + h >= W - 2 or cy + h >= Hh - 2:
            continue
        k, fm = 0, 0.0
        for y in range(cy - h, cy + h + 1):
            for x in range(cx - h, cx + h + 1):
                f[k] = ref[y, x]
                fm += f[k]
                gx = (float(ref[y, x - 2]) - 8.0 * ref[y, x - 1] + 8.0 * ref[y, x + 1] - ref[y, x + 2]) / 12
                gy = (float(ref[y - 2, x]) - 8.0 * ref[y - 1, x] + 8.0 * ref[y + 1, x] - ref[y + 2, x]) / 12
                X, Y = x - p0[i, 0], y - p0[i, 1]
                B[k, 0], B[k, 1], B[k, 2], B[k, 3], B[k, 4], B[k, 5] = 1.0, X, Y, X * X, X * Y, Y * Y
                for a in range(6):
                    J[k, a], J[k, 6 + a] = gx * B[k, a] / sc[a], gy * B[k, a] / sc[a]
                k += 1
        fm /= m
        fn = 0.0
        for k in range(m):
            f[k] -= fm
            fn += f[k] * f[k]
        fn = np.sqrt(fn)
        if fn <= 0:
            continue
        H = np.zeros((12, 12))
        for k in range(m):
            for a in range(12):
                for b in range(a + 1):
                    H[a, b] += J[k, a] * J[k, b]
        for a in range(12):
            for b in range(a):
                H[b, a] = H[a, b]
        tr = 0.0
        for a in range(12):
            tr += H[a, a]
        for a in range(12):
            H[a, a] += 1e-9 * tr
        Hi = np.linalg.inv(H)
        p = np.zeros(12)
        p[0], p[6] = start[i, 0] - p0[i, 0], start[i, 1] - p0[i, 1]
        p[1], p[2], p[7], p[8] = grad[i, 0], grad[i, 1], grad[i, 2], grad[i, 3]
        u0, v0 = p[0], p[6]
        ok, best = False, 0.0
        for it in range(maxit):
            ex = (1 + abs(p[1]) + abs(p[2]) + (abs(p[3]) + abs(p[4]) + abs(p[5])) * (h + 1)) * (h + 1) + 3
            ey = (1 + abs(p[7]) + abs(p[8]) + (abs(p[9]) + abs(p[10]) + abs(p[11])) * (h + 1)) * (h + 1) + 3
            qx, qy = p0[i, 0] + p[0], p0[i, 1] + p[6]
            if not (qx - ex > 0 and qy - ey > 0 and qx + ex < W - 1 and qy + ey < Hh - 1):
                ok = False
                break
            gm = 0.0
            for k in range(m):
                X, Y = B[k, 1], B[k, 2]
                x = qx + (1 + p[1]) * X + p[2] * Y + p[3] * B[k, 3] + p[4] * B[k, 4] + p[5] * B[k, 5]
                y = qy + p[7] * X + (1 + p[8]) * Y + p[9] * B[k, 3] + p[10] * B[k, 4] + p[11] * B[k, 5]
                ix, iy = int(np.floor(x)), int(np.floor(y))
                _cub(x - ix, wx)
                _cub(y - iy, wy)
                s = 0.0
                for b in range(4):
                    r = 0.0
                    for a in range(4):
                        r += wx[a] * img[iy + b - 1, ix + a - 1]
                    s += wy[b] * r
                g[k] = s
                gm += s
            gm /= m
            gn, fg = 0.0, 0.0
            for k in range(m):
                g[k] -= gm
                gn += g[k] * g[k]
                fg += f[k] * g[k]
            gn = np.sqrt(gn)
            if gn <= 0:
                ok = False
                break
            best = fg / (fn * gn)
            iters[i] = it + 1
            if ok:
                break
            b12 = np.zeros(12)
            q = fn / gn
            for k in range(m):
                e = q * g[k] - f[k]
                for a in range(12):
                    b12[a] += J[k, a] * e
            d = np.zeros(12)
            for a in range(12):
                for b in range(12):
                    d[a] += Hi[a, b] * b12[b]
            size = 0.0
            for a in range(6):
                size += d[a] ** 2 + d[6 + a] ** 2
                d[a] /= sc[a]
                d[6 + a] /= sc[a]
            D6 = _warp6(d)
            if abs(np.linalg.det(D6)) < 0.05:
                ok = False
                break
            M = _warp6(p) @ np.linalg.inv(D6)
            p[3], p[4], p[5], p[1], p[2], p[0] = M[3, 0], M[3, 1], M[3, 2], M[3, 3] - 1, M[3, 4], M[3, 5]
            p[9], p[10], p[11], p[7], p[8], p[6] = M[4, 0], M[4, 1], M[4, 2], M[4, 3], M[4, 4] - 1, M[4, 5]
            if abs(p[0] - u0) > lim or abs(p[6] - v0) > lim or max(abs(p[1]), abs(p[2]), abs(p[7]), abs(p[8])) > 0.5:
                ok = False
                break
            ok = size < eps * eps or it == maxit - 2
            if it == maxit - 2 and size > 0.1 ** 2:
                ok = False
                break
        if ok:
            pts[i, 0], pts[i, 1], cc[i] = p0[i, 0] + p[0], p0[i, 1] + p[6], best
            par[i] = p
